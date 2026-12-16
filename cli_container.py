"""
/*
 * Copyright (C) 2026 Michael Niedermayer
 *
 * This file is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 2 as
 * published by the Free Software Foundation.
 *
 * This file is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License version 2 for more details.
 *
 * Additional permission:
 *
 * Michael Niedermayer is permitted to relicense this file, in whole or
 * in part, under any version of the GNU General Public License, the GNU
 * Affero General Public License, or the GNU Lesser General Public License
 * published by the Free Software Foundation.
 *
 * This additional permission is personal to Michael Niedermayer.  It is
 * not transferable and does not grant any other person permission to
 * relicense this file under a different license.
 *
 * This additional permission may be removed from modified copies of this
 * file.  Removal of this additional permission does not affect the
 * licensing of the file under the GNU General Public License version 2.
 */

Run one pass of a CLI coding agent (codex, agy, grok, claude) inside an ephemeral
container on a remote podman host, so the CLI never executes on the
wrapper host (which holds the ssh key and the provider API keys).

What belongs here: the container lifecycle, the exec channel that feeds
the prompt on stdin, the shell relay that services the CLI's MCP shell
calls, and persisting a credential the CLI refreshed mid-run. What does
NOT belong here: any CLI's command line, output format or error strings
-- those live in that CLI's reviewer module.

Built on the same podman_host primitives as the review shells --
``start_ephemeral_container`` / ``copy_into_container`` / ``podman exec``
over ``RemoteHost`` ssh -- with no bind mounts: the CLI binary is baked
into the image, everything else (credentials, the bridge, relay.py,
the prompt and schema) is ``podman cp``'d in per run.

The shell tool reaches the review containers through ``relay.py`` (see
``shell_socket.serve_dispatch``): the wrapper drives ``relay.py`` over a
``podman exec -i`` channel exactly as it drives the review shells, so no
socket ever crosses the host boundary.
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Sequence

from common import (EXIT_REVIEW_STOPPED_BY_HALT_FILE, printable,
                    tagged_thread_name)
from podman_host import (
    CONTAINER_CPUS,
    CONTAINER_EXEC_OUTPUT_CAP,
    CONTAINER_MEMORY,
    ContainerHandle,
    ContainerInfraError,
    ContainerShellSession,
    RemoteHost,
    copy_into_container,
    raise_if_unreachable,
    run_on_remote_host,
    start_ephemeral_container,
    stop_container,
    track_exec_channel,
)
from shell_socket import serve_dispatch

logger = logging.getLogger(__name__)

class CliContainer:
    """One ephemeral CLI container on a remote podman host.

    Thin lifecycle wrapper over podman_host: ``start`` launches it,
    ``put_file`` / ``put_text`` copy inputs in, ``run`` execs a command
    with the prompt on stdin, ``kill_run`` interrupts it from another
    thread, ``read_file`` retrieves an output file, and ``stop`` removes
    it. A crash leaves it to ``reap_orphaned_containers``.
    """

    def __init__(
        self,
        *,
        image: str,
        host: RemoteHost,
        memory: str = CONTAINER_MEMORY,
        cpus: str = CONTAINER_CPUS,
        network: str | None = None,
    ) -> None:
        self.image = image
        self.host = host
        self.memory = memory
        self.cpus = cpus
        self.network = network
        self.handle: ContainerHandle | None = None
        self._lock = threading.Lock()
        self._running = False

    def start(self) -> "CliContainer":
        self.handle = start_ephemeral_container(
            image=self.image, host=self.host, network=self.network,
            memory=self.memory, cpus=self.cpus,
        )
        return self

    def _cid(self) -> str:
        if self.handle is None:
            raise RuntimeError("container not started")
        return self.handle.container_id

    def exec_argv(
        self,
        remote_argv: Sequence[str],
        *,
        interactive: bool = False,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """``ssh host podman exec [-i] [-e K=V...] cid <remote_argv>``."""
        flags = ["exec"]
        if interactive:
            flags.append("-i")
        for key, value in (env or {}).items():
            flags += ["-e", f"{key}={value}"]
        return self.host.argv(["podman", *flags, self._cid(), *remote_argv])

    def put_file(self, local_path: Path, dest_dir: str,
                 *, timeout_s: float = 120.0) -> None:
        copy_into_container(self.handle, Path(local_path), dest_dir,
                            timeout_s=timeout_s)

    def put_text(self, text: str, dest_dir: str, filename: str,
                 *, timeout_s: float = 120.0) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / filename
            local.write_text(text, encoding="utf-8")
            self.put_file(local, dest_dir, timeout_s=timeout_s)

    def read_file(self, container_path: str, *, max_bytes: int,
                  timeout_s: float = 60.0) -> str | None:
        """The first ``max_bytes`` of a file in the container; ``None`` if
        it is absent.

        The container's filesystem is untrusted: the file is read through
        ``head -c``, so an oversized one comes back truncated and its
        consumer's parse fails closed, and the wrapper reads under the
        same cap, so a container whose ``head`` ignores it fails the read
        (``ContainerInfraError``) instead of filling host memory. Bytes
        that are not valid UTF-8 are replaced rather than raising.
        """
        cp = run_on_remote_host(
            self.host, "podman", "exec", self._cid(), "head", "-c", str(max_bytes),
            container_path, timeout_s=timeout_s, max_output_bytes=max_bytes)
        return cp.stdout.decode("utf-8", "replace") if cp.returncode == 0 else None

    def last_line(self, containing: str, path_glob: str, *, max_bytes: int,
                  timeout_s: float = 60.0) -> str:
        """The first ``max_bytes`` of the last line containing
        ``containing`` in the container's files matching the shell
        pattern ``path_glob``, "" without such a line; read under the
        cap of ``read_file``."""
        return run_on_remote_host(
            self.host, "podman", "exec", self._cid(), "sh", "-c",
            f'grep -hF -- "$0" {path_glob} | tail -n 1 | head -c {max_bytes}',
            containing, timeout_s=timeout_s, max_output_bytes=max_bytes,
        ).stdout.decode("utf-8", "replace")

    def run(
        self,
        argv: Sequence[str],
        *,
        input_text: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess:
        """Exec ``argv`` in the container with ``input_text`` on stdin.

        Output decoding replaces invalid UTF-8: the container is
        untrusted, and a strict decode would turn hostile bytes on
        stdout/stderr into a raised UnicodeDecodeError. Raises
        ``HostUnresponsive`` when ssh lost the host during the run.
        """
        with self._lock:
            self._running = True
        try:
            with track_exec_channel(self.handle, subprocess.Popen(
                self.exec_argv(argv, interactive=True, env=env),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace",
            )) as proc:
                try:
                    stdout, stderr = proc.communicate(input_text, timeout=timeout_s)
                except BaseException:
                    proc.kill()
                    raise
        finally:
            with self._lock:
                self._running = False
        raise_if_unreachable(self.host, proc.returncode, stderr)
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)

    def kill_run(self) -> bool:
        """SIGKILL every process but PID 1 while ``run`` is in progress, so
        it returns with the container still up for the read-backs.

        Outside a ``run`` this does nothing and returns False, so it cannot
        hit a read-back. ``kill -1`` exits 1 once only PID 1 is left (ESRCH,
        https://man7.org/linux/man-pages/man2/kill.2.html); any other
        failure removes the container instead.
        """
        with self._lock:
            if not self._running:
                return False
            try:
                rc = run_on_remote_host(
                    self.host, "podman", "exec", self._cid(),
                    "sh", "-c", "kill -KILL -1", timeout_s=60.0,
                    max_output_bytes=CONTAINER_EXEC_OUTPUT_CAP).returncode
            except ContainerInfraError:
                rc = None
        if rc not in (0, 1):
            logger.warning("killing the run failed (rc=%s); removing "
                           "its container", rc)
            self.stop()
        return True

    def stop(self) -> None:
        with self._lock:
            handle, self.handle = self.handle, None
        if handle is not None:
            stop_container(handle)


MAX_AUTH_BYTES = 256 * 1024


def persist_refreshed_auth(
    container: CliContainer, container_path: str, auth_local: Path,
    *, copied_in: str, issued: Callable[[dict], str] | None = None,
) -> None:
    """Copy a mid-run token refresh back to the host credential file.

    Best-effort: reads ``container_path``, and if it is a JSON object
    that differs from ``copied_in``, what the run started from,
    atomically replaces the host file (0600), keeping the replaced
    credentials as ``<name>.bak`` (0600). A credential the run left as
    it was is not written back: the host file may hold a refresh by a
    concurrent run. Nor is one that ``issued``, the ISO 8601 time a
    parsed credential was issued at, dates no later than the host's.
    A read/parse failure just logs -- the run already succeeded, so a
    stale host token surfaces as an auth error on a later run rather
    than failing this one.
    """
    try:
        refreshed = container.read_file(container_path, max_bytes=MAX_AUTH_BYTES)
    except Exception:
        logger.warning("could not read back %s for refresh persistence",
                       container_path, exc_info=True)
        return
    if not refreshed or refreshed == copied_in:
        return
    try:
        parsed = json.loads(refreshed)
    except ValueError:
        logger.warning("refreshed %s is not valid JSON; not persisting",
                       container_path)
        return
    if not isinstance(parsed, dict):
        logger.warning("refreshed %s is not a JSON object; not persisting",
                       container_path)
        return
    current = auth_local.read_text(encoding="utf-8") \
        if auth_local.is_file() else ""
    if refreshed == current:
        return
    if issued is not None and current:
        try:
            host_is_later = datetime.fromisoformat(issued(json.loads(current))) \
                >= datetime.fromisoformat(issued(parsed))
        except (LookupError, TypeError, ValueError, AttributeError):
            host_is_later = False
        if host_is_later:
            logger.warning("%s was refreshed later than the %s of the container; "
                           "not replaced", auth_local, container_path)
            return

    def write_0600(path: Path, text: str) -> None:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, text.encode("utf-8"))
        finally:
            os.close(fd)

    if current:
        write_0600(auth_local.with_name(auth_local.name + ".bak"), current)
    tmp = auth_local.with_name(auth_local.name + ".tmp")
    write_0600(tmp, refreshed)
    os.replace(tmp, auth_local)
    logger.info("persisted refreshed %s from container (previous kept as "
                "%s.bak)", auth_local, auth_local.name)


class CliShellRelay:
    """Drive ``relay.py`` in the CLI container and service its shell calls.

    ``start`` execs ``relay.py`` over ``podman exec -i`` and, once it
    reports its container-local socket is bound, pumps every shell-tool
    request the bridge sends up that channel to the review containers via
    ``serve_dispatch`` -- the container side of the same JSON-over-ssh
    transport the review shells use. ``stop`` tears the channel down.
    """

    def __init__(
        self,
        container: CliContainer,
        *,
        relay_container_path: str,
        machine_labels: Sequence[str],
        open_shell: Callable[[str], tuple[ContainerShellSession, str]],
        max_timeout_s: float,
        socket_path: str,
    ) -> None:
        self.container = container
        self.relay_container_path = relay_container_path
        self.socket_path = socket_path
        self.machine_labels = tuple(machine_labels)
        self.open_shell = open_shell
        self.max_timeout_s = max_timeout_s
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        # Kept so the reviewer can poison them for forensics after a crash.
        self._shells: dict[str, ContainerShellSession] = {}
        self._ready = threading.Event()
        self._ready_lines: list[bytes] = []
        self._stopping = False
        self._channel_lost = False

    def start(self, *, ready_timeout_s: float = 30.0) -> "CliShellRelay":
        argv = self.container.exec_argv(
            ["python3", self.relay_container_path, self.socket_path],
            interactive=True,
        )
        logger.info("relay start socket=%s", self.socket_path)
        self._proc = track_exec_channel(self.container.handle, subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ))
        # relay.py prints RELAY-READY on stderr once its socket is bound;
        # the CLI must not start before that, or the bridge races an unbound socket.
        threading.Thread(
            target=self._drain_stderr, daemon=True,
            name=tagged_thread_name("relay-stderr"),
        ).start()
        self._ready.wait(ready_timeout_s)
        ready = b"".join(self._ready_lines)
        if b"RELAY-READY" not in ready:
            self.stop()
            raise ContainerInfraError(f"relay failed to start: {ready!r}")
        self._thread = threading.Thread(
            target=self._serve, daemon=True,
            name=tagged_thread_name("shell-dispatch"),
        )
        self._thread.start()
        return self

    def _serve(self) -> None:
        try:
            serve_dispatch(self._proc.stdout, self._proc.stdin,
                           machine_labels=self.machine_labels,
                           open_shell=self.open_shell,
                           max_timeout_s=self.max_timeout_s,
                           shells=self._shells)
        except SystemExit as stop:
            if stop.code != EXIT_REVIEW_STOPPED_BY_HALT_FILE:
                logger.warning("run stopped (operator cancel or halted review); "
                               "killing the run")
                self.container.kill_run()
        except ValueError as exc:
            # The relay's pipes raise this once stop() closed them: a shell
            # call outlived the CLI and its response has nowhere to go.
            logger.info("shell dispatch: relay already stopped; "
                        "dropping the late shell-call response (%s)", exc)
        else:
            if not self._stopping:
                # EOF before stop(): the channel to relay.py is gone, and
                # the CLI would wait for its pending shell calls until its
                # own tool timeout.
                logger.warning("shell relay channel closed; killing the run")
                self._channel_lost = self.container.kill_run()

    def raise_if_channel_lost(self) -> None:
        if self._channel_lost:
            raise ContainerInfraError(
                "shell relay channel closed while the run was up")

    def _drain_stderr(self) -> None:
        buffered = 0
        saw_ready = False
        for raw in iter(lambda: self._proc.stderr.readline(65536), b""):
            if saw_ready:
                logger.debug("relay stderr: %s",
                             printable(raw.decode(errors="replace").rstrip()))
                continue
            if b"RELAY-READY" in raw:
                saw_ready = True
                self._ready_lines.append(raw)
                self._ready.set()
                continue
            if buffered < 65536:
                self._ready_lines.append(raw)
                buffered += len(raw)
        self._ready.set()

    def opened_sessions(self) -> list[ContainerShellSession]:
        """Review-container sessions this relay opened (for poisoning)."""
        return list(self._shells.values())

    def stop(self) -> None:
        self._stopping = True
        if self._proc is None:
            return
        self._proc.kill()
        self._proc.wait()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            try:
                stream.close()
            except OSError:
                pass
        self._proc = None
