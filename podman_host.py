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

Vendor-agnostic podman container management for the LLM review wrapper.

This module knows about Podman, the host, and the isolated network. It
deliberately does NOT know anything about OpenAI, Anthropic, or any
specific LLM provider's tool-call wire format -- that translation lives
in the per-vendor wrapper. The same primitives are intended to back an
Anthropic wrapper later without modification.

The host-side LAN-block (nftables) that prevents a compromised
container from reaching RFC1918/link-local destinations is set up
out-of-band by ``containers/setup_host`` and is NOT enforced inside
the container or by this module. The intent is that even a fully
compromised container cannot bypass the egress filter.

podman always runs on the ssh host: every control call is
``ssh DEST podman ...`` via ``RemoteHost`` (that account may be local, a
VM, or in the cloud -- it makes no difference). Fixed-shape control
commands are shlex-joined so the remote shell re-tokenizes them to the
exact argv. The LLM's open-ended shell, which cannot be safely joined
that way, never touches ssh argv: it flows through a single persistent
``ContainerShellSession`` -- one ``ssh DEST podman exec -i <cid> python3
<agent>`` pipe driving ``containers/fairy_agent.py``, so commands cross
as JSON data with no re-tokenisation and no per-command handshake.

This replaces the former ``podman --remote`` control plane: plain ssh
authenticates with OpenSSH, needs no ``podman.socket``/linger on the
host, and keeps the podman REST API off the local box entirely.
"""

from __future__ import annotations

import base64
import fcntl
import json
import logging
import math
import os
import queue
import random
import re
import shlex
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Callable, Iterator, Sequence

import service_log
from common import (JsonObject, default_cache_path, printable,
                    tagged_thread_name)

logger = logging.getLogger(__name__)

_CONTAINER_ID_TAIL = re.compile(r"(?<=\b[0-9a-f]{12})[0-9a-f]{52}\b")


@dataclass(frozen=True)
class RemoteHost:
    """The ssh account where podman runs and the containers live.

    Podman is *always* reached as ``ssh host podman ...`` (that account
    may be local, a VM, or in the cloud -- it makes no difference here).
    Plain ssh is used on purpose instead of ``podman --remote``: it
    authenticates with OpenSSH (config/agent/default keys, no Go-ssh
    quirks), needs no ``podman.socket``/linger on the host, and keeps the
    podman REST API off the local box entirely.

    Fixed-shape control commands are shlex-joined into a single remote
    command string, so the remote login shell re-tokenizes them back to
    the exact argv. Only commands assembled in this codebase may go
    through here -- never untrusted or LLM-authored shell, which runs in
    the container via the ``ContainerShellSession`` agent protocol.
    """

    ssh_dest: str
    ssh_opts: tuple[str, ...] = (
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        # The CLI agent relay reads its readiness marker off this stderr; an
        # ssh warning line there would masquerade as a failed relay start.
        "-o", "LogLevel=ERROR",
    )
    identity: str | None = None
    port: int | None = None

    def ssh_argv(self) -> list[str]:
        """``ssh`` plus client options, without the destination -- also
        usable verbatim as ``GIT_SSH_COMMAND``."""
        return ["ssh", *self.ssh_opts,
                *(["-i", self.identity] if self.identity else []),
                *(["-p", str(self.port)] if self.port else [])]

    def argv(self, remote_argv: Sequence[str]) -> list[str]:
        return [*self.ssh_argv(), self.ssh_dest, shlex.join(remote_argv)]


_SSH_CONTROL_DIR = default_cache_path("ssh")
# Win32-OpenSSH has no ControlMaster
# (https://github.com/PowerShell/Win32-OpenSSH/issues/405). A unix socket
# path holds 103 bytes on the BSDs, 107 on Linux; the socket's 32 digit
# name and separator take 33, the suffix ssh binds it under first 17
# (muxserver_listen, https://github.com/openssh/openssh-portable/blob/V_9_6_P1/mux.c).
# ssh splits an option value at whitespace and expands % and ${} in a
# ControlPath (https://man.openbsd.org/ssh_config#ControlPath).
_CONNECTIONS_POOLABLE = (os.name != "nt"
                         and len(os.fsencode(_SSH_CONTROL_DIR)) <= 103 - 33 - 17
                         and re.fullmatch(r"[\w/.+-]+", str(_SSH_CONTROL_DIR)) is not None)
_idle_control_paths: dict[RemoteHost, list[str]] = {}
_idle_control_paths_lock = threading.Lock()


@contextmanager
def pooled_connection(host: RemoteHost) -> Iterator[RemoteHost]:
    """Yield ``host`` over an ssh connection that stays open for the next
    caller and that no other caller uses meanwhile.

    The yielded host is for one command, run to its end within the block.
    """
    if not _CONNECTIONS_POOLABLE:
        yield host
        return
    with _idle_control_paths_lock:
        idle = _idle_control_paths.setdefault(host, [])
        control_path = idle.pop() if idle else None
    logger.debug("ssh connection to %s: %s", host.ssh_dest,
                 control_path or "none idle, opening one")
    if control_path is None:
        _SSH_CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        control_path = str(_SSH_CONTROL_DIR / uuid.uuid4().hex)
    pooled = replace(host, ssh_opts=(
        *host.ssh_opts, "-o", "ControlMaster=auto", "-o", "ControlPersist=60",
        "-o", f"ControlPath={control_path}"))
    try:
        yield pooled
    except BaseException:
        # If the command was killed, its connection stays open while it runs on.
        close_argv = [*pooled.ssh_argv(), "-O", "exit", host.ssh_dest]
        with suppress(subprocess.SubprocessError, OSError):
            closed = subprocess.run(close_argv, capture_output=True,
                                    timeout=HOST_RESPONSE_MARGIN_S)
            logger.debug("closed ssh connection cmd=%s rc=%d err=%s",
                         shlex.join(close_argv), closed.returncode,
                         printable(closed.stderr.decode("utf-8", "replace").strip()))
        raise
    with _idle_control_paths_lock:
        idle.append(control_path)


@dataclass(frozen=True)
class ContainerHandle:
    container_id: str
    image: str
    network: str | None
    host: RemoteHost


@dataclass(frozen=True)
class ExecResult:
    """Outcome of a single shell command executed inside the container.

    ``exit_code`` follows the agent's ``timeout(1)`` convention: ``124``
    means the agent watchdog killed the command's process group, ``127``
    means the command could not be launched. A dead channel (agent
    unresponsive past the host margin, or ssh dropped) is not an
    ``ExecResult`` -- ``ContainerShellSession.exec`` raises instead, so
    the caller aborts the (ephemeral) review.
    """

    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    stdout_truncated: bool
    stderr_truncated: bool


HOST_RESPONSE_MARGIN_S = 30.0
# ssh exits with the remote command's status, or with 255 if an error
# occurred (https://man.openbsd.org/ssh#EXIT_STATUS).
SSH_ERROR_EXIT = 255
CONTAINER_EXEC_OUTPUT_CAP = 1 << 20

# The legitimate agent has at most one response in flight; blocking the
# reader pushes back on the pipe instead of growing host memory.
_RESPONSE_QUEUE_MAX = 32

# Reader-thread sentinel for a frame exceeding the line cap.
_OVERSIZED_FRAME = object()


class ContainerInfraError(RuntimeError):
    """A fault in fairy's container infrastructure -- the podman control
    plane or the transport to it -- never in the model or provider being
    reviewed with."""


class ContainerShellError(ContainerInfraError):
    """The persistent container shell channel into a container failed."""


class HostUnresponsive(ContainerInfraError):
    """A control command on a host did not complete within its timeout,
    or ssh cannot reach the host."""


class ContainerShellSession:
    """A persistent shell channel into a review container.

    Holds one long-lived process -- in production ``ssh host podman exec
    -i <cid> python3 <agent>`` -- and speaks the newline-delimited JSON
    protocol of ``containers/fairy_agent.py``. Each :meth:`exec` writes one
    request and reads its response, so the whole LLM session pays a single
    ssh handshake instead of one per command, and commands cross as data
    (no shell re-tokenisation, and no podman REST surface on the local
    side -- only this fixed JSON schema does).

    The response stream is untrusted: PR-derived code runs in the
    container and can write to the agent's stdout (e.g. via
    ``/proc/<agent>/fd/1``), so frames may be arbitrary hostile bytes,
    not just what ``fairy_agent`` emits. Every frame is therefore
    size-capped and type-checked here, and any malformed frame kills the
    channel (fail closed) rather than being interpreted.

    Constructed from the launch ``argv`` so tests can run the real agent
    directly (``[python3, fairy_agent.py]``) without podman.
    """

    def __init__(self, launch_argv: Sequence[str], *,
                 max_output_bytes: int = 256 * 1024) -> None:
        self._argv = list(launch_argv)
        self._max_output_bytes = max_output_bytes
        # A well-formed frame holds two base64 payloads of at most
        # max_output_bytes each (4/3 expansion) plus small fixed fields.
        self._max_frame_bytes = 3 * max_output_bytes + 65536
        self._lock = threading.Lock()
        self._next_id = 0
        self._proc: subprocess.Popen | None = None
        self._responses: queue.Queue = queue.Queue(maxsize=_RESPONSE_QUEUE_MAX)

    def start(self) -> "ContainerShellSession":
        logger.info("opening container shell session cmd=%s", shlex.join(self._argv))
        self._proc = subprocess.Popen(
            self._argv,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        threading.Thread(target=self._read_loop, daemon=True,
                         name=tagged_thread_name("shell-read")).start()
        threading.Thread(target=self._drain_stderr, daemon=True,
                         name=tagged_thread_name("shell-stderr")).start()
        return self

    def _read_loop(self) -> None:
        # readline (not iteration) so a flushed line is delivered at once
        # rather than waiting for the iterator's read-ahead buffer to fill.
        stdout = self._proc.stdout
        try:
            while True:
                line = stdout.readline(self._max_frame_bytes)
                if not line:
                    return
                if len(line) >= self._max_frame_bytes and not line.endswith(b"\n"):
                    self._responses.put(_OVERSIZED_FRAME)
                    return
                self._responses.put(line)
        finally:
            self._responses.put(None)  # EOF sentinel

    def _drain_stderr(self) -> None:
        stderr = self._proc.stderr
        while True:
            line = stderr.readline(65536)
            if not line:
                return
            logger.debug("container shell stderr: %s",
                         printable(line.decode("utf-8", "replace").rstrip()))

    def exec(self, command: str, *, cwd: str | None = None,
             timeout_s: float = 120.0) -> ExecResult:
        if self._proc is None:
            raise ContainerShellError("container shell session not started")
        with self._lock:
            return self._exec_locked(command, cwd, timeout_s)

    def _exec_locked(self, command: str, cwd: str | None,
                     timeout_s: float) -> ExecResult:
        if self._proc.poll() is not None:
            raise ContainerShellError(
                f"container shell channel closed (exit={self._proc.returncode})"
            )
        req_id = self._next_id
        self._next_id += 1
        req = {
            "id": req_id, "command": command, "cwd": cwd,
            "timeout_s": timeout_s, "max_output_bytes": self._max_output_bytes,
        }
        logger.debug("container shell req id=%d timeout=%.1fs cwd=%s cmd=%s",
                     req_id, timeout_s, cwd, command)
        t0 = time.monotonic()
        try:
            self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self._terminate()
            raise ContainerShellError("container shell channel closed (write failed)") from exc
        try:
            line = self._responses.get(timeout=timeout_s + HOST_RESPONSE_MARGIN_S)
        except queue.Empty:
            logger.error(
                "container shell unresponsive id=%d timeout=%.1fs; killing channel",
                req_id, timeout_s,
            )
            self._terminate()
            raise ContainerShellError("container shell timed out waiting for response")
        if line is None:
            self._terminate()
            raise ContainerShellError("container shell channel closed (eof)")
        if line is _OVERSIZED_FRAME:
            self._terminate()
            raise ContainerShellError(
                f"container shell protocol violation: frame exceeds "
                f"{self._max_frame_bytes} bytes"
            )
        # ValueError covers JSONDecodeError, UnicodeDecodeError and binascii.Error.
        try:
            resp = json.loads(line)
        except ValueError as exc:
            self._terminate()
            raise ContainerShellError(
                "container shell protocol violation: undecodable frame"
            ) from exc
        if not isinstance(resp, dict):
            self._terminate()
            raise ContainerShellError(
                "container shell protocol violation: frame is not an object"
            )
        if resp.get("id") != req_id:
            self._terminate()
            raise ContainerShellError(
                f"container shell protocol desync: want id={req_id} got {resp.get('id')!r}"
            )
        dt = time.monotonic() - t0
        try:
            exit_code = int(resp["exit_code"])
            stdout = base64.b64decode(resp["stdout_b64"]).decode("utf-8", "replace")
            stderr = base64.b64decode(resp["stderr_b64"]).decode("utf-8", "replace")
            duration_s = float(resp.get("duration_s", dt))
            stdout_truncated = bool(resp["stdout_truncated"])
            stderr_truncated = bool(resp["stderr_truncated"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self._terminate()
            raise ContainerShellError(
                f"container shell protocol violation: bad response field: {exc!r}"
            ) from exc
        if not math.isfinite(duration_s):
            # NaN/Infinity parse as JSON here but do not survive re-encoding
            # to strict JSON downstream (tool-result payloads).
            duration_s = dt
        result = ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration_s,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
        )
        logger.debug(
            "container shell resp id=%d rc=%d dt=%.3fs out=%d%s err=%d%s",
            req_id, result.exit_code, result.duration_s,
            len(result.stdout), " (trunc)" if result.stdout_truncated else "",
            len(result.stderr), " (trunc)" if result.stderr_truncated else "",
        )
        return result

    def _terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        if self._proc is None:
            return
        logger.debug("closing container shell session")
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._terminate()
        for stream in (self._proc.stdout, self._proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass
        self._proc = None


@dataclass
class _CmdResult:
    returncode: int
    stdout: bytes
    stderr: bytes

    @property
    def stderr_text(self) -> str:
        return self.stderr.decode(errors="replace").strip()


def _run_capture(cmd: list[str], *, timeout_s: float, label: str,
                 logged_cmd: str, input_bytes: bytes | None) -> _CmdResult:
    """Run ``cmd`` to completion capturing output, with debug timing logs.

    ``label`` tags the logs (e.g. ``"podman"`` / ``"ssh"``) so the debug
    stream stays greppable per the debug-visibility rule.
    """
    logger.debug("%s start cmd=%s timeout=%.1fs", label, logged_cmd, timeout_s)
    t0 = time.monotonic()
    try:
        cp = subprocess.run(cmd, input=input_bytes, capture_output=True,
                            timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        logger.error("%s timeout cmd=%s timeout=%.1fs", label, logged_cmd, timeout_s)
        raise
    dt = time.monotonic() - t0
    logger.debug(
        "%s done cmd=%s rc=%d dt=%.3fs out=%d err=%d",
        label, logged_cmd, cp.returncode, dt, len(cp.stdout), len(cp.stderr),
    )
    return _CmdResult(returncode=cp.returncode, stdout=cp.stdout, stderr=cp.stderr)


def _run_capture_capped(cmd: list[str], *, timeout_s: float, label: str,
                        logged_cmd: str, max_output_bytes: int,
                        input_bytes: bytes | None) -> _CmdResult:
    """``_run_capture`` with a hard per-stream output cap: the command
    reads data out of an untrusted container, so its output must stay
    bounded, and ``subprocess.run`` would buffer without limit. Raises
    ``ContainerInfraError`` once either stream exceeds the cap."""
    logger.debug("%s start cmd=%s timeout=%.1fs cap=%d",
                 label, logged_cmd, timeout_s, max_output_bytes)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE if input_bytes is not None else None,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sinks: dict[str, list[bytes]] = {"out": [], "err": []}
    overrun = threading.Event()

    # Both pipes drain concurrently: reading them in sequence deadlocks
    # once the child fills the unread pipe's buffer, and only a
    # ``wait(timeout=...)`` on the process -- not a deadline between
    # blocking reads -- can actually enforce the timeout. A drainer
    # kills the child the moment its cap is crossed.
    def drain(stream, sink: list[bytes]) -> None:
        received = 0
        while True:
            chunk = stream.read(65536)
            if not chunk:
                return
            received += len(chunk)
            if received > max_output_bytes:
                overrun.set()
                proc.kill()
                return
            sink.append(chunk)

    drainers = [
        threading.Thread(target=drain, args=(proc.stdout, sinks["out"]),
                         daemon=True, name=tagged_thread_name("cap-out")),
        threading.Thread(target=drain, args=(proc.stderr, sinks["err"]),
                         daemon=True, name=tagged_thread_name("cap-err")),
    ]
    for thread in drainers:
        thread.start()
    try:
        if input_bytes is not None:
            try:
                proc.stdin.write(input_bytes)
            except BrokenPipeError:
                pass
            proc.stdin.close()
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            logger.error("%s timeout cmd=%s timeout=%.1fs",
                         label, logged_cmd, timeout_s)
            proc.kill()
            proc.wait()
            raise
        for thread in drainers:
            thread.join(timeout=HOST_RESPONSE_MARGIN_S)
        if any(thread.is_alive() for thread in drainers):
            # a sink a live drainer still appends to must not be
            # returned as a complete result
            raise ContainerInfraError(
                f"{label} command's output drain stalled: {shlex.join(cmd)}")
        if overrun.is_set():
            raise ContainerInfraError(
                f"{label} command exceeded the {max_output_bytes}-byte "
                f"output cap: {shlex.join(cmd)}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError:
                pass
    stdout, stderr = b"".join(sinks["out"]), b"".join(sinks["err"])
    logger.debug("%s done cmd=%s rc=%d dt=%.3fs out=%d err=%d", label,
                 logged_cmd, rc, time.monotonic() - t0,
                 len(stdout), len(stderr))
    return _CmdResult(returncode=rc, stdout=stdout, stderr=stderr)


def run_on_remote_host(
    host: RemoteHost,
    *remote_argv: str,
    timeout_s: float = 120.0,
    max_output_bytes: int | None = None,
    input_bytes: bytes | None = None,
) -> _CmdResult:
    """Run a fixed-shape control command on the podman host over ssh.

    See ``RemoteHost`` for why this exists and the strict limits on
    what may be passed through it. ``max_output_bytes`` bounds each
    output stream and fails closed on overrun (``ContainerInfraError``)
    -- for commands whose output an untrusted container controls.
    ``input_bytes`` is the command's stdin. Raises ``HostUnresponsive``
    when the command does not complete within ``timeout_s``, ssh
    cannot reach the host, or ``service_log`` holds the host.
    """
    logged_cmd = _CONTAINER_ID_TAIL.sub("", f"{host.ssh_dest} {shlex.join(remote_argv)}")
    if retry_at := service_log.begin_attempt(_service(host)):
        raise HostUnresponsive(
            f"{host.ssh_dest} did not answer; its next attempt is in "
            f"{retry_at - time.time():.0f}s")
    try:
        with pooled_connection(host) as pooled:
            if max_output_bytes is not None:
                result = _run_capture_capped(pooled.argv(remote_argv), timeout_s=timeout_s,
                                             label="ssh", logged_cmd=logged_cmd,
                                             max_output_bytes=max_output_bytes,
                                             input_bytes=input_bytes)
            else:
                result = _run_capture(pooled.argv(remote_argv), timeout_s=timeout_s,
                                      label="ssh", logged_cmd=logged_cmd,
                                      input_bytes=input_bytes)
    except subprocess.TimeoutExpired as exc:
        service_log.end_attempt(_service(host), _ssh_reaches(host))
        raise HostUnresponsive(
            f"{host.ssh_dest} did not answer within {timeout_s:.0f}s: "
            f"{shlex.join(remote_argv)}") from exc
    raise_if_unreachable(host, result.returncode, result.stderr_text)
    service_log.end_attempt(_service(host), True)
    return result


def _service(host: RemoteHost) -> str:
    return f"ssh {host.ssh_dest}:{host.port or 22}"


def raise_if_unreachable(host: RemoteHost, ssh_returncode: int,
                         ssh_stderr: str) -> None:
    """Raises ``HostUnresponsive`` when an ssh to ``host`` exited with
    ssh's own error status and ssh cannot reach the host."""
    if ssh_returncode == SSH_ERROR_EXIT and not _ssh_reaches(host):
        service_log.end_attempt(_service(host), False)
        raise HostUnresponsive(
            f"ssh cannot reach {host.ssh_dest}: {ssh_stderr}")


def _ssh_reaches(host: RemoteHost) -> bool:
    try:
        return _run_capture(host.argv(["true"]), timeout_s=HOST_RESPONSE_MARGIN_S,
                            label="ssh", logged_cmd=f"{host.ssh_dest} true",
                            input_bytes=None).returncode != SSH_ERROR_EXIT
    except subprocess.TimeoutExpired:
        return False


def _podman(host: RemoteHost, *args: str, timeout_s: float = 60.0) -> _CmdResult:
    """Run a short, bounded-output ``podman`` subcommand on the host over
    ssh (``image exists``, ``network create``, ``run -d``, ``rm -f``).
    The LLM's open-ended shell work goes through ``ContainerShellSession``
    instead."""
    return run_on_remote_host(host, "podman", *args, timeout_s=timeout_s)


def image_tag_exists(image_tag: str, *, host: RemoteHost) -> bool:
    """Return True if ``podman image exists <tag>`` succeeds.

    A missing image exits 1 silently; anything on stderr is podman or
    the transport failing and raises ``ContainerInfraError``.
    """
    cp = _podman(host, "image", "exists", image_tag)
    if cp.returncode != 0 and cp.stderr:
        raise ContainerInfraError(
            f"podman image exists {image_tag!r} on {host.ssh_dest} failed: "
            f"{cp.stderr_text}"
        )
    return cp.returncode == 0


def ensure_isolated_network(name: str, *, host: RemoteHost) -> None:
    """Create the named podman network if missing.

    The host nftables LAN-block that gives this network its "internet
    yes, LAN no" property is installed by ``containers/setup_host`` and
    is intentionally NOT touched here.
    """
    if _podman(host, "network", "exists", name).returncode == 0:
        logger.debug("isolated network already exists name=%s", name)
        return
    logger.info("creating isolated podman network name=%s", name)
    cp = _podman(host, "network", "create", name)
    if cp.returncode != 0:
        raise ContainerInfraError(
            f"podman network create {name!r} failed: {cp.stderr_text}"
        )


def _build_over_ssh(
    host: RemoteHost,
    *,
    image_tag: str,
    dockerfile: Path,
    context_dir: Path,
    label_args: list[str],
    timeout_s: float,
) -> int:
    """Build the image on the host, streaming the context as a tar into
    ``podman build ... -`` over ssh stdin.

    stdout/stderr are inherited so apt-get progress is visible live, per
    the debug-visibility rule -- a capture-and-print-on-failure design
    would hide minutes of build output until after it failed.
    """
    try:
        rel_dockerfile = str(dockerfile.relative_to(context_dir))
    except ValueError as exc:
        raise ContainerInfraError(
            f"dockerfile {dockerfile} must live inside build context {context_dir}"
        ) from exc
    tar_argv = ["tar", "-C", str(context_dir), "-cf", "-", "."]
    build_argv = host.argv([
        "podman", "build", "-t", image_tag, *label_args, "-f", rel_dockerfile, "-",
    ])
    logger.info(
        "podman build over ssh: %s | %s timeout=%.1fs",
        shlex.join(tar_argv), shlex.join(build_argv), timeout_s,
    )
    t0 = time.monotonic()
    tar = subprocess.Popen(tar_argv, stdout=subprocess.PIPE)
    try:
        build = subprocess.Popen(build_argv, stdin=tar.stdout)
    except OSError:
        tar.stdout.close()
        tar.kill()
        tar.wait()
        raise
    tar.stdout.close()  # build now owns the read end
    try:
        rc = build.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        logger.error("podman build over ssh timed out after %.1fs", timeout_s)
        build.kill()
        build.wait()
        tar.kill()
        tar.wait()
        raise
    tar.wait()
    logger.info("podman build over ssh done rc=%d dt=%.3fs", rc, time.monotonic() - t0)
    return rc


def image_label(image_tag: str, label_key: str, *, host: RemoteHost) -> str | None:
    """Return the value of ``label_key`` on ``image_tag``, or ``None`` if
    the image or the label is absent."""
    fmt = '{{ index .Config.Labels "' + label_key + '" }}'
    cp = _podman(host, "image", "inspect", "--format", fmt, image_tag)
    if cp.returncode != 0:
        return None
    value = cp.stdout.decode(errors="replace").strip()
    return value or None


def build_image_if_needed(
    *,
    image_tag: str,
    dockerfile: Path,
    context_dir: Path,
    force: bool = False,
    labels: dict[str, str] | None = None,
    host: RemoteHost,
    build_timeout_s: float = 3600.0,
) -> None:
    if not force and image_tag_exists(image_tag, host=host):
        logger.info("image already present tag=%s", image_tag)
        return
    label_args: list[str] = []
    for key, value in (labels or {}).items():
        label_args += ["--label", f"{key}={value}"]
    logger.info(
        "building container image tag=%s dockerfile=%s context=%s labels=%s",
        image_tag, dockerfile, context_dir, labels or {},
    )
    rc = _build_over_ssh(
        host, image_tag=image_tag, dockerfile=dockerfile,
        context_dir=context_dir, label_args=label_args, timeout_s=build_timeout_s,
    )
    if rc != 0:
        raise ContainerInfraError(
            f"podman build {image_tag!r} failed (rc={rc}); see streamed output above"
        )


# Resource limits for ephemeral review containers. The prompt advertises
# these to the model (llm_prompt), so change them here, not at call sites.
CONTAINER_MEMORY = "8g"
CONTAINER_CPUS = "8"
# Fork-bomb backstop. Verified 2026-08-09 on the fairy-review image that
# `apt-get install`, `make -j32`, and 300 concurrent processes all stay
# under this cap, so it bounds a hostile PR's process count without
# constraining real builds/fuzzing.
CONTAINER_PIDS_LIMIT = 4096

# Relative to the podman account's home, like the mirror root.
SECCOMP_PROFILE_PATH = "fairy-seccomp.json"
HOST_DEFAULT_SECCOMP_PROFILE = "/usr/share/containers/seccomp.json"
_SECCOMP_REMOVED_SYSCALLS = frozenset({
    "clone", "clone3", "unshare", "setns",
    "mount", "umount2", "pivot_root", "mount_setattr", "open_tree",
    "move_mount", "fsopen", "fsconfig", "fsmount", "fspick",
    "keyctl", "add_key", "request_key", "userfaultfd",
})
# CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS | CLONE_NEWIPC |
# CLONE_NEWUSER | CLONE_NEWPID | CLONE_NEWNET
_CLONE_NAMESPACE_FLAGS = 0x7E020000
_ENOSYS = 38


def harden_seccomp_profile(profile: JsonObject) -> JsonObject:
    """podman's default seccomp profile without the syscalls that create
    namespaces, mounts or kernel keyrings or register userfaultfd: a
    nested user namespace hands PR code the capabilities most kernel
    privilege escalations start from. ``clone`` stays allowed without
    ``CLONE_NEW*`` flags; ``clone3`` fails with ENOSYS so libc falls
    back to ``clone``."""
    syscalls = []
    for rule in profile["syscalls"]:
        names = [name for name in rule["names"]
                 if name not in _SECCOMP_REMOVED_SYSCALLS]
        if names:
            syscalls.append({**rule, "names": names})
    syscalls.append({"names": ["clone"], "action": "SCMP_ACT_ALLOW",
                     "args": [{"index": 0, "value": _CLONE_NAMESPACE_FLAGS,
                               "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ"}]})
    syscalls.append({"names": ["clone3"], "action": "SCMP_ACT_ERRNO",
                     "errnoRet": _ENOSYS})
    return {**profile, "syscalls": syscalls}


def install_seccomp_profile(host: RemoteHost) -> None:
    """Write ``harden_seccomp_profile`` of the host's own default profile
    to ``SECCOMP_PROFILE_PATH`` on ``host``."""
    default = run_on_remote_host(host, "cat", HOST_DEFAULT_SECCOMP_PROFILE)
    if default.returncode != 0:
        raise ContainerInfraError(
            f"reading {HOST_DEFAULT_SECCOMP_PROFILE} on {host.ssh_dest} failed: "
            f"{default.stderr_text}")
    try:
        profile = harden_seccomp_profile(json.loads(default.stdout))
    except (ValueError, KeyError, TypeError) as exc:
        raise ContainerInfraError(
            f"{HOST_DEFAULT_SECCOMP_PROFILE} on {host.ssh_dest} is not a "
            f"seccomp profile: {exc!r}") from exc
    logger.info("installing seccomp profile on %s: %s",
                host.ssh_dest, SECCOMP_PROFILE_PATH)
    staging = shlex.quote(SECCOMP_PROFILE_PATH + ".tmp")
    cp = run_on_remote_host(
        host, "sh", "-c",
        f"cat > {staging} && mv -f {staging} {shlex.quote(SECCOMP_PROFILE_PATH)}",
        input_bytes=json.dumps(profile).encode("utf-8"))
    if cp.returncode != 0:
        raise ContainerInfraError(
            f"writing {SECCOMP_PROFILE_PATH} on {host.ssh_dest} failed: "
            f"{cp.stderr_text}")

_state_lock = threading.Lock()
_running: dict[str, tuple[ContainerHandle, list[subprocess.Popen]]] = {}
_paused: set[str] = set()
_frozen = False
_OWNER_LABEL = "fairy.owner"
_owner_token = uuid.uuid4().hex
_owner_locks: dict[Path, IO[str]] = {}
_container_hosts_lock = threading.Lock()
_container_hosts_listener: Callable[[list[str]], None] | None = None


@dataclass(frozen=True)
class ShellHostSpec:
    """One machine that runs review containers, as configured on the CLI.

    ``label`` is the deployment-chosen machine name the LLM passes as the
    shell tool's ``machine`` parameter; the core never interprets it.
    """
    label: str
    host: RemoteHost
    cpus: str = CONTAINER_CPUS
    memory: str = CONTAINER_MEMORY
    gpu: str | None = None  # podman --device value, e.g. nvidia.com/gpu=0
    devices: tuple[str, ...] = ()
    available: bool = True

    @property
    def podman_device_args(self) -> tuple[str, ...]:
        return tuple(f"--device={d}" for d in filter(None, (self.gpu, *self.devices)))


def parse_shell_host(spec: str, *, identity: str | None = None) -> ShellHostSpec:
    """Parse ``[LABEL=]SSH_DEST[,port=N][,cpus=N][,memory=SIZE][,gpu=DEVICE][,device=PATH]...``.

    A bare ``user@host`` (or ssh alias) gets the label ``x86_64``.
    ``device=`` may repeat, one host device node per occurrence.
    Raises ValueError on unknown keys; callers turn that into a CLI error.
    """
    first, *rest = spec.split(",")
    label = "x86_64"
    ssh_dest = first
    if "=" in first.split("@", 1)[0]:
        label, ssh_dest = first.split("=", 1)
    options: dict[str, str] = {}
    devices: list[str] = []
    for segment in rest:
        key, sep, value = segment.partition("=")
        if not sep or key not in ("port", "cpus", "memory", "gpu", "device"):
            raise ValueError(f"unknown key {key!r} in shell host spec {spec!r} "
                             "(valid: port=, cpus=, memory=, gpu=, device=)")
        if key == "device":
            devices.append(value)
        else:
            options[key] = value
    return ShellHostSpec(
        label=label,
        host=RemoteHost(ssh_dest, identity=identity,
                        port=int(options["port"]) if "port" in options else None),
        cpus=options.get("cpus", CONTAINER_CPUS),
        memory=options.get("memory", CONTAINER_MEMORY),
        gpu=options.get("gpu"),
        devices=tuple(devices),
    )


def on_container_hosts_change(listener: Callable[[list[str]], None]) -> None:
    """Call ``listener`` with the hosts this process has running containers
    on, as ``SSH_DEST[:PORT]``, whenever a container starts or ends."""
    global _container_hosts_listener
    _container_hosts_listener = listener


def _container_hosts_changed() -> None:
    with _container_hosts_lock:
        with _state_lock:
            hosts = sorted({
                handle.host.ssh_dest + f":{handle.host.port}" * bool(handle.host.port)
                for handle, _ in _running.values()})
        logger.debug("hosts with running containers: %s", hosts)
        if _container_hosts_listener is not None:
            _container_hosts_listener(hosts)


def start_ephemeral_container(
    *,
    image: str,
    host: RemoteHost,
    network: str | None = None,
    memory: str = CONTAINER_MEMORY,
    cpus: str = CONTAINER_CPUS,
    extra_args: tuple[str, ...] = (),
) -> ContainerHandle:
    """Start a fresh container that lives only for one review.

    The container runs ``sleep infinity`` as PID 1; the LLM's commands
    are issued through a ``ContainerShellSession``. PID 1 without a
    SIGTERM handler never receives podman's stop signal
    (https://man7.org/linux/man-pages/man7/pid_namespaces.7.html), so
    ``--stop-timeout=0`` kills it without waiting. ``--rm`` ensures the
    container is removed when stopped, and :func:`reap_orphaned_containers`
    removes it should this process end first, so leftover state cannot be
    reused across reviews -- per the "no reuse" requirement.

    ``network`` is the podman network to attach. Pass ``None`` or ``""``
    to omit ``--network`` entirely and use podman's default (rootless
    default is pasta), which is the mode used until the out-of-band
    egress LAN-block is in place.

    The working directory comes from the image's ``WORKDIR``; we do NOT
    pass ``podman run -w``. podman 4.9.3 (rootless, overlay) rejects
    ``--workdir`` pointing at a directory created by a Containerfile
    ``WORKDIR`` instruction ("workdir ... does not exist on container")
    even though it exists and ``podman exec -w`` resolves it fine -- so
    the flag would only break startup without buying anything.

    ``--userns=nomap`` leaves the podman account itself out of the
    container's id mapping: root inside is the account's first
    subordinate uid, so a process that escapes the container owns
    nothing of the account -- not its home, its ssh keys, the mirrors or
    its other containers. A device node a review needs must therefore be
    accessible to that subordinate uid (an ACL on the node), and the
    image's directories must be real layers, since a directory podman
    creates at start belongs to the unmapped account.

    The seccomp profile is the one ``install_seccomp_profile`` put on the
    host; ``podman run`` fails naming the file on a host without it.
    """
    _hold_owner_lock(host)
    args = [
        "run", "-d", "--rm",
        f"--label={_OWNER_LABEL}={_owner_token}",
        *([f"--network={network}"] if network else []),
        f"--memory={memory}",
        f"--cpus={cpus}",
        f"--pids-limit={CONTAINER_PIDS_LIMIT}",
        # PR code runs as root inside; block it from re-gaining privileges
        # through a setuid binary. Reviews never need this (the image ships
        # no sudo and apt runs as the container's own root).
        "--security-opt=no-new-privileges",
        f"--security-opt=seccomp={SECCOMP_PROFILE_PATH}",
        "--userns=nomap",
        "--stop-timeout=0",
        *extra_args,
        image, "sleep", "infinity",
    ]
    logger.info(
        "starting ephemeral container image=%s network=%s memory=%s cpus=%s extra_args=%s",
        image, network or "(default)", memory, cpus, list(extra_args),
    )
    cp = _podman(host, *args, timeout_s=120.0)
    if cp.returncode != 0:
        raise ContainerInfraError(
            f"podman run failed: {cp.stderr_text}"
        )
    container_id = cp.stdout.decode(errors="replace").strip()
    if not container_id:
        raise ContainerInfraError("podman run returned empty container id")
    logger.info(
        "ephemeral container started id=%s image=%s network=%s",
        container_id[:12], image, network,
    )
    handle = ContainerHandle(
        container_id=container_id, image=image, network=network, host=host,
    )
    with _state_lock:
        _running[container_id] = (handle, [])
        frozen = _frozen
    _container_hosts_changed()
    if frozen:
        pause_container(handle)
    return handle


def _reap(host: RemoteHost, container_ids: list[str], what: str) -> bool:
    """``podman rm -f`` the leaked ``container_ids``, ``what`` naming them in
    the logs; True once they are gone."""
    rm = _podman(host, "rm", "-f", *container_ids, timeout_s=120.0)
    if rm.returncode != 0:
        logger.warning("reap: rm of %d %s on %s failed: %s", len(container_ids),
                       what, host.ssh_dest, rm.stderr_text)
        return False
    logger.info("reaped %d %s on %s: %s", len(container_ids), what,
                host.ssh_dest, container_ids)
    return True


def _owner_dir(host: RemoteHost) -> Path:
    return default_cache_path("container-owners") / f"{host.ssh_dest}_{host.port}"


def _hold_owner_lock(host: RemoteHost) -> None:
    """Mark this process as the live owner of its containers on ``host``
    until it ends, however it ends: the kernel drops an flock with its
    holder. The file is locked before it is renamed into view, so a
    reaper never sees it unlocked while this process lives."""
    directory = _owner_dir(host)
    with _state_lock:
        if directory in _owner_locks:
            return
        directory.mkdir(parents=True, exist_ok=True)
        staging = directory / f".{_owner_token}"
        lock = open(staging, "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        staging.rename(directory / _owner_token)
        _owner_locks[directory] = lock


def reap_orphaned_containers(host: RemoteHost) -> None:
    """Remove the containers on ``host`` whose owner, a process on this
    machine, has ended without removing them; paused ones stay for
    inspection. Containers owned from other machines are left alone,
    as is everything on a host that does not answer."""
    directory = _owner_dir(host)
    for owner_file in directory.glob("[!.]*") if directory.is_dir() else ():
        try:
            lock = open(owner_file)
        except FileNotFoundError:
            continue
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                listed = _podman(host, "ps", "-a", "--filter",
                                 f"label={_OWNER_LABEL}={owner_file.name}",
                                 "--format", "{{.ID}} {{.State}}")
                if listed.returncode != 0:
                    logger.warning("reap: listing the containers of %s on %s failed: %s",
                                   owner_file.name, host.ssh_dest, listed.stderr_text)
                    continue
                orphans = []
                for line in listed.stdout.decode(errors="replace").splitlines():
                    container_id, _, state = line.partition(" ")
                    if state != "paused":
                        orphans.append(container_id)
                if orphans and not _reap(
                        host, orphans, f"container(s) of ended owner {owner_file.name}"):
                    continue
            except HostUnresponsive as exc:
                logger.warning("reap: skipping %s, it does not answer: %s",
                               host.ssh_dest, exc)
                return
            owner_file.unlink(missing_ok=True)


def reap_stale_containers(
    host: RemoteHost, *, images: Sequence[str], older_than: str = "60m",
) -> int:
    """Force-remove leaked review/CLI agent containers on ``host``.

    Fairy's containers run ``sleep infinity``, so an interrupted or crashed
    run (before the wrapper's cleanup) leaves them behind. This reaps only
    the given ``images`` and only containers in ``created``/``exited``
    state -- never ``running`` (a live review is ``Up``) and never
    ``paused`` (the poison path keeps those for forensics) -- and only
    those older than ``older_than`` (a podman duration), so a container a
    concurrent run just created is never removed. Best-effort; returns the
    number removed and logs on failure.
    """
    removed = 0
    for image in images:
        listed = _podman(
            host, "ps", "-aq",
            "--filter", f"ancestor={image}",
            "--filter", f"until={older_than}",
            "--filter", "status=created",
            "--filter", "status=exited",
            timeout_s=60.0,
        )
        if listed.returncode != 0:
            logger.warning(
                "reap: listing %s on %s failed: %s", image, host.ssh_dest,
                listed.stderr_text)
            continue
        ids = listed.stdout.decode(errors="replace").split()
        if ids and _reap(host, ids, f"stale container(s) image={image}"):
            removed += len(ids)
    return removed


def track_exec_channel(handle: ContainerHandle,
                       proc: subprocess.Popen) -> subprocess.Popen:
    """Register ``proc``, a ``podman exec`` into ``handle``'s container, to
    be killed when the container is paused; returns ``proc``."""
    with _state_lock:
        if handle.container_id in _running:
            _running[handle.container_id][1].append(proc)
            return proc
        paused = handle.container_id in _paused
    if paused:
        proc.kill()
    return proc


def pause_container(handle: ContainerHandle) -> None:
    """``podman pause`` the container, preserving it for forensics, and kill
    this process's exec channels into it so the calls blocked on them fail.

    Unlike :func:`stop_container` this leaves the container on the host --
    frozen, not removed -- so a review container suspected of tampering
    (see the CLI agent poison path) can be inspected later. A container that
    cannot be paused is removed instead. The operator must ``podman rm -f``
    a paused one by hand once done, since nothing else will reclaim it;
    a later stop_container leaves it in place.
    """
    with _state_lock:
        if handle.container_id in _paused:
            return
        _paused.add(handle.container_id)
        _, channels = _running.pop(handle.container_id, (None, []))
    _container_hosts_changed()
    logger.debug("pausing container id=%s exec_channels=%d",
                 handle.container_id[:12], len(channels))
    cp = _podman(handle.host, "pause", handle.container_id, timeout_s=60.0)
    for proc in channels:
        proc.kill()
    if cp.returncode != 0:
        logger.warning(
            "podman pause id=%s failed: %s; removing it instead",
            handle.container_id[:12], cp.stderr_text,
        )
        with _state_lock:
            _paused.discard(handle.container_id)
        stop_container(handle)
        return
    logger.warning(
        "container PAUSED for forensics id=%s host=%s; inspect it, then "
        "`podman rm -f %s` on that host to release the resources",
        handle.container_id[:12], handle.host.ssh_dest, handle.container_id[:12],
    )


def pause_all_containers() -> None:
    """Pause every container this process started and has not removed, and
    every one it starts from now on."""
    global _frozen
    with _state_lock:
        _frozen = True
        handles = [handle for handle, _ in _running.values()]
    logger.warning("pausing all %d running container(s) of this process",
                   len(handles))
    for handle in handles:
        pause_container(handle)


def stop_all_containers() -> None:
    """Remove every running container this process started; paused ones
    stay. A container whose start is still in flight is left to
    :func:`reap_orphaned_containers`."""
    with _state_lock:
        handles = [handle for handle, _ in _running.values()]
    logger.warning("removing all %d running container(s) of this process",
                   len(handles))
    for handle in handles:
        stop_container(handle)


def stop_container(handle: ContainerHandle) -> None:
    """Forcibly remove the container, unless it was paused.

    Safe to call multiple times -- if the container is already gone
    (e.g. ``--rm`` cleanup raced us) we log a warning and return.
    """
    with _state_lock:
        if handle.container_id in _paused:
            logger.info("container id=%s stays paused", handle.container_id[:12])
            return
        _running.pop(handle.container_id, None)
    _container_hosts_changed()
    logger.debug("stopping container id=%s", handle.container_id[:12])
    cp = _podman(handle.host, "rm", "-f", handle.container_id, timeout_s=60.0)
    if cp.returncode != 0:
        logger.warning(
            "podman rm -f id=%s failed (already gone?): %s",
            handle.container_id[:12], cp.stderr_text,
        )
        return
    logger.info("ephemeral container stopped id=%s", handle.container_id[:12])


def copy_into_container(
    handle: ContainerHandle,
    local_path: Path,
    dest_dir: str,
    *,
    timeout_s: float = 120.0,
    attempts: int = 3,
) -> None:
    """Copy one local file into the container by streaming a single-file
    tar into ``podman cp -`` over ssh (no host temp file, no quoting).
    ``dest_dir`` is created first. A failed ``podman cp`` is retried up
    to ``attempts`` times with a short random delay."""
    local_path = Path(local_path)
    cp = run_on_remote_host(handle.host, "podman", "exec", handle.container_id,
                            "mkdir", "-p", dest_dir, timeout_s=timeout_s,
                            max_output_bytes=CONTAINER_EXEC_OUTPUT_CAP)
    if cp.returncode != 0:
        raise ContainerInfraError(
            f"mkdir -p {dest_dir} in container failed: "
            f"{cp.stderr_text}"
        )
    # Without -b 1 tar pads the stream to 10240 bytes, and podman 4.9.3 cp
    # failed with "io: read/write on closed pipe" on every try at each of
    # 7 file sizes whose padding reached past a 32768 byte offset of the
    # stream; with -b 1 none of 131 sizes failed (observed 2026-10-02).
    tar_argv = ["tar", "-b", "1", "-C", str(local_path.parent), "-cf", "-", local_path.name]
    cp_remote_argv = ["podman", "cp", "-", f"{handle.container_id}:{dest_dir}"]
    logger.info("copy into container id=%s file=%s -> %s",
                handle.container_id[:12], local_path, dest_dir)
    for attempt in range(1, attempts + 1):
        with pooled_connection(handle.host) as pooled:
            error = _pipe_tar_into_cp(tar_argv, pooled.argv(cp_remote_argv), timeout_s)
        if error is None:
            return
        if attempt == attempts:
            raise ContainerInfraError(f"podman cp into container failed: {error}")
        delay = random.uniform(0.5, 3.0)
        logger.info(
            "podman cp into container id=%s failed (attempt %d/%d): %s; retrying in %.1fs",
            handle.container_id[:12], attempt, attempts, error.replace("\n", " "), delay,
        )
        time.sleep(delay)


def _pipe_tar_into_cp(tar_argv: list[str], cp_argv: list[str],
                      timeout_s: float) -> str | None:
    """Run ``tar_argv | cp_argv``; None on success, else cp's stderr."""
    tar = subprocess.Popen(tar_argv, stdout=subprocess.PIPE)
    cpp = subprocess.Popen(cp_argv, stdin=tar.stdout,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tar.stdout.close()
    try:
        _, err = cpp.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        cpp.kill()
        cpp.wait()
        tar.kill()
        tar.wait()
        raise
    tar.wait()
    if cpp.returncode == 0:
        return None
    return err.decode(errors="replace").strip()


def open_container_shell(
    handle: ContainerHandle,
    agent_remote_path: str,
    *,
    max_output_bytes: int = 256 * 1024,
) -> ContainerShellSession:
    """Open the persistent shell channel into the container:
    ``ssh host podman exec -i <cid> python3 <agent>`` driving the
    ``fairy_agent`` protocol."""
    argv = handle.host.argv([
        "podman", "exec", "-i", handle.container_id, "python3", agent_remote_path,
    ])
    session = ContainerShellSession(argv, max_output_bytes=max_output_bytes).start()
    track_exec_channel(handle, session._proc)
    return session
