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

The ``Reviewer`` shared by the CLI coding-agent backends (codex, agy, grok, claude).

One pass of a ``RoleSpec`` is one CLI process in an ephemeral container
on the backend's podman host (see ``cli_container``): the role prompt
goes in on stdin or as a file, with the patch and source bundle inlined,
the CLI drives the model, the review-container shell reaches it as an MCP tool
through ``mcp_shell_bridge.py`` -> ``relay.py`` -> ``serve_dispatch``,
and the schema-forced final object comes back for ``role.validate``.

What belongs here: everything the backends do alike -- the prompt, the
container and relay lifecycle, the credential copy-in and refresh
persistence, the concurrency slot, the debug dump, the poison and
cleanup paths, and the exceptions the pipeline treats as clean
provider-side stops. What does NOT belong here: a CLI's command line,
its output format and its error strings -- a backend supplies those
through ``_stage``, ``_run_summary`` and ``_final_object``.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Sequence

from cli_container import CliContainer, CliShellRelay, persist_refreshed_auth
import concurrency
from common import JsonObject, dump_response_debug_artifacts
from llm_prompt import REVIEWER_ROLE, generate_llm_prompt
from llm_review_api import (BadModelOutput, BranchCollectionFailed, LoginFailed,
                            ProviderTurnFailed, QuotaExhausted, ReviewContext,
                            Reviewer, RoleSpec, allowance_left, ensure_quota)
from podman_host import ContainerInfraError, HostUnresponsive, ShellHostSpec
from prompt_budget import fit_strings
import shell_tool

__all__ = [
    "MCP_TOOL_TIMEOUT_S",
    "CliAuthFailed",
    "CliReviewer",
    "Staged",
    "last_event",
    "parse_event_line",
]

logger = logging.getLogger(__name__)
_unresponsive_hosts: set[ShellHostSpec] = set()

_REPO_DIR = Path(__file__).resolve().parent
_BRIDGE_PATH = _REPO_DIR / "mcp_shell_bridge.py"
_BRIDGE_CLIENT_PATH = _REPO_DIR / "shell_bridge_client.py"
_RELAY_PATH = _REPO_DIR / "containers" / "relay.py"

# Deliberately far above the real per-command cap, which is enforced
# wrapper-side (exec_shell_call clamps to --podman-exec-timeout).
MCP_TOOL_TIMEOUT_S = 86_400


class CliAuthFailed(LoginFailed):
    """The CLI rejected the stored credentials; only a human login can
    restore service, so do not retry."""


@dataclass(frozen=True)
class Staged:
    """What ``_stage`` prepared for one run: the CLI argv, the container
    env of that process, what it reads on stdin, and local files to copy
    in as ``(file, container directory)`` before it starts."""

    cmd: list[str]
    env: dict[str, str]
    stdin_text: str
    files: list[tuple[Path, str]] = field(default_factory=list)


def parse_event_line(line: str) -> JsonObject | None:
    """One JSONL event, or ``None`` for a blank, non-JSON or non-object line."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def last_event(jsonl: str,
               wanted: Callable[[JsonObject], bool]) -> JsonObject | None:
    """The last JSONL event ``wanted`` accepts, or ``None``."""
    for line in reversed(jsonl.splitlines()):
        event = parse_event_line(line)
        if event is not None and wanted(event):
            return event
    return None


class CliReviewer(Reviewer):
    """One CLI pass of a ``RoleSpec`` behind the shared interface.

    Class attributes a backend sets:

    ``backend``
        the provider prefix (``"codex"``); also the concurrency slot,
        the prompt vendor and the debug-dump id prefix
    ``efforts``
        the ``@effort`` values the CLI accepts
    ``run_dir``
        the container directory for per-run files (schema, bridge, relay)
    ``credential_dir``
        the container directory the credential file is copied into
    ``credential_name``
        the credential's file name, there and in the wrapper-side home
    ``default_home``
        that home relative to the user's own, for when none is given
    ``home_help``
        the help of the programs' ``--<backend>-home``
    ``image_binaries``
        the names its image has in /usr/local/bin, the CLI's first
    ``max_patch_bytes``, ``max_bundle_bytes``
        the most patch and source a run inlines when the backend takes
        part
    ``max_prompt_bytes``
        the most prompt the CLI is given; the context's inputs are cut
        to fit, then the prompt itself
    ``login_hint``
        how a human restores a rejected credential
    ``credential_issued``
        the ISO 8601 time a parsed credential was issued at; None when
        the credential does not tell

    ``default_image``, the tag of the backend's image, follows from
    ``backend``.

    ``run(ctx)`` raises ``QuotaExhausted`` while the credential's account
    is held off for an exhausted balance or usage window (``quota_key``),
    ``CliAuthFailed`` after setting the host credential aside as
    ``<name>.invalid`` so later passes fail fast, ``ProviderTurnFailed``
    when the provider ended the turn, and ``BadModelOutput`` when the
    final object fails validation.
    """

    backend: str
    efforts: tuple[str, ...]
    run_dir: str
    credential_dir: str
    credential_name: str
    default_home: str
    home_help: str
    image_binaries: tuple[str, ...]
    max_patch_bytes: int
    max_bundle_bytes: int
    max_prompt_bytes = sys.maxsize
    login_hint: str
    credential_issued: Callable[[dict], str] | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls.default_image = f"localhost/fairy-{cls.backend}:latest"

    def __init__(
        self,
        model: str,
        *,
        name: str,
        role: RoleSpec = REVIEWER_ROLE,
        cli_bin: str | None = None,
        home: str | None = None,
        hosts: Sequence[ShellHostSpec] = (),
        image: str | None = None,
        exec_timeout_s: float = 600.0,
        effort: str | None = None,
        run_timeout_s: float = 0.0,
        verbose: bool = False,
        debug_dir: str | None = None,
    ) -> None:
        if effort is not None and effort not in self.efforts:
            raise ValueError(f"effort {effort!r} not in {self.efforts}")
        self.model = model
        self.name = name
        self.role = role
        self.hosts = hosts
        self.cli_bin = cli_bin or self.backend
        self.image = image or self.default_image
        self.credential_local = (
            Path(home) if home else Path.home() / self.default_home
        ) / self.credential_name
        self.exec_timeout_s = exec_timeout_s
        self.effort = effort
        self.run_timeout_s = run_timeout_s  # 0 disables the watchdog
        self.verbose = verbose
        self.debug_dir = debug_dir

    @property
    def socket_path(self) -> str:
        return f"{self.run_dir}/shell.sock"

    @property
    def quota_key(self) -> str:
        """The ``account_log`` key of the credential's account."""
        return f"{self.backend}/{self.credential_local}"

    @property
    def credential_container_path(self) -> str:
        return f"{self.credential_dir}/{self.credential_local.name}"

    def _bridge_args(self, machine_labels: tuple[str, ...]) -> list[str]:
        """What ``python3`` runs as the CLI's MCP server (see ``_stage``)."""
        return [f"{self.run_dir}/{_BRIDGE_PATH.name}", "--socket", self.socket_path,
                *(arg for label in machine_labels for arg in ("--machine", label))]

    def _schema_file(self, scratch: str) -> Path:
        """The role's output schema as a file in ``scratch``, for ``_stage``
        of a CLI that takes the schema as a path."""
        schema = Path(scratch) / "output_schema.json"
        schema.write_text(json.dumps(self.role.schema["schema"]), encoding="utf-8")
        return schema

    def _prompt_features(self) -> set[str]:
        """Prompt features beyond ``source_bundle`` / ``podman_shell``."""
        return set()

    def _prompt_tail(self, use_shell: bool) -> str:
        """Backend-specific lines after the role's user texts; "" for none."""
        return ""

    @abstractmethod
    def _stage(self, scratch: str, prompt: str, *, use_shell: bool,
               machine_labels: tuple[str, ...]) -> Staged:
        """Prepare the run before the container starts.

        ``scratch`` is a local directory for files to copy in; ``prompt``
        reaches the CLI on stdin or in one of those files. With
        ``use_shell`` the CLI must be configured to spawn
        ``{run_dir}/mcp_shell_bridge.py --socket {socket_path}
        --machine L...`` as its MCP server; the base copies the bridge,
        its client and the relay into ``run_dir``.
        """

    @abstractmethod
    def _run_summary(self, proc: subprocess.CompletedProcess
                     ) -> tuple[JsonObject, str]:
        """``(usage, error_text)`` of the finished process, for the log and
        the debug dump; must not raise."""

    @abstractmethod
    def _final_object(self, container: CliContainer,
                      proc: subprocess.CompletedProcess,
                      error_text: str) -> object:
        """The CLI's final object for ``role.validate``, or a raised
        ``QuotaExhausted`` / ``CliAuthFailed`` / ``ProviderTurnFailed`` /
        ``RuntimeError`` (``BadModelOutput`` when the CLI ran but its
        final message is not JSON)."""

    def _allowance_left(self, container: CliContainer
                        ) -> tuple[float | None, float | None]:
        """``allowance_left``'s ``remaining_allowance`` and ``resets_at``
        after the run in ``container``."""
        return None, None

    def _credential_missing(self) -> LoginFailed:
        return LoginFailed(
            f"{self.name}: {self.backend} credential "
            f"{self.credential_local.name} not found at "
            f"{self.credential_local} ({self.login_hint})"
        )

    def _invalidate_credential(self, errors: str) -> CliAuthFailed:
        """Set the host credential aside as ``<name>.invalid`` and return
        the ``CliAuthFailed`` to raise."""
        invalidated = self.credential_local.with_name(
            self.credential_local.name + ".invalid")
        try:
            self.credential_local.replace(invalidated)
        except FileNotFoundError:
            pass  # a parallel pass already set it aside
        logger.critical(
            "%s: credentials rejected; %s set aside as %s so no further "
            "logins are attempted until a human logs in again (%s)", self.backend,
            self.credential_local, invalidated.name, self.login_hint)
        return CliAuthFailed(
            f"{self.name}: {self.backend} rejected the credentials; "
            f"{self.credential_local} set aside as {invalidated.name}, "
            f"{self.login_hint} to restore service; errors: {errors or '-'}"
        )

    def _build_prompt(self, ctx: ReviewContext, use_shell: bool) -> str:
        features = self._prompt_features()
        if ctx.source_bundle is not None:
            features.add("source_bundle")
        if use_shell:
            features.add("podman_shell")
        developer = generate_llm_prompt(
            role=self.role.name,
            vendor=self.backend,
            model=self.model,
            features=features,
            repo_roots=ctx.repo_roots,
            container_repo_mounts=ctx.repo_mount_paths,
            machines=ctx.machines,
            reviewer_username=ctx.reviewer_username,
            project_facts=ctx.project_facts,
            ci_triage_mode=ctx.ci_triage_mode,
            **self.role.prompt_kwargs,
        )
        user_texts = self.role.user_texts(ctx)
        parts = [developer, user_texts[0]]
        if ctx.patch_text:
            parts.append(ctx.patch_text)
        if ctx.source_bundle is not None:
            parts.append(ctx.source_bundle)
        parts.extend(user_texts[1:])
        if tail := self._prompt_tail(use_shell):
            parts.append(tail)
        parts.append(
            "Your final message must be exactly one JSON object matching "
            "the configured output schema -- no surrounding text."
        )
        return "\n\n".join(parts)

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        if not self.hosts:
            raise RuntimeError(
                f"{self.name}: {self.backend} requires --{self.backend}-host; "
                f"there is no local {self.backend} backend."
            )
        ensure_quota(self.quota_key, self.allowance_limit)
        use_shell = bool(ctx.machines) and ctx.open_shell is not None
        prompt = self._build_prompt(ctx, use_shell)
        excess_bytes = len(prompt.encode(errors="replace")) - self.max_prompt_bytes
        if excess_bytes > 0:
            prompt = fit_strings(
                self._build_prompt(ctx.with_inputs_cut(excess_bytes), use_shell),
                self.max_prompt_bytes)
            logger.info(
                "%s prompt exceeded its %d bytes by %d, inputs cut to a prompt of %d",
                self.backend, self.max_prompt_bytes, excess_bytes,
                len(prompt.encode(errors="replace")))
        scratch = tempfile.mkdtemp(prefix=f"fairy-{self.backend}-")  # local staging only
        container: CliContainer | None = None
        relay: CliShellRelay | None = None
        machine_labels = tuple(m.label for m in ctx.machines)
        try:
            if not self.credential_local.is_file():
                raise self._credential_missing()
            staged = self._stage(scratch, prompt, use_shell=use_shell,
                                 machine_labels=machine_labels)

            for spec in sorted(self.hosts, key=_unresponsive_hosts.__contains__):
                try:
                    container = CliContainer(
                        image=self.image, host=spec.host,
                        memory=spec.memory, cpus=spec.cpus,
                    ).start()
                    break
                except HostUnresponsive as exc:
                    _unresponsive_hosts.add(spec)
                    logger.warning("%s host does not answer: %s", self.backend, exc)
            if container is None:
                raise HostUnresponsive(
                    f"no {self.backend} host answers: "
                    + ", ".join(spec.host.ssh_dest for spec in self.hosts))
            for local, dest_dir in staged.files:
                container.put_file(local, dest_dir)
            if use_shell:
                for local in (_BRIDGE_PATH, _BRIDGE_CLIENT_PATH, _RELAY_PATH):
                    container.put_file(local, self.run_dir)
                relay = CliShellRelay(
                    container,
                    relay_container_path=f"{self.run_dir}/relay.py",
                    machine_labels=machine_labels,
                    open_shell=ctx.open_shell,
                    max_timeout_s=self.exec_timeout_s,
                    socket_path=self.socket_path,
                ).start()

            with concurrency.slot(self.backend):
                # Not before the wait for the slot: the pass that held it
                # may have refreshed the credential.
                credential = Path(scratch) / self.credential_local.name
                try:
                    shutil.copy2(self.credential_local, credential)
                except FileNotFoundError as exc:
                    raise self._credential_missing() from exc
                container.put_file(credential, self.credential_dir)
                logger.info(
                    "%s start role=%s model=%s effort=%s shell=%s host=%s",
                    self.backend, self.role.name, self.model,
                    self.effort or "-", use_shell, spec.host.ssh_dest,
                )
                started = time.monotonic()
                try:
                    proc = container.run(
                        staged.cmd, input_text=staged.stdin_text,
                        env=staged.env,
                        timeout_s=self.run_timeout_s or None,
                    )
                except subprocess.TimeoutExpired:
                    raise RuntimeError(
                        f"{self.name}: {self.backend} exceeded "
                        f"--{self.backend}-timeout-seconds "
                        f"({self.run_timeout_s:.0f}s)"
                    )
                finally:
                    # The CLI may have rotated the OAuth tokens mid-run, and
                    # --rm is about to discard the container's copy.
                    persist_refreshed_auth(
                        container, self.credential_container_path,
                        self.credential_local,
                        copied_in=credential.read_text(encoding="utf-8"),
                        issued=self.credential_issued)
                elapsed = time.monotonic() - started

            if relay is not None:
                relay.raise_if_channel_lost()
            usage, error_text = self._run_summary(proc)
            logger.info(
                "%s done rc=%d dt=%.1fs usage=%s", self.backend,
                proc.returncode, elapsed,
                json.dumps(usage, ensure_ascii=False) if usage else "-",
            )
            self._dump_debug_artifacts(ctx, prompt, staged.cmd, proc, usage)
            result = self.role.validate(
                self._final_object(container, proc, error_text))
            allowance_left(self.quota_key, self.allowance_limit,
                           *self._allowance_left(container))
            ctx.collect_into(
                result, relay.opened_sessions() if relay is not None else [])
            if self.verbose:
                verdict = result.get("classification") or result.get("route") or "-"
                logger.debug("%s %s verdict=%s", self.backend,
                             self.role.name, verdict)
            return result
        except (LoginFailed, QuotaExhausted, ProviderTurnFailed):
            raise  # clean provider-side stop; the containers are not suspect
        except BadModelOutput:
            raise  # the CLI ran fine, only the final JSON was malformed
        except BranchCollectionFailed:
            raise  # the CLI ran fine; fairy's own branch packing failed
        except ContainerInfraError:
            raise  # the hosts failed fairy, not the model: nothing to inspect
        except Exception:
            shell_tool.abort_if_cancelled()
            if shell_tool.halted():
                raise  # a sibling's halt tore this run down; not evidence

            # An abnormal exit may mean a PR-derived command tampered with the
            # review containers, so mark them for forensics rather than removal.
            if ctx.report_poisoned is not None and relay is not None:
                for session in relay.opened_sessions():
                    ctx.report_poisoned(session)
            raise
        finally:
            if relay is not None:
                relay.stop()
                if ctx.close_shells is not None:
                    ctx.close_shells(relay.opened_sessions())
            if container is not None:
                container.stop()
            shutil.rmtree(scratch, ignore_errors=True)

    def _dump_debug_artifacts(
        self, ctx: ReviewContext, prompt: str, cmd: list[str],
        proc: subprocess.CompletedProcess, usage: JsonObject,
    ) -> None:
        """One dump file per run in the API backends' request/response
        format (``dump_response_debug_artifacts``), so CLI runs read the
        same way as openai:/anthropic: ones in the debug dir."""
        if not self.debug_dir:
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dump_response_debug_artifacts(
            {
                "id": f"{self.backend}-{stamp}-{self.role.name}",
                "model": self.model,
                "events": [parse_event_line(line) or {"raw": line}
                           for line in proc.stdout.splitlines()
                           if line.strip()],
                "stderr": proc.stderr,
                "returncode": proc.returncode,
                "usage": usage,
            },
            {"model": self.model, "effort": self.effort, "cmd": cmd,
             "input": prompt},
            wrapper_request=ctx.request,
            debug_dir=self.debug_dir, verbose=self.verbose,
        )
