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

Claude-Code-CLI (``claude``) pass of a ``RoleSpec``: the headless ``claude -p``
command line, the per-run ``$HOME`` claude reads its login from, the
stream-json output and claude's error strings, on top of
``cli_reviewer.CliReviewer`` which runs the pinned claude binary in a
container on the ``--claude-host``.

The prompt goes in on stdin. Every built-in tool is removed; the shell
into the review containers is the one MCP server configured and the one
tool allowed. claude replaces an ``@path`` in the prompt by that file's
content even without a file tool, so attachment processing is off and PR
text stays text.

A result that names a missing or rejected login is a credential failure:
the host login is set aside and a human restores it. A run that ends
without the schema-forced answer after a rejected rate limit is a
``QuotaExhausted`` that holds the account until the reset time the event
names. Every other run without that answer is a ``ProviderTurnFailed``
that takes the retry and fallback path.

``--concurrency claude:N`` caps how many passes run at once.
"""

from __future__ import annotations

import json
import logging
import subprocess

from cli_container import CliContainer
from cli_reviewer import CliReviewer, Staged, last_event
from common import JsonObject
from llm_review_api import ProviderTurnFailed, quota_exhausted

__all__ = [
    "CREDENTIAL_NAME",
    "ClaudeReviewer",
    "ClaudeTurnFailed",
    "build_claude_command",
    "rejected_rate_limit",
    "result_event",
]

logger = logging.getLogger(__name__)

# claude 2.1.318 --help
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")

CONTAINER_HOME = "/claude-home"
# claude 2.1.318 on Linux keeps the login under $HOME/.claude
# (https://code.claude.com/docs/en/authentication#credential-management).
CONFIG_RELATIVE_DIR = ".claude"
CREDENTIAL_NAME = ".credentials.json"
MCP_SERVER = "shell"
# CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC covers the self-update
# (https://code.claude.com/docs/en/env-vars); the image pins the binary.
CONTAINER_ENV = {"HOME": CONTAINER_HOME,
                 "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                 "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1"}

# claude 2.1.318 ended the run with these as the result text, without a
# login file and with one the server rejected (observed 2026-11-05); a
# revoked login has not been observed.
LOGIN_FAILURE_MARKS = ("Not logged in", "Failed to authenticate")


class ClaudeTurnFailed(ProviderTurnFailed):
    """claude ended the run without the schema-forced answer."""


def build_claude_command(
    *,
    claude_bin: str,
    model: str,
    effort: str | None,
    schema: JsonObject,
    mcp_config: str | None,
) -> list[str]:
    """The headless ``claude`` argv for one pass; the prompt arrives on
    stdin. ``mcp_config`` is the JSON of the MCP shell server, ``None`` for
    no shell.

    Kept a pure function of its inputs so tests can pin the exact
    security-relevant flag set without spawning anything.
    """
    cmd = [
        claude_bin, "-p",
        "--output-format", "stream-json", "--verbose",
        "--json-schema", json.dumps(schema),
        "--model", model,
        "--tools", "",
        # PR text in the prompt must not expand as a skill or command.
        "--disable-slash-commands",
        "--permission-prompts", "none",
        "--no-session-persistence",
        "--strict-mcp-config",
    ]
    if mcp_config:
        cmd += ["--mcp-config", mcp_config, "--allowedTools", f"mcp__{MCP_SERVER}"]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def result_event(jsonl: str) -> JsonObject | None:
    """The ``result`` line of a stream-json run, ``None`` when the run never
    produced one."""
    return last_event(jsonl, lambda event: event.get("type") == "result")


def rejected_rate_limit(jsonl: str) -> JsonObject | None:
    """The ``rate_limit_info`` of the last ``rate_limit_event`` with status
    ``rejected`` (https://code.claude.com/docs/en/agent-sdk/typescript#sdkratelimitevent),
    ``None`` without one."""
    event = last_event(jsonl, lambda event: event.get("type") == "rate_limit_event"
                       and isinstance(event.get("rate_limit_info"), dict)
                       and event["rate_limit_info"].get("status") == "rejected")
    return event["rate_limit_info"] if event else None


class ClaudeReviewer(CliReviewer):
    """One headless ``claude`` pass of a ``RoleSpec`` (see ``CliReviewer``).

    claude specifics: the login is copied into a private ``$HOME``; the
    MCP shell is passed on the command line; the schema-forced answer is
    the ``structured_output`` of the ``result`` line.
    """

    backend = "claude"
    efforts = CLAUDE_EFFORTS
    # Under /work = the image WORKDIR.
    run_dir = "/work/.claude-run"
    credential_dir = f"{CONTAINER_HOME}/{CONFIG_RELATIVE_DIR}"
    credential_name = CREDENTIAL_NAME
    default_home = CONFIG_RELATIVE_DIR
    image_binaries = ("claude",)
    home_help = (
        f"Wrapper-side directory holding claude's {CREDENTIAL_NAME}, copied "
        f"into the claude container. Default: claude's own ~/{default_home}.")
    login_hint = f"log in with an interactive `claude` and copy its {CREDENTIAL_NAME} to --claude-home"
    # claude's own input limit is unknown; these are our choice until its
    # behaviour and cost are understood
    max_patch_bytes = 300_000
    max_bundle_bytes = 450_000

    def _stage(self, scratch: str, prompt: str, *, use_shell: bool,
               machine_labels: tuple[str, ...]) -> Staged:
        mcp_config = json.dumps({"mcpServers": {MCP_SERVER: {
            "command": "python3",
            "args": self._bridge_args(machine_labels)}}}) if use_shell else None
        return Staged(
            build_claude_command(
                claude_bin=self.cli_bin, model=self.model, effort=self.effort,
                schema=self.role.schema["schema"], mcp_config=mcp_config),
            CONTAINER_ENV, prompt)

    def _run_summary(self, proc: subprocess.CompletedProcess
                     ) -> tuple[JsonObject, str]:
        result = result_event(proc.stdout) or {}
        usage = result.get("usage")
        errors = result.get(
            "errors", [result.get("result")] if result.get("is_error") else [])
        return (usage if isinstance(usage, dict) else {},
                "\n".join(map(str, errors)) if isinstance(errors, list) else "")

    def _final_object(self, container: CliContainer,
                      proc: subprocess.CompletedProcess,
                      error_text: str) -> object:
        result = result_event(proc.stdout)
        if result is None:
            raise RuntimeError(
                f"{self.name}: claude produced no result line "
                f"(rc={proc.returncode}); stderr: "
                f"{proc.stderr.strip()[-2000:] or '-'}"
            )
        if "structured_output" in result:
            return result["structured_output"]
        if any(mark in error_text for mark in LOGIN_FAILURE_MARKS):
            raise self._invalidate_credential(error_text)
        if (limit := rejected_rate_limit(proc.stdout)) is not None:
            resets_at = limit.get("resetsAt")
            raise quota_exhausted(
                self.quota_key,
                f"{self.name}: claude rate limit rejected; resets at "
                f"{resets_at}; errors: {error_text or '-'}",
                resets_at if isinstance(resets_at, (int, float)) else 0,
                self.allowance_limit)
        raise ClaudeTurnFailed(
            f"{self.name}: claude ended with {result.get('subtype')!r} and "
            f"no structured_output; errors: {error_text or '-'}"
        )
