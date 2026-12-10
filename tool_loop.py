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

The submit_review / shell tool loop shared by the reviewers that drive a
chat API one turn at a time (Anthropic / GLM, Gemini, Chat Completions).

What belongs here: the provider-neutral loop -- prompt assembly, shell
dispatch, the submit_review nudge and the tool-round cap -- and what a
provider implements to plug into it: the ``Conversation`` interface and
the ``ToolLoopReviewer`` base.

What does NOT belong: any provider's request/response encoding, which
of its failures are retried or client setup (those stay in the
``*_reviewer`` modules).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import concurrency
from common import JsonObject, call_with_retry, dump_response_debug_artifacts
from llm_prompt import REVIEWER_ROLE, generate_llm_prompt
from llm_review_api import (BadModelOutput, ReviewContext, Reviewer, RoleSpec, allowance_left,
                            ensure_quota)
from shell_bridge_client import SHELL_TOOL_NAME
from shell_tool import abort_if_cancelled, build_shell_tool_schema, exec_machine_call

__all__ = [
    "SUBMIT_REVIEW",
    "Conversation",
    "ToolCall",
    "ToolLoopReviewer",
    "review_prompt",
    "review_tools",
    "run_tool_loop",
]

logger = logging.getLogger(__name__)

SUBMIT_REVIEW = "submit_review"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: JsonObject


class Conversation(ABC):
    """One review pass's chat history on one provider.

    debug_dump_path: the file its requests are dumped to, None before
                     the first dump
    """

    debug_dump_path: str | None = None

    @abstractmethod
    def send(self) -> list[ToolCall]:
        """Send the history, append the model's reply to it and return the
        tool calls in that reply."""

    @abstractmethod
    def add_user_text(self, text: str) -> None:
        """Append a user turn holding ``text``."""

    @abstractmethod
    def add_tool_results(self, results: list[tuple[ToolCall, JsonObject, bool]]) -> None:
        """Append the turn answering the last reply's tool calls; each
        entry is ``(call, payload, is_error)``."""


def review_prompt(role: RoleSpec, ctx: ReviewContext, *, vendor: str,
                  model: str) -> tuple[str, list[str]]:
    """The system prompt and the ordered user texts of one review pass."""
    features: set[str] = set()
    if ctx.source_bundle is not None:
        features.add("source_bundle")
    if ctx.open_shell is not None:
        features.add("podman_shell")
    system = generate_llm_prompt(
        role=role.name,
        vendor=vendor,
        model=model,
        features=features,
        repo_roots=ctx.repo_roots,
        container_repo_mounts=ctx.repo_mount_paths,
        machines=ctx.machines,
        reviewer_username=ctx.reviewer_username,
        project_facts=ctx.project_facts,
        ci_triage_mode=ctx.ci_triage_mode,
        **role.prompt_kwargs,
    )
    user_texts = role.user_texts(ctx)
    texts = [user_texts[0]]
    if ctx.patch_text:  # empty for the issue-investigator task (no patch)
        texts.append(ctx.patch_text)
    if ctx.source_bundle is not None:
        texts.append(ctx.source_bundle)
    texts += user_texts[1:]
    texts.append("Return your final verdict by calling the submit_review tool. "
                 "Do not put the review in plain text.")
    return system, texts


def review_tools(role: RoleSpec, ctx: ReviewContext) -> list[JsonObject]:
    """The pass's tools as ``{"name", "description", "input_schema"}``:
    submit_review, plus the shell tool when ``ctx`` has a shell."""
    tools: list[JsonObject] = [{
        "name": SUBMIT_REVIEW,
        "description": (
            "Return your final verdict. Call this exactly once, when "
            "finished, filling every schema field."
        ),
        "input_schema": role.schema["schema"],
    }]
    if ctx.open_shell is not None:
        tools.append(build_shell_tool_schema([m.label for m in ctx.machines]))
    return tools


def run_tool_loop(conversation: Conversation, role: RoleSpec, ctx: ReviewContext,
                  *, what: str, max_tool_rounds: int,
                  exec_timeout_s: float) -> dict[str, object]:
    """Run ``conversation`` until the model calls submit_review and return
    the role-validated verdict.

    Shell calls run on the sessions of ``ctx.pass_shells``. A reply
    without tool calls is nudged once, a second one raises
    ``BadModelOutput``. More than ``max_tool_rounds`` tool rounds
    (0: unlimited) raise ``RuntimeError``; ``what`` names the API call in
    logs and errors.
    """
    labels = tuple(m.label for m in ctx.machines)
    nudged = False
    rounds = 0
    with ctx.pass_shells() as shells:
        while True:
            logger.info("%s role=%s round=%d shell=%s",
                        what, role.name, rounds, ctx.open_shell is not None)
            calls = conversation.send()
            submit = next((c for c in calls if c.name == SUBMIT_REVIEW), None)
            if submit is not None:
                result = role.validate(submit.input)
                ctx.collect_into(result, shells.values())
                verdict = result.get("classification") or result.get("route") or "-"
                logger.debug("%s %s verdict=%s", what, role.name, verdict)
                return result

            if not calls:
                if nudged:
                    raise BadModelOutput()
                nudged = True
                conversation.add_user_text(
                    "You did not call submit_review. Return the verdict now via submit_review.")
                continue

            rounds += 1
            if max_tool_rounds > 0 and rounds > max_tool_rounds:
                raise RuntimeError(f"{what}: exceeded shell tool-call limit ({max_tool_rounds})")

            results: list[tuple[ToolCall, JsonObject, bool]] = []
            for call in calls:
                if call.name == SHELL_TOOL_NAME and ctx.open_shell is not None:
                    payload = exec_machine_call(shells, labels, ctx.open_shell, call.input,
                                                max_timeout_s=exec_timeout_s)
                    results.append((call, payload, False))
                else:
                    results.append((call, {"error": f"unsupported tool {call.name!r}"}, True))
            conversation.add_tool_results(results)


class ToolLoopReviewer(Reviewer):
    """A ``Reviewer`` running its role through ``run_tool_loop``.

    A backend sets
    efforts:     the ``effort`` values it takes
    api_call:    its API call, as logs and errors name it
    api_key_env: the variable its API key is read from by default, None
                 without a key
    and implements ``conversation``.

    ``name`` is the label recorded on the ``Review``, e.g.
    ``"zai:glm-5.4"``. ``effort`` None keeps the provider default.
    ``reasoning_summary`` takes --reasoning-summary's vocabulary.
    """

    efforts: tuple[str, ...]
    api_call: str
    api_key_env: str | None

    def __init__(
        self,
        model: str,
        *,
        name: str,
        role: RoleSpec = REVIEWER_ROLE,
        api_key_env: str | None = None,
        max_tool_rounds: int = 0,
        exec_timeout_s: float = 600.0,
        effort: str | None = None,
        reasoning_summary: str | None = None,
        verbose: bool = False,
        debug_dir: str | None = None,
    ) -> None:
        if effort is not None and effort not in self.efforts:
            raise ValueError(f"effort {effort!r} not in {self.efforts}")
        self.model = model
        self.name = name
        self.role = role
        if api_key_env:
            self.api_key_env = api_key_env
        self.max_tool_rounds = max_tool_rounds
        self.exec_timeout_s = exec_timeout_s
        self.effort = effort
        self.reasoning_summary = reasoning_summary
        self.verbose = verbose
        self.debug_dir = debug_dir

    @abstractmethod
    def conversation(self, ctx: ReviewContext, system: str, texts: list[str],
                     tools: list[JsonObject]) -> Conversation:
        """The chat of one pass: ``system`` and ``texts`` are
        ``review_prompt``'s, ``tools`` are ``review_tools``'."""

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        if self.quota_key:
            ensure_quota(self.quota_key, self.allowance_limit)
        system, texts = review_prompt(self.role, ctx, vendor=self.name.partition(":")[0],
                                      model=self.model)
        result = run_tool_loop(
            self.conversation(ctx, system, texts, review_tools(self.role, ctx)),
            self.role, ctx, what=self.api_call, max_tool_rounds=self.max_tool_rounds,
            exec_timeout_s=self.exec_timeout_s)
        if self.quota_key:
            allowance_left(self.quota_key, self.allowance_limit)
        return result

    def send(self, conversation: Conversation, ctx: ReviewContext, request: JsonObject,
             post: Callable[[], JsonObject],
             retryable: Callable[[Exception], bool]) -> JsonObject:
        """Return ``post()``, the provider's reply to ``request``.

        The call holds the provider's concurrency slot, is retried on the
        exceptions ``retryable`` accepts and is dumped to ``debug_dir``.
        """
        abort_if_cancelled()
        with concurrency.slot(self.name.partition(":")[0]):
            response = call_with_retry(post, retryable=retryable, what=self.api_call)
        if self.debug_dir:
            conversation.debug_dump_path = dump_response_debug_artifacts(
                response, request, wrapper_request=ctx.request, debug_dir=self.debug_dir,
                verbose=self.verbose, conversation=conversation.debug_dump_path,
            ) or conversation.debug_dump_path
        return response
