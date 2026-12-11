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

ChatCompletionsReviewer: one review pass on a server speaking the OpenAI
Chat Completions API, e.g. a self-hosted model, behind the shared
``Reviewer`` interface and driven by ``tool_loop``.

The model investigates via the ``shell`` function and returns its verdict
by calling a ``submit_review`` function whose parameters are the role's
output schema.
"""

from __future__ import annotations

import json
import logging
from typing import Iterable, Iterator

import httpx

from common import LLM_HTTP_TIMEOUT_S, JsonObject, load_api_key
from llm_review_api import BadModelOutput, ProviderTurnFailed, ReviewContext
from tool_loop import Conversation, ToolCall, ToolLoopReviewer

__all__ = [
    "CHAT_COMPLETIONS_EFFORTS",
    "ChatCompletionsReviewer",
]

logger = logging.getLogger(__name__)

CHAT_COMPLETIONS_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class ChatCompletionsReviewer(ToolLoopReviewer):
    """One Chat Completions pass of a ``RoleSpec`` behind the shared
    interface.

    base_url:    the API root of the server, e.g. ``http://192.0.2.1:8080/v1``
    api_key_env: the variable holding its bearer key, None for a server
                 without one
    effort:      a ``CHAT_COMPLETIONS_EFFORTS`` name sent as
                 ``reasoning_effort``; None keeps the server default
    temperature: the sampling temperature; None keeps the server default
    """

    efforts = CHAT_COMPLETIONS_EFFORTS
    api_call = "chat.completions"
    api_key_env = None

    def __init__(self, model: str, *, base_url: str, temperature: float | None = None,
                 **tool_loop_reviewer_args: object) -> None:
        super().__init__(model, **tool_loop_reviewer_args)
        self.base_url = base_url
        self.temperature = temperature

    def _client(self) -> httpx.Client:
        headers = {}
        if self.api_key_env:
            api_key = load_api_key(self.api_key_env)
            if not api_key:
                raise RuntimeError(f"{self.api_key_env} is not set (env or .env)")
            headers["Authorization"] = f"Bearer {api_key}"
        return httpx.Client(base_url=self.base_url, timeout=LLM_HTTP_TIMEOUT_S, headers=headers)

    def conversation(self, ctx: ReviewContext, system: str, texts: list[str],
                     tools: list[JsonObject]) -> Conversation:
        return _Conversation(self, ctx, system, texts, tools)


def _events(lines: Iterable[str]) -> Iterator[str]:
    """The data of each server-sent event in ``lines``."""
    data: list[str] = []
    for line in (*lines, ""):
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            yield "\n".join(data)
            data = []


def _unstreamed(lines: Iterable[str]) -> JsonObject:
    """Assemble the chunks of a streamed reply into a reply that was not
    streamed.

    lines: the stream, as server-sent event lines
    """
    reply: JsonObject = {}
    message: JsonObject = {"role": "assistant", "content": None}
    calls: dict[int, JsonObject] = {}
    for event in _events(lines):
        if event == "[DONE]":
            break
        chunk = json.loads(event)
        if "error" in chunk:
            raise ProviderTurnFailed(f"chat.completions stream: {chunk['error']}")
        reply.update({key: chunk[key] for key in ("id", "usage") if chunk.get(key)})
        for choice in chunk["choices"]:
            if choice.get("finish_reason"):
                reply["choices"] = [{"message": message,
                                     "finish_reason": choice["finish_reason"]}]
            for key, piece in choice["delta"].items():
                if key == "tool_calls":
                    for part in piece:
                        call = calls.setdefault(part["index"], {
                            "type": "function", "function": {"name": "", "arguments": ""}})
                        if part.get("id"):
                            call["id"] = part["id"]
                        for field, text in (part.get("function") or {}).items():
                            call["function"][field] += text or ""
                elif key != "role" and isinstance(piece, str):
                    message[key] = (message.get(key) or "") + piece
    if "choices" not in reply:
        raise ProviderTurnFailed("chat.completions stream ended without a finish_reason")
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return reply


class _Conversation(Conversation):
    def __init__(self, reviewer: ChatCompletionsReviewer, ctx: ReviewContext, system: str,
                 texts: list[str], tools: list[JsonObject]) -> None:
        self.reviewer = reviewer
        self.client = reviewer._client()
        self.ctx = ctx
        self.config: JsonObject = {
            "model": reviewer.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "tools": [{"type": "function", "function": {
                "name": t["name"], "description": t["description"],
                "parameters": t["input_schema"]}} for t in tools],
        }
        if reviewer.effort is not None:
            self.config["reasoning_effort"] = reviewer.effort
        if reviewer.temperature is not None:
            self.config["temperature"] = reviewer.temperature
        self.messages: list[JsonObject] = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": t} for t in texts]}]

    def send(self) -> list[ToolCall]:
        request = {**self.config, "messages": list(self.messages)}

        def post() -> JsonObject:
            with self.client.stream("POST", "chat/completions", json=request) as response:
                if response.is_error:
                    response.read()
                    logger.warning("chat.completions HTTP %d: %s",
                                   response.status_code, response.text[:2000])
                return _unstreamed(response.raise_for_status().iter_lines())

        response = self.reviewer.send(self, self.ctx, request, post, lambda exc: False)
        choice = response["choices"][0]
        logger.info("chat.completions finish_reason=%s usage=%s",
                    choice.get("finish_reason"), response.get("usage"))
        self.messages.append(choice["message"])
        try:
            calls = [ToolCall(call["id"], call["function"]["name"],
                              json.loads(call["function"]["arguments"]))
                     for call in choice["message"].get("tool_calls") or []]
        except json.JSONDecodeError as exc:
            raise BadModelOutput(f"tool call arguments are not JSON: {exc}") from exc
        if not all(isinstance(call.input, dict) for call in calls):
            raise BadModelOutput("tool call arguments are not a JSON object")
        return calls

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_tool_results(self, results: list[tuple[ToolCall, JsonObject, bool]]) -> None:
        self.messages += [
            {"role": "tool", "tool_call_id": call.id,
             "content": json.dumps(payload, ensure_ascii=False)}
            for call, payload, _is_error in results]
