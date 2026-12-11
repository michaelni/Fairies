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

ChatCompletionsReviewer on the shared tool loop, replayed with a scripted
client.

The fixtures are the server-sent events of two replies of a TensorFold
0.6.0 server running GLM-5.3, the ids replaced by dummies.
"""

from __future__ import annotations

import contextlib
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unittest import mock  # noqa: E402

import httpx  # noqa: E402

import chat_completions_reviewer  # noqa: E402
from llm_review_api import BadModelOutput, ProviderTurnFailed  # noqa: E402
from tests.test_anthropic_reviewer import _ctx, _FakeShell  # noqa: E402

SHELL_CALLS, SUBMIT_REVIEW = ((Path(__file__).parent / "fixtures" / "chat_completions"
                               / f"{reply}.sse").read_text()
                              for reply in ("shell_calls", "submit_review"))


class _ScriptedClient:
    """Answers each streamed POST with the next queued (status, body)."""

    def __init__(self, replies: list[tuple[int, str]]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict] = []

    @contextlib.contextmanager
    def stream(self, method: str, url: str, *, json: dict):
        self.bodies.append(json)
        status, body = self.replies.pop(0)
        yield httpx.Response(status, text=body, request=httpx.Request(method, url))


def _reviewer(client: _ScriptedClient | None = None, **kwargs: object
              ) -> chat_completions_reviewer.ChatCompletionsReviewer:
    reviewer = chat_completions_reviewer.ChatCompletionsReviewer(
        "GLM-5.3-EXL3", name="chat-completions:GLM-5.3-EXL3",
        base_url="http://192.0.2.1:8888/v1", **kwargs)
    if client:
        reviewer._client = lambda: client  # type: ignore[method-assign]
    return reviewer


class ChatCompletionsReviewLoopTests(unittest.TestCase):
    def test_shell_round_then_submit(self) -> None:
        shell = _FakeShell()
        client = _ScriptedClient([(200, SHELL_CALLS), (200, SUBMIT_REVIEW)])

        review = _reviewer(client).review(_ctx(shell))

        self.assertEqual("reply_no_verdict", review.classification)
        self.assertEqual("chat-completions:GLM-5.3-EXL3", review.model)
        self.assertEqual(2, len(shell.commands))
        first, second = client.bodies
        self.assertEqual(("GLM-5.3-EXL3", True), (first["model"], first["stream"]))
        self.assertNotIn("reasoning_effort", first)
        self.assertEqual(["submit_review", "shell"],
                         [tool["function"]["name"] for tool in first["tools"]])
        self.assertEqual(["system", "user"], [m["role"] for m in first["messages"]])
        reply, *results = second["messages"][2:]
        self.assertEqual(["content", "reasoning_content", "role", "tool_calls"], sorted(reply))
        self.assertTrue(reply["reasoning_content"].startswith("The PR is titled"))
        self.assertEqual(shell.commands, [json.loads(call["function"]["arguments"])["command"]
                                          for call in reply["tool_calls"]])
        self.assertEqual([("tool", call["id"]) for call in reply["tool_calls"]],
                         [(result["role"], result["tool_call_id"]) for result in results])
        self.assertIn("commit deadbeef", results[0]["content"])

    def test_effort_and_temperature_are_sent_when_given(self) -> None:
        client = _ScriptedClient([(200, SUBMIT_REVIEW), (200, SUBMIT_REVIEW)])
        _reviewer(client, effort="max", temperature=0.2).review(_ctx(None))
        _reviewer(client).review(_ctx(None))
        given, default = client.bodies
        self.assertEqual(("max", 0.2), (given["reasoning_effort"], given["temperature"]))
        self.assertFalse({"reasoning_effort", "temperature"} & default.keys())

    def test_unknown_effort_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _reviewer(effort="ultra")

    def test_arguments_that_are_no_json_object_are_bad_model_output(self) -> None:
        whole = next(line for line in SUBMIT_REVIEW.splitlines() if '"arguments"' in line)
        chunk = json.loads(whole.removeprefix("data: "))
        call = chunk["choices"][0]["delta"]["tool_calls"][0]["function"]
        for arguments in (call["arguments"][:40], "null"):
            with self.subTest(arguments=arguments):
                call["arguments"] = arguments
                bad = SUBMIT_REVIEW.replace(whole, "data: " + json.dumps(chunk))
                with self.assertRaises(BadModelOutput):
                    _reviewer(_ScriptedClient([(200, bad)])).review(_ctx(None))

    def test_tool_calls_streamed_in_interleaved_pieces_are_joined_by_index(self) -> None:
        def chunk(*calls: dict, **more: object) -> str:
            return "data:" + json.dumps({"id": "c", "choices": [
                {"index": 0, "delta": {"tool_calls": list(calls)}, **more}]})

        stream = "\n\n".join([
            ": ping",
            chunk({"index": 1, "id": "b", "type": "function", "function": {"name": "shell"}}),
            chunk({"index": 0, "id": "a", "type": "function", "function": {"name": "sh", "arguments": None}}),
            chunk({"index": 1, "function": {"arguments": '{"command":'}}),
            chunk({"index": 0, "function": {"name": "ell", "arguments": '{"command": "true"}'}}),
            chunk({"index": 1, "function": {"arguments": ' "false"}'}}, finish_reason="tool_calls"),
            'data: {"id": "c", "choices": [], "usage": {"total_tokens": 7}}',
            "data: [DONE]", ""])
        reply = chat_completions_reviewer._unstreamed(stream.splitlines())
        self.assertEqual({"total_tokens": 7}, reply["usage"])
        self.assertEqual(
            [("a", "shell", '{"command": "true"}'), ("b", "shell", '{"command": "false"}')],
            [(call["id"], call["function"]["name"], call["function"]["arguments"])
             for call in reply["choices"][0]["message"]["tool_calls"]])

    def test_text_deltas_are_joined_and_an_event_may_span_lines(self) -> None:
        stream = ('data: {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "a"}}]}\n\n'
                  'data: {"id": "c", "choices": [{"index": 0,\ndata: "delta": {"content": "b"}, "finish_reason": "stop"}]}\n')
        message = chat_completions_reviewer._unstreamed(stream.splitlines())["choices"][0]["message"]
        self.assertEqual({"role": "assistant", "content": "ab"}, message)

    def test_error_event_is_a_provider_ended_turn(self) -> None:
        with self.assertRaisesRegex(ProviderTurnFailed, "overloaded"):
            chat_completions_reviewer._unstreamed(['data: {"error": {"message": "overloaded"}}', ""])

    def test_stream_cut_before_its_end_is_a_provider_ended_turn(self) -> None:
        cut = SUBMIT_REVIEW[:SUBMIT_REVIEW.index('"tool_calls"')].rpartition("\n")[0]
        with self.assertRaises(ProviderTurnFailed):
            _reviewer(_ScriptedClient([(200, cut)])).review(_ctx(None))

    def test_http_error_fails_the_pass_without_retry(self) -> None:
        client = _ScriptedClient([(503, '{"error": "busy"}')])
        with self.assertRaises(httpx.HTTPStatusError), \
                self.assertLogs(chat_completions_reviewer.logger, "WARNING") as logged:
            _reviewer(client).review(_ctx(None))
        self.assertIn('{"error": "busy"}', logged.output[0])
        self.assertEqual(1, len(client.bodies))

    def test_bearer_key_only_when_a_variable_names_one(self) -> None:
        self.assertNotIn("authorization", _reviewer()._client().headers)
        with mock.patch.dict("os.environ", {"CLUSTER_API_KEY": "0000"}):
            client = _reviewer(api_key_env="CLUSTER_API_KEY")._client()
        self.assertEqual("Bearer 0000", client.headers["authorization"])
        self.assertEqual("http://192.0.2.1:8888/v1/", str(client.base_url))


if __name__ == "__main__":
    unittest.main()
