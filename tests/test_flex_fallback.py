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

Tests for the ``flex`` -> ``default`` last-attempt fallback.

Today's failure mode (observed 2026-05-07 in fairy.log against
production OpenAI): the ``flex`` service tier pool gets saturated
and ``responses.create`` returns 429 / Cloudflare 502 indefinitely
while the wrapper's rate-limit retry loop spins until the outer
``--llm-timeout`` fires. With ``--llm-max-attempts 3`` that wastes
up to ``3 * llm_timeout`` per PR on the same dead-end queue.

``flex_fallback_extra_args`` extracts the last-attempt fallback
policy: when the configured wrapper cmd asked for ``--service-tier
flex`` and/or ``--triage-service-tier flex``, the helper returns
the argparse-last-wins overrides that downgrade those tiers to
``default``. Other tiers are left alone so the helper is a no-op for
non-flex setups.

These tests pin the parsing edge cases (``--flag value`` vs
``--flag=value``, both flags at once, only one set, neither set,
non-flex tiers) so future readers don't have to re-derive them
from the loop in ``flex_fallback_extra_args``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
from openai import APIConnectionError, BadRequestError, RateLimitError  # noqa: E402
from openai.types.responses import ResponseError  # noqa: E402

import concurrency  # noqa: E402
import fairy  # noqa: E402
import openai_common  # noqa: E402
import openai_reviewer  # noqa: E402
import podman_host  # noqa: E402
from openai_reviewer import MAX_FLEX_REFUSALS  # noqa: E402


def rate_limit_error(code: str) -> RateLimitError:
    response = httpx.Response(
        429, headers={"retry-after": "300"},
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
    return RateLimitError(code, response=response, body={"code": code})


ANSWER = mock.Mock(status="completed")


def cancel_of(client: mock.Mock) -> mock.Mock:
    return client.with_options.return_value.responses.cancel


class RefusingClient:
    """``responses.create`` refuses flex requests with the queued error
    codes once ``answers_before_refusals`` requests were answered."""

    def __init__(self, *refusal_codes: str, answers: Sequence[object] = (ANSWER,),
                 answers_before_refusals: int = 0) -> None:
        self.refusal_codes = list(refusal_codes)
        self.answers = list(answers)
        self.first_refused_answer = len(answers) - answers_before_refusals
        self.sent_tiers: list[object] = []
        self.responses = mock.Mock()
        self.responses.create.side_effect = self.create

    def create(self, **kwargs: object) -> object:
        self.sent_tiers.append(kwargs.get("service_tier"))
        if (self.refusal_codes and kwargs.get("service_tier") == "flex"
                and len(self.answers) <= self.first_refused_answer):
            raise rate_limit_error(self.refusal_codes.pop(0))
        return self.answers.pop(0)


def final_response(response_id: str, output: Sequence[object] = ()) -> mock.Mock:
    rsp = mock.Mock()
    rsp.id = response_id
    rsp.dumped = {"output": list(output)}
    return rsp


def shell_call_response(response_id: str) -> mock.Mock:
    return final_response(response_id, [{
        "type": "function_call", "call_id": response_id, "name": "shell",
        "arguments": '{"command": "true"}'}])


def to_default() -> openai_reviewer.TierFallbacks:
    return openai_reviewer.TierFallbacks([{"service_tier": "default"}])


def bad_request(param: str | None, message: str) -> BadRequestError:
    return BadRequestError(
        message, response=httpx.Response(400, request=httpx.Request(
            "POST", "https://api.openai.com/v1/responses")),
        body={"message": message, "type": "invalid_request_error", "param": param, "code": None})


def run_tool_rounds(client: object, initial_kwargs: dict[str, object],
                    fallbacks: openai_reviewer.TierFallbacks | None = None) -> object:
    session = mock.Mock(spec=podman_host.ContainerShellSession)
    session.exec.return_value = podman_host.ExecResult(
        exit_code=0, stdout="", stderr="", duration_s=0.01,
        stdout_truncated=False, stderr_truncated=False)
    with mock.patch.object(openai_reviewer, "response_to_debug_json",
                           side_effect=lambda rsp: rsp.dumped):
        return openai_reviewer.run_responses_resolving_podman_shell(
            client, initial_kwargs=initial_kwargs,
            shells={"x86_64": session}, machine_labels=("x86_64",),
            open_shell=lambda label: (session, ""),
            max_tool_rounds=10, max_shell_timeout_s=60.0,
            what="test", verbose=False, fallbacks=fallbacks)


@mock.patch.object(openai_common.time, "sleep")
class FlexRefusalFallbackTests(unittest.TestCase):
    def test_last_flex_refusal_resends_on_default_without_waiting(self, sleep: mock.Mock) -> None:
        client = RefusingClient(*["flex_unavailable"] * (MAX_FLEX_REFUSALS + 2))
        kwargs = {"model": "gpt-x", "service_tier": "flex"}
        self.assertIs(ANSWER, openai_reviewer.create_response(
            client, kwargs, what="test", verbose=False, fallbacks=to_default()))
        self.assertEqual(["flex"] * MAX_FLEX_REFUSALS + ["default"], client.sent_tiers)
        self.assertEqual([mock.call(300.0)] * (MAX_FLEX_REFUSALS - 1), sleep.call_args_list)
        self.assertEqual("default", kwargs["service_tier"])

    def test_other_rate_limits_stay_on_flex(self, sleep: mock.Mock) -> None:
        client = RefusingClient(*["rate_limit_exceeded"] * 5)
        openai_reviewer.create_response(
            client, {"model": "gpt-x", "service_tier": "flex"}, what="test", verbose=False,
            fallbacks=to_default())
        self.assertEqual(["flex"] * 6, client.sent_tiers)

    def test_tool_rounds_after_a_fallback_stay_on_default(self, sleep: mock.Mock) -> None:
        client = RefusingClient(
            *["flex_unavailable"] * MAX_FLEX_REFUSALS,
            answers=[shell_call_response("r1"), shell_call_response("r2"), final_response("r3")],
            answers_before_refusals=1)
        run_tool_rounds(client, {"model": "gpt-x", "service_tier": "flex"}, to_default())
        self.assertEqual(["flex"] * (1 + MAX_FLEX_REFUSALS) + ["default"] * 2,
                         client.sent_tiers)

    def test_tiers_the_model_does_not_support_are_left_for_the_next_one(self, sleep: mock.Mock) -> None:
        background = {"service_tier": "default", "background": True, "extra_body": {
            "background_options": {"completion_window": "2h", "continuation_id": "0" * 32}}}
        sent = []
        answers = [
            bad_request("service_tier", "This model does not support service_tier=flex. Use "
                        "background=true with background_options.completion_window instead."),
            bad_request("background_options.completion_window",
                        "Background completion windows are not supported for this model."),
            shell_call_response("r1"), final_response("r2")]

        def create(**kwargs: object) -> object:
            sent.append({key: kwargs[key] for key in openai_reviewer.TIER_KWARGS if key in kwargs})
            answer = answers.pop(0)
            if isinstance(answer, BadRequestError):
                raise answer
            return answer

        client = mock.Mock()
        client.responses.create.side_effect = create
        with mock.patch.object(openai_reviewer, "abort_if_cancelled"), \
                self.assertNoLogs(openai_reviewer.logger, "WARNING"):
            run_tool_rounds(client, {"model": "gpt-x", "service_tier": "flex"},
                            openai_reviewer.TierFallbacks([background, {"service_tier": "default"}]))
        self.assertEqual([{"service_tier": "flex"}, background] + [{"service_tier": "default"}] * 2, sent)

    def test_flex_refused_without_naming_a_parameter_is_left_too(self, sleep: mock.Mock) -> None:
        client = mock.Mock()
        client.responses.create.side_effect = [
            bad_request(None, "Flex is not available for this model."), ANSWER]
        kwargs = {"model": "gpt-x", "service_tier": "flex"}
        self.assertIs(ANSWER, openai_reviewer.create_response(
            client, kwargs, what="test", verbose=False, fallbacks=to_default()))
        self.assertEqual("default", kwargs["service_tier"])
        client.responses.create.side_effect = [bad_request(None, "Invalid request.")]
        with self.assertRaises(BadRequestError):
            openai_reviewer.create_response(
                client, {"model": "gpt-x", "service_tier": "default"}, what="test", verbose=False,
                fallbacks=to_default())


@mock.patch.object(openai_common.time, "sleep")
class BackgroundResponseTests(unittest.TestCase):
    def test_background_response_is_polled_until_it_left_the_queue(self, sleep: mock.Mock) -> None:
        client = mock.Mock()
        client.responses.create.return_value = mock.Mock(id="resp_1", status="queued")
        client.responses.retrieve.side_effect = [
            mock.Mock(id="resp_1", status="in_progress"),
            APIConnectionError(request=httpx.Request("GET", "https://api.openai.com/v1/responses/resp_1")),
            ANSWER]
        with mock.patch.object(openai_reviewer, "abort_if_cancelled"):
            self.assertIs(ANSWER, openai_reviewer.create_response(
                client, {"model": "gpt-x", "background": True}, what="test", verbose=False))
        self.assertEqual([mock.call("resp_1")] * 3, client.responses.retrieve.call_args_list)
        cancel_of(client).assert_not_called()

    def test_tool_round_that_failed_with_a_server_error_is_requested_again(
            self, sleep: mock.Mock) -> None:
        failed = final_response("resp_1")
        failed.status = "failed"
        failed.error = ResponseError.model_construct(
            code="server_error", message="An error occurred while processing your request.")
        for sent, background, answers in (
                (2, True, [failed, final_response("resp_2")]),
                (1 + openai_common.DEFAULT_RATE_LIMIT_RETRIES, True, [failed] * 99),
                (1, False, [failed])):
            with self.subTest(sent=sent, background=background):
                client = mock.Mock()
                client.responses.create.side_effect = answers
                sleep.reset_mock()
                run_tool_rounds(client, {"model": "gpt-x", "background": background})
                self.assertEqual(sent, client.responses.create.call_count)
                self.assertEqual([mock.call(delay) for delay in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0)][:sent - 1],
                                 sleep.call_args_list[:7])

    def test_tool_round_that_failed_with_a_server_error_is_requested_again_without_window(
            self, sleep: mock.Mock) -> None:
        def failed(code: str) -> mock.Mock:
            response = final_response("resp_failed")
            response.status = "failed"
            response.error = ResponseError.model_construct(code=code, message=code)
            return response
        background = {"service_tier": "default", "background": True, "extra_body": {
            "background_options": {"completion_window": "2h", "continuation_id": "0" * 32}}}
        without_window = {"service_tier": "default", "background": True}
        flagged = failed("cyber_policy")
        for answers, tiers_sent, result in (
                ([failed("server_error"), flagged], [background, without_window], flagged),
                ([shell_call_response("r1"), failed("server_error"), shell_call_response("r2"),
                  final_response("r3")], [background, background, without_window, background], None)):
            with self.subTest(tiers_sent=tiers_sent):
                sent = []

                def create(**kwargs: object) -> object:
                    sent.append({key: kwargs[key] for key in openai_reviewer.TIER_KWARGS if key in kwargs})
                    return answers.pop(0)

                client = mock.Mock()
                client.responses.create.side_effect = create
                returned = run_tool_rounds(client, {"model": "gpt-x", **background})
                self.assertEqual(tiers_sent, sent)
                if result is not None:
                    self.assertIs(result, returned)
                sleep.assert_not_called()

    def test_tool_round_that_failed_for_lack_of_flex_capacity_is_requested_again_later(
            self, sleep: mock.Mock) -> None:
        failed = final_response("resp_1")
        failed.status = "failed"
        failed.error = ResponseError.model_construct(
            code="flex_unavailable", message="Flex processing is temporarily unavailable. "
            "Please try again later or use standard processing.",
            headers={"retry-after": "300", "retry-after-ms": "300000"})
        background = {"service_tier": "default", "background": True, "extra_body": {
            "background_options": {"completion_window": "2h", "continuation_id": "0" * 32}}}
        for failures, last_tier in ((1, background), (MAX_FLEX_REFUSALS, {"service_tier": "default"})):
            with self.subTest(failures=failures):
                sent = []
                answers = [failed] * failures + [final_response("resp_2")]

                def create(**kwargs: object) -> object:
                    sent.append({key: kwargs[key] for key in openai_reviewer.TIER_KWARGS if key in kwargs})
                    return answers.pop(0)

                client = mock.Mock()
                client.responses.create.side_effect = create
                sleep.reset_mock()
                run_tool_rounds(client, {"model": "gpt-x", **background}, to_default())
                self.assertEqual([background] * failures + [last_tier], sent)
                self.assertEqual([mock.call(300.0)] * min(failures, MAX_FLEX_REFUSALS - 1),
                                 sleep.call_args_list)
        client = mock.Mock()
        client.responses.create.side_effect = [failed] * 99
        run_tool_rounds(client, {"model": "gpt-x", **background})
        self.assertEqual(MAX_FLEX_REFUSALS, client.responses.create.call_count)

    def test_cancelled_review_cancels_its_background_response(self, sleep: mock.Mock) -> None:
        client = mock.Mock()
        client.responses.create.return_value = mock.Mock(id="resp_1", status="queued")
        cancel_of(client).side_effect = rate_limit_error("already_completed")
        with mock.patch.object(openai_reviewer, "abort_if_cancelled", side_effect=SystemExit(3)):
            with self.assertRaises(SystemExit):
                openai_reviewer.create_response(
                    client, {"model": "gpt-x", "background": True}, what="test", verbose=False)
        cancel_of(client).assert_called_once_with("resp_1")

    def test_terminated_wrapper_cancels_the_responses_it_waits_for(self, sleep: mock.Mock) -> None:
        client = mock.Mock()
        client.responses.create.return_value = mock.Mock(id="resp_1", status="queued")
        client.responses.retrieve.return_value = mock.Mock(id="resp_1", status="completed")
        with mock.patch.object(openai_reviewer, "abort_if_cancelled",
                               side_effect=openai_reviewer.cancel_background_responses):
            openai_reviewer.create_response(
                client, {"model": "gpt-x", "background": True}, what="test", verbose=False)
        cancel_of(client).assert_called_once_with("resp_1")
        openai_reviewer.cancel_background_responses()
        cancel_of(client).assert_called_once()

    def test_tool_rounds_leave_a_continuation_id_that_stays_busy(self, sleep: mock.Mock) -> None:
        busy = bad_request(
            "background_options.continuation_id",
            "This continuation_id already has the maximum number of queued or running requests.")
        sent_ids = []
        answers = [busy] * 7 + [shell_call_response("r1"), busy, final_response("r2")]

        def create(**kwargs: object) -> object:
            sent_ids.append(kwargs["extra_body"]["background_options"]["continuation_id"])
            answer = answers.pop(0)
            if answer is busy:
                raise busy
            return answer

        client = mock.Mock()
        client.responses.create.side_effect = create
        with mock.patch.object(openai_reviewer.uuid, "uuid4", return_value=mock.Mock(hex="1" * 32)):
            run_tool_rounds(client, {"model": "gpt-x", "background": True, "extra_body": {
                "background_options": {"completion_window": "2h", "continuation_id": "0" * 32}}})
        self.assertEqual(["0" * 32] * 7 + ["1" * 32] * 3, sent_ids)
        self.assertEqual([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1.0], [call.args[0] for call in sleep.call_args_list])

    def test_tool_rounds_repeat_the_background_options(self, sleep: mock.Mock) -> None:
        background = {"background": True, "extra_body": {"background_options": {
            "completion_window": "2h", "continuation_id": "0" * 32}}}
        client = mock.Mock()
        client.responses.create.side_effect = [shell_call_response("r1"), final_response("r2")]
        run_tool_rounds(client, {"model": "gpt-x", **background})
        for call in client.responses.create.call_args_list:
            self.assertEqual(background, {key: call.kwargs[key] for key in background})


class ServiceTierLadderTests(unittest.TestCase):
    def test_a_pass_starts_on_the_first_tier_of_its_ladder(self) -> None:
        background = {"service_tier": "default", "background": True, "extra_body": {
            "background_options": {"completion_window": "2h", "continuation_id": mock.ANY}}}
        for service_tier, tier_kwargs in (
                (None, []),
                ("priority", [{"service_tier": "priority"}]),
                ("flex", [{"service_tier": "flex"}, {"service_tier": "default"}]),
                ("background-2h", [background]),
                ("flex-2h", [{"service_tier": "flex"}, background, {"service_tier": "default"}])):
            with self.subTest(service_tier=service_tier):
                reviewer = openai_reviewer.OpenAIReviewer(
                    SimpleNamespace(model="vendor/gpt-x", verbosity=None, service_tier=service_tier),
                    resources=None)
                with tempfile.TemporaryDirectory() as lock_root, mock.patch.object(
                        concurrency, "default_cache_path", lambda name: Path(lock_root) / name), \
                        reviewer._service_tiers() as service_tiers:
                    self.assertEqual(tier_kwargs, service_tiers.tier_kwargs)


class FlexFallbackExtraArgsTests(unittest.TestCase):
    def test_unset_service_tier_is_not_flex(self) -> None:
        for cmd in ("", "./pr_review_wrapper.py --model gpt-5.4 --reasoning-effort high"):
            with self.subTest(cmd=cmd):
                self.assertEqual(fairy.flex_fallback_extra_args(cmd), [])

    def test_non_flex_tier_returns_empty(self) -> None:
        # Operator already on ``default`` / ``priority`` -- nothing to
        # downgrade. The fallback only fires for flex.
        for tier in ("auto", "default", "priority"):
            with self.subTest(tier=tier):
                cmd = f"./wrapper.py --service-tier {tier}"
                self.assertEqual(fairy.flex_fallback_extra_args(cmd), [])

    def test_main_flex_separate_token(self) -> None:
        cmd = "./wrapper.py --model gpt-5.4 --service-tier flex --reasoning-effort high"
        self.assertEqual(
            fairy.flex_fallback_extra_args(cmd),
            ["--service-tier", "default"],
        )

    def test_main_flex_equals_form(self) -> None:
        cmd = "./wrapper.py --service-tier=flex --reasoning-effort high"
        self.assertEqual(
            fairy.flex_fallback_extra_args(cmd),
            ["--service-tier", "default"],
        )

    def test_triage_flex_only(self) -> None:
        # Triage flex with the main tier explicitly non-flex: only the
        # triage flag gets a downgrade.
        cmd = "./wrapper.py --service-tier default --triage-service-tier flex --triage-model gpt-5.4-mini"
        self.assertEqual(
            fairy.flex_fallback_extra_args(cmd),
            ["--triage-service-tier", "default"],
        )

    def test_both_flex(self) -> None:
        cmd = (
            "./wrapper.py --service-tier flex "
            "--triage-service-tier=flex --triage-model gpt-5.4-mini"
        )
        self.assertEqual(
            fairy.flex_fallback_extra_args(cmd),
            [
                "--service-tier", "default",
                "--triage-service-tier", "default",
            ],
        )

    def test_real_failing_cmd_from_log(self) -> None:
        # Verbatim from fairy.log 2026-05-07: PR #20997 timed out
        # after 7200s on flex. Exercising the actual cmd shape that
        # motivated the fallback guards against future quoting / flag
        # re-orderings silently regressing the match.
        cmd = (
            "./pr_review_wrapper.py --repo-root ffmpeg --model gpt-5.4 "
            "--triage-model gpt-5.4-mini --extra-repo-root all_ffmpeg "
            "--use-vector-store-search --reasoning-effort high --verbose "
            "--debug-response-dir openaidebug --use-web-search "
            "--use-openai-container-repos --max-tool-calls 100 "
            "--service-tier flex --allowed-model gpt-5.5 --allowed-model gpt-5.4"
        )
        self.assertEqual(
            fairy.flex_fallback_extra_args(cmd),
            ["--service-tier", "default"],
        )

    def test_flex_substring_in_other_value_is_ignored(self) -> None:
        # ``flex`` appearing as part of another flag's value (not as
        # the value of a service-tier flag) must not trigger the
        # fallback. This guards against a naive ``"flex" in cmd``
        # check sneaking in during a refactor.
        cmd = "./wrapper.py --debug-response-dir openaidebug-flex --service-tier default"
        self.assertEqual(fairy.flex_fallback_extra_args(cmd), [])


if __name__ == "__main__":
    unittest.main()
