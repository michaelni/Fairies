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

Provider factory + review_pr orchestration, with fake reviewers.

Pins the composable seam: ``make_reviewer`` parses ``provider:model`` into
the right backend, and ``review_pr`` fans the model reviewers out, collects
their drafts on the context, and hands them to the combiner. Real SDK calls
are never made; reviewers are fakes implementing the shared interface.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
import tempfile
import time
import threading
import unittest
from unittest import mock
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from account_fallback import Outcome, PeakHours  # noqa: E402
from llm_prompt import COMBINER_ROLE, REVIEWER_ROLE  # noqa: E402
import llm_review_api  # noqa: E402
import service_log  # noqa: E402
from common import UNRESPONSIVE_HOST_HOLD_S  # noqa: E402
from test_service_log import use_own_log  # noqa: E402
from llm_review_api import (REVIEWER_PROGRESS_STATES, LoginFailed, Review,  # noqa: E402
                            ReviewContext, Reviewer,
                            ProviderContentFlagged, ProviderTurnFailed,
                            QuotaExhausted, allowance_left, quota_exhausted,
                            review_with_turn_retries)
from podman_host import ContainerInfraError, ContainerShellError, HostUnresponsive  # noqa: E402
import pr_review_wrapper  # noqa: E402
import review_pipeline  # noqa: E402
from test_account_log import isolate  # noqa: E402
from codex_reviewer import CodexReviewer, CodexTurnFailed  # noqa: E402
import workset  # noqa: E402
from openai_reviewer import OpenAIResources, OpenAIReviewer  # noqa: E402
from anthropic_reviewer import AnthropicReviewer  # noqa: E402
from gemini_reviewer import GeminiReviewer  # noqa: E402
from chat_completions_reviewer import ChatCompletionsReviewer  # noqa: E402


def _ctx() -> ReviewContext:
    return ReviewContext(
        request={}, patch_text="", patch_truncated=False, source_bundle=None,
        source_files=[], source_notes=[], reviewer_username="fairy",
        ci_triage_mode=False, repo_roots=[Path.cwd()], repo_mount_paths=[],
    )


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        model="gpt-5.4-mini", podman_max_tool_rounds=0, podman_exec_timeout=600.0,
        service_tier="flex", reasoning_summary="auto", verbosity="high",
    )


def _codex_args() -> argparse.Namespace:
    a = _args()
    a.codex_host = [object()]
    a.codex_bin = "codex"
    a.codex_home = None
    a.codex_image = "img"
    a.web_search = "cached"
    a.codex_timeout_seconds = 0.0
    return a


class _FakeReviewer(Reviewer):
    def __init__(self, name: str, review: Review) -> None:
        self.name = name
        self._review = review
        self.seen_drafts: list[Review] | None = None

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        raise NotImplementedError

    def review(self, ctx: ReviewContext) -> Review:
        self.seen_drafts = list(ctx.review_drafts())
        return self._review


class _FailingReviewer(Reviewer):
    def __init__(self, name: str, error: str | None = None,
                 exc_type: type[RuntimeError] = RuntimeError) -> None:
        self.name = name
        self.error = error or f"{name}: simulated provider failure"
        self.exc_type = exc_type

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        raise self.exc_type(self.error)


class _UnansweredReviewer(_FakeReviewer):
    """A reviewer on a host that does not answer before ``hosts_up``."""

    def __init__(self, name: str, hosts_up: threading.Event) -> None:
        super().__init__(name, Review("approve", "ok", model=name))
        self.hosts_up = hosts_up

    def review(self, ctx: ReviewContext) -> Review:
        if not self.hosts_up.is_set():
            raise HostUnresponsive(f"fairy@h did not answer within 60s: {self.name}")
        return super().review(ctx)


def _outage(test: unittest.TestCase) -> tuple[ReviewContext, threading.Event, list[str]]:
    """An outage the first wait for a service ends, for the length of
    ``test``: a context, the event reviewers take for their hosts being
    up, and what each wait was for."""
    hosts_up, waited_for = threading.Event(), []
    test.enterContext(mock.patch.object(
        llm_review_api, "await_service", lambda cause, failures, sleep:
        (test.assertLess(failures, 5), waited_for.append(str(cause)), hosts_up.set())))
    return _ctx(), hosts_up, waited_for


class _HeldReviewer(Reviewer):
    """A reviewer whose account's quota is exhausted until ``due_at``."""

    def __init__(self, name: str, due_at: float, error: str | None = None) -> None:
        self.name, self.due_at = name, due_at
        self.error = error or f"{name}: quota exhausted"

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        raise QuotaExhausted(self.error, self.due_at)


class _FlaggedReviewer(Reviewer):
    """ProviderTurnFailed on the first ``fail_times`` calls, then a draft."""

    def __init__(self, name: str, review: Review, fail_times: int,
                 error: str | None = None,
                 exc_type: type[ProviderTurnFailed] = ProviderTurnFailed) -> None:
        self.name = name
        self._review = review
        self.fail_times = fail_times
        self.error = error or f"{name}: content flagged"
        self.exc_type = exc_type
        self.calls = 0

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        raise NotImplementedError

    def review(self, ctx: ReviewContext) -> Review:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc_type(self.error)
        return self._review


class AwaitServiceTests(unittest.TestCase):
    """``await_service`` with a clock the sleeps move."""

    HOST = "ssh fairy@h:22"

    def setUp(self) -> None:
        use_own_log(self)
        self.now = 1_800_000_000.0
        self.slept: list[float] = []
        self.on_sleep = lambda: None
        for module in (llm_review_api, service_log):
            self.enterContext(mock.patch.object(
                module, "time", mock.Mock(time=lambda: self.now)))
        self.enterContext(self.assertLogs(level="WARNING"))

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        self.on_sleep()

    def fail_attempts(self, service: str, times: int) -> None:
        for _ in range(times):
            self.now = service_log.next_attempt_at() or self.now
            service_log.begin_attempt(service)
            service_log.end_attempt(service, False)

    def test_without_a_service_known_down_the_wait_is_the_first_retry(self) -> None:
        llm_review_api.await_service(RuntimeError("no machine answers"), 1, self.sleep)
        self.assertEqual([5, 5, 5], self.slept)

    def test_the_wait_lasts_until_the_next_attempt_may_begin(self) -> None:
        self.fail_attempts(self.HOST, 3)
        llm_review_api.await_service(RuntimeError("fairy@h"), 1, self.sleep)
        self.assertEqual([5] * 12, self.slept)

    def test_the_wait_ends_when_the_service_answers(self) -> None:
        self.fail_attempts(self.HOST, 5)
        self.on_sleep = lambda: service_log.end_attempt(self.HOST, True)
        llm_review_api.await_service(RuntimeError("fairy@h"), 1, self.sleep)
        self.assertEqual([5], self.slept)

    def test_without_a_service_known_down_the_wait_grows_with_the_failures(self) -> None:
        llm_review_api.await_service(RuntimeError("podman hangs"), 9, self.sleep)
        self.assertEqual(UNRESPONSIVE_HOST_HOLD_S, sum(self.slept))

    def test_the_wait_ends_when_another_service_s_attempt_changes_the_log(self) -> None:
        self.fail_attempts(self.HOST, 5)
        self.fail_attempts("ssh fairy@other:22", 1)
        self.on_sleep = lambda: service_log.end_attempt(self.HOST, True)
        llm_review_api.await_service(RuntimeError("fairy@h"), 1, self.sleep)
        self.assertEqual([5], self.slept)

    def test_a_service_nobody_attempts_any_more_does_not_end_the_wait_early(self) -> None:
        self.fail_attempts("ssh fairy@gone:22", 1)
        self.now += 3600
        llm_review_api.await_service(RuntimeError("fairy@h"), 1, self.sleep)
        self.assertEqual([5, 5, 5], self.slept)


class MakeReviewerTests(unittest.TestCase):
    def test_further_specs_are_the_reviewers_other_accounts(self) -> None:
        r = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol@high|codex:gpt-5.6-sol@high:codex-home=/second-home"
            ":allowance-limit=0.9|zai:glm-4.6@low:allowance-limit=1.5",
            args=_codex_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        second, third = r.alternates
        self.assertEqual(["codex:gpt-5.6-sol", "codex:gpt-5.6-sol+second-home", "zai:glm-4.6"],
                         [r.name, second.name, third.name])
        self.assertEqual([1.0, 0.9, 1.5],
                         [r.allowance_limit, second.allowance_limit, third.allowance_limit])
        self.assertEqual(((), ()), (second.alternates, third.alternates))

    def test_an_allowance_limit_that_is_no_share_is_rejected(self) -> None:
        for limit in ("most", "0", "-0.5", "nan"):
            with self.subTest(limit=limit), \
                    self.assertRaisesRegex(SystemExit, "allowance-limit"):
                review_pipeline.make_reviewer(
                    f"zai:glm-4.6:allowance-limit={limit}", args=_args(), resources=None,
                    role=REVIEWER_ROLE, verbose=False)

    def test_mandatory_is_the_reviewers(self) -> None:
        self.assertEqual([True, False, False], [review_pipeline.make_reviewer(
            f"zai:glm-4.6{option}", args=_args(), resources=None, role=REVIEWER_ROLE,
            verbose=False).mandatory for option in (":mandatory=yes", ":mandatory=no", "")])
        with self.assertRaisesRegex(SystemExit, "mandatory is yes or no, not 'true'"):
            review_pipeline.make_reviewer(
                "zai:glm-4.6:mandatory=true", args=_args(), resources=None,
                role=REVIEWER_ROLE, verbose=False)

    def test_peak_hours_are_the_reviewers(self) -> None:
        r = review_pipeline.make_reviewer(
            "zai:glm-4.6:peak-hours=6-10/mon-fri|zai:glm-4.6:api-key-env=SECOND_KEY",
            args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertEqual([PeakHours(start=6, end=10, days=frozenset(range(5))), None],
                         [r.peak_hours, r.alternates[0].peak_hours])
        with self.assertRaisesRegex(SystemExit, "peak-hours"):
            review_pipeline.make_reviewer(
                "zai:glm-4.6:peak-hours=6-25", args=_args(), resources=None,
                role=REVIEWER_ROLE, verbose=False)

    def test_openai_prefix_builds_openai(self) -> None:
        r = review_pipeline.make_reviewer("openai:gpt-5.4", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, OpenAIReviewer)
        self.assertEqual("openai:gpt-5.4", r.name)
        self.assertEqual("gpt-5.4", r.model)

    def test_bare_model_name_rejected(self) -> None:
        # No default provider: openai needs its prefix like everyone else.
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer("gpt-5.4", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)

    def test_zai_uses_anthropic_endpoint(self) -> None:
        r = review_pipeline.make_reviewer("zai:glm-4.6", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, AnthropicReviewer)
        self.assertEqual("zai:glm-4.6", r.name)
        self.assertEqual("https://api.z.ai/api/anthropic", r.base_url)
        self.assertEqual("ZAI_API_KEY", r.api_key_env)

    def test_openrouter_uses_anthropic_endpoint(self) -> None:
        r = review_pipeline.make_reviewer("openrouter:stealth/space-bunny-alpha", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, AnthropicReviewer)
        self.assertEqual("openrouter:stealth/space-bunny-alpha", r.name)
        self.assertEqual("stealth/space-bunny-alpha", r.model)
        self.assertEqual("https://openrouter.ai/api", r.base_url)
        self.assertEqual("OPENROUTER_API_KEY", r.api_key_env)

    def test_gemini_provider(self) -> None:
        r = review_pipeline.make_reviewer("gemini:gemini-3.8-flash@high", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, GeminiReviewer)
        self.assertEqual("gemini:gemini-3.8-flash", r.name)
        self.assertEqual("high", r.effort)
        self.assertEqual("GEMINI_API_KEY", r.api_key_env)

    def test_chat_completions_as_alternate_account(self) -> None:
        r = review_pipeline.make_reviewer(
            "zai:glm-5.3|chat-completions:GLM-5.3-EXL3@max"
            ":base-url=https://192.0.2.1:8444/v1:api-key-env=CLUSTER_API_KEY:temperature=0.2",
            args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, AnthropicReviewer)
        cluster, = r.alternates
        self.assertIsInstance(cluster, ChatCompletionsReviewer)
        self.assertEqual("chat-completions:GLM-5.3-EXL3+CLUSTER_API_KEY", cluster.name)
        self.assertEqual("https://192.0.2.1:8444/v1", cluster.base_url)
        self.assertEqual("CLUSTER_API_KEY", cluster.api_key_env)
        self.assertEqual("max", cluster.effort)
        self.assertEqual(0.2, cluster.temperature)
        self.assertIsNone(cluster.quota_key)

    def test_chat_completions_temperature_must_be_a_number_from_0_up(self) -> None:
        for temperature in ("-1", "nan", "warm"):
            with self.subTest(temperature=temperature), self.assertRaisesRegex(SystemExit, "temperature"):
                review_pipeline.make_reviewer(
                    f"chat-completions:m:base-url=http://192.0.2.1/v1:temperature={temperature}",
                    args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)

    def test_chat_completions_requires_base_url(self) -> None:
        with self.assertRaisesRegex(SystemExit, "base-url"):
            review_pipeline.make_reviewer(
                "chat-completions:GLM-5.3-EXL3", args=_args(), resources=None,
                role=REVIEWER_ROLE, verbose=False)

    def test_anthropic_provider(self) -> None:
        r = review_pipeline.make_reviewer("anthropic:claude-opus-4", args=_args(), resources=None, role=COMBINER_ROLE, verbose=False)
        self.assertIsInstance(r, AnthropicReviewer)
        self.assertEqual("anthropic:claude-opus-4", r.name)
        self.assertEqual("https://api.anthropic.com", r.base_url)
        self.assertIs(COMBINER_ROLE, r.role)

    def test_unknown_provider_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer("nosuch:x", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)

    def test_effort_suffix_and_default_effort(self) -> None:
        r = review_pipeline.make_reviewer("openai:gpt-5.5@xhigh", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False, default_effort="high")
        self.assertEqual("gpt-5.5", r.model)
        self.assertEqual("xhigh", r.effort)
        r = review_pipeline.make_reviewer("openai:gpt-5.5", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False, default_effort="high")
        self.assertEqual("high", r.effort)
        r = review_pipeline.make_reviewer("openai:gpt-5.5", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsNone(r.effort)

    def test_effort_suffix_sets_anthropic_thinking_effort(self) -> None:
        r = review_pipeline.make_reviewer("zai:glm-5.3@low", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertIsInstance(r, AnthropicReviewer)
        self.assertEqual("glm-5.3", r.model)
        self.assertEqual("low", r.effort)
        self.assertIsNone(
            review_pipeline.make_reviewer("zai:glm-5.3", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False).effort
        )

    def test_invalid_anthropic_effort_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer("zai:glm-5.3@turbo", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)

    def test_codex_home_option_selects_the_login(self) -> None:
        r = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol@high:codex-home=/second-home",
            args=_codex_args(), resources=None, role=REVIEWER_ROLE,
            verbose=False)
        self.assertEqual("/second-home", str(r.credential_local.parent))
        self.assertEqual("high", r.effort)
        self.assertEqual("codex:gpt-5.6-sol+second-home", r.name)

    def test_api_key_env_option_selects_the_key(self) -> None:
        r = review_pipeline.make_reviewer(
            "zai:glm-4.6:api-key-env=ZAI_API_KEY_2",
            args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertEqual("ZAI_API_KEY_2", r.api_key_env)
        self.assertEqual("zai:glm-4.6+ZAI_API_KEY_2", r.name)
        r = review_pipeline.make_reviewer(
            "gemini:gemini-3.8-flash:api-key-env=GEMINI_API_KEY_2",
            args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertEqual("GEMINI_API_KEY_2", r.api_key_env)
        second_account = OpenAIResources(
            client=None, tools=[], include=[], patch_file_id=None,
            vector_store_ids=[], uploaded_file_ids=[], debug_dir_specified=False)
        r = review_pipeline.make_reviewer(
            "openai:gpt-5.4:api-key-env=OPENAI_API_KEY_2", args=_args(),
            resources=replace(second_account, other_accounts={"OPENAI_API_KEY_2": second_account}),
            role=REVIEWER_ROLE, verbose=False)
        self.assertIs(second_account, r.res)
        self.assertEqual("openai:gpt-5.4+OPENAI_API_KEY_2", r.name)

    def test_openai_api_key_envs(self) -> None:
        self.assertEqual(
            {"OPENAI_API_KEY", "OPENAI_API_KEY_2"},
            review_pipeline.openai_api_key_envs([
                "openai:gpt-5.4@high", "codex:gpt-5.4:codex-home=/second-home",
                "openai:gpt-5.4:allowance-limit=0.9:api-key-env=OPENAI_API_KEY_2",
                "zai:glm-4.6:api-key-env=ZAI_API_KEY_2"]))

    def test_option_value_may_contain_colons(self) -> None:
        """A Windows codex home like C:\\codex-home survives the split."""
        r = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol:codex-home=C:\\codex-home",
            args=_codex_args(), resources=None, role=REVIEWER_ROLE,
            verbose=False)
        self.assertEqual("C:\\codex-home", str(r.credential_local.parent))

    def test_unknown_option_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "zai:glm-4.6:frobnicate=1", args=_args(), resources=None,
                role=REVIEWER_ROLE, verbose=False)

    def test_misspelled_option_key_rejected_not_swallowed(self) -> None:
        """Regression (review finding): keys outside [a-z-] dissolved
        into the model name, silently keeping the default login."""
        for spec in ("codex:gpt-5.6-sol:CODEX-HOME=/x",
                     "codex:gpt-5.6-sol:codex_home=/x"):
            with self.subTest(spec=spec), self.assertRaises(SystemExit):
                review_pipeline.make_reviewer(
                    spec, args=_codex_args(), resources=None,
                    role=REVIEWER_ROLE, verbose=False)

    def test_empty_option_value_rejected(self) -> None:
        """Regression (review finding): codex-home= (an unset shell
        variable) silently selected the default login."""
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "codex:gpt-5.6-sol:codex-home=", args=_codex_args(),
                resources=None, role=REVIEWER_ROLE, verbose=False)

    def test_option_on_the_wrong_provider_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "zai:glm-4.6:codex-home=/x", args=_args(), resources=None,
                role=REVIEWER_ROLE, verbose=False)

    def test_explicit_none_service_tier_is_not_inherited(self) -> None:
        # Regression: the triager passes --triage-service-tier verbatim,
        # documented as independent of --service-tier. An explicit None
        # must send no tier even when --service-tier is set (flex here);
        # only leaving the parameter unset inherits it.
        r = review_pipeline.make_reviewer("openai:gpt-5.4-mini", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False, service_tier=None)
        self.assertIsNone(r.service_tier)
        r = review_pipeline.make_reviewer("openai:gpt-5.4-mini", args=_args(), resources=None, role=REVIEWER_ROLE, verbose=False)
        self.assertEqual("flex", r.service_tier)


class _FakeVetter(Reviewer):
    """Returns or raises ``results`` in order, one per call."""

    def __init__(self, *results: dict | Exception) -> None:
        self.name = "openai:vet"
        self._results = list(results)

    def run(self, ctx: ReviewContext) -> dict[str, object]:
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class VetReviewTests(unittest.TestCase):
    def test_result_passes_through(self) -> None:
        out = review_pipeline.vet_review(
            _FakeVetter({"hold_for_human_inspection": False, "reason": "r"}), _ctx())
        self.assertEqual({"hold_for_human_inspection": False, "reason": "r"}, out)

    def test_a_failed_run_holds_with_the_failure_as_reason(self) -> None:
        out = review_pipeline.vet_review(
            _FakeVetter(RuntimeError("boom"), RuntimeError("boom")), _ctx())
        self.assertIs(True, out["hold_for_human_inspection"])
        self.assertEqual("vet stage failed: RuntimeError: boom", out["reason"])

    def test_a_hold_stands_only_when_a_second_run_holds_too(self) -> None:
        hold = {"hold_for_human_inspection": True, "reason": "h"}
        passed = {"hold_for_human_inspection": False, "reason": "p"}
        self.assertEqual(passed, review_pipeline.vet_review(_FakeVetter(hold, passed), _ctx()))
        self.assertEqual(hold, review_pipeline.vet_review(_FakeVetter(hold, dict(hold)), _ctx()))
        vetter = _FakeVetter(passed, hold)
        self.assertEqual(passed, review_pipeline.vet_review(vetter, _ctx()))
        self.assertEqual([hold], vetter._results)

    def test_a_container_infra_failure_is_raised(self) -> None:
        failure = ContainerInfraError(
            "remote-local 'podman cp fairy-mirrors/ffmpeg.git "
            "b471a9ebc92b:/work/ffmpeg/.git' failed (rc=125)")
        with self.assertRaises(ContainerInfraError):
            review_pipeline.vet_review(_FakeVetter(failure), _ctx())

    def test_a_provider_ended_turn_is_retried(self) -> None:
        verdict = {"hold_for_human_inspection": False, "reason": "r"}
        capacity = CodexTurnFailed(
            'codex:gpt-6-luna: codex exec produced no final message (rc=1); '
            'errors: {"type": "error", "message": "Selected model is at capacity."}')
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_pipeline.vet_review(_FakeVetter(capacity, verdict), _ctx())
        self.assertEqual(verdict, out)


class ReviewPrTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate(self)

    def test_single_reviewer_no_combiner_returns_draft(self) -> None:
        ctx = _ctx()
        draft = Review("minor_issues_approve", "nit", model="a")
        out = review_pipeline.review_pr(ctx, [_FakeReviewer("a", draft)], None)
        self.assertIs(out, draft)
        self.assertEqual([draft], ctx.drafts)

    def test_multiple_reviewers_require_combiner(self) -> None:
        ctx = _ctx()
        with self.assertRaises(SystemExit):
            review_pipeline.review_pr(
                ctx,
                [_FakeReviewer("a", Review("approve", model="a")),
                 _FakeReviewer("b", Review("approve", model="b"))],
                None,
            )

    def test_combiner_sees_all_drafts(self) -> None:
        ctx = _ctx()
        d1 = Review("moderate_issues", "issue1", model="a")
        d2 = Review("major_issues", "issue2", model="b")
        merged = Review("major_issues", "verified+merged", model="combiner")
        combiner = _FakeReviewer("combiner", merged)
        out = review_pipeline.review_pr(ctx, [_FakeReviewer("a", d1), _FakeReviewer("b", d2)], combiner)
        self.assertIs(out, merged)
        self.assertEqual([d1, d2], ctx.drafts)
        self.assertEqual([d1, d2], combiner.seen_drafts)

    def test_on_drafts_reports_before_the_combiner(self) -> None:
        ctx = _ctx()
        d1 = Review("moderate_issues", "issue1", model="a")
        merged = Review("major_issues", "merged", model="c")
        seen: list[list[Review]] = []
        out = review_pipeline.review_pr(
            ctx, [_FakeReviewer("a", d1)], _FakeReviewer("c", merged),
            on_drafts=seen.append,
        )
        self.assertEqual(seen, [[d1]])
        self.assertIs(out, merged)

    def test_failed_reviewer_does_not_discard_surviving_draft(self) -> None:
        # Regression: a z.ai quota exhaustion (RateLimitError 1308) used to
        # abort the whole ensemble review; the GPT draft must survive and
        # still be verified by the combine stage.
        ctx = _ctx()
        survivor = Review("major_issues", "found it", model="openai:gpt-5.4")
        merged = Review("major_issues", "verified", model="combiner")
        combiner = _FakeReviewer("combiner", merged)
        with self.assertLogs("llm_review_api", level="ERROR"):
            out = review_pipeline.review_pr(
                ctx,
                [_FakeReviewer("a", survivor), _FailingReviewer("zai:glm-5.3")],
                combiner,
            )
        self.assertIs(out, merged)
        self.assertEqual([survivor], ctx.drafts)
        self.assertEqual([survivor], combiner.seen_drafts)
        self.assertEqual(
            ["zai:glm-5.3: zai:glm-5.3: simulated provider failure"],
            ctx.failed_reviewers)

    def test_a_long_provider_error_survives_whole(self) -> None:
        # Regression: PR #24151 (2026-08-25) -- clipping the reason at 160
        # characters cut z.ai's 429 body mid-sentence, exactly where the
        # reset time the operator needs to plan the re-run sits.
        quota = (
            "Error code: 429 - {'type': 'error', 'error': {'type': "
            "'rate_limit_error', 'code': '1310', 'message': "
            "'[1310][Weekly/Monthly Limit Exhausted. Your limit will reset "
            "at 2026-08-25 18:29:11][000000000000000000000000000001]'}, "
            "'request_id': '000000000000000000000000000001'}")
        ctx = _ctx()
        survivor = Review("approve", "ok", model="openai:gpt-5.4")
        with self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx,
                [_FakeReviewer("a", survivor),
                 _FailingReviewer("zai:glm-5.3", quota)],
                _FakeReviewer("combiner", Review("approve", "ok", model="c")),
            )
        self.assertEqual([f"zai:glm-5.3: {quota}"], ctx.failed_reviewers)

    def test_a_quota_hold_logs_its_whole_error_without_a_traceback(self) -> None:
        error = ('grok:grok-4.7: grok balance exhausted; errors: Internal error: {\n'
                 '  "message": "API error (status 402 Payment Required): '
                 'Grok Build usage balance exhausted",\n'
                 '  "http_status": 402\n}')
        with self.assertLogs("llm_review_api", level="ERROR") as logs:
            review_pipeline.review_pr(
                _ctx(),
                [_FakeReviewer("a", Review("approve", "ok", model="a")),
                 _HeldReviewer("grok:grok-4.7", 0.0, error),
                 _FailingReviewer("zai:glm-5.3")],
                _FakeReviewer("combiner", Review("approve", "ok", model="c")),
            )
        held, failed = logs.records
        self.assertIn(error, held.getMessage())
        self.assertFalse(held.exc_info)
        self.assertTrue(failed.exc_info)

    def test_parallel_reviewers_report_their_progress(self) -> None:
        ctx = _ctx()
        seen: list[list[str]] = []
        with self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx,
                [_FakeReviewer("a", Review("approve", "ok", model="a")),
                 _FailingReviewer("zai:glm-5.3")],
                _FakeReviewer("combiner", Review("approve", "ok", model="c")),
                on_progress=seen.append,
            )
        self.assertEqual(["pending", "pending"], seen[0])
        self.assertEqual(["done", "failed"], seen[-1])
        for state in seen:
            self.assertEqual(2, len(state))
            self.assertTrue(set(state) <= set(REVIEWER_PROGRESS_STATES), state)

    def test_a_reviewer_runs_once_it_holds_its_provider_slot(self) -> None:
        import concurrency

        class _SlottedReviewer(_FakeReviewer):
            def review(self, ctx: ReviewContext) -> Review:
                with concurrency.slot("prov"):
                    return super().review(ctx)

        seen: list[list[str]] = []
        review_pipeline.review_pr(
            _ctx(),
            [_SlottedReviewer("a", Review("approve", "ok", model="a")),
             _FakeReviewer("b", Review("approve", "ok", model="b"))],
            _FakeReviewer("combiner", Review("approve", "ok", model="c")),
            on_progress=seen.append,
        )
        self.assertIn("running", [state[0] for state in seen])
        self.assertNotIn("running", [state[1] for state in seen])

    def test_parallel_reviewers_run_on_threads_tagged_with_their_name(self) -> None:
        import threading
        seen: dict[str, str] = {}

        class _NameCapturingReviewer(_FakeReviewer):
            def review(self, ctx: ReviewContext) -> Review:
                seen[self.name] = threading.current_thread().name
                return super().review(ctx)

        ctx = _ctx()
        d1 = Review("approve", "ok", model="a")
        d2 = Review("approve", "ok", model="b")
        review_pipeline.review_pr(
            ctx,
            [_NameCapturingReviewer("openai:gpt-5.4", d1),
             _NameCapturingReviewer("zai:glm-5.3", d2)],
            _FakeReviewer("combiner", Review("approve", "ok", model="c")),
        )
        self.assertEqual({"openai:gpt-5.4": "reviewer~openai:gpt-5.4",
                          "zai:glm-5.3": "reviewer~zai:glm-5.3"}, seen)

    def test_a_container_fault_is_attributed_to_infrastructure(self) -> None:
        # Regression: PR #23998 (2026-08-15) -- a dead container shell
        # channel was logged as a bare "reviewer zai:glm-5.3 failed",
        # reading like a model fault and hiding the cause from an
        # error-level grep. The E line must carry both the infrastructure
        # attribution and the reason.
        class _InfraDeadReviewer(Reviewer):
            name = "zai:glm-5.3"

            def __init__(self, exc: Exception) -> None:
                self._exc = exc

            def run(self, ctx: ReviewContext) -> dict[str, object]:
                raise self._exc

        for exc in (
            ContainerShellError("container shell timed out waiting for response"),
            ContainerInfraError("podman run failed: no space left on device"),
        ):
            with self.subTest(exc=exc):
                ctx = _ctx()
                survivor = Review("approve", "ok", model="openai:gpt-5.4")
                merged = Review("approve", "ok", model="combiner")
                with self.assertLogs("llm_review_api", level="ERROR") as logs:
                    review_pipeline.review_pr(
                        ctx,
                        [_FakeReviewer("a", survivor), _InfraDeadReviewer(exc)],
                        _FakeReviewer("combiner", merged),
                    )
                self.assertEqual([f"zai:glm-5.3: {exc}"], ctx.failed_reviewers)
                self.assertIn(
                    "failed on container infrastructure (not the model): "
                    f"{exc}", logs.output[0])

    def test_a_provider_ended_turn_is_retried_and_recovers(self) -> None:
        """gpt-5.6-sol's "possible cybersecurity risk" flag on PR #23901:
        transient, so a retry -- of that reviewer alone -- recovers the
        full ensemble."""
        ctx = _ctx()
        d1 = Review("minor_issues_approve", "ok", model="glm")
        d2 = Review("major_issues", "found it", model="gpt")
        flagged = _FlaggedReviewer("codex:gpt", d2, fail_times=1)
        merged = Review("major_issues", "verified", model="combiner")
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_pipeline.review_pr(
                ctx, [_FakeReviewer("zai:glm", d1), flagged],
                _FakeReviewer("combiner", merged))
        self.assertIs(out, merged)
        self.assertEqual([d1, d2], ctx.drafts)
        self.assertEqual(2, flagged.calls)
        self.assertEqual([], ctx.failed_reviewers)

    def test_a_flagged_combiner_is_retried_to_its_budget(self) -> None:
        ctx = _ctx()
        d1 = Review("moderate_issues", "issue", model="glm")
        merged = Review("moderate_issues", "verified", model="combiner")
        combiner = _FlaggedReviewer("codex:gpt", merged, fail_times=7)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_pipeline.review_pr(
                ctx, [_FakeReviewer("zai:glm", d1)], combiner)
        self.assertIs(out, merged)
        self.assertEqual(8, combiner.calls)

    def test_an_exhausted_combiner_propagates(self) -> None:
        """The error state's doubling backoff owns the persistent case:
        the wrapper maps this to EXIT_TURN_FAILED, which also skips the
        outer --llm-max-attempts loop."""
        ctx = _ctx()
        d1 = Review("moderate_issues", "issue", model="glm")
        combiner = _FlaggedReviewer("codex:gpt", d1, fail_times=8)
        with self.assertRaises(ProviderTurnFailed), \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_pipeline.review_pr(
                ctx, [_FakeReviewer("zai:glm", d1)], combiner)
        self.assertEqual(8, combiner.calls)

    def test_all_reviewers_held_off_by_quota_abort_due_at_the_earliest(self) -> None:
        ctx = _ctx()
        with self.assertRaises(QuotaExhausted) as caught, \
                self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx, [_HeldReviewer("codex:a", 2000.0), _HeldReviewer("zai:b", 1000.0)],
                _FakeReviewer("combiner", Review("approve", "ok", model="c")))
        self.assertEqual(1000.0, caught.exception.due_at)
        self.assertIn("codex:a: quota exhausted", str(caught.exception))

    def test_a_held_combiner_is_known_before_the_reviewers_spend_anything(self) -> None:
        ctx = _ctx()
        reviewer = _FakeReviewer("a", Review("approve", "ok", model="a"))
        combiner = _FakeReviewer("combiner", Review("approve", "ok", model="c"))
        combiner.quota_key = "codex/home"
        quota_exhausted("codex/home", "plan usage limit reached")
        combiner.fallbacks = (_FakeReviewer("fallback", Review("approve", "ok", model="f")),)
        with self.assertRaisesRegex(QuotaExhausted, "plan usage limit reached"):
            review_pipeline.review_pr(ctx, [reviewer], combiner)
        self.assertIsNone(reviewer.seen_drafts)

    def test_reviewers_that_all_sit_on_a_host_that_does_not_answer_are_waited_for(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)
        combiner = _FakeReviewer("combiner", Review("approve", "ok", model="c"))
        with self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx, [_UnansweredReviewer("codex:a", hosts_up),
                      _UnansweredReviewer("codex:b", hosts_up)], combiner)
        self.assertEqual(["all reviewers failed: codex:a: fairy@h did not answer within "
                          "60s: codex:a; codex:b: fairy@h did not answer within 60s: codex:b"],
                         waited_for)
        self.assertEqual(2, len(combiner.seen_drafts))
        self.assertEqual([], ctx.failed_reviewers)

    def test_a_host_that_does_not_answer_is_waited_for_beside_a_quota_hold(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)
        combiner = _FakeReviewer("combiner", Review("approve", "ok", model="c"))
        with self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx, [_HeldReviewer("zai:a", 2000.0),
                      _UnansweredReviewer("codex:b", hosts_up)], combiner)
        self.assertEqual(["all reviewers failed: zai:a: zai:a: quota exhausted; "
                          "codex:b: fairy@h did not answer within 60s: codex:b"], waited_for)
        self.assertEqual(1, len(combiner.seen_drafts))

    def test_a_reviewer_on_a_host_that_does_not_answer_is_dropped(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)
        combiner = _FakeReviewer("combiner", Review("approve", "ok", model="c"))
        with self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx, [_FakeReviewer("zai:a", Review("approve", "ok", model="a")),
                      _UnansweredReviewer("codex:b", hosts_up)], combiner)
        self.assertEqual([], waited_for)
        self.assertEqual(1, len(combiner.seen_drafts))

    def test_a_mandatory_reviewer_on_a_host_that_does_not_answer_is_waited_for(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)
        combiner = _FakeReviewer("combiner", Review("approve", "ok", model="c"))
        mandatory = _UnansweredReviewer("codex:b", hosts_up)
        mandatory.mandatory = True
        review_pipeline.review_pr(
            ctx, [_FakeReviewer("zai:a", Review("approve", "ok", model="a")), mandatory],
            combiner)
        self.assertEqual(["fairy@h did not answer within 60s: codex:b"], waited_for)
        self.assertEqual(2, len(combiner.seen_drafts))

    def test_the_vetter_is_waited_for(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)

        class _Vetter(Reviewer):
            name = "codex:v"

            def run(self, ctx: ReviewContext) -> dict[str, object]:
                if not hosts_up.is_set():
                    raise HostUnresponsive("fairy@h did not answer")
                return {"hold_for_human_inspection": False, "reason": "fine"}

        self.assertEqual("fine", review_pipeline.vet_review(_Vetter(), ctx)["reason"])
        self.assertEqual(["fairy@h did not answer"], waited_for)

    def test_a_sole_reviewer_and_the_combiner_are_waited_for(self) -> None:
        ctx, hosts_up, waited_for = _outage(self)
        review_pipeline.review_pr(ctx, [_UnansweredReviewer("codex:a", hosts_up)], None)
        hosts_up.clear()
        review_pipeline.review_pr(
            ctx, [_FakeReviewer("zai:a", Review("approve", "ok", model="a"))],
            _UnansweredReviewer("codex:c", hosts_up))
        self.assertEqual(["fairy@h did not answer within 60s: codex:a",
                          "fairy@h did not answer within 60s: codex:c"], waited_for)

    def test_a_quota_hold_beside_another_failure_is_an_ordinary_failure(self) -> None:
        ctx = _ctx()
        with self.assertRaises(RuntimeError) as caught, \
                self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(
                ctx, [_HeldReviewer("codex:a", 2000.0), _FailingReviewer("zai:b")],
                _FakeReviewer("combiner", Review("approve", "ok", model="c")))
        self.assertNotIsInstance(caught.exception, QuotaExhausted)

    def test_all_reviewers_turn_failed_skips_the_outer_loop(self) -> None:
        """An all-flagged (or all-turn-failed) ensemble aborts as
        ProviderTurnFailed so the wrapper exits EXIT_TURN_FAILED and
        fairy's --llm-max-attempts loop does not re-run the ensemble
        against the same provider condition."""
        ctx = _ctx()
        d = Review("moderate_issues", "issue", model="x")
        a = _FlaggedReviewer("codex:a", d, fail_times=99,
                             exc_type=ProviderContentFlagged)
        b = _FlaggedReviewer("codex:b", d, fail_times=99,
                             exc_type=ProviderContentFlagged)
        with self.assertRaises(ProviderTurnFailed) as caught, \
                self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(ctx, [a, b], _FakeReviewer("combiner", d))
        self.assertEqual(4, a.calls)
        self.assertEqual(4, b.calls)
        self.assertIn("codex:a", str(caught.exception))
        self.assertIn("content flagged", str(caught.exception))

    def test_a_non_turn_failure_keeps_the_generic_abort(self) -> None:
        ctx = _ctx()
        d = Review("moderate_issues", "issue", model="x")
        a = _FlaggedReviewer("codex:a", d, fail_times=99)
        b = _FailingReviewer("openai:b")
        with self.assertRaises(RuntimeError) as caught, \
                self.assertLogs("llm_review_api", level="ERROR"):
            review_pipeline.review_pr(ctx, [a, b], _FakeReviewer("combiner", d))
        self.assertNotIsInstance(caught.exception, ProviderTurnFailed)

    def test_an_exhausted_reviewer_is_dropped_and_named(self) -> None:
        ctx = _ctx()
        d1 = Review("minor_issues_approve", "ok", model="glm")
        flagged = _FlaggedReviewer("codex:gpt", d1, fail_times=4)
        merged = Review("minor_issues_approve", "verified", model="combiner")
        with self.assertLogs("llm_review_api", level="ERROR"):
            out = review_pipeline.review_pr(
                ctx, [_FakeReviewer("zai:glm", d1), flagged],
                _FakeReviewer("combiner", merged))
        self.assertIs(out, merged)
        self.assertEqual(4, flagged.calls)
        self.assertEqual(["codex:gpt: codex:gpt: content flagged"],
                         ctx.failed_reviewers)

    def test_a_flagged_single_reviewer_is_retried(self) -> None:
        ctx = _ctx()
        d1 = Review("minor_issues_approve", "ok", model="gpt")
        flagged = _FlaggedReviewer("codex:gpt", d1, fail_times=1)
        merged = Review("minor_issues_approve", "verified", model="combiner")
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_pipeline.review_pr(
                ctx, [flagged], _FakeReviewer("combiner", merged))
        self.assertIs(out, merged)
        self.assertEqual(2, flagged.calls)

    def test_single_reviewer_with_combiner_still_combines(self) -> None:
        ctx = _ctx()
        draft = Review("moderate_issues", "issue", model="a")
        merged = Review("minor_issues_approve", "verified", model="combiner")
        combiner = _FakeReviewer("combiner", merged)
        out = review_pipeline.review_pr(ctx, [_FakeReviewer("a", draft)], combiner)
        self.assertIs(out, merged)
        self.assertEqual([draft], combiner.seen_drafts)

    def test_combiner_still_merges_when_two_of_three_survive(self) -> None:
        ctx = _ctx()
        d1 = Review("minor_issues_approve", "nit", model="a")
        d3 = Review("major_issues", "bug", model="c")
        merged = Review("major_issues", "merged", model="combiner")
        combiner = _FakeReviewer("combiner", merged)
        with self.assertLogs("llm_review_api", level="ERROR"):
            out = review_pipeline.review_pr(
                ctx,
                [_FakeReviewer("a", d1), _FailingReviewer("b"), _FakeReviewer("c", d3)],
                combiner,
            )
        self.assertIs(out, merged)
        self.assertEqual([d1, d3], combiner.seen_drafts)

    def test_all_reviewers_failing_aborts(self) -> None:
        ctx = _ctx()
        with self.assertLogs("llm_review_api", level="ERROR"), self.assertRaises(RuntimeError):
            review_pipeline.review_pr(
                ctx, [_FailingReviewer("a"), _FailingReviewer("b")], None,
            )


class TurnRetryWarningTests(unittest.TestCase):
    def test_warning_keeps_the_full_provider_error(self) -> None:
        """Regression: the retry warning cut ``str(exc)`` to 160 chars,
        which dropped the actionable tail of gpt-5.6-sol's moderation
        message (observed 2026-08-09: "...cybersecurity risk. )" with
        the rephrase / Trusted Access remediation cut off)."""
        error = (
            'codex:gpt-5.6-sol: codex exec produced no final message '
            '(rc=1); errors: {"type": "error", "message": "This content '
            'was flagged for possible cybersecurity risk. If this seems '
            'wrong, try rephrasing your request. To get authorized for '
            'security work, join the Trusted Access for Cyber program: '
            'https://chatgpt.com/cyber"}'
        )

        draft = Review("minor_issues_approve", "ok", model="gpt")
        reviewer = _FlaggedReviewer(
            "codex:gpt-5.6-sol", draft, fail_times=1, error=error)
        with self.assertLogs("llm_review_api", level="WARNING") as logs:
            out = review_with_turn_retries(reviewer, _ctx(), attempts=4)
        self.assertIs(out, draft)
        self.assertIn(error, logs.output[0])


class AttachTurnFallbacksTests(unittest.TestCase):
    def _args(self, **overrides: object) -> argparse.Namespace:
        a = _codex_args()
        a.cyber_fallback_model = None
        a.fallback_model = None
        a.verbose = False
        vars(a).update(overrides)
        return a

    def _primary(self) -> _FakeReviewer:
        r = _FakeReviewer("codex:gpt-5.6-sol",
                          Review("minor_issues_approve", "ok", model="gpt"))
        r.role = REVIEWER_ROLE
        return r

    def test_cyber_fallback_then_fallback_model(self) -> None:
        args = self._args(
            cyber_fallback_model="codex:gpt-5.6-sol@high:codex-home=/second-home",
            fallback_model="zai:glm-4.6@low")
        r = self._primary()
        pr_review_wrapper.attach_turn_fallbacks(
            r, args=args, resources=None, verbosity="high", failure_fails_run=True)
        cyber, fb = r.fallbacks
        self.assertEqual("codex:gpt-5.6-sol+second-home", cyber.name)
        self.assertEqual("/second-home", str(cyber.credential_local.parent))
        self.assertEqual(frozenset({Outcome.CYBER_FLAGGED}), cyber.fallback_for)
        self.assertEqual(frozenset(Outcome), fb.fallback_for)
        self.assertEqual("zai:glm-4.6", fb.name)
        self.assertEqual("low", fb.effort)
        self.assertIs(r.role, cyber.role)
        self.assertIs(r.role, fb.role)

    def test_ensemble_member_gets_no_model_fallback(self) -> None:
        args = self._args(
            cyber_fallback_model="codex:gpt-5.6-sol:codex-home=/second-home",
            fallback_model="zai:glm-4.6")
        r = self._primary()
        pr_review_wrapper.attach_turn_fallbacks(
            r, args=args, resources=None, verbosity="high", failure_fails_run=False)
        self.assertEqual(["codex:gpt-5.6-sol+second-home"],
                         [f.name for f in r.fallbacks])

    def test_the_cyber_fallback_may_be_another_provider(self) -> None:
        args = self._args(cyber_fallback_model="zai:glm-4.6")
        r = self._primary()
        pr_review_wrapper.attach_turn_fallbacks(
            r, args=args, resources=None, verbosity="high", failure_fails_run=False)
        self.assertEqual(["zai:glm-4.6"], [f.name for f in r.fallbacks])

    def test_unconfigured_flags_leave_no_fallbacks(self) -> None:
        r = self._primary()
        pr_review_wrapper.attach_turn_fallbacks(
            r, args=self._args(), resources=None, verbosity="high",
            failure_fails_run=True)
        self.assertEqual((), r.fallbacks)


class TurnRetryFallbackTests(unittest.TestCase):
    DRAFT = Review("minor_issues_approve", "ok", model="fallback")

    def setUp(self) -> None:
        isolate(self)

    def test_content_flag_switches_at_the_first_attempt(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99,
                                   exc_type=ProviderContentFlagged)
        fallback = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.fallbacks = (fallback,)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(1, primary.calls)
        self.assertEqual(1, fallback.calls)

    def test_other_turn_failures_spend_the_budget_first(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99)
        fallback = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.fallbacks = (fallback,)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(4, primary.calls)
        self.assertEqual(1, fallback.calls)

    def test_non_flag_failures_skip_a_flag_only_fallback(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99)
        cyber = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=0)
        cyber.fallback_for = frozenset({Outcome.CYBER_FLAGGED})
        glm = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.fallbacks = (cyber, glm)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(4, primary.calls)
        self.assertEqual(0, cyber.calls)
        self.assertEqual(1, glm.calls)

    def test_a_content_flag_reaches_the_flag_only_fallback(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99,
                                   exc_type=ProviderContentFlagged)
        cyber = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=0)
        cyber.fallback_for = frozenset({Outcome.CYBER_FLAGGED})
        primary.fallbacks = (cyber,)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(1, primary.calls)
        self.assertEqual(1, cyber.calls)

    def test_the_whole_chain_failing_propagates(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99,
                                   exc_type=ProviderContentFlagged)
        fallback = _FlaggedReviewer("codex:sol+second", self.DRAFT,
                                    fail_times=99,
                                    exc_type=ProviderContentFlagged)
        primary.fallbacks = (fallback,)
        with self.assertRaises(ProviderContentFlagged), \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertEqual(1, primary.calls)
        self.assertEqual(1, fallback.calls)

    def test_a_fallback_is_never_retried(self) -> None:
        """A stand-in may run on expensive API credits: it gets exactly
        one attempt even for a failure the primary would retry."""
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99)
        fallback = _FlaggedReviewer("openai:gpt-5.6+OPENAI_API_KEY_2",
                                    self.DRAFT, fail_times=1)
        primary.fallbacks = (fallback,)
        with self.assertRaises(ProviderTurnFailed), \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertEqual(4, primary.calls)
        self.assertEqual(1, fallback.calls)

    def test_any_fallback_failure_skips_the_outer_loop(self) -> None:
        """Regression: the cyber fallback died on a config error (a
        RuntimeError, not a turn failure), the wrapper exited with a
        generic error and fairy's outer --llm-max-attempts loop invoked
        the fallback twice more (2026-08-10, attempts at
        07:03/07:07/07:16). Every fallback failure is therefore raised
        as ProviderTurnFailed, which maps to EXIT_TURN_FAILED and skips
        the outer loop."""
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99,
                                   exc_type=ProviderContentFlagged)
        fallback = _FailingReviewer("codex:sol+second")
        primary.fallbacks = (fallback,)
        with self.assertRaises(ProviderTurnFailed) as caught, \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertNotIsInstance(caught.exception, ProviderContentFlagged)
        self.assertIn("simulated provider failure", str(caught.exception))
        self.assertEqual(1, primary.calls)

    def test_a_flag_without_fallbacks_keeps_the_retry_budget(self) -> None:
        """Regression (review finding): splitting ProviderContentFlagged
        out of ProviderTurnFailed dropped a flagged, fallback-less
        reviewer from 4 in-run attempts to 1."""
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=2,
                                   exc_type=ProviderContentFlagged)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(3, primary.calls)

    def test_a_held_primary_switches_to_its_fallback_at_once(self) -> None:
        primary = _HeldReviewer("codex:sol", 2000.0)
        flag_only = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=0)
        flag_only.fallback_for = frozenset({Outcome.CYBER_FLAGGED})
        fallback = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.fallbacks = (flag_only, fallback)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual([0, 1], [flag_only.calls, fallback.calls])

    def test_held_primary_and_fallback_raise_the_earliest_due_time(self) -> None:
        primary = _HeldReviewer("codex:sol", 2000.0)
        primary.fallbacks = (_HeldReviewer("zai:glm", 1000.0),)
        with self.assertRaises(QuotaExhausted) as caught, \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertEqual(1000.0, caught.exception.due_at)
        self.assertIn("codex:sol: quota exhausted; zai:glm: quota exhausted",
                      str(caught.exception))

    def test_a_reviewer_out_of_allowance_runs_on_its_next_account(self) -> None:
        primary = _HeldReviewer("codex:sol", 2000.0)
        second = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=1)
        primary.alternates = (second, _FlaggedReviewer("openai:sol", self.DRAFT, 0))
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual([2, 0], [r.calls for r in primary.alternates])

    def test_an_account_held_by_its_log_is_passed_over_without_a_call(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=0)
        second = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=0)
        third = _FlaggedReviewer("openai:sol", self.DRAFT, fail_times=0)
        primary.quota_key, second.quota_key = "codex/home", "codex/second"
        primary.alternates, second.allowance_limit = (second, third), 0.9
        quota_exhausted("codex/home", "plan usage limit reached")
        review_with_turn_retries(primary, _ctx(), attempts=4)
        allowance_left("codex/second", 0.9, 0.05, time.time() + 3600)
        with self.assertLogs("llm_review_api", level="INFO") as logs:
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertRegex(logs.output[0], "account skipped: .*codex:sol is held .* 0% of its")
        self.assertRegex(logs.output[1],
                         "account skipped: .*codex:sol\\+second is held .* 5% of its")
        self.assertEqual([0, 1, 1], [primary.calls, second.calls, third.calls])

    def test_a_reviewer_in_its_peak_hours_runs_on_its_next_account(self) -> None:
        primary = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        second = _FlaggedReviewer("zai:glm+second", self.DRAFT, fail_times=0)
        primary.peak_hours, primary.alternates = PeakHours(start=0, end=24), (second,)
        review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertEqual([0, 1], [primary.calls, second.calls])

    def test_a_reviewer_in_its_peak_hours_is_held_until_they_end(self) -> None:
        primary = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.quota_key, primary.peak_hours = "zai/key", PeakHours(start=6, end=10)
        day = 20 * 365 * 86400
        for hour, due_hour, error in (
                (7, 10, "^no provider call: zai:glm is in its peak hours$"),
                (9.9, 21.9, "^BACKOFF, .*plan usage limit reached$")):
            with self.subTest(hour=hour), \
                    mock.patch.object(time, "time", return_value=day + hour * 3600):
                quota_exhausted("zai/key", "plan usage limit reached", day + 7.5 * 3600)
                with self.assertRaisesRegex(QuotaExhausted, error) as caught:
                    review_with_turn_retries(primary, _ctx(), attempts=4)
                self.assertAlmostEqual(day + due_hour * 3600, caught.exception.due_at)
        self.assertEqual(0, primary.calls)

    def test_every_account_held_raises_the_earliest_due_time(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=0)
        primary.quota_key = "codex/home"
        primary.alternates = (_HeldReviewer("codex:sol+second", time.time() + 7200),)
        quota_exhausted("codex/home", "plan usage limit reached")
        with self.assertRaises(QuotaExhausted) as caught, \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertAlmostEqual(time.time() + 7200, caught.exception.due_at, delta=2)
        self.assertRegex(str(caught.exception),
                         "^codex:sol\\+second: quota exhausted; BACKOFF, no provider "
                         "call: codex:sol is held .*plan usage limit reached$")
        self.assertEqual(0, primary.calls)

    def test_a_failed_login_runs_on_the_reviewers_next_account(self) -> None:
        primary = _HeldReviewer("codex:sol", 2000.0)
        third = _FlaggedReviewer("openai:sol", self.DRAFT, fail_times=0)
        primary.alternates = (
            _FailingReviewer("codex:sol+second", exc_type=LoginFailed), third)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual(1, third.calls)

    def test_no_account_logged_in_raises_the_first_failed_login(self) -> None:
        primary = _FailingReviewer("codex:sol", exc_type=LoginFailed)
        primary.alternates = (_FailingReviewer("codex:sol+second", exc_type=LoginFailed),)
        with self.assertRaisesRegex(LoginFailed, "^codex:sol: "), \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)

    def test_a_failure_of_another_account_of_the_reviewer_is_not_a_fallbacks(self) -> None:
        primary = _HeldReviewer("codex:sol", 2000.0)
        primary.alternates = (_FailingReviewer("codex:sol+second"),)
        with self.assertRaises(RuntimeError) as caught, \
                self.assertLogs("llm_review_api", level="WARNING"):
            review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertNotIsInstance(caught.exception, ProviderTurnFailed)

    def test_two_fallbacks_run_in_order(self) -> None:
        primary = _FlaggedReviewer("codex:sol", self.DRAFT, fail_times=99,
                                   exc_type=ProviderContentFlagged)
        cyber = _FlaggedReviewer("codex:sol+second", self.DRAFT, fail_times=99,
                                 exc_type=ProviderContentFlagged)
        glm = _FlaggedReviewer("zai:glm", self.DRAFT, fail_times=0)
        primary.fallbacks = (cyber, glm)
        with self.assertLogs("llm_review_api", level="WARNING"):
            out = review_with_turn_retries(primary, _ctx(), attempts=4)
        self.assertIs(out, self.DRAFT)
        self.assertEqual([1, 1, 1], [primary.calls, cyber.calls, glm.calls])


class RunTriageTests(unittest.TestCase):
    class _Triager(Reviewer):
        def __init__(self, result: dict[str, object] | None = None, *, fail: bool = False) -> None:
            self.name = "fake:triager"
            self.role = REVIEWER_ROLE
            self._result = result or {"route": "engage", "message": "", "reason": "ok"}
            self._fail = fail

        def run(self, ctx: ReviewContext) -> dict[str, object]:
            if self._fail:
                raise RuntimeError("simulated triage failure")
            return dict(self._result)

    def test_returns_validated_dict(self) -> None:
        result = review_pipeline.run_triage(
            self._Triager({"route": "skip", "message": "", "reason": "waiting"}),
            _ctx(),
        )
        self.assertEqual("skip", result["route"])

    def test_failure_returns_none(self) -> None:
        self.assertIsNone(review_pipeline.run_triage(self._Triager(fail=True), _ctx()))

    def test_a_triager_out_of_allowance_runs_on_its_next_account(self) -> None:
        triager = _HeldReviewer("codex:luna", 2000.0)
        triager.alternates = (self._Triager(),)
        with self.assertLogs("llm_review_api", level="WARNING"):
            self.assertEqual("engage", review_pipeline.run_triage(triager, _ctx())["route"])


class WrapperWorksetNoteTests(unittest.TestCase):
    """The wrapper records stage progress and outputs in the caller's file."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "pr-9.json"
        import json
        self.path.write_text(json.dumps({"title": "t", "author": "a"}),
                             encoding="utf-8")
        self.args = argparse.Namespace(workset_file=self.path)

    def _raw(self) -> dict:
        import json
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_stage_and_triage_result_recorded(self) -> None:
        pr_review_wrapper.workset_note_stage(self.args, "triage")
        pr_review_wrapper.workset_note(
            self.args, "triage", {"route": "engage", "reason": "r"})
        data = self._raw()
        self.assertEqual(data["stage"], "triage")
        self.assertEqual(data["triage"], {"route": "engage", "reason": "r"})
        self.assertEqual(data["title"], "t")  # ticket fields undisturbed

    def test_drafts_recorded(self) -> None:
        drafts = [Review(
            "moderate_issues", "d1",
            ({"label": "l", "op": "add", "reason": "", "post": False},),
            model="a",
        )]
        pr_review_wrapper.workset_note_drafts(self.args, drafts)
        data = self._raw()
        self.assertEqual(data["drafts"][0]["message"], "d1")
        self.assertEqual(data["drafts"][0]["model"], "a")
        self.assertEqual(data["drafts"][0]["label_changes"][0]["label"], "l")

    def test_failed_reviewers_land_on_the_ticket(self) -> None:
        pr_review_wrapper.workset_note_drafts(
            self.args, [], failed=["codex:gpt-5.6-sol: content flagged"])
        self.assertEqual(self._raw()["failed_reviewers"],
                         ["codex:gpt-5.6-sol: content flagged"])

    def test_a_rerun_without_failures_clears_the_earlier_ones(self) -> None:
        """Regression: PR #24773 on 2026-09-30 kept an interrupted run's
        failed agy reviewer next to the draft the rerun produced."""
        pr_review_wrapper.workset_note_drafts(
            self.args, [],
            failed=["agy:gemini-3.1-pro: agy ended with status 'SUCCESS'"])
        pr_review_wrapper.workset_note_drafts(
            self.args, [Review("approve", "d", (), model="agy:gemini-3.1-pro")])
        self.assertEqual([], self._raw()["failed_reviewers"])

    def test_notes_work_on_a_stateless_filedb_ticket(self) -> None:
        self.path.write_text('{"title": "t"}\n', encoding="utf-8")
        pr_review_wrapper.workset_note_stage(self.args, "review")
        self.assertEqual(self._raw()["stage"], "review")

    def test_a_stage_runs_once_its_model_holds_a_slot(self) -> None:
        import concurrency
        self.addCleanup(concurrency.configure, [])
        concurrency.configure([])
        pr_review_wrapper.workset_note_stage(self.args, "triage")
        self.assertIs(False, self._raw()["stage_running"])
        with concurrency.slot("prov"):
            self.assertIs(True, self._raw()["stage_running"])
        pr_review_wrapper.workset_note_stage(self.args, "vet")
        self.assertEqual(("vet", False),
                         (self._raw()["stage"], self._raw()["stage_running"]))

    def test_no_workset_file_is_a_noop(self) -> None:
        pr_review_wrapper.workset_note_stage(
            argparse.Namespace(workset_file=None), "triage")


if __name__ == "__main__":
    unittest.main()
