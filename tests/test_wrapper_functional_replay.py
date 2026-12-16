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

Replay the full wrapper flow with captured request/response pairs.

This test feeds saved stdin payloads into `pr_review_wrapper.main()`
while mocking external services, then verifies the final wrapper JSON output.
It is needed as a top-level regression check so changes in wiring, parsing, or
rendering do not silently break the end-to-end wrapper behavior.

The fixtures here are the wrapper's own debug-response JSON files (the same
format the wrapper writes to ``--debug-response-dir``). To add a new case,
pick a representative file from that directory and copy it into
``tests/fixtures/wrapper_functional_runs/<name>.json`` -- no separate
capture or build tool needed; the debug JSON already contains both
``wrapper_request`` (the stdin object) and ``response`` (the OpenAI
response), which is all this replay needs.
"""
import base64
import io
import json
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import openai  # noqa: F401
except ModuleNotFoundError:
    fake_openai = types.ModuleType("openai")

    class _FakeOpenAI:  # pragma: no cover - test shim
        pass

    class _FakeError(Exception):
        pass

    fake_openai.OpenAI = _FakeOpenAI
    fake_openai.RateLimitError = _FakeError
    fake_openai.AuthenticationError = _FakeError
    fake_openai.InternalServerError = _FakeError
    sys.modules["openai"] = fake_openai

try:
    import dotenv  # noqa: F401
except ModuleNotFoundError:
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.dotenv_values = lambda *_args, **_kwargs: {}
    sys.modules["dotenv"] = fake_dotenv

import pr_review_wrapper as wrapper
import openai_reviewer
import shell_tool
from llm_review_api import REPRO_REFUSE, QuotaExhausted, Review
from common import EXIT_REVIEW_HELD, EXIT_REVIEW_STOPPED_BY_HALT_FILE
from test_podman_host import ContainerStateHarness


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "wrapper_functional_runs"


class _FakeResponses:
    def __init__(self, response_payload: dict[str, object]) -> None:
        self._payload = response_payload
        self.last_kwargs: dict[str, object] | None = None

    def create(self, **kwargs: object) -> mock.Mock:
        self.last_kwargs = dict(kwargs)
        return mock.Mock(status=self._payload.get("status"), output_text=None,
                         model_dump=lambda: self._payload)


class _FakeOpenAIClient:
    def __init__(
        self,
        response_payload: dict[str, object],
        api_key: str,
        **extra_kwargs: object,
    ) -> None:
        # ``wrapper.main()`` passes ``timeout`` / ``max_retries`` on top of
        # ``api_key``; accept and ignore any other client-construction
        # kwargs so this mock stays compatible when the real constructor
        # signature evolves.
        self.response_payload = response_payload
        self.api_key = api_key
        self.client_kwargs = extra_kwargs
        self.responses = _FakeResponses(response_payload)


_module_patches = (
    mock.patch.object(wrapper, "stop_containers_and_responses_on_termination"),
    mock.patch.object(wrapper, "read_project_facts", return_value=""),
)


def setUpModule() -> None:
    for patch in _module_patches:
        patch.start()


def tearDownModule() -> None:
    for patch in _module_patches:
        patch.stop()


class WrapperFunctionalReplayTests(unittest.TestCase):
    def test_replays_fixture_through_main(self) -> None:
        fixture_paths = sorted(FIXTURE_DIR.glob("*.json"))
        self.assertTrue(fixture_paths, "no wrapper functional fixtures found")

        for fixture_path in fixture_paths:
            with self.subTest(fixture=fixture_path.name):
                fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
                request_obj = fixture["wrapper_request"]
                response_obj = fixture["response"]

                stdin_payload = json.dumps(request_obj, ensure_ascii=False)
                stdout_buffer = io.StringIO()

                fake_client_holder: dict[str, _FakeOpenAIClient] = {}

                def fake_openai_ctor(*, api_key: str, **extra_kwargs: object) -> _FakeOpenAIClient:
                    client = _FakeOpenAIClient(response_obj, api_key=api_key, **extra_kwargs)
                    fake_client_holder["client"] = client
                    return client

                with (
                    mock.patch.object(wrapper, "OpenAI", side_effect=fake_openai_ctor),
                    mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
                    mock.patch.object(wrapper, "upload_text_file", side_effect=["file-patch", "file-source"]),
                    mock.patch.object(wrapper, "delete_uploaded_file", return_value=None),
                    mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
                    mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
                    mock.patch.object(wrapper.sys, "argv", ["pr_review_wrapper.py", "--model", "openai:gpt-5.4", "--no-source-bundle"]),
                    mock.patch.object(wrapper.sys, "stdin", io.StringIO(stdin_payload)),
                    mock.patch.object(wrapper.sys, "stdout", stdout_buffer),
                ):
                    exit_code = wrapper.main()

                self.assertEqual(0, exit_code)
                self.assertIn("client", fake_client_holder)

                output_obj = json.loads(stdout_buffer.getvalue())
                self.assertIn("classification", output_obj)
                self.assertIn("message", output_obj)
                self.assertIsInstance(output_obj["message"], str)
                self.assertNotIn("\uE200", output_obj["message"])
                self.assertNotIn("\uE201", output_obj["message"])
                self.assertIn("Sources:", output_obj["message"])

    def test_api_key_env_reviewer_runs_on_its_own_account(self) -> None:
        fixture = json.loads(
            (FIXTURE_DIR / "sample_multi_source_filecite.json").read_text(encoding="utf-8"))
        clients: list[_FakeOpenAIClient] = []

        def fake_openai_ctor(*, api_key: str, **extra_kwargs: object) -> _FakeOpenAIClient:
            clients.append(_FakeOpenAIClient(fixture["response"], api_key=api_key, **extra_kwargs))
            return clients[-1]

        with (
            mock.patch.object(wrapper, "OpenAI", side_effect=fake_openai_ctor),
            mock.patch.object(wrapper, "load_api_key",
                              side_effect={"OPENAI_API_KEY_2": "second-key"}.get),
            mock.patch.object(wrapper, "upload_text_file", return_value="file-patch") as upload,
            mock.patch.object(wrapper, "delete_uploaded_file") as delete,
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.sys, "argv", [
                "pr_review_wrapper.py", "--no-source-bundle",
                "--model", "openai:gpt-5.4:api-key-env=OPENAI_API_KEY_2"]),
            mock.patch.object(wrapper.sys, "stdin",
                              io.StringIO(json.dumps(fixture["wrapper_request"]))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
        ):
            self.assertEqual(0, wrapper.main())

        second_account, = clients
        self.assertEqual("second-key", second_account.api_key)
        self.assertEqual(second_account, upload.call_args.args[0])
        self.assertEqual(
            {"type": "input_file", "file_id": "file-patch"},
            second_account.responses.last_kwargs["input"][1]["content"][1])
        delete.assert_called_once_with(second_account, "file-patch", verbose=False)


class _MainPassReached(Exception):
    """Sentinel: control reached the main reviewer responses.create call."""


def _run_wrapper_with_stubbed_triage(
    request_obj: dict,
    triage_result: dict,
    review_pr_stub: object = None,
    model_args: list[str] | None = None,
) -> tuple[int | None, str, bool]:
    """Run ``wrapper.main()`` with external services mocked and the triage
    stage stubbed to ``triage_result``.

    Returns ``(exit_code, stdout, main_pass_reached)``. ``main_pass_reached``
    is True iff control reached the main reviewer ``responses.create`` call
    (a sentinel is raised there), in which case ``exit_code`` is None.
    ``review_pr_stub``, when given, replaces ``wrapper.review_pr`` so the
    main pass completes with a canned ``Review`` instead of hitting the
    sentinel.
    """
    fixture = json.loads(
        (FIXTURE_DIR / "sample_multi_source_filecite.json").read_text(encoding="utf-8")
    )

    def fake_ctor(*, api_key: str, **extra: object) -> _FakeOpenAIClient:
        return _FakeOpenAIClient(fixture["response"], api_key=api_key, **extra)

    stdout_buffer = io.StringIO()
    main_pass_reached = False

    def sentinel_create(*_a: object, **_kw: object) -> object:
        nonlocal main_pass_reached
        main_pass_reached = True
        raise _MainPassReached()

    with (
        mock.patch.object(wrapper, "OpenAI", side_effect=fake_ctor),
        mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
        mock.patch.object(wrapper, "upload_text_file", side_effect=["file-patch", "file-source"]),
        mock.patch.object(wrapper, "delete_uploaded_file", return_value=None),
        mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
        mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
        mock.patch.object(wrapper, "run_triage", return_value=triage_result),
        mock.patch.object(wrapper, "review_pr", side_effect=review_pr_stub or wrapper.review_pr),
        # The main pass runs inside OpenAIReviewer, so the sentinel must
        # intercept openai_reviewer's namespace, not the wrapper's.
        mock.patch.object(openai_reviewer, "call_with_rate_limit_retry", side_effect=sentinel_create),
        mock.patch.object(
            wrapper.sys, "argv",
            ["pr_review_wrapper.py", *(model_args or ["--model", "openai:gpt-5.4"]),
             "--no-source-bundle", "--triage-model", "openai:gpt-x"],
        ),
        mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(request_obj))),
        mock.patch.object(wrapper.sys, "stdout", stdout_buffer),
    ):
        try:
            exit_code: int | None = wrapper.main()
        except _MainPassReached:
            exit_code = None
    return exit_code, stdout_buffer.getvalue(), main_pass_reached


def _fixture_request(**extra: object) -> dict:
    fixture = json.loads(
        (FIXTURE_DIR / "sample_multi_source_filecite.json").read_text(encoding="utf-8")
    )
    request_obj = dict(fixture["wrapper_request"])
    request_obj.update(extra)
    return request_obj


class TriageSkipOverrideTests(unittest.TestCase):
    """``ignore_triage_skip`` makes the wrapper run the main pass on skip.

    The flag is fairy's forced-review override crossing the
    process boundary. Triage is stubbed to vote ``skip``; the only
    difference between the two runs is the request flag, so this pins
    that the wrapper honors it rather than always short-circuiting on a
    skip verdict.
    """

    TRIAGE_SKIP = {
        "route": "skip",
        "reason": "already approved on this head",
        "label_changes": [],
    }

    def test_skip_honored_without_flag(self) -> None:
        exit_code, out, main_pass_reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(), self.TRIAGE_SKIP,
        )
        self.assertFalse(main_pass_reached)
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(out), {
            "classification": "skip",
            "message": "triager: already approved on this head"})

    def test_skip_overridden_with_flag(self) -> None:
        _exit_code, out, main_pass_reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(ignore_triage_skip=True), self.TRIAGE_SKIP,
        )
        self.assertTrue(main_pass_reached)
        self.assertEqual(out, "")


class MainPassSkipStageTests(unittest.TestCase):
    def test_only_a_skip_message_names_the_stage_that_chose_it(self) -> None:
        for classification, model_args, message in (
                ("skip", [], "reviewer: nothing new"),
                ("skip", ["--combine-model", "openai:gpt-5.4"], "combiner: nothing new"),
                ("moderate_issues", [], "nothing new")):
            with self.subTest(classification=classification, model_args=model_args):
                _exit_code, out, _reached = _run_wrapper_with_stubbed_triage(
                    _fixture_request(),
                    {"route": "engage", "reason": "worth a look", "label_changes": []},
                    review_pr_stub=lambda ctx, reviewers, combiner, **kw: Review(
                        classification, "nothing new", model="openai:gpt-5.4"),
                    model_args=["--model", "openai:gpt-5.4", *model_args],
                )
                self.assertEqual(json.loads(out)["message"], message)


class CiTriageEngageTests(unittest.TestCase):
    """Routing on a CI-red request (``ci_triage`` present).

    ``engage`` reaches the main reviewer pass even on red CI (the old code
    forced such requests to skip). ``reply_no_verdict`` still short-circuits,
    and ``force_engage`` (fairy's --force-engage) makes the
    wrapper run the full pass regardless of the triage route.
    """

    CI_TRIAGE = {"head_ref": "pr-head", "failures": ["Test / Fate"]}
    TRIAGE_ENGAGE = {"route": "engage", "reason": "worth a look", "label_changes": []}
    TRIAGE_REPLY = {
        "route": "reply_no_verdict",
        "reason": "tree is red",
        "message": "Heads-up: CI is red.",
        "label_changes": [],
    }

    def test_engage_on_red_ci_reaches_main_pass(self) -> None:
        _exit, out, reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(ci_triage=self.CI_TRIAGE), self.TRIAGE_ENGAGE,
        )
        self.assertTrue(reached)
        self.assertEqual(out, "")

    def test_reply_no_verdict_short_circuits_on_red_ci(self) -> None:
        exit_code, out, reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(ci_triage=self.CI_TRIAGE), self.TRIAGE_REPLY,
        )
        self.assertFalse(reached)
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(out)["classification"], "reply_no_verdict")

    def test_force_engage_overrides_reply_no_verdict_on_red_ci(self) -> None:
        _exit, out, reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(ci_triage=self.CI_TRIAGE, force_engage=True),
            self.TRIAGE_REPLY,
        )
        self.assertTrue(reached)
        self.assertEqual(out, "")


class EngageLabelOwnershipTests(unittest.TestCase):
    """On engage the final verdict author owns the labels: the wrapper
    emits the review's label_changes and discards the triage guesses."""

    TRIAGE_ENGAGE_WITH_LABELS = {
        "route": "engage",
        "reason": "worth a look",
        "label_changes": [
            {"label": "enhancement", "op": "add", "reason": "triage guess", "post": False},
        ],
    }

    def test_an_ensemble_held_off_by_quota_exits_with_the_due_time(self) -> None:
        def held(ctx: object, reviewers: list, combiner: object, **kw: object) -> Review:
            raise QuotaExhausted("all reviewers failed: codex:gpt: usage limit", 1791646674.0)

        exit_code, out, _reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(),
            {"route": "engage", "reason": "r", "label_changes": []},
            review_pr_stub=held)
        self.assertEqual(EXIT_REVIEW_HELD, exit_code)
        self.assertEqual({"error": "every account is held: "
                                   "all reviewers failed: codex:gpt: usage limit",
                          "due_at": 1791646674.0}, json.loads(out))

    def test_a_host_that_does_not_answer_holds_the_review(self) -> None:
        def unanswered(ctx: object, reviewers: list, combiner: object, **kw: object) -> Review:
            raise wrapper.podman_host.HostUnresponsive(
                "fairy@h did not answer within 60s: podman run")

        before = time.time()
        exit_code, out, _reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(),
            {"route": "engage", "reason": "r", "label_changes": []},
            review_pr_stub=unanswered)
        self.assertEqual(EXIT_REVIEW_HELD, exit_code)
        hold = json.loads(out)
        self.assertEqual("fairy@h did not answer within 60s: podman run", hold["error"])
        self.assertAlmostEqual(before + wrapper.UNRESPONSIVE_HOST_HOLD_S,
                               hold["due_at"], delta=30)

    def test_a_forge_that_does_not_answer_is_waited_for(self) -> None:
        unanswered = "git ls-remote fforge failed: fatal: unable to access"
        with mock.patch.object(wrapper, "read_project_facts", side_effect=[
                wrapper.RemoteUnresponsive(unanswered), ""]) as read_facts, \
                mock.patch.object(wrapper.llm_review_api.service_log, "FIRST_RETRY_S", 0):
            _exit_code, _out, main_pass_reached = _run_wrapper_with_stubbed_triage(
                _fixture_request(),
                {"route": "engage", "reason": "r", "label_changes": []})
        self.assertTrue(main_pass_reached)
        self.assertEqual(2, read_facts.call_count)

    def test_reviewer_labels_emitted_triage_labels_discarded(self) -> None:
        reviewer_labels = (
            {"label": "needs docs", "op": "add", "reason": "doc mismatch", "post": True},
        )
        seen: dict[str, object] = {}

        def stub(ctx: object, reviewers: list, combiner: object, **kw: object) -> Review:
            seen["reviewers"] = reviewers
            seen["combiner"] = combiner
            return Review(
                "minor_issues_approve", "docs drifted",
                label_changes=reviewer_labels, model="openai:x",
            )

        exit_code, out, _reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(triage_label_allowlist=["needs docs", "enhancement"]),
            self.TRIAGE_ENGAGE_WITH_LABELS,
            review_pr_stub=stub,
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(out)["label_changes"], list(reviewer_labels))
        # Single-reviewer run: the reviewer role itself owns label_changes.
        (reviewer,) = seen["reviewers"]
        self.assertIn("label_changes", reviewer.role.schema["schema"]["properties"])
        self.assertIsNone(seen["combiner"])

    def test_only_issue_verdicts_may_report_a_refused_reproduction(self) -> None:
        for task, classification, labels in (("pr", "approve", ["needs docs"]),
                                             ("issue", "reply", ["needs docs", REPRO_REFUSE])):
            with self.subTest(task=task):
                seen: dict[str, list] = {}

                def stub(ctx: object, reviewers: list, combiner: object, **kw: object) -> Review:
                    seen["reviewers"] = reviewers
                    return Review(classification, "m", model="openai:x")

                exit_code, _out, _reached = _run_wrapper_with_stubbed_triage(
                    _fixture_request(triage_label_allowlist=["needs docs"]),
                    self.TRIAGE_ENGAGE_WITH_LABELS, review_pr_stub=stub,
                    model_args=["--model", "openai:gpt-5.4", "--task", task])
                self.assertEqual(exit_code, 0)
                (reviewer,) = seen["reviewers"]
                self.assertEqual(reviewer.role.prompt_kwargs["allowed_labels"], labels)


class MainPassPromptWiringTests(unittest.TestCase):
    """Each --model / --extra-model prompt reaches that reviewer's RoleSpec.

    The same model under two prompts is the case the wiring exists for, so
    it is the one pinned here: nothing but the role tells the two apart.
    """

    def test_each_reviewer_runs_the_prompt_its_spec_named(self) -> None:
        seen: dict[str, object] = {}

        def stub(ctx: object, reviewers: list, combiner: object, **kw: object) -> Review:
            seen["roles"] = [r.role.name for r in reviewers]
            seen["names"] = [r.name for r in reviewers]
            seen["combiner_role"] = combiner.role.name
            return Review("skip", "", model="openai:gpt-5.4")

        exit_code, _out, _reached = _run_wrapper_with_stubbed_triage(
            _fixture_request(),
            {"route": "engage", "reason": "worth a look", "label_changes": []},
            review_pr_stub=stub,
            model_args=["--model", "code_review=openai:gpt-5.4",
                        "--extra-model", "design_review=openai:gpt-5.4",
                        "--combine-model", "openai:gpt-5.4"],
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(["code_review", "design_review"], seen["roles"])
        self.assertEqual(["openai:gpt-5.4", "openai:gpt-5.4"], seen["names"])
        self.assertEqual("combiner", seen["combiner_role"])


class UnattendedPostingBlockTests(unittest.TestCase):
    def test_limits_on_pull_requests_pushes_and_bundle_bytes(self) -> None:
        push = {"repo": "example", "branch": "b", "mode": "ff"}
        big = base64.b64encode(b"x" * (512 * 1024 + 1)).decode()
        for branches, blocked in (
                ([], None),
                ([dict(push, pr={"title": "t"})] * 1 + [push] * 4 + [dict(push, mode="delete")] * 5, None),
                ([dict(push, pr={"title": "t"})] * 2, "2 pull requests"),
                ([push] * 6, "6 pushed branches"),
                ([dict(push, bundle=big)], f"{512 * 1024 + 1} bytes of git bundles")):
            with self.subTest(branches=branches):
                reason = wrapper.unattended_posting_block(branches)
                if blocked is None:
                    self.assertIsNone(reason)
                else:
                    self.assertIn(blocked, reason)


class VetStageTests(unittest.TestCase):
    """The vet stage runs on a postable verdict after the main pass and
    records its result on the workset ticket, where the agent's vetted
    auto mode and the TUI read it."""

    def _run(self, review: Review | None, *extra_args: str,
             triage: dict | None = None) -> tuple[dict, list]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ticket = Path(tmp.name) / "pr-1.json"
        ticket.write_text("{}", encoding="utf-8")
        seen: list = []
        self.vet_tiers: list = []

        def fake_vet(vetter: object, ctx: object) -> dict:
            seen.append((vetter.name, vetter.role.name, vetter.role.user_texts(ctx)))
            self.vet_tiers.append(vetter.service_tier)
            return {"hold_for_human_inspection": False, "reason": "clean"}

        with mock.patch.object(wrapper, "vet_review", side_effect=fake_vet):
            exit_code, _out, _reached = _run_wrapper_with_stubbed_triage(
                _fixture_request(),
                triage or {"route": "engage", "reason": "r", "label_changes": []},
                review_pr_stub=lambda ctx, reviewers, combiner, **kw: review,
                model_args=["--model", "openai:gpt-5.4",
                            "--workset-file", str(ticket), *extra_args],
            )
        self.assertEqual(0, exit_code)
        return json.loads(ticket.read_text(encoding="utf-8")), seen

    def test_verdict_is_vetted_and_the_result_recorded(self) -> None:
        ticket, seen = self._run(
            Review("moderate_issues", "LLM-GPT-5.4: one issue", model="openai:gpt-5.4"),
            "--vet-model", "openai:gpt-x@low")
        self.assertEqual(ticket["stage"], "vet")
        self.assertEqual(ticket["vetting"],
                         {"hold_for_human_inspection": False, "reason": "clean"})
        [(name, role, texts)] = seen
        self.assertEqual("openai:gpt-x", name)
        self.assertEqual("vetter", role)
        self.assertIn("LLM-GPT-5.4: one issue", texts[-1])

    def test_vetter_takes_the_triage_service_tier(self) -> None:
        for extra, tier in (((), None), (("--triage-service-tier", "flex"), "flex")):
            with self.subTest(tier=tier):
                self._run(Review("moderate_issues", "LLM-GPT-5.4: one issue", model="openai:gpt-5.4"),
                          "--vet-model", "openai:gpt-x@low", *extra)
                self.assertEqual([tier], self.vet_tiers)

    def test_triage_verdict_that_posts_is_vetted(self) -> None:
        labels = [{"label": "needs docs", "op": "add", "reason": "r", "post": False}]
        for route, label_changes, message in (
                ("reply_no_verdict", labels, "see the docs"),
                ("skip", labels, "triager: r"),
                ("skip", [], None)):
            with self.subTest(route=route, label_changes=label_changes):
                ticket, seen = self._run(
                    None, "--vet-model", "openai:gpt-x@low",
                    triage={"route": route, "reason": "r", "message": "see the docs",
                            "label_changes": label_changes})
                if message is None:
                    self.assertEqual([], seen)
                    self.assertNotIn("vetting", ticket)
                    continue
                self.assertEqual(ticket["vetting"],
                                 {"hold_for_human_inspection": False, "reason": "clean"})
                [(_name, role, texts)] = seen
                self.assertEqual("vetter", role)
                self.assertIn(f"classification: {route}", texts[-1])
                self.assertIn("needs docs", texts[-1])
                self.assertIn(message, texts[-1])

    def test_more_than_one_opened_pull_request_holds_without_the_vetter(self) -> None:
        branches = tuple({"repo": "example", "branch": f"pr1-{i}", "mode": "push",
                          "pr": {"title": f"t{i}"}} for i in (1, 2))
        for extra in ((), ("--vet-model", "openai:gpt-x")):
            with self.subTest(extra=extra):
                ticket, seen = self._run(
                    Review("approve", "", branches=branches, model="openai:gpt-5.4"), *extra)
                self.assertEqual([], seen)
                self.assertIs(True, ticket["vetting"]["hold_for_human_inspection"])
                self.assertIn("2 pull requests", ticket["vetting"]["reason"])

    def test_a_closing_triage_reply_is_emitted_and_vetted(self) -> None:
        with mock.patch.object(wrapper, "emit_review_stdout",
                               wraps=wrapper.emit_review_stdout) as emit:
            ticket, seen = self._run(
                None, "--vet-model", "openai:gpt-x", "--task", "issue",
                triage={"route": "reply_no_verdict", "reason": "r", "message": "fixed by 1234abcd",
                        "close": True, "label_changes": []})
        self.assertIs(True, emit.call_args.kwargs["close"])
        [(_name, role, _texts)] = seen
        self.assertEqual("issue_vetter", role)
        self.assertEqual(ticket["vetting"],
                         {"hold_for_human_inspection": False, "reason": "clean"})

    def test_unconfigured_vetter_and_unpostable_skip_verdict_vet_nothing(self) -> None:
        for review, extra in (
                (Review("approve", "", model="openai:gpt-5.4"), ()),
                (Review("skip", "", model="openai:gpt-5.4"), ("--vet-model", "openai:gpt-x"))):
            with self.subTest(review=review, extra=extra):
                ticket, seen = self._run(review, *extra)
                self.assertEqual([], seen)
                self.assertNotIn("vetting", ticket)

    def test_stages_share_containers_only_when_asked_never_with_the_vetter(self) -> None:
        branches = ({"repo": "example", "branch": "pr1-1", "mode": "push"},)
        # opened container ids: 0 holds the --session-command transcript
        for shared, stage_ids, stopped_before_vet, vet_id in (
                (False, [1, 2], 1, 3), (True, [0, 0], 1, 1)):
            with self.subTest(shared=shared):
                handles = [mock.Mock(name=f"handle {i}") for i in range(4)]
                sessions = [mock.Mock(name=f"session {i}") for i in range(4)]
                seen: dict[str, object] = {}

                def fake_review_pr(ctx, reviewers, combiner, **kw):
                    seen["stages"] = [ctx.open_shell("x86_64")[0] for _ in range(2)]
                    return Review("approve", "", branches=branches, model="openai:gpt-5.4")

                def fake_vet(vetter, ctx):
                    seen["stopped_before_vet"] = [c.args[0] for c in stop.call_args_list]
                    seen["vetter"] = ctx.open_shell("x86_64")[0]
                    return {"hold_for_human_inspection": False, "reason": "clean"}

                with (
                    mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
                    mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
                    mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
                    mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
                    mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
                    mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
                    mock.patch.object(wrapper, "open_review_container_shell",
                                      side_effect=[(h, s, "") for h, s in zip(handles, sessions)]),
                    mock.patch.object(wrapper.branch_persist, "add_to_container_remote") as add_remote,
                    mock.patch.object(wrapper.podman_host, "stop_container") as stop,
                    mock.patch.object(wrapper.podman_host, "reap_orphaned_containers"),
                    mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
                    mock.patch.object(wrapper, "vet_review", side_effect=fake_vet),
                    mock.patch.object(
                        wrapper.sys, "argv",
                        ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                         "--vet-model", "anthropic:claude-opus-4",
                         "--podman", "--shell-host", "fairy@h", "--no-source-bundle",
                         *(["--shared-containers"] if shared else [])],
                    ),
                    mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(_fixture_request()))),
                    mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
                ):
                    self.assertEqual(0, wrapper.main())
                self.assertEqual([sessions[i] for i in stage_ids], seen["stages"])
                self.assertEqual(handles[:stopped_before_vet], seen["stopped_before_vet"])
                self.assertIs(sessions[vet_id], seen["vetter"])
                add_remote.assert_called_once_with(handles[vet_id], list(branches), {})


class UnavailableMachineTests(unittest.TestCase):
    def _review(self, down_at_start: set[str], down_at_open: set[str],
                fake_review_pr: object = None, *argv: str) -> tuple[int, str, mock.Mock]:
        """Run ``wrapper.main()`` with machines x86_64 and arm64, those
        named not answering at the start resp. when a container opens."""
        def image_tag_exists(image: str, *, host: object) -> bool:
            if host.ssh_dest in down_at_start:
                raise wrapper.podman_host.HostUnresponsive(f"ssh cannot reach {host.ssh_dest}")
            return True

        def open_container(spec, *a: object):
            if spec.label in down_at_open:
                raise wrapper.podman_host.HostUnresponsive(
                    f"{spec.host.ssh_dest} did not answer within 60s: podman run")
            return mock.Mock(), mock.Mock(name=f"session on {spec.label}"), ""

        stdout = io.StringIO()
        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists",
                              side_effect=image_tag_exists),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              side_effect=open_container) as open_shell,
            mock.patch.object(wrapper.podman_host, "stop_container"),
            mock.patch.object(wrapper.podman_host, "reap_orphaned_containers"),
            mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                 "--podman", "--shell-host", "x86_64=fairy@h1",
                 "--shell-host", "arm64=fairy@h2", "--no-source-bundle", *argv],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(_fixture_request()))),
            mock.patch.object(wrapper.sys, "stdout", stdout),
        ):
            return wrapper.main(), stdout.getvalue(), open_shell

    def test_the_review_runs_on_the_machines_that_answer(self) -> None:
        for down_at_start, down_at_open in (({"fairy@h1"}, set()), (set(), {"x86_64"})):
            with self.subTest(down_at_start=down_at_start, down_at_open=down_at_open):
                seen: dict[str, object] = {}

                def fake_review_pr(ctx, reviewers, combiner, **kw):
                    seen["machines"] = [(m.label, m.available) for m in ctx.machines]
                    for _ in range(2):
                        seen["x86_64"] = shell_tool.exec_machine_call(
                            {}, ["arm64", "x86_64"], ctx.open_shell,
                            {"command": "true", "machine": "x86_64"}, max_timeout_s=1)
                    seen["arm64"] = ctx.open_shell("arm64")[0]
                    return Review("approve", "", model="anthropic:claude-opus-4")

                exit_code, _out, open_shell = self._review(
                    down_at_start, down_at_open, fake_review_pr)
                self.assertEqual(0, exit_code)
                self.assertEqual([("arm64", True), ("x86_64", False)], seen["machines"])
                self.assertEqual(
                    {"error": "machine x86_64 is unavailable; available: arm64"},
                    seen["x86_64"])
                self.assertIn("session on arm64", repr(seen["arm64"]))
                self.assertEqual(
                    ["x86_64"] * bool(down_at_open) + ["arm64", "arm64"],
                    [c.args[0].label for c in open_shell.call_args_list])

    def test_the_review_waits_while_no_machine_answers(self) -> None:
        """Whichever machine answers again, to the image check first
        and to the container start after it, is the one the review
        goes on with."""
        for back, host in (("x86_64", "fairy@h1"), ("arm64", "fairy@h2")):
            with self.subTest(back=back):
                down_at_start = {"fairy@h1", "fairy@h2"}
                down_at_open = {"x86_64", "arm64"}
                waits = []

                def one_answers(cause: Exception, failures: int, sleep: object) -> None:
                    self.assertLess(failures, 5)
                    waits.append(str(cause))
                    (down_at_start.discard(host) if len(waits) == 1
                     else down_at_open.discard(back))

                with mock.patch.object(wrapper.llm_review_api, "await_service", one_answers):
                    exit_code, _out, open_shell = self._review(
                        down_at_start, down_at_open, lambda ctx, reviewers, combiner, **kw:
                        Review("approve", "", model="anthropic:claude-opus-4"))
                self.assertEqual(0, exit_code)
                self.assertEqual(2, len(waits))
                self.assertRegex(waits[0], "^no machine answers: ")
                self.assertEqual([back, back],
                                 [c.args[0].label for c in open_shell.call_args_list])

    def test_a_waiting_review_keeps_its_work_file_fresh(self) -> None:
        down_at_start = {"fairy@h1", "fairy@h2"}
        ticket = Path(self.enterContext(tempfile.TemporaryDirectory()), "pr-1.json")
        ticket.write_text("{}", encoding="utf-8")

        def machines_answer(cause: Exception, failures: int, sleep) -> None:
            sleep(0)
            down_at_start.clear()

        with mock.patch.object(wrapper.llm_review_api, "await_service", machines_answer), \
                mock.patch.object(wrapper.os, "utime") as touch:
            self._review(down_at_start, set(), lambda ctx, reviewers, combiner, **kw: Review(
                "approve", "", model="anthropic:claude-opus-4"), "--workset-file", str(ticket))
        self.assertEqual(ticket, Path(touch.call_args.args[0]))

    def test_a_cancel_ends_the_wait_for_a_machine(self) -> None:
        with mock.patch.object(wrapper.shell_tool, "abort_if_cancelled",
                               side_effect=SystemExit(6)) as cancel, \
                mock.patch.object(wrapper.llm_review_api.service_log, "FIRST_RETRY_S", 1), \
                self.assertRaises(SystemExit):
            self._review({"fairy@h1", "fairy@h2"}, set())
        cancel.assert_called()


class PodmanCleanupOnEarlyFailureTests(ContainerStateHarness, unittest.TestCase):
    """Regression: a wrapper failure after the eager container open but
    before the review (here: build_source_bundle rejecting a request
    without pull_request.head_sha, observed 2026-07-14 on a smoke run)
    used to skip the finally and leak the container on the podman host."""

    def test_container_released_when_bundle_build_fails(self) -> None:
        request_obj = _fixture_request()
        request_obj["pull_request"] = dict(request_obj["pull_request"])
        request_obj["pull_request"].pop("head_sha", None)

        handle = mock.Mock(name="handle")
        session = mock.Mock(name="session")
        stopped: list[object] = []

        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              return_value=(handle, session, "")),
            mock.patch.object(wrapper.podman_host, "stop_container", stopped.append),
            mock.patch.object(wrapper.podman_host, "reap_orphaned_containers") as reap,
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "openai:gpt-5.4",
                 "--podman", "--shell-host", "fairy@h"],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(request_obj))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "head_sha"):
                wrapper.main()

        session.close.assert_called_once_with()
        self.assertEqual([handle], stopped)
        reap.assert_called_once_with(wrapper.podman_host.RemoteHost("fairy@h"))

    @staticmethod
    def _open_review(spec, repo_specs, args, session_commands=()):
        handle = wrapper.podman_host.start_ephemeral_container(
            image="i", host=spec.host)
        return handle, mock.Mock(name="session"), ""

    def test_halt_file_pauses_every_container_of_the_run(self) -> None:
        request_obj = _fixture_request()
        halt_file = tempfile.NamedTemporaryFile()
        self.addCleanup(halt_file.close)
        podman_calls = self.record_podman()

        def fake_review_pr(ctx, reviewers, combiner, **kw):
            ctx.open_shell("x86_64")
            raise wrapper.podman_host.ContainerShellError(
                "container shell channel closed (eof)")

        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              side_effect=self._open_review),
            mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
            mock.patch.object(wrapper, "stop_containers_and_responses_on_termination") as watch,
            mock.patch.object(wrapper.shell_tool, "HALT_FILE", None),
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                 "--podman", "--shell-host", "fairy@h", "--no-source-bundle",
                 "--halt-file", halt_file.name],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(request_obj))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as caught:
                wrapper.main()

        self.assertEqual(EXIT_REVIEW_STOPPED_BY_HALT_FILE, caught.exception.code)
        watch.assert_called_once_with()
        self.assertEqual([("rm", "-f", "cid1"), ("pause", "cid2")],
                         [call for call in podman_calls if call[0] != "run"])

    def test_container_closed_by_its_stage_is_removed_once(self) -> None:
        podman_calls = self.record_podman()
        removed_during_review: list[tuple[str, ...]] = []

        def fake_review_pr(ctx, reviewers, combiner, **kw):
            session, _ = ctx.open_shell("x86_64")
            ctx.close_shells([session])
            removed_during_review.extend(c for c in podman_calls if c[0] == "rm")
            return wrapper.llm_review_api.Review(
                classification="approve", message="")

        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              side_effect=self._open_review),
            mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                 "--podman", "--shell-host", "fairy@h", "--no-source-bundle"],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(_fixture_request()))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
        ):
            self.assertEqual(0, wrapper.main())

        self.assertEqual([("rm", "-f", "cid1"), ("rm", "-f", "cid2")], removed_during_review)
        self.assertEqual(removed_during_review,
                         [call for call in podman_calls if call[0] == "rm"])

    def test_a_failed_stop_keeps_the_review_and_is_retried_at_the_end(self) -> None:
        handles = [mock.Mock(container_id=f"{use}-cid") for use in ("first", "stage")]
        sessions = [mock.Mock(name=f"{use} session") for use in ("first", "stage")]
        stopped: list[mock.Mock] = []

        def stop_container(handle):
            stopped.append(handle)
            if handle is handles[1] and stopped.count(handle) == 1:
                raise subprocess.TimeoutExpired("podman rm", 60.0)

        def fake_review_pr(ctx, reviewers, combiner, **kw):
            session, _ = ctx.open_shell("x86_64")
            ctx.close_shells([session])
            return wrapper.llm_review_api.Review(
                classification="approve", message="")

        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              side_effect=[(h, s, "") for h, s in zip(handles, sessions)]),
            mock.patch.object(wrapper.podman_host, "stop_container", side_effect=stop_container),
            mock.patch.object(wrapper.podman_host, "reap_orphaned_containers"),
            mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                 "--podman", "--shell-host", "fairy@h", "--no-source-bundle"],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(_fixture_request()))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()),
        ):
            self.assertEqual(0, wrapper.main())

        self.assertEqual(1, stopped.count(handles[0]))
        self.assertEqual(2, stopped.count(handles[1]))

    def test_poisoned_container_paused_at_once_not_removed(self) -> None:
        request_obj = _fixture_request()
        podman_calls = self.record_podman()
        paused_during_review: list[tuple[str, ...]] = []
        halted: list[bool] = []

        def fake_review_pr(ctx, reviewers, combiner, **kw):
            session, _ = ctx.open_shell("x86_64")   # opens+registers one
            ctx.report_poisoned(session)            # flag it suspect
            paused_during_review.extend(c for c in podman_calls if c[0] == "pause")
            halted.append(wrapper.shell_tool.halted())
            return wrapper.llm_review_api.Review(
                classification="approve", message="")

        with (
            mock.patch.object(wrapper, "OpenAI", return_value=mock.Mock()),
            mock.patch.object(wrapper, "load_api_key", return_value="test-key"),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper.podman_host, "image_tag_exists", return_value=True),
            mock.patch.object(wrapper.podman_repos, "build_repo_specs", return_value=[]),
            mock.patch.object(wrapper, "open_review_container_shell",
                              side_effect=self._open_review),
            mock.patch.object(wrapper, "review_pr", side_effect=fake_review_pr),
            # process-global, so restore it rather than halt the whole run
            mock.patch.object(wrapper.shell_tool, "_halted", False),
            mock.patch.object(
                wrapper.sys, "argv",
                # anthropic: keeps the OpenAI patch-upload path out of the way
                ["pr_review_wrapper.py", "--model", "anthropic:claude-opus-4",
                 "--podman", "--shell-host", "fairy@h", "--no-source-bundle"],
            ),
            mock.patch.object(wrapper.sys, "stdin", io.StringIO(json.dumps(request_obj))),
            mock.patch.object(wrapper.sys, "stdout", io.StringIO()) as stdout,
        ):
            rc = wrapper.main()

        self.assertEqual([("pause", "cid2")], paused_during_review)
        self.assertEqual([("rm", "-f", "cid1"), ("pause", "cid2")],
                         [call for call in podman_calls if call[0] != "run"])
        # The draft came back clean, but a suspect container taints it:
        # halt without posting instead of handing fairy a verdict.
        self.assertEqual(wrapper.EXIT_REVIEW_HALTED, rc)
        self.assertEqual("", stdout.getvalue())
        self.assertEqual([True], halted)  # siblings stop at their next shell call


class CodexOnlyNoOpenAIKeyTests(unittest.TestCase):
    """A codex:- (or anthropic:-) only run must not require OPENAI_API_KEY.

    Regression: main() built the OpenAI client unconditionally and exited
    if the key was missing, coupling a codex run to an unrelated OpenAI
    API key. With no openai: model and no OpenAI-hosted subsystem, the key
    is never loaded and the client is never built.
    """

    def test_codex_only_run_skips_openai_key_and_client(self) -> None:
        openai_ctor = mock.Mock(name="OpenAI")
        load_key = mock.Mock(name="load_api_key", return_value=None)
        upload = mock.Mock(name="upload_text_file")

        def stub_review(_ctx: object, _reviewers: list, _combiner: object,
                        **_kw: object) -> Review:
            return Review("approve", "looks good", model="codex:gpt-5")

        stdout = io.StringIO()
        with (
            mock.patch.object(wrapper, "OpenAI", openai_ctor),
            mock.patch.object(wrapper, "load_api_key", load_key),
            mock.patch.object(wrapper, "upload_text_file", upload),
            mock.patch.object(wrapper, "find_repo_root", return_value=Path.cwd()),
            mock.patch.object(wrapper, "get_all_repo_roots", return_value=[Path.cwd()]),
            mock.patch.object(wrapper, "review_pr", side_effect=stub_review),
            mock.patch.object(wrapper.podman_host, "reap_orphaned_containers") as reap,
            mock.patch.object(
                wrapper.sys, "argv",
                ["pr_review_wrapper.py", "--model", "codex:gpt-5",
                 "--codex-host", "fairy@codexbox", "--no-source-bundle"],
            ),
            mock.patch.object(wrapper.sys, "stdin",
                              io.StringIO(json.dumps(_fixture_request()))),
            mock.patch.object(wrapper.sys, "stdout", stdout),
        ):
            exit_code = wrapper.main()

        self.assertEqual(0, exit_code)
        self.assertEqual(json.loads(stdout.getvalue())["classification"], "approve")
        load_key.assert_not_called()
        openai_ctor.assert_not_called()
        upload.assert_not_called()
        reap.assert_called_once_with(wrapper.podman_host.RemoteHost("fairy@codexbox"))


class CodexHostValidationTests(unittest.TestCase):
    """A codex: spec in any slot requires --codex-host, and it is checked
    at parse time so a misconfiguration fails before any billing."""

    def _parse(self, argv):
        with mock.patch.object(wrapper.sys, "argv",
                               ["pr_review_wrapper.py", *argv]):
            return wrapper.parse_args()

    def test_codex_model_without_host_errors(self) -> None:
        with self.assertRaises(SystemExit):
            self._parse(["--model", "codex:gpt-5.6-sol"])

    def test_codex_in_allowlist_without_host_errors(self) -> None:
        # The triager could pick this codex model, so it needs a host too.
        with self.assertRaises(SystemExit):
            self._parse(["--model", "openai:gpt-5.4",
                         "--triage-model", "openai:gpt-5.4-mini",
                         "--allowed-model", "codex:gpt-5.6-sol"])

    def test_codex_model_with_host_parses(self) -> None:
        args = self._parse(["--model", "codex:gpt-5.6-sol",
                            "--codex-host", "fairy@codexbox"])
        self.assertEqual("codex:gpt-5.6-sol", args.model)
        self.assertTrue(args.codex_host)

    def test_non_codex_run_needs_no_codex_host(self) -> None:
        args = self._parse(["--model", "openai:gpt-5.4"])
        self.assertEqual([], args.codex_host)

    def test_codex_run_tightens_inline_byte_caps(self) -> None:
        args = self._parse(["--model", "codex:gpt-5.6-terra",
                            "--codex-host", "fairy@codexbox"])
        self.assertEqual(wrapper.CLI_BACKENDS["codex"].max_patch_bytes, args.max_patch_bytes)
        self.assertEqual(wrapper.CLI_BACKENDS["codex"].max_bundle_bytes, args.max_bundle_bytes)
        # 1,048,576 input chars per turn was observed rejected; leave
        # >= 200 KB for the developer prompt + PR discussion + overhead.
        self.assertLessEqual(
            args.max_patch_bytes + args.max_bundle_bytes, 1_048_576 - 200_000)

    def test_agy_run_tightens_its_own_byte_caps(self) -> None:
        args = self._parse(["--model", "agy:gemini-3.1-pro@high",
                            "--agy-host", "fairy@agybox"])
        self.assertEqual(wrapper.CLI_BACKENDS["agy"].max_patch_bytes, args.max_patch_bytes)
        self.assertEqual(wrapper.CLI_BACKENDS["agy"].max_bundle_bytes, args.max_bundle_bytes)

    def test_grok_run_tightens_its_own_byte_caps(self) -> None:
        args = self._parse(["--model", "grok:grok-4.7@high",
                            "--grok-host", "fairy@grokbox"])
        self.assertEqual(wrapper.CLI_BACKENDS["grok"].max_patch_bytes, args.max_patch_bytes)
        self.assertEqual(wrapper.CLI_BACKENDS["grok"].max_bundle_bytes, args.max_bundle_bytes)

    def test_codex_caps_only_shrink_never_grow(self) -> None:
        args = self._parse(["--model", "codex:gpt-5.6-terra",
                            "--codex-host", "fairy@codexbox",
                            "--max-patch-bytes", "50000"])
        self.assertEqual(50000, args.max_patch_bytes)

    def test_non_codex_run_keeps_default_byte_caps(self) -> None:
        args = self._parse(["--model", "openai:gpt-5.4"])
        self.assertEqual(wrapper.DEFAULT_MAX_PATCH_BYTES, args.max_patch_bytes)
        self.assertEqual(wrapper.DEFAULT_MAX_BUNDLE_BYTES, args.max_bundle_bytes)


if __name__ == "__main__":
    unittest.main()
