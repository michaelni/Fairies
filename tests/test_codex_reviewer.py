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

CodexReviewer: command construction, event parsing, run() behavior."""

import argparse
import contextlib
import dataclasses
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import calendar
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import account_log
import cli_reviewer
import codex_reviewer
import llm_prompt
import llm_review_api
import prompt_cut_replay
import concurrency
import podman_host
import pr_review_wrapper as wrapper
import review_pipeline
from test_cli_container import MACHINES, ROLE, FakeCliContainer, make_ctx
from test_account_log import isolate
from cli_reviewer import CliAuthFailed
from codex_reviewer import (
    CodexReviewer,
    CodexTurnFailed,
    build_codex_exec_command,
    resolve_web_search,
    summarize_codex_events,
)
from llm_prompt import REVIEWER_ROLE
from llm_review_api import (BadModelOutput, BranchCollectionFailed, LoginFailed,
                            ProviderContentFlagged, QuotaExhausted)

CODEX_HOST = podman_host.parse_shell_host("fairy@codexbox")


_CATALOG_JSON = json.dumps({"models": [{"slug": "gpt-5.6-sol"}]})


def _codex_home_with_auth(**files) -> str:
    """A temp CODEX_HOME containing auth.json (+ optional extra files)."""
    home = tempfile.mkdtemp(prefix="codex-home-")
    Path(home, "auth.json").write_text('{"tokens": {}}', encoding="utf-8")
    for name, content in files.items():
        Path(home, name).write_text(content, encoding="utf-8")
    return home


def _codex_home_ready(**files) -> str:
    """A CODEX_HOME a pass can run from: auth.json plus a models_cache.json
    carrying the test model."""
    return _codex_home_with_auth(
        **{"models_cache.json": _CATALOG_JSON, **files})


class BuildCommandTests(unittest.TestCase):
    def _cmd(self, **kwargs):
        defaults = dict(
            codex_bin="codex", model="gpt-5.6-sol", effort="xhigh",
            scratch_dir="/tmp/s", schema_path="/tmp/s/schema.json",
            last_message_path="/tmp/s/last.json",
            bridge_args=["/run/fairy/mcp_shell_bridge.py",
                         "--socket", "/run/fairy/shell.sock",
                         "--machine", "x86_64", "--machine", "arm64"],
        )
        defaults.update(kwargs)
        return build_codex_exec_command(**defaults)

    def test_zero_local_execution_flag_set(self) -> None:
        cmd = self._cmd()
        joined = " ".join(cmd)
        self.assertIn("features.shell_tool=false", cmd)
        self.assertIn("--sandbox danger-full-access", joined)
        self.assertIn("features.shell_tool=false", cmd)
        self.assertIn("features.unified_exec=false", cmd)
        self.assertIn("features.apps=false", cmd)
        self.assertIn("analytics.enabled=false", cmd)
        self.assertIn('web_search="cached"', cmd)
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", cmd)
        self.assertNotIn("--yolo", cmd)

    def test_web_search_mode_is_emitted(self) -> None:
        self.assertIn('web_search="live"',
                      self._cmd(web_search="live"))
        self.assertIn('web_search="disabled"',
                      self._cmd(web_search="disabled"))

    def test_verbosity_and_reasoning_summary_emitted(self) -> None:
        cmd = self._cmd(verbosity="high", reasoning_summary="detailed")
        self.assertIn('model_verbosity="high"', cmd)
        self.assertIn('model_reasoning_summary="detailed"', cmd)
        bare = self._cmd()
        self.assertFalse(any("model_verbosity" in c for c in bare))
        self.assertFalse(any("model_reasoning_summary" in c for c in bare))

    def test_prompt_comes_from_stdin(self) -> None:
        self.assertEqual("-", self._cmd()[-1])

    def test_mcp_shell_config_present_with_socket(self) -> None:
        cmd = self._cmd()
        joined = " ".join(cmd)
        self.assertIn('mcp_servers.shell.default_tools_approval_mode="approve"', cmd)
        self.assertIn("mcp_servers.shell.command=", joined)
        args_value = next(
            c for c in cmd if c.startswith("mcp_servers.shell.args="))
        bridge_args = json.loads(args_value.partition("=")[2])
        self.assertIn("--socket", bridge_args)
        self.assertEqual(
            ["x86_64", "arm64"],
            [bridge_args[i + 1] for i, a in enumerate(bridge_args)
             if a == "--machine"],
        )

    def test_no_mcp_config_without_bridge(self) -> None:
        cmd = self._cmd(bridge_args=None)
        self.assertFalse(any("mcp_servers" in c for c in cmd))

    def test_effort_flag_only_when_set(self) -> None:
        self.assertIn('model_reasoning_effort="xhigh"', self._cmd())
        self.assertFalse(any(
            "model_reasoning_effort" in c for c in self._cmd(effort=None)))

    def test_unified_exec_pinned_off(self) -> None:
        self.assertIn("features.unified_exec=false", self._cmd())

    def test_catalog_override_flag_only_when_path_given(self) -> None:
        self.assertNotIn("model_catalog_json", " ".join(self._cmd()))
        cmd = self._cmd(catalog_override_path="/tmp/s/hardened_catalog.json")
        self.assertIn("model_catalog_json=/tmp/s/hardened_catalog.json", cmd)

    def test_daybreak_flag_only_when_requested(self) -> None:
        self.assertNotIn("daybreak=true", self._cmd())
        self.assertIn("daybreak=true", self._cmd(daybreak=True))


class WebSearchModeTests(unittest.TestCase):
    def test_resolve_maps_flag_to_mode(self) -> None:
        self.assertEqual("disabled", resolve_web_search("off"))
        self.assertEqual("live", resolve_web_search("live"))
        self.assertEqual("cached", resolve_web_search("cached"))

    def test_invalid_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CodexReviewer("m", name="codex:m", role=ROLE, hosts=[CODEX_HOST],
                          web_search="sometimes")

    def _prompt_features(self, web_search):
        reviewer = CodexReviewer("m", name="codex:m", role=ROLE,
                                 hosts=[CODEX_HOST], web_search=web_search)
        with mock.patch.object(cli_reviewer, "generate_llm_prompt",
                               return_value="DEV") as gen:
            reviewer._build_prompt(make_ctx(), False)
        return gen.call_args.kwargs["features"]

    def test_web_search_feature_tracks_mode(self) -> None:
        self.assertNotIn("web_search", self._prompt_features("disabled"))
        self.assertIn("web_search", self._prompt_features("live"))
        self.assertIn("web_search", self._prompt_features("cached"))


class EventParsingTests(unittest.TestCase):
    def test_usage_and_errors_extracted(self) -> None:
        jsonl = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            "codex banner line",
            json.dumps({"type": "turn.completed",
                        "usage": {"input_tokens": 100, "output_tokens": 7}}),
            json.dumps({"type": "turn.failed",
                        "error": {"message": "boom"}}),
        ])
        usage, error_text = summarize_codex_events(jsonl)
        self.assertEqual({"input_tokens": 100, "output_tokens": 7}, usage)
        self.assertIn("boom", error_text)

    def test_tolerates_unknown_shapes(self) -> None:
        usage, error_text = summarize_codex_events("[1,2]\n{}\nnot json\n")
        self.assertEqual({}, usage)
        self.assertEqual("", error_text)


_USAGE_LIMIT_EVENT = (
    '{"thread_id": "00000000-0000-0000-0000-000000000001", "type": "thread.started"}\n'
    '{"type": "turn.started"}\n'
    '{"message": "You\'ve hit your usage limit. Visit https://chatgpt.com/codex/settings/usage '
    'to purchase more credits or try again at Aug 8th, 2099 3:34 AM.", "type": "error"}\n'
    '{"error": {"message": "You\'ve hit your usage limit. Visit https://chatgpt.com/codex/settings/usage '
    'to purchase more credits or try again at Aug 8th, 2099 3:34 AM."}, "type": "turn.failed"}\n'
)


_CODEX_0_157_SESSION_TOKEN_COUNT = (
    '{"timestamp":"2026-10-22T00:00:00.000Z","ordinal":15,"type":"event_msg","payload":'
    '{"type":"token_count","info":{"total_token_usage":{"input_tokens":20467,'
    '"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":662,'
    '"reasoning_output_tokens":399,"total_tokens":21129},"last_token_usage":'
    '{"input_tokens":20467,"cached_input_tokens":0,"cache_write_input_tokens":0,'
    '"output_tokens":662,"reasoning_output_tokens":399,"total_tokens":21129},'
    '"model_context_window":258400},"rate_limits":{"limit_id":"codex","limit_name":null,'
    '"primary":{"used_percent":52.0,"window_minutes":10080,"resets_at":4102444800},'
    '"secondary":null,"credits":{"has_credits":true,"unlimited":false,"balance":"0"},'
    '"individual_limit":null,"spend_control_reached":null,"plan_type":"pro",'
    '"rate_limit_reached_type":null}}}\n'
)


class CodexReviewerRunTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate(self)

    def _reviewer(self, *, codex_home=None, **kw):
        return CodexReviewer(
            "gpt-5.6-sol", name="codex:gpt-5.6-sol", role=ROLE,
            hosts=[CODEX_HOST],
            home=codex_home or _codex_home_ready(), **kw)

    def _run(self, *, jsonl="", stderr="", returncode=0,
             last_message='{"classification": "approve", "message": "ok"}',
             ctx=None, on_run=None, reviewer=None, refreshed_auth=None,
             channel_lost=False, token_count=_CODEX_0_157_SESSION_TOKEN_COUNT):
        reviewer = reviewer or self._reviewer()
        proc = subprocess.CompletedProcess(
            [], returncode, stdout=jsonl, stderr=stderr)
        self.container = FakeCliContainer(
            proc, last_message, on_run=on_run, refreshed_auth=refreshed_auth,
            last_line=token_count)
        with mock.patch.object(cli_reviewer, "CliContainer",
                               return_value=self.container), \
                mock.patch.object(cli_reviewer, "CliShellRelay") as relay:
            relay.return_value.start.return_value = relay.return_value
            relay.return_value.opened_sessions.return_value = \
                getattr(self, "_relay_sessions", [])
            if channel_lost:
                relay.return_value.raise_if_channel_lost.side_effect = \
                    podman_host.ContainerInfraError("shell relay channel closed")
            return reviewer.run(ctx or make_ctx())

    def test_validated_result_from_last_message(self) -> None:
        result = self._run()
        self.assertEqual("approve", result["classification"])
        self.assertIn("the patch", self.container.input_text)
        self.assertIn("Review the following PR.", self.container.input_text)

    def test_a_discussion_above_the_prompt_limit_is_cut_to_it(self) -> None:
        ctx = make_ctx(request={"pull_request": {"number": 7},
                                "discussion": [{"body": "comment " * 200_000}]})
        self._run(ctx=ctx, reviewer=CodexReviewer(
            "gpt-5.6-sol", name="codex:gpt-5.6-sol", hosts=[CODEX_HOST],
            home=_codex_home_ready(),
            role=dataclasses.replace(REVIEWER_ROLE, validate=dict)))
        prompt_bytes = len(self.container.input_text.encode())
        self.assertLessEqual(prompt_bytes, CodexReviewer.max_prompt_bytes)
        self.assertGreater(prompt_bytes, CodexReviewer.max_prompt_bytes - 100)
        self.assertIn("the patch", self.container.input_text)

    def test_the_replay_of_a_stored_prompt_is_the_prompt_a_limited_reviewer_sends(self) -> None:
        request = {
            "pull_request": {"number": 7},
            "discussion": [
                {"kind": "comment", "body": "old " * 5000},
                {"kind": "mentioned_in_comment",
                 "body": "elsewhere " * 3000 + "as in #7 " + "later " * 2000},
                {"kind": "comment", "body": "newest comment"}],
            "ci_triage": {"failure_contexts": [{"log_tail": "log " * 5000}]},
            "patch": "+patch ä\n" * 4000}
        notes = ["stopped before g.c: source bundle size limit reached"]
        for source_notes, last in ((notes, "===== NOTES =====\n" + notes[0] + "\n"), ([], "")):
            ctx = make_ctx(
                request=request, patch_text=wrapper.build_patch_bundle(request["patch"], 30_001)[0],
                patch_truncated=True, source_files=["f.c"], source_notes=source_notes,
                source_bundle="Repository: r\nChanged files: 1\n\n===== BEGIN FILE: f.c =====\n"
                + "source\n\n\n" * 5000 + "===== END FILE: f.c =====\n\n" + last)
            reviewer = CodexReviewer(
                "gpt-5.6-sol", name="codex:gpt-5.6-sol", hosts=[CODEX_HOST],
                home=_codex_home_ready(), role=dataclasses.replace(REVIEWER_ROLE, validate=dict))
            with mock.patch.object(llm_prompt, "REFERENCED_TEXT_MAX_BYTES", sys.maxsize):
                stored = reviewer._build_prompt(ctx, True)
            for cut_bytes in (-1, 1000, 60_000, 150_000, len(stored.encode()) - 3000):
                with self.subTest(source_notes=source_notes, cut_bytes=cut_bytes):
                    limit = len(stored.encode()) - cut_bytes
                    with mock.patch.object(CodexReviewer, "max_prompt_bytes", limit):
                        self._run(ctx=ctx, reviewer=reviewer)
                    replayed, sizes = prompt_cut_replay.replay(stored, request, limit)
                    self.assertEqual(self.container.input_text, replayed)
                    self.assertEqual(f"{len(stored.encode())}>{len(replayed.encode())}", sizes[0])

    # a production codex run with a dummy thread_id
    _REAL_EVENTS = (
        '{"type":"thread.started","thread_id":"00000000-0000-0000-0000-000000000001"}\n'
        '{"type":"turn.started"}\n'
        '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"{\\"route\\":\\"engage\\",\\"message\\":\\"\\",\\"reason\\":\\"The author pushed substantial force-pushed revisions after our May 3 review and stated that the previously identified issues were addressed; a fresh full review is warranted.\\",\\"prompt_injection\\":false,\\"requested_models\\":[],\\"requested_effort\\":null,\\"label_changes\\":[]}"}}\n'
        '{"type":"turn.completed","usage":{"input_tokens":99767,"cached_input_tokens":0,"output_tokens":186,"reasoning_output_tokens":113}}\n'
    )
    _REAL_STDERR = (
        "2026-07-18T19:42:29.206563Z ERROR rmcp::transport::worker: worker "
        "quit with fatal: Transport channel closed, when "
        "Client(HttpRequest(HttpRequest(\"http/request failed: error sending "
        "request for url (https://host/backend-api/ps/mcp)\")))\n"
    )

    def test_debug_dump_matches_api_backend_format(self) -> None:
        """One request/response JSONL per run, like openai:/anthropic:, not
        loose prompt/events/stderr files."""
        debug_dir = tempfile.mkdtemp(prefix="codex-dbg-")
        ctx = make_ctx()
        self._run(reviewer=self._reviewer(debug_dir=debug_dir),
                  jsonl=self._REAL_EVENTS, stderr=self._REAL_STDERR, ctx=ctx)
        (path,) = Path(debug_dir).iterdir()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual({"request", "response", "wrapper_request"},
                         set(payload))
        response = payload["response"]
        self.assertEqual(response["id"], path.name.removesuffix(".jsonl"))
        self.assertRegex(response["id"], r"^codex-\d{8}-\d{6}-review$")
        self.assertEqual(
            [json.loads(line) for line in self._REAL_EVENTS.splitlines()],
            response["events"])
        self.assertEqual(self._REAL_STDERR, response["stderr"])
        self.assertEqual(0, response["returncode"])
        self.assertEqual(99767, response["usage"]["input_tokens"])
        self.assertEqual(self.container.input_text,
                         payload["request"]["input"])
        self.assertEqual(self.container.cmd, payload["request"]["cmd"])
        self.assertEqual(ctx.request, payload["wrapper_request"])

    def test_container_gets_auth_and_bridge_files(self) -> None:
        self._run()
        for name in ("auth.json", "mcp_shell_bridge.py", "shell_bridge_client.py",
                     "relay.py", "output_schema.json"):
            self.assertIn(name, self.container.copied)

    def test_only_codex_home_reaches_container_env(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-x",
                                          "CODEX_API_KEY": "sk-y"}):
            self._run()
        self.assertEqual(
            {"CODEX_HOME": codex_reviewer.CONTAINER_CODEX_HOME},
            self.container.env,
        )

    def test_hardened_cached_catalog_passed_without_fetching(self) -> None:
        """The pass hardens the host cache and execs nothing but the
        review itself; the cache is refreshed only by
        --ensure-codex-catalogs-only before the workers start, so
        parallel passes never fetch concurrently."""
        home = _codex_home_with_auth(**{"models_cache.json": json.dumps({
            "models": [{"slug": "gpt-5.6-sol",
                        "input_modalities": ["text", "image"],
                        "apply_patch_tool_type": "freeform",
                        "tool_mode": "code_mode_only"}]})})
        self._run(reviewer=self._reviewer(codex_home=home))
        (exec_cmd,) = self.container.run_cmds
        self.assertEqual("exec", exec_cmd[1])
        self.assertIn("hardened_catalog.json", self.container.copied)
        entry = json.loads(
            self.container.copied["hardened_catalog.json"])["models"][0]
        self.assertEqual(["text"], entry["input_modalities"])
        self.assertIsNone(entry["apply_patch_tool_type"])
        self.assertEqual("code_mode_only", entry["tool_mode"])
        self.assertTrue(any(c.startswith("model_catalog_json=")
                            for c in self.container.cmd))

    def _run_with_cyber_programs(self, programs):
        home = _codex_home_with_auth(**{"models_cache.json": json.dumps({
            "models": [{"slug": "gpt-5.6-sol",
                        "available_access_programs": {"cyber": programs}}]})})
        self._run(reviewer=self._reviewer(codex_home=home))
        return self.container.cmd

    def test_daybreak_requested_only_when_the_catalog_grants_it(self) -> None:
        self.assertIn("daybreak=true",
                      self._run_with_cyber_programs(["standard", "daybreak_blue"]))
        self.assertNotIn("daybreak=true",
                         self._run_with_cyber_programs(["standard"]))

    def test_no_catalog_refuses_to_run_unhardened(self) -> None:
        """A pass without a hardening override never reaches codex:
        dropping the view_image/apply_patch lock silently would trade
        security for availability without operator approval."""
        with self.assertRaisesRegex(RuntimeError, "refusing to run"):
            self._run(reviewer=self._reviewer(
                codex_home=_codex_home_with_auth()))  # no models_cache.json
        self.assertIsNone(self.container.cmd)

    def test_model_absent_from_catalog_refuses_to_run(self) -> None:
        home = _codex_home_with_auth(**{"models_cache.json": json.dumps(
            {"models": [{"slug": "some-other-model"}]})})
        with self.assertRaisesRegex(RuntimeError, "absent from the codex"):
            self._run(reviewer=self._reviewer(codex_home=home))
        self.assertIsNone(self.container.cmd)

    def test_stale_cache_is_used_as_is(self) -> None:
        stale = json.dumps({"models": [{"slug": "gpt-5.6-sol"}]})
        home = _codex_home_with_auth(**{"models_cache.json": stale})
        os.utime(Path(home, "models_cache.json"), (1, 1))
        self._run(reviewer=self._reviewer(codex_home=home))
        (exec_cmd,) = self.container.run_cmds
        self.assertEqual("exec", exec_cmd[1])
        self.assertEqual(stale, Path(home, "models_cache.json")
                         .read_text(encoding="utf-8"))
        self.assertIn("hardened_catalog.json", self.container.copied)

    def test_usage_limit_holds_the_account_until_the_named_time(self) -> None:
        reviewer = self._reviewer()
        with self.assertRaises(QuotaExhausted) as caught:
            self._run(reviewer=reviewer, jsonl=_USAGE_LIMIT_EVENT, last_message=None,
                      returncode=1)
        self.assertGreater(caught.exception.due_at, time.time() + 600)
        exhaustion, = account_log.read(reviewer.quota_key)
        self.assertEqual(
            calendar.timegm(time.strptime('2099-08-08 03:34', '%Y-%m-%d %H:%M')),
            exhaustion.allowance_resets_at)
        self.assertEqual(1, len(self.container.run_cmds))
        with self.assertRaisesRegex(QuotaExhausted, "possibly another process"):
            self._run(reviewer=reviewer, jsonl=_USAGE_LIMIT_EVENT, last_message=None,
                      returncode=1)
        self.assertEqual([], self.container.run_cmds)

    def test_a_success_releases_the_account(self) -> None:
        reviewer = self._reviewer()
        with self.assertRaises(QuotaExhausted):
            self._run(reviewer=reviewer, jsonl=_USAGE_LIMIT_EVENT, last_message=None,
                      returncode=1)
        with mock.patch.object(llm_review_api.time, "time", return_value=4102444800 + 1):
            self._run(reviewer=reviewer)
            self._run(reviewer=reviewer)

    def test_a_pass_logs_what_is_left_of_the_longest_usage_window(self) -> None:
        reviewer = self._reviewer()
        reset = int(time.time()) + 3600
        self._run(reviewer=reviewer, token_count=_CODEX_0_157_SESSION_TOKEN_COUNT.replace(
            "4102444800", str(reset)))
        use, = account_log.read(reviewer.quota_key)
        self.assertAlmostEqual(0.48, use.remaining_allowance)
        self.assertEqual(reset, use.allowance_resets_at)
        self.assertEqual(
            ["/work/.codex-home/sessions/*/*/*/rollout-*.jsonl"],
            [path for path, _ in self.container.read_file_calls if "*" in path])

    def test_use_over_the_allowance_limit_holds_the_account(self) -> None:
        reviewer = self._reviewer()
        reviewer.allowance_limit = 0.5
        self._run(reviewer=reviewer)
        with self.assertRaisesRegex(QuotaExhausted, "48% of its allowance left") as held:
            self._run(reviewer=reviewer)
        self.assertAlmostEqual(time.time() + 7 * 24 * 3600, held.exception.due_at, delta=5)
        self.assertEqual([], self.container.run_cmds)

    def test_a_limit_above_1_uses_a_spent_account_until_it_is_refused(self) -> None:
        reviewer = self._reviewer()
        reviewer.allowance_limit = 1.5
        spent = _CODEX_0_157_SESSION_TOKEN_COUNT.replace('"used_percent":52.0',
                                                         '"used_percent":100.0')
        self._run(reviewer=reviewer, token_count=spent)
        self._run(reviewer=reviewer, token_count=spent)
        self.assertEqual(0, account_log.read(reviewer.quota_key)[-1].remaining_allowance)
        with self.assertRaises(QuotaExhausted):
            self._run(reviewer=reviewer, jsonl=_USAGE_LIMIT_EVENT, last_message=None,
                      returncode=1)
        self.container.run_cmds.clear()
        with self.assertRaisesRegex(QuotaExhausted, "is held") as held:
            self._run(reviewer=reviewer)
        self.assertAlmostEqual(time.time() + 12 * 3600, held.exception.due_at, delta=5)
        self.assertEqual([], self.container.run_cmds)

    def test_the_longer_of_two_usage_windows_counts(self) -> None:
        reviewer = self._reviewer()
        self._run(reviewer=reviewer, token_count=_CODEX_0_157_SESSION_TOKEN_COUNT.replace(
            '"secondary":null',
            '"secondary":{"used_percent":97.5,"window_minutes":300,"resets_at":4102400000}'))
        self.assertAlmostEqual(
            0.48, account_log.read(reviewer.quota_key)[0].remaining_allowance)

    def test_a_session_file_that_cannot_be_read_keeps_the_review(self) -> None:
        reviewer = self._reviewer()
        with mock.patch.object(FakeCliContainer, "last_line",
                               side_effect=podman_host.HostUnresponsive("no answer")), \
                self.assertLogs(codex_reviewer.logger, "WARNING"):
            self.assertEqual("approve", self._run(reviewer=reviewer)["classification"])
        self.assertIsNone(account_log.read(reviewer.quota_key)[0].remaining_allowance)

    def test_a_session_without_a_usage_window_leaves_the_account_usable(self) -> None:
        reviewer = self._reviewer()
        for token_count in ("", "no json\n",
                            _CODEX_0_157_SESSION_TOKEN_COUNT.replace('"window_minutes":10080,', "")):
            with self.subTest(token_count=token_count), \
                    self.assertLogs(codex_reviewer.logger, "WARNING"):
                self._run(reviewer=reviewer, token_count=token_count)
            use, = account_log.read(reviewer.quota_key)
            self.assertIsNone(use.remaining_allowance)

    def test_missing_final_message_is_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no final message"):
            self._run(last_message=None)

    # message text as shipped in codex-cli 0.147.0
    _DEAD_REFRESH_TOKEN_EVENT = json.dumps({"type": "error", "message":
        "Your access token could not be refreshed because your refresh "
        "token has expired. Please log out and sign in again."})

    def test_auth_failure_sets_auth_json_aside(self) -> None:
        home = _codex_home_ready()
        with self.assertRaises(CliAuthFailed), \
                self.assertLogs(cli_reviewer.logger, "CRITICAL"):
            self._run(reviewer=self._reviewer(codex_home=home),
                      jsonl=self._DEAD_REFRESH_TOKEN_EVENT,
                      last_message=None, returncode=1)
        self.assertFalse(Path(home, "auth.json").exists())
        self.assertEqual('{"tokens": {}}', Path(home, "auth.json.invalid")
                         .read_text(encoding="utf-8"))

    def test_auth_failure_on_stderr_sets_auth_json_aside(self) -> None:
        home = _codex_home_ready()
        # message text as shipped in codex-cli 0.147.0
        stderr = ("ERROR: no Codex credentials were found. Run codex login "
                  "or provide an API key\n")
        with self.assertRaises(CliAuthFailed):
            self._run(reviewer=self._reviewer(codex_home=home),
                      stderr=stderr, last_message=None, returncode=1)
        self.assertFalse(Path(home, "auth.json").exists())
        self.assertTrue(Path(home, "auth.json.invalid").is_file())

    def test_unauthorized_turn_failure_sets_auth_json_aside(self) -> None:
        home = _codex_home_ready()
        jsonl = "\n".join(json.dumps(event) for event in (
            {"type": "error", "message": "Reconnecting... 5/5 (workspace "
             "routing discovery unauthorized (401))"},
            {"type": "error",
             "message": "workspace routing discovery unauthorized (401)"},
            {"type": "turn.failed", "error": {
                "message": "workspace routing discovery unauthorized (401)"}}))
        with self.assertRaises(CliAuthFailed):
            self._run(reviewer=self._reviewer(codex_home=home),
                      jsonl=jsonl, last_message=None, returncode=1)
        self.assertFalse(Path(home, "auth.json").exists())
        self.assertTrue(Path(home, "auth.json.invalid").is_file())

    # stderr lines of failed codex runs, timestamps dropped
    _HTTP_401_STDERR_LINES = (
        'ERROR codex_login::auth::manager: Failed to refresh token '
        'status=401 Unauthorized detail=TokenErrorDetail { error_code: '
        'Some("refresh_token_invalidated"), .. }',
        "ERROR codex_login::auth::manager: Failed to refresh token: "
        "401 Unauthorized: {",
        "ERROR codex_api::endpoint::responses_websocket: failed to connect "
        "to websocket: HTTP error: 401 Unauthorized, url: "
        "wss://chatgpt.com/backend-api/codex/responses",
        "ERROR rmcp::transport::worker: worker quit with fatal: Transport "
        'channel closed, when UnexpectedServerResponse("HTTP 401: {',
    )

    def test_http_401_on_stderr_of_a_failed_run_sets_auth_json_aside(self) -> None:
        jsonl = json.dumps({"type": "turn.failed",
                            "error": {"message": "stream disconnected"}})
        for line in self._HTTP_401_STDERR_LINES:
            home = _codex_home_ready()
            with self.subTest(line=line), self.assertRaises(CliAuthFailed):
                self._run(reviewer=self._reviewer(codex_home=home), jsonl=jsonl,
                          stderr=line + "\n", last_message=None, returncode=1)
            self.assertFalse(Path(home, "auth.json").exists())

    def test_http_401_of_a_run_that_answered_leaves_auth_alone(self) -> None:
        home = _codex_home_ready()
        self._run(reviewer=self._reviewer(codex_home=home),
                  stderr=self._HTTP_401_STDERR_LINES[2] + "\n")
        self.assertTrue(Path(home, "auth.json").is_file())

    def test_plain_turn_failure_leaves_auth_alone(self) -> None:
        home = _codex_home_ready()
        jsonl = json.dumps({"type": "turn.failed",
                            "error": {"message": "stream disconnected"}})
        with self.assertRaises(CodexTurnFailed):
            self._run(reviewer=self._reviewer(codex_home=home),
                      jsonl=jsonl, last_message=None, returncode=1)
        self.assertTrue(Path(home, "auth.json").is_file())

    def test_auth_failure_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(CliAuthFailed):
            self._run(ctx=ctx, jsonl=self._DEAD_REFRESH_TOKEN_EVENT,
                      last_message=None, returncode=1)
        self.assertEqual([], poisoned)

    def test_cancel_killed_run_skips_poisoning(self) -> None:
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        self._relay_sessions = ["a session codex had opened"]
        with mock.patch.object(cli_reviewer.shell_tool, "cancelled",
                               return_value=True):
            with self.assertRaises(SystemExit):
                self._run(last_message=None, ctx=ctx)
        self.assertFalse(poisoned)

    def test_cancel_killed_run_persists_refreshed_auth(self) -> None:
        home = _codex_home_ready()
        rotated = '{"tokens": {"refresh_token": "rotated"}}'
        with mock.patch.object(cli_reviewer.shell_tool, "cancelled",
                               return_value=True), \
                self.assertRaises(SystemExit):
            self._run(reviewer=self._reviewer(codex_home=home), returncode=-9,
                      last_message=None, refreshed_auth=rotated)
        self.assertEqual(
            rotated, Path(home, "auth.json").read_text(encoding="utf-8"))

    def test_a_login_refreshed_later_is_not_replaced_by_an_earlier_one(self) -> None:
        earlier, later = ('{"last_refresh": "2026-11-20T05:02:39.030385199Z"}',
                          '{"last_refresh": "2026-11-20T05:02:39.186697131Z"}')
        for on_host, in_container, kept in ((later, earlier, later), (earlier, later, later)):
            home = _codex_home_ready()
            Path(home, "auth.json").write_text(on_host, encoding="utf-8")
            self._run(reviewer=self._reviewer(codex_home=home), refreshed_auth=in_container)
            self.assertEqual(kept, Path(home, "auth.json").read_text(encoding="utf-8"))

    def test_non_json_final_message_is_bad_model_output(self) -> None:
        with self.assertRaises(BadModelOutput):
            self._run(last_message="I approve of this patch.")

    def test_refreshed_auth_persisted_back_with_backup(self) -> None:
        home = _codex_home_ready()
        reviewer = self._reviewer(codex_home=home)
        before = Path(home, "auth.json").read_text(encoding="utf-8")
        rotated = '{"tokens": {"refresh_token": "rotated"}}'
        self._run(reviewer=reviewer, refreshed_auth=rotated)
        auth_path = Path(home, "auth.json")
        self.assertEqual(rotated, auth_path.read_text(encoding="utf-8"))
        self.assertEqual(0o600, auth_path.stat().st_mode & 0o777)
        bak = Path(home, "auth.json.bak")
        self.assertEqual(before, bak.read_text(encoding="utf-8"))
        self.assertEqual(0o600, bak.stat().st_mode & 0o777)

    def test_unchanged_auth_not_rewritten(self) -> None:
        home = _codex_home_ready()
        auth_path = Path(home, "auth.json")
        before = auth_path.read_text(encoding="utf-8")
        # refreshed_auth defaults to the copied auth (identical) -> no write.
        self._run(reviewer=self._reviewer(codex_home=home))
        self.assertEqual(before, auth_path.read_text(encoding="utf-8"))

    def test_non_object_refreshed_auth_not_persisted(self) -> None:
        home = _codex_home_ready()
        before = Path(home, "auth.json").read_text(encoding="utf-8")
        for planted in ('["not", "auth"]', '"a-string"', "not json at all"):
            self._run(reviewer=self._reviewer(codex_home=home),
                      refreshed_auth=planted)
            self.assertEqual(
                before, Path(home, "auth.json").read_text(encoding="utf-8"))

    def test_container_read_backs_are_size_capped(self) -> None:
        self._run()
        for path, kw in self.container.read_file_calls:
            self.assertIsNotNone(kw.get("max_bytes"), path)

    def test_lost_relay_channel_fails_as_infrastructure_without_poisoning(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(podman_host.ContainerInfraError):
            self._run(ctx=ctx, last_message=None, returncode=137, channel_lost=True)
        self.assertEqual([], poisoned)

    def test_crash_poisons_review_containers(self) -> None:
        s1 = mock.Mock(spec=podman_host.ContainerShellSession)
        s2 = mock.Mock(spec=podman_host.ContainerShellSession)
        self._relay_sessions = [s1, s2]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(RuntimeError):
            self._run(ctx=ctx, last_message=None)
        self.assertEqual([s1, s2], poisoned)

    def test_review_containers_close_when_the_run_ends(self) -> None:
        session = mock.Mock(spec=podman_host.ContainerShellSession)
        self._relay_sessions = [session]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        for last_message, outcome in (
                ('{"classification": "approve", "message": "ok"}', contextlib.nullcontext()),
                ("not json", self.assertRaises(BadModelOutput)),
                (None, self.assertRaises(RuntimeError))):
            with self.subTest(last_message=last_message):
                closed = []
                with outcome:
                    self._run(ctx=make_ctx(close_shells=closed.extend),
                              last_message=last_message)
                self.assertEqual([session], closed)

    def test_branch_collection_failure_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []

        def collect(sessions, declared, pull_requests):
            raise RuntimeError("bundle create failed")

        ctx = make_ctx(report_poisoned=poisoned.append, collect_branches=collect)
        with self.assertRaises(BranchCollectionFailed):
            self._run(ctx=ctx)
        self.assertEqual([], poisoned)  # fairy's packing failed, not codex

    def test_bad_output_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(BadModelOutput):
            self._run(ctx=ctx, last_message="not json")
        self.assertEqual([], poisoned)  # codex ran fine; not suspect

    def test_usage_limit_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(QuotaExhausted):
            self._run(ctx=ctx, jsonl=_USAGE_LIMIT_EVENT, last_message=None)
        self.assertEqual([], poisoned)  # clean quota stop

    # verbatim from the codex run on PR #23750, 2026-07-28: the provider
    # refused mid-review and the containers were paused for forensics.
    _REAL_REFUSAL = (
        '{"message": "This content was flagged for possible cybersecurity '
        'risk. If this seems wrong, try rephrasing your request. To get '
        'authorized for security work, join the Trusted Access for Cyber '
        'program: https://chatgpt.com/cyber", "type": "error"}\n'
        '{"error": {"message": "This content was flagged for possible '
        'cybersecurity risk. If this seems wrong, try rephrasing your '
        'request. To get authorized for security work, join the Trusted '
        'Access for Cyber program: https://chatgpt.com/cyber"}, '
        '"type": "turn.failed"}\n'
    )

    def test_provider_refusal_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with self.assertRaises(ProviderContentFlagged):
            self._run(ctx=ctx, jsonl=self._REAL_REFUSAL,
                      last_message=None, returncode=1)
        self.assertEqual([], poisoned)

    def test_plain_turn_failure_is_not_content_flagged(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        jsonl = json.dumps({"type": "turn.failed",
                            "error": {"message": "stream disconnected"}})
        with self.assertRaises(CodexTurnFailed) as caught:
            self._run(jsonl=jsonl, last_message=None, returncode=1)
        self.assertNotIsInstance(caught.exception, ProviderContentFlagged)

    def test_halted_run_does_not_poison(self) -> None:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        self.addCleanup(lambda: delattr(self, "_relay_sessions"))
        poisoned = []
        ctx = make_ctx(report_poisoned=poisoned.append)
        with mock.patch.object(cli_reviewer.shell_tool, "_halted", True):
            with self.assertRaises(RuntimeError):
                self._run(ctx=ctx, last_message=None)
        # A sibling already halted the run, so this crash is its consequence
        # rather than fresh evidence about this container.
        self.assertEqual([], poisoned)

    def test_shellless_context_omits_mcp(self) -> None:
        self._run(ctx=make_ctx(open_shell=None))
        self.assertFalse(any("mcp_servers" in c for c in self.container.cmd))

    def test_no_codex_host_is_error(self) -> None:
        reviewer = CodexReviewer("gpt-5.6-sol", name="codex:gpt-5.6-sol",
                                 role=ROLE, home=_codex_home_with_auth())
        with self.assertRaisesRegex(RuntimeError, "requires --codex-host"):
            reviewer.run(make_ctx())

    def _run_on_two_hosts(self, hosts_answering: int) -> list[str]:
        """Run a reviewer whose first ``2 - hosts_answering`` of two hosts
        do not answer; returns what cli_reviewer logged."""
        reviewer = self._reviewer()
        reviewer.hosts = [CODEX_HOST, podman_host.parse_shell_host("fairy@sparebox")]
        unanswered = iter(range(2 - hosts_answering))

        def start(container):
            for _ in unanswered:
                raise podman_host.HostUnresponsive("ssh cannot reach the host")
            return container

        with mock.patch.object(FakeCliContainer, "start", start), \
                mock.patch.object(cli_reviewer, "_unresponsive_hosts", set()), \
                self.assertLogs(cli_reviewer.logger, "INFO") as logged:
            self._run(reviewer=reviewer)
            self._run(reviewer=reviewer)
        return logged.output

    def test_runs_on_the_next_host_when_one_does_not_answer(self) -> None:
        logged = self._run_on_two_hosts(hosts_answering=1)
        self.assertEqual(1, sum("codex host does not answer" in line for line in logged))
        self.assertEqual(2, sum("host=fairy@sparebox" in line for line in logged))

    def test_no_host_answering_is_an_unresponsive_host(self) -> None:
        with self.assertRaisesRegex(
                podman_host.HostUnresponsive,
                "no codex host answers: fairy@codexbox, fairy@sparebox"):
            self._run_on_two_hosts(hosts_answering=0)

    def test_missing_auth_is_error(self) -> None:
        home = tempfile.mkdtemp(prefix="codex-home-noauth-")  # no auth.json
        with self.assertRaisesRegex(LoginFailed, "auth.json not found"):
            self._run(reviewer=self._reviewer(codex_home=home))

    def test_auth_set_aside_during_the_wait_for_the_slot_is_a_failed_login(self) -> None:
        home = _codex_home_ready()

        @contextlib.contextmanager
        def slot_after_a_rejected_login(backend: str):
            Path(home, "auth.json").rename(Path(home, "auth.json.invalid"))
            yield

        with mock.patch.object(cli_reviewer.concurrency, "slot",
                               slot_after_a_rejected_login), \
                self.assertRaisesRegex(LoginFailed, "auth.json not found"):
            self._run(reviewer=self._reviewer(codex_home=home))

    def test_invalid_effort_rejected(self) -> None:
        # "minimal" is codex's documented lowest effort but the server
        # rejects it (see CODEX_EFFORTS); it must not validate here.
        with self.assertRaises(ValueError):
            CodexReviewer("m", name="codex:m", role=ROLE, effort="minimal")

    def test_refreshed_auth_is_persisted_from_a_pass_that_timed_out(self) -> None:
        home = _codex_home_ready()
        rotated = '{"tokens": {"refresh_token": "rotated"}}'

        def time_out():
            raise subprocess.TimeoutExpired([], 1)

        with self.assertRaisesRegex(RuntimeError, "codex-timeout-seconds"):
            self._run(reviewer=self._reviewer(codex_home=home, run_timeout_s=1),
                      on_run=time_out, refreshed_auth=rotated)
        self.assertEqual(rotated, Path(home, "auth.json").read_text(encoding="utf-8"))

    def test_a_pass_that_did_not_refresh_leaves_a_siblings_refresh_alone(self) -> None:
        home = _codex_home_ready()
        siblings = '{"tokens": {"refresh_token": "refreshed by a sibling"}}'

        def sibling_persists():
            Path(home, "auth.json").write_text(siblings, encoding="utf-8")

        self._run(reviewer=self._reviewer(codex_home=home), on_run=sibling_persists)
        self.assertEqual(siblings, Path(home, "auth.json").read_text(encoding="utf-8"))

    def test_credential_is_copied_in_after_the_wait_for_the_slot(self) -> None:
        """The pass that held the slot may have refreshed the credential
        while this one waited."""
        home = _codex_home_ready()

        @contextlib.contextmanager
        def slot_after_a_refresh(provider):
            Path(home, "auth.json").write_text('{"tokens": "refreshed"}', encoding="utf-8")
            yield

        with mock.patch.object(concurrency, "slot", slot_after_a_refresh):
            self._run(reviewer=self._reviewer(codex_home=home))
        self.assertEqual('{"tokens": "refreshed"}', self.container.copied["auth.json"])

    def test_codex_exec_takes_a_concurrency_slot(self) -> None:
        # an assert in a worker never fails the test -- assert peak on the main thread
        import threading
        import time
        reviewer = self._reviewer()
        peak, active = [], 0
        counter_lock = threading.Lock()

        def busy():
            nonlocal active
            with counter_lock:
                active += 1
                peak.append(active)
            time.sleep(0.02)
            with counter_lock:
                active -= 1

        def make_fake(*a, **k):
            return FakeCliContainer(
                subprocess.CompletedProcess([], 0, stdout="", stderr=""),
                '{"classification": "approve", "message": "ok"}', on_run=busy)

        with tempfile.TemporaryDirectory() as lock_root:
            with mock.patch.object(concurrency, "default_cache_path",
                                   lambda name: Path(lock_root) / name):
                concurrency.configure([("codex", 1)])
                self.addCleanup(concurrency.configure, [])
                with mock.patch.object(cli_reviewer, "CliContainer",
                                       side_effect=make_fake), \
                        mock.patch.object(cli_reviewer, "CliShellRelay") as relay:
                    relay.return_value.start.return_value = relay.return_value
                    threads = [threading.Thread(target=reviewer.run, args=(make_ctx(),))
                               for _ in range(3)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()

        self.assertEqual(max(peak), 1)


class FactoryTests(unittest.TestCase):
    def _args(self, **extra):
        base = dict(
            codex_bin="codex-pinned", codex_timeout_seconds=0.0,
            codex_home=None, codex_host=[CODEX_HOST], codex_image="img:test",
            podman_exec_timeout=600.0, debug_response_dir=None,
            podman_max_tool_rounds=0,
            web_search="off", verbosity="high", reasoning_summary="detailed",
        )
        base.update(extra)
        return argparse.Namespace(**base)

    def test_make_reviewer_builds_codex(self) -> None:
        reviewer = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol@xhigh", args=self._args(), resources=None,
            role=ROLE, verbose=False,
        )
        self.assertIsInstance(reviewer, CodexReviewer)
        self.assertEqual("codex:gpt-5.6-sol", reviewer.name)
        self.assertEqual("xhigh", reviewer.effort)
        self.assertEqual("codex-pinned", reviewer.cli_bin)
        self.assertEqual([CODEX_HOST], reviewer.hosts)
        self.assertEqual("disabled", reviewer.web_search)  # --web-search off

    def test_make_reviewer_web_search_modes(self) -> None:
        live = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol", args=self._args(web_search="live"),
            resources=None, role=ROLE, verbose=False)
        self.assertEqual("live", live.web_search)
        cached = review_pipeline.make_reviewer(
            "codex:gpt-5.6-sol", args=self._args(web_search="cached"),
            resources=None, role=ROLE, verbose=False)
        self.assertEqual("cached", cached.web_search)

    def test_codex_without_host_is_cli_error(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "codex:gpt-5.6-sol", args=self._args(codex_host=[]),
                resources=None, role=ROLE, verbose=False,
            )

    def test_bad_effort_suffix_is_cli_error(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "codex:gpt-5.6-sol@minimal", args=self._args(), resources=None,
                role=ROLE, verbose=False,
            )


if __name__ == "__main__":
    unittest.main()
