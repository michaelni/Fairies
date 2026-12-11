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

ClaudeReviewer: command construction, stream-json parsing, run() behavior."""

import argparse
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import claude_reviewer
import cli_reviewer
import podman_host
import review_pipeline
from claude_reviewer import (
    CREDENTIAL_NAME,
    ClaudeReviewer,
    ClaudeTurnFailed,
    build_claude_command,
    rejected_rate_limit,
    result_event,
)
from cli_reviewer import CliAuthFailed
from llm_review_api import ProviderTurnFailed, QuotaExhausted
from test_cli_container import ROLE, FakeCliContainer, make_ctx
from test_account_log import isolate

CLAUDE_HOST = podman_host.parse_shell_host("fairy@claudebox")

# from a claude 2.1.318 -p --output-format stream-json --json-schema run,
# 2026-11-05 (model claude-haiku-5-5); timing fields cut, ids dummies, the
# structured output a review-shaped one
_REAL_RESULT_EVENT = (
    '{"type":"result","subtype":"success","is_error":false,"num_turns":2,"stop_reason":"tool_use",'
    '"session_id":"00000000-0000-0000-0000-000000000001","total_cost_usd":0.0027887,'
    '"usage":{"input_tokens":2,"cache_creation_input_tokens":11515,"cache_read_input_tokens":0,'
    '"output_tokens":971,"output_tokens_details":{"thinking_tokens":477},"service_tier":"standard"},'
    '"permission_denials":[],"terminal_reason":"completed","api_error_status":null,'
    '"result":"{\\"classification\\":\\"major_issues\\",\\"message\\":\\"The patch reads one past the buffer end.\\"}",'
    '"structured_output":{"classification":"major_issues","message":"The patch reads one past the buffer end."},'
    '"uuid":"00000000-0000-0000-0000-000000000002"}\n'
)
_REAL_STREAM = (
    '{"type":"system","subtype":"init","cwd":"/work","session_id":"00000000-0000-0000-0000-000000000001",'
    '"tools":["StructuredOutput"],"mcp_servers":[{"name":"shell","status":"connected","source":"dynamic"}],'
    '"model":"claude-haiku-5-5","permissionMode":"default"}\n'
    '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1794045600,'
    '"rateLimitType":"seven_day","utilization":0.45},"uuid":"00000000-0000-0000-0000-000000000003",'
    '"session_id":"00000000-0000-0000-0000-000000000001"}\n'
    + _REAL_RESULT_EVENT
)

# claude 2.1.318 result lines without a login file and with one the server
# rejected, 2026-11-05; usage and ids cut
_NOT_LOGGED_IN = (
    '{"type":"result","subtype":"success","is_error":true,"num_turns":1,"stop_reason":"stop_sequence",'
    '"terminal_reason":"api_error","api_error_status":null,"permission_denials":[],'
    '"result":"Not logged in · Please run /login","session_id":"","total_cost_usd":0}\n'
)
_REJECTED_LOGIN = _NOT_LOGGED_IN.replace(
    "Not logged in · Please run /login",
    "Failed to authenticate: OAuth session expired and could not be refreshed")

# the error arm of SDKResultMessage and a rejected rate limit event, as
# https://code.claude.com/docs/en/agent-sdk/typescript documents them
_EXECUTION_ERROR = (
    '{"type":"result","subtype":"error_during_execution","is_error":true,"num_turns":1,'
    '"stop_reason":null,"errors":["Internal error"],"permission_denials":[],"usage":{},'
    '"total_cost_usd":0,"session_id":"","uuid":""}\n'
)
_REJECTED_RATE_LIMIT = (
    '{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","resetsAt":4102444800,'
    '"rateLimitType":"five_hour"},"uuid":"","session_id":""}\n'
)


def _claude_home(credential='{"claudeAiOauth": {"accessToken": "a", "refreshToken": "r"}}') -> str:
    home = tempfile.mkdtemp(prefix="claude-home-")
    if credential is not None:
        Path(home, CREDENTIAL_NAME).write_text(credential, encoding="utf-8")
    return home


class BuildCommandTests(unittest.TestCase):
    def _cmd(self, **kwargs):
        defaults = dict(claude_bin="claude", model="opus", effort="high",
                        schema=ROLE.schema["schema"],
                        mcp_config='{"mcpServers": {"shell": {}}}')
        defaults.update(kwargs)
        return build_claude_command(**defaults)

    def test_headless_stream_json_with_schema_and_no_builtin_tools(self) -> None:
        cmd = self._cmd()
        joined = " ".join(cmd)
        self.assertEqual(["claude", "-p"], cmd[:2])
        self.assertIn("--output-format stream-json --verbose", joined)
        self.assertEqual(ROLE.schema["schema"],
                         json.loads(cmd[cmd.index("--json-schema") + 1]))
        self.assertIn("--model opus", joined)
        self.assertEqual("", cmd[cmd.index("--tools") + 1])
        for flag in ("--disable-slash-commands", "--no-session-persistence",
                     "--strict-mcp-config"):
            self.assertIn(flag, cmd)
        self.assertIn("--permission-prompts none", joined)
        self.assertEqual('{"mcpServers": {"shell": {}}}', cmd[cmd.index("--mcp-config") + 1])
        self.assertEqual("mcp__shell", cmd[cmd.index("--allowedTools") + 1])
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertNotIn("bypassPermissions", cmd)

    def test_no_mcp_server_grants_no_tool(self) -> None:
        cmd = self._cmd(mcp_config=None)
        self.assertNotIn("--mcp-config", cmd)
        self.assertNotIn("--allowedTools", cmd)
        self.assertIn("--strict-mcp-config", cmd)

    def test_effort_flag_only_when_set(self) -> None:
        self.assertIn("--effort high", " ".join(self._cmd()))
        self.assertNotIn("--effort", self._cmd(effort=None))


class EventParsingTests(unittest.TestCase):
    def test_result_line_carries_usage_and_structured_output(self) -> None:
        result = result_event(_REAL_STREAM)
        self.assertEqual(11515, result["usage"]["cache_creation_input_tokens"])
        self.assertEqual("major_issues", result["structured_output"]["classification"])

    def test_no_result_line(self) -> None:
        self.assertIsNone(result_event('{"type":"system"}\nnot json\n[1]\n'))

    def test_rejected_rate_limit_is_the_last_rejected_event(self) -> None:
        self.assertIsNone(rejected_rate_limit(_REAL_STREAM))
        self.assertEqual(4102444800, rejected_rate_limit(
            _REAL_STREAM + _REJECTED_RATE_LIMIT)["resetsAt"])
        self.assertIsNone(rejected_rate_limit(
            '{"type":"rate_limit_event","rate_limit_info":"rejected"}\n'))


class ClaudeReviewerRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self._relay_sessions = []
        isolate(self)

    def _reviewer(self, *, claude_home=None, **kw):
        return ClaudeReviewer("opus", name="claude:opus", role=ROLE, hosts=[CLAUDE_HOST],
                              home=claude_home or _claude_home(), **kw)

    def _run(self, *, stdout=_REAL_STREAM, stderr="", returncode=0,
             ctx=None, reviewer=None, refreshed_credential=None):
        reviewer = reviewer or self._reviewer()
        proc = subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)
        self.container = FakeCliContainer(
            proc, None, credential_name=CREDENTIAL_NAME, refreshed_auth=refreshed_credential)
        with mock.patch.object(cli_reviewer, "CliContainer",
                               return_value=self.container), \
                mock.patch.object(cli_reviewer, "CliShellRelay") as relay:
            relay.return_value.start.return_value = relay.return_value
            relay.return_value.opened_sessions.return_value = self._relay_sessions
            return reviewer.run(ctx or make_ctx())

    def _poisoned_after(self, exc_type, **run_kw) -> list:
        self._relay_sessions = [mock.Mock(spec=podman_host.ContainerShellSession)]
        poisoned = []
        with self.assertRaises(exc_type):
            self._run(ctx=make_ctx(report_poisoned=poisoned.append), **run_kw)
        return poisoned

    def test_structured_output_is_the_validated_result(self) -> None:
        self.assertEqual("major_issues", self._run()["classification"])

    def test_prompt_goes_in_on_stdin(self) -> None:
        self._run()
        self.assertIn("the patch", self.container.input_text)
        self.assertIn("Review the following PR.", self.container.input_text)

    def test_container_gets_login_bridge_and_the_mcp_shell_on_the_command_line(self) -> None:
        self._run()
        copied = self.container.copied
        for name in (CREDENTIAL_NAME, "mcp_shell_bridge.py", "shell_bridge_client.py",
                     "relay.py"):
            self.assertIn(name, copied)
        self.assertEqual("/claude-home/.claude", self.container.dest_dirs[CREDENTIAL_NAME])
        cmd = self.container.cmd
        (server,) = json.loads(cmd[cmd.index("--mcp-config") + 1])["mcpServers"].values()
        self.assertEqual("python3", server["command"])
        self.assertEqual("/work/.claude-run/mcp_shell_bridge.py", server["args"][0])
        self.assertIn("--socket", server["args"])
        self.assertEqual(["x86_64", "arm64"],
                         [server["args"][i + 1] for i, a in enumerate(server["args"])
                          if a == "--machine"])
        self.assertEqual("mcp__shell", cmd[cmd.index("--allowedTools") + 1])

    def test_container_env_is_the_private_home_without_attachments(self) -> None:
        self._run()
        self.assertEqual({"HOME": "/claude-home",
                          "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                          "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1"}, self.container.env)

    def test_shellless_context_grants_nothing(self) -> None:
        self._run(ctx=make_ctx(open_shell=None))
        self.assertNotIn("--mcp-config", self.container.cmd)
        self.assertNotIn("--allowedTools", self.container.cmd)
        self.assertNotIn("mcp_shell_bridge.py", self.container.copied)

    def test_login_failure_sets_the_login_aside(self) -> None:
        home = _claude_home()
        for stdout in (_NOT_LOGGED_IN, _REJECTED_LOGIN):
            Path(home, CREDENTIAL_NAME).write_text("{}", encoding="utf-8")
            with self.subTest(stdout=stdout), self.assertRaises(CliAuthFailed), \
                    self.assertLogs(cli_reviewer.logger, "CRITICAL"):
                self._run(reviewer=self._reviewer(claude_home=home), stdout=stdout,
                          returncode=1)
            self.assertFalse(Path(home, CREDENTIAL_NAME).exists())
            self.assertTrue(Path(home, CREDENTIAL_NAME + ".invalid").is_file())

    def test_rejected_rate_limit_without_an_answer_holds_the_account(self) -> None:
        home = _claude_home()
        reviewer = self._reviewer(claude_home=home)
        with self.assertRaisesRegex(QuotaExhausted, "rate limit rejected") as caught:
            self._run(reviewer=reviewer, stdout=_REJECTED_RATE_LIMIT + _EXECUTION_ERROR,
                      returncode=1)
        self.assertAlmostEqual(time.time() + 12 * 3600, caught.exception.due_at, delta=5)
        self.assertEqual([], self._poisoned_after(
            QuotaExhausted, reviewer=reviewer, stdout="", returncode=1))
        self.assertIsNone(self.container.cmd)
        self.assertTrue(Path(home, CREDENTIAL_NAME).is_file())

    def test_rejected_rate_limit_with_an_answer_keeps_it(self) -> None:
        self.assertEqual("major_issues", self._run(
            stdout=_REJECTED_RATE_LIMIT + _REAL_RESULT_EVENT)["classification"])

    def test_run_without_an_answer_ends_the_turn(self) -> None:
        with self.assertRaisesRegex(ClaudeTurnFailed, "Internal error") as caught:
            self._run(stdout=_EXECUTION_ERROR, returncode=1)
        self.assertIsInstance(caught.exception, ProviderTurnFailed)
        with self.assertRaisesRegex(ClaudeTurnFailed, "Something else"):
            self._run(stdout=_NOT_LOGGED_IN.replace("Not logged in", "Something else"),
                      returncode=1)
        self.assertEqual([], self._poisoned_after(ClaudeTurnFailed, stdout=_EXECUTION_ERROR))

    def test_no_result_line_is_a_crash_that_poisons(self) -> None:
        self.assertEqual(1, len(self._poisoned_after(RuntimeError, stdout="", returncode=137)))

    def test_refreshed_credential_is_persisted_from_the_private_home(self) -> None:
        home = _claude_home()
        rotated = '{"claudeAiOauth": {"accessToken": "b", "refreshToken": "s"}}'
        self._run(reviewer=self._reviewer(claude_home=home), refreshed_credential=rotated)
        self.assertEqual(rotated, Path(home, CREDENTIAL_NAME).read_text(encoding="utf-8"))
        self.assertTrue(Path(home, CREDENTIAL_NAME + ".bak").is_file())
        (read_back,) = [p for p, _ in self.container.read_file_calls]
        self.assertEqual(f"/claude-home/.claude/{CREDENTIAL_NAME}", read_back)

    def test_debug_dump_is_prefixed_claude(self) -> None:
        debug_dir = tempfile.mkdtemp(prefix="claude-dbg-")
        self._run(reviewer=self._reviewer(debug_dir=debug_dir))
        (path,) = Path(debug_dir).iterdir()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["response"]["id"], r"^claude-\d{8}-\d{6}-review$")
        self.assertEqual(971, payload["response"]["usage"]["output_tokens"])
        self.assertEqual(self.container.cmd, payload["request"]["cmd"])

    def test_missing_login_is_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, f"{CREDENTIAL_NAME} not found"):
            self._run(reviewer=self._reviewer(claude_home=_claude_home(credential=None)))
        self.assertIsNone(self.container.cmd)

    def test_no_claude_host_is_error(self) -> None:
        reviewer = ClaudeReviewer("m", name="claude:m", role=ROLE, home=_claude_home())
        with self.assertRaisesRegex(RuntimeError, "requires --claude-host"):
            reviewer.run(make_ctx())

    def test_invalid_effort_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ClaudeReviewer("m", name="claude:m", role=ROLE, effort="ultra")


class FactoryTests(unittest.TestCase):
    def _args(self, **extra):
        base = dict(
            claude_bin="claude-pinned", claude_timeout_seconds=0.0, claude_home=None,
            claude_host=[CLAUDE_HOST], claude_image="img:test",
            podman_exec_timeout=600.0, debug_response_dir=None,
        )
        base.update(extra)
        return argparse.Namespace(**base)

    def test_make_reviewer_builds_claude(self) -> None:
        reviewer = review_pipeline.make_reviewer(
            "claude:opus@xhigh", args=self._args(),
            resources=None, role=ROLE, verbose=False)
        self.assertIsInstance(reviewer, ClaudeReviewer)
        self.assertEqual("claude:opus", reviewer.name)
        self.assertEqual("xhigh", reviewer.effort)
        self.assertEqual("claude-pinned", reviewer.cli_bin)
        self.assertEqual([CLAUDE_HOST], reviewer.hosts)
        self.assertEqual("img:test", reviewer.image)
        self.assertEqual(Path.home() / ".claude" / CREDENTIAL_NAME, reviewer.credential_local)

    def test_claude_home_option_selects_the_login(self) -> None:
        reviewer = review_pipeline.make_reviewer(
            "claude:opus:claude-home=/second-home", args=self._args(),
            resources=None, role=ROLE, verbose=False)
        self.assertEqual(Path("/second-home", CREDENTIAL_NAME), reviewer.credential_local)
        self.assertEqual("claude:opus+second-home", reviewer.name)

    def test_claude_without_host_is_cli_error(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "claude:opus", args=self._args(claude_host=[]),
                resources=None, role=ROLE, verbose=False)

    def test_bad_effort_suffix_is_cli_error(self) -> None:
        with self.assertRaises(SystemExit):
            review_pipeline.make_reviewer(
                "claude:opus@ultra", args=self._args(),
                resources=None, role=ROLE, verbose=False)


if __name__ == "__main__":
    unittest.main()
