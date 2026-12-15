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

fairy.py options: the flag string through to whatever consumes it.

Every namespace here comes from the real ``fairy.parse_args`` on a
shlex-split flag string, so a renamed flag, a moved ``dest`` or a
dropped default fails here instead of quietly reaching production.
The assertions are on the effect the flag has -- the skip reason, the
gcli command line, the prune horizon -- not on the attribute value.
"""

from __future__ import annotations

import argparse
import contextlib
import shlex
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent  # noqa: E402
import common  # noqa: E402
import fairy  # noqa: E402
import forge_gcli  # noqa: E402
import filedb  # noqa: E402
import gcli_cache  # noqa: E402

from test_agent import forge_listing  # noqa: E402

NOW = datetime(2026, 7, 24, 12, 0, tzinfo=timezone.utc)
OLD = "2026-06-01T00:00:00Z"

HUMAN_COMMENT = {"user": {"login": "dev"}, "created_at": OLD,
                 "updated_at": OLD, "body": "please have a look"}

FAILING_CI = [{"context": "/ build", "state": "failure",
               "description": "Tests failed in 2m13s",
               "target_url": "/o/r/actions/runs/1/jobs/0",
               "created_at": OLD, "updated_at": OLD}]

GREEN_CI = [{"context": "/ build", "state": "success",
             "created_at": OLD, "updated_at": OLD}]

APPROVAL = {"user": {"login": "carol"}, "state": "APPROVED", "stale": False,
            "submitted_at": OLD, "updated_at": OLD}

OLDER = "2026-05-01T00:00:00Z"
CHANGE_REQUEST = {"user": {"login": "carol"}, "state": "REQUEST_CHANGES",
                  "stale": False, "submitted_at": OLDER, "updated_at": OLDER}


def pr_ns(flags: str = "") -> argparse.Namespace:
    return fairy.parse_args(shlex.split("--owner o --repo r " + flags))


def open_pr(number: int = 1, title: str = "a fix") -> dict:
    return {"number": number, "state": "open", "mergeable": True,
            "title": title, "updated_at": OLD, "head": {"sha": "h1"},
            "user": {"login": "dev"}, "html_url": f"https://forge/pr/{number}"}


class PrepareCase(unittest.TestCase):
    """Shared harness: ``prepare_pr`` on a real parsed namespace with
    the forge mocked out."""

    def prepare(self, flags: str, comments: list | None = None,
                self_login: str | None = None, statuses: list | None = None,
                pr: dict | None = None, reviews: list | None = None):
        with mock.patch.object(fairy, "list_commit_statuses",
                                  return_value=FAILING_CI if statuses is None
                                  else statuses), \
                mock.patch.object(fairy, "get_auto_merge_info",
                                  return_value="no"), \
                mock.patch.object(fairy, "attach_ci_failure_logs"):
            return fairy.prepare_pr(
                pr_ns(flags), pr or open_pr(), now=NOW, self_login=self_login,
                wip_re=fairy.compile_wip_regex([]),
                thread=(reviews or [], comments or [HUMAN_COMMENT], [], [], {}))


class RedCiRoutingTests(PrepareCase):
    """A CI-red PR reaches the LLM pipeline with the failure payload;
    with no reviewer command it stops at a skip."""

    def test_without_llm_review_cmd_red_ci_stops_at_a_skip(self) -> None:
        decision = self.prepare("")
        self.assertEqual(decision.action, "skip")
        self.assertEqual(decision.reason, "CI not successful: / build")

    def test_red_ci_reaches_the_wrapper_with_the_failure_payload(self) -> None:
        prepared = self.prepare("--llm-review-cmd wrapper --patch-repo /p")
        self.assertEqual(prepared.ci_triage["head_sha"], "h1")
        contexts = prepared.ci_triage["failure_contexts"]
        self.assertEqual([d["context"] for d in contexts], ["/ build"])
        self.assertIn("CI red", prepared.base_reason)


PENDING_CI = [{"context": "/ build", "state": "pending",
               "created_at": OLD, "updated_at": OLD}]


class PendingCiTests(PrepareCase):
    """A gate decision says whether the head's CI was still running, so
    the agent can look again when it finishes instead of hourly."""

    def test_a_running_job_marks_the_skip_pending(self) -> None:
        decision = self.prepare("", statuses=PENDING_CI)
        self.assertEqual(decision.reason, "CI not successful: / build")
        self.assertTrue(decision.ci_pending)

    def test_settled_ci_is_not_pending(self) -> None:
        self.assertFalse(self.prepare("", statuses=GREEN_CI).ci_pending)

    def test_the_already_approved_gate_reports_pending_too(self) -> None:
        approval = {**APPROVAL, "user": {"login": "fairy"}}
        decision = self.prepare("", statuses=PENDING_CI, reviews=[approval],
                                self_login="fairy")
        self.assertEqual(decision.reason, "already approved by fairy")
        self.assertTrue(decision.ci_pending)


class GreenCiCacheTests(unittest.TestCase):
    """CI that had all passed is not asked for again while the PR is
    skipped whatever it says; anything else asks the forge every time."""

    def forge_requests(self, statuses: list, approved: bool = True) -> int:
        """How often two prepares of one PR, its cache saved and loaded
        in between as by a restart, ask the forge for its CI."""
        approval = {**APPROVAL, "user": {"login": "fairy"}}
        ns = pr_ns()
        key = gcli_cache.entry_key(ns, "pulls", ns.owner, ns.repo, 1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(forge_gcli, "list_commit_statuses",
                                  return_value=statuses) as forge, \
                mock.patch.object(fairy, "get_auto_merge_info", return_value="no"):
            path = Path(tmp) / "pulls.pkl"
            gcli_cache.save_cache(path, gcli_cache.Cache(
                entries={key: gcli_cache.Entry(NOW, NOW, NOW)}))
            for _ in range(2):
                cache = gcli_cache.load_cache(path)
                fairy.prepare_pr(
                    ns, {**open_pr(), "head": {"sha": "1" * 40}},
                    now=NOW, self_login="fairy", wip_re=fairy.compile_wip_regex([]),
                    thread=([approval] * approved, [HUMAN_COMMENT], [], [], {}),
                    cache_entry=cache.entries[key])
                gcli_cache.save_cache(path, cache)
        return forge.call_count

    def test_passed_ci_of_an_approved_pr_is_asked_once(self) -> None:
        self.assertEqual(self.forge_requests(GREEN_CI), 1)

    def test_failed_running_and_absent_ci_are_asked_every_time(self) -> None:
        for name, statuses in (("failed", FAILING_CI), ("running", PENDING_CI),
                               ("absent", [])):
            with self.subTest(name):
                self.assertEqual(self.forge_requests(statuses), 2)

    def test_a_pr_that_may_be_reviewed_is_asked_every_time(self) -> None:
        self.assertEqual(self.forge_requests(GREEN_CI, approved=False), 2)


class MissingCiGateTests(PrepareCase):
    """An empty commit-status list stops only a run without a reviewer
    command; an LLM review proceeds without CI evidence.

    Regression: FFmpeg/fateserver runs no CI, so the statuses fetch for
    https://code.ffmpeg.org/FFmpeg/fateserver/pulls/2 (this fixture)
    genuinely returns [] and the PR sat in skipped/ forever with
    "no commit statuses / CI results found"."""

    FATESERVER_PR2 = {
        "number": 2, "state": "open", "mergeable": True,
        "title": "Opinionated list of fixes", "updated_at": OLD,
        "head": {"sha": "4b23f6da3b3b1119958b7f2c0011a1ed7028d5cd"},
        "user": {"login": "carol"},
        "html_url": "https://code.ffmpeg.org/FFmpeg/fateserver/pulls/2"}

    def test_an_llm_review_proceeds_without_any_statuses(self) -> None:
        prepared = self.prepare("--llm-review-cmd wrapper --patch-repo /p",
                                statuses=[], pr=self.FATESERVER_PR2)
        self.assertEqual(prepared.base_reason,
                         "matches all rules; CI contexts=0")

    def test_without_a_reviewer_command_the_missing_ci_is_the_reason(self) -> None:
        decision = self.prepare("", statuses=[], pr=self.FATESERVER_PR2)
        self.assertEqual(decision.action, "skip")
        self.assertEqual(decision.reason,
                         "no commit statuses / CI results found")


class NoReviewerCommandTests(PrepareCase):
    """Passing every rule is not an approval: only a reviewer verdict is,
    so without --llm-review-cmd even a green, rule-matching PR skips."""

    def test_a_matching_pr_skips_naming_the_missing_command(self) -> None:
        decision = self.prepare("", statuses=GREEN_CI)
        self.assertEqual(decision.action, "skip")
        self.assertEqual(decision.reason,
                         "matches all rules; CI contexts=1; "
                         "--llm-review-cmd not set (no approval)")

    def test_the_skip_carries_the_external_approver(self) -> None:
        decision = self.prepare("", statuses=GREEN_CI, reviews=[APPROVAL])
        self.assertEqual(decision.external_approvers, ("carol",))


class ChangeRequestGateTests(PrepareCase):
    """An outstanding change request skips the PR, unless it is the
    reviewer identity's own: that one is its verdict, and whether the
    activity since then warrants a new review is the triager's call."""

    def test_someone_elses_change_request_skips_the_pr(self) -> None:
        decision = self.prepare("", statuses=GREEN_CI, self_login="fairy",
                                reviews=[CHANGE_REQUEST])
        self.assertEqual(decision.reason,
                         "outstanding change requests from: carol")

    def test_the_reviewers_own_change_request_does_not(self) -> None:
        own = dict(CHANGE_REQUEST, user={"login": "fairy"})
        decision = self.prepare("", statuses=GREEN_CI, self_login="fairy",
                                reviews=[own])
        self.assertEqual(decision.reason,
                         "matches all rules; CI contexts=1; "
                         "--llm-review-cmd not set (no approval)")

    def test_a_dismissed_change_request_does_not(self) -> None:
        dismissed = dict(CHANGE_REQUEST, dismissed=True)
        decision = self.prepare("", statuses=GREEN_CI, self_login="fairy",
                                reviews=[dismissed])
        self.assertEqual(decision.reason,
                         "matches all rules; CI contexts=1; "
                         "--llm-review-cmd not set (no approval)")


class ApproveMessageTests(unittest.TestCase):
    """--approve-message rides on the gcli approve command as the -T
    body file, combined with the LLM's own message."""

    def approve_body(self, flags: str, review_message: str) -> str | None:
        body: list[str] = []

        def fake_run_cmd(cmd, **kwargs):
            if "-T" in cmd:
                body.append(Path(cmd[cmd.index("-T") + 1]).read_text())
            return argparse.Namespace(returncode=0, stderr="")

        with mock.patch.object(forge_gcli, "run_cmd", side_effect=fake_run_cmd):
            fairy.gcli_approve(pr_ns(flags), 1, review_message)
        return body[0] if body else None

    def test_the_message_is_posted_with_the_approval(self) -> None:
        self.assertEqual(
            self.approve_body("--approve-message 'Thanks, LGTM.'", ""),
            "Thanks, LGTM.")

    def test_it_precedes_the_llm_message(self) -> None:
        self.assertEqual(
            self.approve_body("--approve-message 'Thanks.'", "No issues found."),
            "Thanks.\n\nNo issues found.")

    def test_without_it_a_bare_approval_carries_no_body(self) -> None:
        self.assertIsNone(self.approve_body("", ""))


class ScanCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = filedb.Db(Path(tmp.name))

    def scan(self, ns: argparse.Namespace, prs: list[dict],
             prepare=None) -> None:
        with mock.patch.object(fairy, "list_open_prs", return_value=prs), \
                forge_listing(), \
                mock.patch.object(fairy, "get_pr",
                                  side_effect=lambda ns, n: open_pr(n)), \
                mock.patch.object(forge_gcli, "self_login", return_value=None), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=gcli_cache.Cache()), \
                mock.patch.object(agent.gcli_cache, "save_cache"), \
                mock.patch.object(agent, "_fetch_thread", side_effect=lambda
                                  ns, kind, item, *rest, **kw: (item, ([], [], [], [], {}))
                                  ) as self.fetch_thread, \
                (mock.patch.object(fairy, "safe_prepare_pr", prepare)
                 if prepare is not None else contextlib.nullcontext()):
            agent.scan_pass(self.db, ns, None, now=NOW)


class WipPrefixTests(ScanCase):
    """--wip-prefix extends the title gate the agent compiles for the
    scan. The thread is stubbed empty, so a PR that gets past the
    title gate is skipped for its missing activity instead."""

    def test_a_custom_prefix_skips_the_pr(self) -> None:
        self.scan(pr_ns("--wip-prefix SPIKE:"), [open_pr(1, "SPIKE: try this")])
        self.assertEqual(self.db.get("skipped", "pr", "1")["reason"],
                         "marked WIP/draft")

    def test_an_unknown_prefix_is_not_a_gate(self) -> None:
        self.scan(pr_ns(), [open_pr(1, "SPIKE: try this")])
        self.assertEqual(self.db.get("skipped", "pr", "1")["reason"],
                         "cannot determine activity timestamp")

    def test_the_builtin_prefixes_survive_a_custom_one(self) -> None:
        self.scan(pr_ns("--wip-prefix SPIKE:"), [open_pr(1, "WIP: try this")])
        self.assertEqual(self.db.get("skipped", "pr", "1")["reason"],
                         "marked WIP/draft")


class CacheDefaultTests(unittest.TestCase):
    """Without --cache the PR side derives its own pickle from the side
    identity, so no two concurrently running sides share a file."""

    def test_the_default_is_derived_from_the_side_identity(self) -> None:
        self.assertEqual(pr_ns().cache,
                         common.default_cache_path("gitea__o_r_pulls.pkl"))

    def test_an_explicit_path_wins(self) -> None:
        self.assertEqual(pr_ns("--cache x.pkl").cache, Path("x.pkl"))


class DiscussionCacheMaxAgeTests(ScanCase):
    """--discussion-cache-max-age-hours is the TTL of the scan's fetch of
    the cached reviews/comments trio."""

    def ttl_for(self, flags: str) -> timedelta:
        prepare = mock.Mock(side_effect=lambda ns, pr, **kw: fairy.Decision(
            pr["number"], "t", "dev", "-", "skip", "no activity", None))
        self.scan(pr_ns(flags), [open_pr(1)], prepare=prepare)
        return self.fetch_thread.call_args.args[4]

    def test_the_flag_sets_the_ttl_of_the_fetch(self) -> None:
        self.assertEqual(self.ttl_for("--discussion-cache-max-age-hours 6"),
                         timedelta(hours=6))

    def test_the_default_is_a_day(self) -> None:
        self.assertEqual(self.ttl_for(""), timedelta(hours=24))


class WorksetRetentionDaysTests(ScanCase):
    """--workset-retention-days is the age at which the scan prunes the
    settled tickets of items that left the open listing."""

    def settled_survives(self, flags: str, age_days: float) -> bool:
        self.db.push("posted", "pr", "99", {"title": "long merged"})
        self.db.push(filedb.ITEM_STATE, "pr", "99", {"state": "merged"})
        data = self.db.get("posted", "pr", "99")
        data["state_changed_at"] = (
            NOW - timedelta(days=age_days)).isoformat()
        self.db.write(self.db.path("posted", "pr", "99"), data)
        self.scan(pr_ns(flags), [])
        return self.db.get("posted", "pr", "99") is not None

    def test_a_ticket_older_than_the_retention_is_pruned(self) -> None:
        self.assertFalse(self.settled_survives(
            "--workset-retention-days 10", age_days=20))

    def test_a_longer_retention_keeps_the_same_ticket(self) -> None:
        self.assertTrue(self.settled_survives(
            "--workset-retention-days 30", age_days=20))

    def test_the_default_keeps_two_weeks(self) -> None:
        self.assertTrue(self.settled_survives("", age_days=13))
        self.assertFalse(self.settled_survives("", age_days=15))


if __name__ == "__main__":
    unittest.main()
