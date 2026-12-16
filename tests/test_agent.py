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

agent: gate outcomes, backoff, limit and requests become filedb tickets."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent  # noqa: E402
import author_settle  # noqa: E402
import db_config  # noqa: E402
import fairy  # noqa: E402
import forge_gcli  # noqa: E402
import filedb  # noqa: E402
import git_util  # noqa: E402
import halt_marker  # noqa: E402
import issue_fairy  # noqa: E402
import pr_landing  # noqa: E402

NOW = datetime(2026, 7, 24, 12, 0, tzinfo=timezone.utc)


def make_pr(n: int) -> dict:
    return {"number": n, "title": f"t{n}", "user": {"login": "a"},
            "updated_at": "2026-07-19T10:00:00Z",
            "head": {"sha": f"h{n}", "ref": f"b{n}", "repo": {"full_name": f"fork/r{n}"}},
            "base": {"sha": f"base{n}", "ref": "main"},
            "html_url": f"https://forge/pr/{n}"}


def prepared_for(pr: dict) -> fairy.PreparedPR:
    return fairy.PreparedPR(
        pr=pr, number=pr["number"], title=pr["title"], author="a",
        auto_merge="-", last_activity=None, base_reason="review",
        discussion=[], reviewer_username="fairy")


def gate_skip(pr: dict, reason: str = "no activity", **fields) -> fairy.Decision:
    return fairy.Decision(pr["number"], pr["title"], "a", "-", "skip",
                          reason, None, **fields)


@contextlib.contextmanager
def forge_listing(probe: str | None = "p1", changed=(), writers=()):
    """The scan's updated-since listings stubbed: ``changed`` is what a
    listing since the last pass returns (an exception: what it raises),
    ``probe`` the forge's newest stamp (an exception: what asking for
    it raises), and ``writers`` the logins with write
    access (an exception: what fetching them raises)."""
    newest = {"side_effect": probe} if isinstance(probe, Exception) \
        else {"return_value": probe}
    listing = {"side_effect": changed} if isinstance(changed, Exception) \
        else {"return_value": list(changed)}
    assignees = {"side_effect": writers} if isinstance(writers, Exception) \
        else {"return_value": [{"login": login} for login in writers]}
    with mock.patch.object(forge_gcli, "newest_updated_at", **newest), \
            mock.patch.object(forge_gcli, "list_since", **listing) as since, \
            mock.patch.object(issue_fairy, "list_issues_since", **listing), \
            mock.patch.object(forge_gcli, "list_assignees", **assignees):
        yield since


class AgentCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = filedb.Db(Path(tmp.name))
        self.ns = fairy.parse_args(["--owner", "o", "--repo", "r"])
        self.prepare = mock.Mock(side_effect=lambda ns, pr, **kw: prepared_for(pr))
        self.thread = mock.Mock(return_value=([], [], [], [], {}))
        patcher = mock.patch.object(agent, "_fetch_thread", side_effect=lambda
                                    ns, kind, item, *rest, **kw:
                                    (item, self.thread(ns, kind, item, *rest, **kw)))
        self.fetch_thread = patcher.start()
        self.addCleanup(patcher.stop)

    def scan(self, prs: list[dict], fetch=None, *, full: bool = True,
             changed=(), probe: str = "p1", writers=(),
             now: datetime = NOW) -> None:
        """A pass: ``prs`` is the full open listing or what lists it, ``changed`` what the
        forge updated since the last pass, ``probe`` its newest stamp,
        ``writers`` the logins with write access."""
        with mock.patch.object(fairy, "list_open_prs", **(
                    {"side_effect": prs} if callable(prs) else {"return_value": prs})), \
                forge_listing(probe, changed, writers) as self.since, \
                mock.patch.object(fairy, "get_pr",
                                  side_effect=fetch or (lambda ns, n: make_pr(n))), \
                mock.patch.object(fairy, "safe_prepare_pr", self.prepare), \
                mock.patch.object(forge_gcli, "self_login",
                                  return_value="fairy") as self.login, \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.scan_pass(self.db, self.ns, None, now=now, full=full)

    def age(self, state: str, kind: str, number: int, hours: float) -> None:
        data = self.db.get(state, kind, number)
        data["state_changed_at"] = (NOW - timedelta(hours=hours)).isoformat()
        for field in ("llm_at", "snoozed_at"):
            if data.get(field):  # the backoff window is measured from these
                data[field] = data["state_changed_at"]
        self.db.write(self.db.path(state, kind, number), data)


class TicketRoutingTests(AgentCase):
    def test_prepared_goes_to_queued_with_payload(self) -> None:
        self.scan([make_pr(1)])
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["title"], "t1")
        self.assertEqual(t["skip_backoff_h"], 0)
        self.assertEqual(t["prepared"]["pr"]["head"]["sha"], "h1")
        prepared = fairy.prepared_pr_from_dict(t["prepared"])
        self.assertEqual(prepared.number, 1)

    def test_a_queued_item_samples_fresh_reactions(self) -> None:
        comment = {"user": {"login": "carol"}, "body": "ping",
                   "created_at": "2026-07-19T10:00:00Z"}
        self.thread.side_effect = lambda ns, kind, item, *rest, **kw: (
            [], [{**comment, "reactions": [{"user": "dave", "content": "+1"}]}], [], [],
            {"rocket": ["dave"]}) if kw.get("fresh_reactions") else ([], [comment], [], [], {})
        self.scan([make_pr(1)])
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["prepared"]["reactions"], {"rocket": ["dave"]})
        self.assertEqual(t["prepared"]["discussion"][0]["reactions"], {"+1": ["dave"]})
        self.assertEqual(self.db.get("items", "pr", "1")["reactions"], {})

    def test_the_refresh_keeps_the_sampled_discussion_at_the_simulate_past_cutoff(self) -> None:
        """FFmpeg PR 21603 replayed at its cutoff of 2026-10-09T19:35:54Z:
        the review fairy posted at 23:17 that day stays out of the
        sampled discussion."""
        self.ns.simulate_past = datetime(2026, 10, 9, 19, 35, 54, tzinfo=timezone.utc)
        asked = {"user": {"login": "michaelni"}, "created_at": "2026-10-09T13:57:08Z",
                 "updated_at": "2026-10-09T13:57:08Z",
                 "body": "please rebase this so it can be tested, it currently conflicts with the target branch"}
        posted = {"user": {"login": "Forgejo_Fairy"}, "created_at": "2026-10-09T23:17:41Z",
                  "updated_at": "2026-10-09T23:17:41Z",
                  "body": "LLM-GPT-6-ASTRA combined review of 156b13080f49 and 096ed8b4ceb2."}
        labelled = {"type": forge_gcli.LABEL_EVENT, "user": {"login": "Forgejo_Fairy"},
                    "created_at": "2026-10-09T23:17:42Z", "label": {"name": "major_issues"}}
        self.thread.return_value = ([], [asked, posted], [], [labelled], {})
        self.scan([make_pr(1)])
        discussion = self.db.get("queued", "pr", "1")["prepared"]["discussion"]
        self.assertEqual([(d["kind"], d["created_at"]) for d in discussion],
                         [("comment", "2026-10-09T13:57:08Z")])

    def test_an_item_that_moved_under_the_refresh_keeps_the_sampled_thread(self) -> None:
        moved = dict(make_pr(1), updated_at="2026-07-19T10:00:10Z")
        self.fetch_thread.side_effect = lambda ns, kind, item, *rest, **kw: (
            (moved, ([], [], [], [], {"rocket": ["dave"]})) if kw.get("fresh_reactions")
            else (item, ([], [], [], [], {})))
        self.scan([make_pr(1)])
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["prepared"]["reactions"], {})
        self.assertEqual(t["expected_updated_at"], make_pr(1)["updated_at"])

    def test_a_queued_ticket_is_stamped_with_the_pass_time(self) -> None:
        self.scan([make_pr(1)])
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["sampled_at"], NOW.isoformat())
        self.assertEqual(t["expected_updated_at"], make_pr(1)["updated_at"])

    def test_a_queued_payload_is_sampled_again_by_a_full_pass(self) -> None:
        self.scan([make_pr(1)])
        self.db.update("queued", "pr", "1", lambda d: d.update(skip_backoff_h=24))
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            prepared_for(pr), base_reason="later")
        self.scan([make_pr(1)], now=NOW + timedelta(hours=1))
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["prepared"]["base_reason"], "later")
        self.assertEqual(t["sampled_at"], (NOW + timedelta(hours=1)).isoformat())
        self.assertEqual(t["skip_backoff_h"], 24)

    def test_an_incremental_pass_samples_a_changed_queued_item_again(self) -> None:
        self.scan([make_pr(1)])
        self.prepare.reset_mock()
        self.scan([], full=False, changed=[dict(make_pr(1), updated_at="2026-07-19T11:00:00Z")])
        self.assertEqual(self.prepare.call_args.args[1]["number"], 1)

    def test_an_incremental_pass_samples_a_queued_item_again_while_its_ci_ran(self) -> None:
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            prepared_for(pr), ci_pending=True)
        self.scan([make_pr(1)])
        self.assertTrue(self.db.get("queued", "pr", "1")["ci_pending"])
        self.prepare.reset_mock()
        self.scan([], full=False)
        self.assertEqual(self.prepare.call_args.args[1]["number"], 1)

    def test_an_incremental_pass_leaves_an_unchanged_queued_item_alone(self) -> None:
        self.scan([make_pr(1)])
        self.prepare.reset_mock()
        self.scan([], full=False)
        self.prepare.assert_not_called()

    def test_a_queued_item_the_gates_now_skip_leaves_the_queue(self) -> None:
        self.scan([make_pr(1)])
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "skipped")

    def test_a_failed_sampling_keeps_the_queued_payload(self) -> None:
        self.scan([make_pr(1)])
        self.thread.side_effect = RuntimeError("forge down")
        self.prepare.side_effect = fairy.safe_prepare_pr
        self.scan([make_pr(1)])
        self.assertIsNotNone(self.db.get("queued", "pr", "1")["prepared"])

    def test_a_forced_queued_ticket_keeps_its_gate_bypass(self) -> None:
        self.db.push("requests", "pr", "1", {"action": "rerun"})
        self.scan([make_pr(1)])
        self.prepare.side_effect = lambda ns, pr, **kw: (
            prepared_for(pr) if pr["number"] in ns.force_review_prs else gate_skip(pr))
        self.scan([make_pr(1)])
        self.assertTrue(self.db.get("queued", "pr", "1")["forced"])
        self.assertEqual(self.ns.force_review_prs, set())

    def test_a_held_queued_ticket_keeps_its_retry_time_until_it_is_forced(self) -> None:
        self.scan([make_pr(1)])
        self.db.try_move("queued", "queued", "pr", "1",
                         mutate=lambda d: d.update(retry_at="2026-07-20T00:00:00+00:00"))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("queued", "pr", "1")["retry_at"],
                         "2026-07-20T00:00:00+00:00")
        self.db.push("requests", "pr", "1", {"action": "rerun"})
        self.scan([make_pr(1)])
        self.assertNotIn("retry_at", self.db.get("queued", "pr", "1"))

    def test_a_forced_queued_ticket_of_a_closed_item_is_cancelled(self) -> None:
        self.db.push("requests", "pr", "9", {"action": "rerun"})
        self.scan([make_pr(9)])
        self.scan([make_pr(1)], fetch=lambda ns, n: dict(make_pr(n), state="closed"))
        self.assertEqual(self.db.get("cancelled", "pr", "9")["reason"],
                         "closed without merge")

    def test_limit_caps_queued_and_persists_nothing(self) -> None:
        self.ns.limit = 2
        self.scan([make_pr(n) for n in (1, 2, 3)])
        self.assertEqual(self.db.list_state("queued"), [("pr", "1"), ("pr", "2")])
        self.assertIsNone(self.db.find("pr", "3"))

    def test_sampling_a_queued_payload_again_does_not_count_against_the_limit(self) -> None:
        self.ns.limit = 1
        self.scan([make_pr(1)])
        self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(self.db.list_state("queued"), [("pr", "1"), ("pr", "2")])

    def test_forge_forced_review_bypasses_the_limit(self) -> None:
        """A REQUEST_REVIEW / mention must not starve behind stale
        eligible items filling --limit (production: FFmpeg #23896)."""
        self.ns.limit = 1
        self.prepare.side_effect = lambda ns, pr, **kw: (
            dataclasses.replace(prepared_for(pr), forced_review=True)
            if pr["number"] == 2 else prepared_for(pr))
        self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(self.db.find("pr", "1"), "queued")
        self.assertEqual(self.db.find("pr", "2"), "queued")

    def test_gate_outcomes_land_in_their_directories(self) -> None:
        prs = [make_pr(n) for n in (1, 2, 3, 4)]
        outcomes = {
            1: gate_skip(prs[0], "already approved", merge_ready=True,
                         approved_at=NOW - timedelta(days=12)),
            2: gate_skip(prs[1], "ci red", cancelled_ci_contexts=("job1",)),
            3: gate_skip(prs[2], "needs human", external_approvers=("dev",)),
            4: gate_skip(prs[3], "no activity"),
        }
        self.prepare.side_effect = lambda ns, pr, **kw: outcomes[pr["number"]]
        self.scan(prs)
        self.assertEqual(self.db.list_state("merge-ready"), [("pr", "1")])
        self.assertEqual(self.db.list_state("ci-blocked"), [("pr", "2")])
        self.assertEqual(self.db.list_state("awaiting-approver"), [("pr", "3")])
        self.assertEqual(self.db.list_state("skipped"), [("pr", "4")])
        self.assertEqual(self.db.get("ci-blocked", "pr", "2")
                         ["cancelled_ci_contexts"], ["job1"])
        # attention rows are acted on in the forge web UI: the link
        # must ride on the ticket
        self.assertEqual(self.db.get("merge-ready", "pr", "1")["html_url"],
                         "https://forge/pr/1")
        self.assertEqual(self.db.get("merge-ready", "pr", "1")["approved_at"],
                         (NOW - timedelta(days=12)).isoformat())

    def test_pr_prepare_failure_is_a_paced_error_not_a_skip(self) -> None:
        # like the issue side: a row, a summary line, error backoff --
        # and never a clobbered standing verdict
        self.prepare.side_effect = lambda ns, pr, **kw: fairy.Decision(
            pr["number"], pr["title"], "a", "-", "error",
            "gcli timeout", None, "error", "")
        self.scan([make_pr(1)])
        self.assertIn("gcli timeout", self.db.get("error", "pr", "1")["error"])
        self.prepare.reset_mock()
        self.scan([make_pr(1)])  # within the error backoff: no refetch churn
        self.prepare.assert_not_called()
        self.db.push("reviewed", "pr", "2", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "old", "expected_head_sha": "old"})
        self.prepare.side_effect = lambda ns, pr, **kw: fairy.Decision(
            pr["number"], pr["title"], "a", "-", "error",
            "forge 500", None, "error", "")
        self.scan([make_pr(2)])
        self.assertEqual(self.db.find("pr", "2"), "reviewed")  # verdict kept

    def test_unchanged_gate_outcome_is_not_rewritten(self) -> None:
        # a rewrite per scan would defeat the TUI's dir-mtime gate and
        # re-stamp state_changed_at every pass
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "ci red", cancelled_ci_contexts=("job1",))
        self.scan([make_pr(1)])
        stamp = self.db.path("ci-blocked", "pr", "1").stat().st_mtime_ns
        later = NOW + timedelta(hours=6)
        self.scan([make_pr(1)], now=later)
        self.assertEqual(
            self.db.path("ci-blocked", "pr", "1").stat().st_mtime_ns, stamp)
        self.assertEqual(self.db.get("ci-blocked", "pr", "1")["sampled_at"],
                         NOW.isoformat())
        moved = dict(make_pr(1), updated_at="2026-07-24T17:00:00Z")
        self.scan([moved], fetch=lambda ns, n: moved, now=later)
        self.assertEqual(self.db.get("ci-blocked", "pr", "1")["sampled_at"],
                         later.isoformat())
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "ci red", cancelled_ci_contexts=("job1", "job2"))
        self.scan([make_pr(1)])  # outcome changed: must be rewritten
        self.assertEqual(self.db.get("ci-blocked", "pr", "1")
                         ["cancelled_ci_contexts"], ["job1", "job2"])

    def test_gate_skip_does_not_clobber_the_archive(self) -> None:
        self.db.push("posted", "pr", "1", {"posted": True})
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "posted")

    def test_an_unacknowledged_agent_post_is_not_rerouted(self) -> None:
        """The approval the agent posted on its own stays in posted/
        until y or s; the merge-ready/ row it earns would hide it
        (production: FFmpeg #20359 an hour after the auto-post)."""
        self.db.push("posted", "pr", "1", {"agent_promoted": True})
        self.db.push("posted", "pr", "2", {"agent_promoted": True,
                                           "acknowledged_at": NOW.isoformat()})
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "already approved", merge_ready=True, approved_at=NOW)
        self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(self.db.find("pr", "1"), "posted")
        self.assertEqual(self.db.find("pr", "2"), "merge-ready")

    def test_new_activity_carries_the_unacknowledged_agent_post_along(self) -> None:
        """A push replaces the posted/ ticket with a queued/ one; the
        fact that the agent already posted must survive on it, and on
        the gate ticket of the scan after that."""
        self.db.push("posted", "pr", "1", {"agent_promoted": True,
                                           "posted_at": "2026-07-24T10:00:00+00:00"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("queued", "pr", "1")["unacknowledged_post_at"],
                         "2026-07-24T10:00:00+00:00")
        self.db.push("reviewed", "pr", "2", {
            "unacknowledged_post_at": "2026-07-24T10:00:00+00:00",
            "expected_updated_at": "stale", "send_blocked": "PR is no longer open"})
        self.ns.auto_mode = True  # manual mode keeps a reviewed/ verdict as is
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(2)])
        self.assertEqual(self.db.get("skipped", "pr", "2")["unacknowledged_post_at"],
                         "2026-07-24T10:00:00+00:00")

    def test_a_gate_ticket_says_whether_ci_was_pending(self) -> None:
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "CI not successful: build", ci_pending=True)
        self.scan([make_pr(1)])
        self.assertTrue(self.db.get("skipped", "pr", "1")["ci_pending"])

    def test_gate_skip_refreshes_the_archived_activity_stamp(self) -> None:
        self.db.push("posted", "pr", "1",
                     {"last_activity_iso": "2026-07-17T21:32:47+00:00"})
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            gate_skip(pr), last_activity=datetime(2026, 8, 20, 13, 44, 49,
                                                  tzinfo=timezone.utc))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("posted", "pr", "1")["last_activity_iso"],
                         "2026-08-20T13:44:49+00:00")

    def test_the_refresh_records_the_gates_verdict_on_the_archived_ticket(self) -> None:
        self.db.push("posted", "pr", "1", {"llm_at": "t"})
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "activity is newer than threshold")
        self.scan([make_pr(1)])
        ticket = self.db.get("posted", "pr", "1")
        self.assertEqual(ticket["gate_reason"], "activity is newer than threshold")
        self.assertEqual(ticket["gate_updated_at"], "2026-07-19T10:00:00Z")
        self.db.push("reviewed", "pr", "2", {"llm_at": "t", "gate_reason": "old"})
        self.prepare.side_effect = lambda ns, pr, **kw: prepared_for(pr)
        self.scan([make_pr(2)])
        self.assertIsNone(self.db.get("reviewed", "pr", "2")["gate_reason"])

    def test_a_gate_skip_replaces_the_error_of_an_earlier_gate(self) -> None:
        self.db.push("error", "pr", "1", {"error": "timeline: code 500"})
        self.age("error", "pr", "1", hours=48)
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "skipped")
        self.assertNotIn("error", self.db.get("skipped", "pr", "1"))

    def test_gate_skip_refreshes_an_llm_error_tickets_activity_stamp(self) -> None:
        self.db.push("error", "pr", "1", {"error": "boom", "llm_at": NOW.isoformat(),
                                          "last_activity_iso": "old"})
        self.age("error", "pr", "1", hours=48)
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            gate_skip(pr), last_activity=NOW)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("error", "pr", "1")["last_activity_iso"],
                         NOW.isoformat())

    def test_gate_error_refreshes_the_archived_activity_stamp(self) -> None:
        self.db.push("posted", "pr", "1", {"last_activity_iso": "old"})
        self.prepare.side_effect = lambda ns, pr, **kw: fairy.Decision(
            pr["number"], pr["title"], "a", "-", "error", "boom", NOW)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "posted")
        self.assertEqual(self.db.get("posted", "pr", "1")["last_activity_iso"],
                         NOW.isoformat())


def llm_skip(backoff: float, updated: str = "2026-07-19T10:00:00Z",
             head: str = "h1", last_iso: str | None = None) -> dict:
    return {"llm_at": NOW.isoformat(), "skip_backoff_h": backoff,
            "expected_updated_at": updated, "expected_head_sha": head,
            "last_activity_iso": last_iso, "reviewed_activity_iso": last_iso}


class BackoffTests(AgentCase):
    def test_plain_operator_skip_is_reconsidered_next_scan(self) -> None:
        self.db.push("skipped", "pr", "1",
                     {"reason": "operator skip", "skip_backoff_h": 24})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")
        self.assertEqual(self.db.get("queued", "pr", "1")["skip_backoff_h"], 24)

    def test_llm_skip_waits_out_its_backoff_untouched(self) -> None:
        self.db.push("skipped", "pr", "1", llm_skip(0))
        self.age("skipped", "pr", "1", hours=1)  # within the 24h minimum
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "skipped")

    def test_expired_backoff_requeues_with_doubled_wait(self) -> None:
        self.db.push("skipped", "pr", "1", llm_skip(24))
        self.age("skipped", "pr", "1", hours=49)  # past the 48h doubled wait
        self.scan([make_pr(1)])
        t = self.db.get("queued", "pr", "1")
        self.assertEqual(t["skip_backoff_h"], 48)
        self.assertIsNone(self.db.get("skipped", "pr", "1"))

    def test_new_activity_bypasses_the_window_without_doubling(self) -> None:
        # A new comment must reach the gates now, not after the 48h
        # window; the backoff only doubles for waits actually served.
        self.db.push("skipped", "pr", "1",
                     llm_skip(24, updated="old", last_iso="2026-07-01T00:00:00+00:00"))
        self.age("skipped", "pr", "1", hours=1)
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            prepared_for(pr), last_activity=datetime(2026, 7, 19, tzinfo=timezone.utc))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("queued", "pr", "1")["skip_backoff_h"], 24)

    def test_a_gate_skip_in_the_window_refreshes_the_stamp_not_the_baseline(
            self) -> None:
        # the age column must show the new comment; the bypass must
        # still see it as new once the gates let the PR through
        self.db.push("skipped", "pr", "1",
                     llm_skip(24, updated="old", last_iso="2026-07-01T00:00:00+00:00"))
        self.age("skipped", "pr", "1", hours=1)
        fresh = datetime(2026, 7, 19, tzinfo=timezone.utc)
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            gate_skip(pr), last_activity=fresh)
        self.scan([make_pr(1)])
        data = self.db.get("skipped", "pr", "1")
        self.assertEqual(data["last_activity_iso"], fresh.isoformat())
        self.assertEqual(data["reviewed_activity_iso"], "2026-07-01T00:00:00+00:00")
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            prepared_for(pr), last_activity=fresh)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_new_head_bypasses_the_window_too(self) -> None:
        self.db.push("skipped", "pr", "1", llm_skip(24, updated="old",
                                                  head="old-sha"))
        self.age("skipped", "pr", "1", hours=1)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_operator_skip_snoozes_with_doubling(self) -> None:
        # Approved cutover divergence D5: s means "not now", not "not
        # this run" -- a >=24h doubling wait that any real activity
        # bypasses, instead of the old re-review-every-run.
        self.db.push("skipped", "pr", "1", {
            "llm_at": NOW.isoformat(), "reason": "operator skip",
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "h1"})
        self.age("skipped", "pr", "1", hours=1)
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()  # snoozing
        self.age("skipped", "pr", "1", hours=25)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("queued", "pr", "1")["skip_backoff_h"], 24)

    def test_s_on_a_queued_row_snoozes_without_an_llm_run(self) -> None:
        # s before the worker got there: no llm_at exists, only the
        # press; the item must not bounce straight back to queued
        self.db.push("skipped", "pr", "1", {
            "snoozed_at": NOW.isoformat(), "reason": "operator skip",
            "skip_backoff_h": 0,
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "h1"})
        self.age("skipped", "pr", "1", hours=1)
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "skipped")
        self.age("skipped", "pr", "1", hours=25)
        self.scan([make_pr(1)])  # snooze served: normal life resumes
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_label_edit_does_not_bypass_the_window(self) -> None:
        # A label/milestone edit bumps updated_at but neither head nor
        # discussion: the wait must hold (old compute_llm_skip_backoff
        # keyed on exactly this), and the refreshed updated_at makes the
        # next scans cheap again.
        self.db.push("skipped", "pr", "1", llm_skip(24, updated="old"))
        self.age("skipped", "pr", "1", hours=1)
        self.scan([make_pr(1)])  # prepared.last_activity None == stored None
        self.assertEqual(self.db.find("pr", "1"), "skipped")
        self.assertEqual(self.db.get("skipped", "pr", "1")["expected_updated_at"],
                         "2026-07-19T10:00:00Z")

    def test_operator_skip_of_an_old_verdict_still_snoozes(self) -> None:
        # llm_at may be days old when the operator presses s; the snooze
        # is measured from the press, not the review
        t = {"llm_at": (NOW - timedelta(hours=100)).isoformat(),
             "snoozed_at": (NOW - timedelta(hours=1)).isoformat(),
             "reason": "operator skip",
             "review": {"classification": "moderate_issues"},
             "expected_updated_at": "2026-07-19T10:00:00Z",
             "expected_head_sha": "h1"}
        self.db.push("skipped", "pr", "1", t)
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "skipped")

    def test_x_on_a_queued_item_sticks(self) -> None:
        self.scan([make_pr(1)])  # queued ticket now carries the guard
        self.assertTrue(self.db.try_move(
            "queued", "cancelled", "pr", "1",
            mutate=lambda d: d.update(reason="operator cancel")))
        self.prepare.reset_mock()
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "cancelled")

    def test_label_refresh_does_not_extend_the_window(self) -> None:
        # The wait is measured from llm_at: however often labels get
        # edited (each refresh re-stamps state_changed_at), the item
        # re-enters the gates once the original window has passed.
        self.db.push("skipped", "pr", "1", llm_skip(0, updated="old"))
        data = self.db.get("skipped", "pr", "1")
        data["llm_at"] = (NOW - timedelta(hours=25)).isoformat()
        self.db.write(self.db.path("skipped", "pr", "1"), data)  # freshly refreshed, old LLM run
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")


class ReuseTests(AgentCase):
    def test_standing_reviewed_verdict_suppresses_rereview(self) -> None:
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "h1"})
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_standing_skip_with_labels_verdict_is_not_rereviewed(self) -> None:
        # skip+labels sits in reviewed/ awaiting the operator; re-queueing
        # it would burn one LLM run per scan pass, forever.
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "skip",
                       "label_changes": [{"label": "needs docs", "op": "add"}]},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "h1"})
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_a_standing_sample_suppresses_the_base_review(self) -> None:
        """Production #24677: s on the base's verdict of an older head,
        while a sample of the current head awaited y in reviewed/; the
        next scan re-reviewed the unchanged PR. A sample still queued or
        under review covers the PR just the same."""
        pr = dict(make_pr(24677), updated_at="2026-10-06T01:14:58Z",
                  head={"sha": "7bead62c647bbc581b44deb300f94f519c522e61",
                        "ref": "ff-tmp-usacbufov"})
        skipped_base = {
            "reason": "operator skip",
            "expected_updated_at": "2026-09-24T19:16:57Z",
            "expected_head_sha": "f2a0e1a4faa89a35995ccf5d42a949d9be1d0134"}
        self.scan([pr])  # the ticket a sample of the current head gets
        sample = self.db.get("queued", "pr", "24677")
        for state in ("queued", "llm", "reviewed"):
            with self.subTest(state):
                self.db.replace("skipped", "pr", "24677", skipped_base,
                                expect=self.db.find("pr", "24677"))
                self.db.push(state, "pr", "24677s3", sample)
                self.scan([pr])
                self.assertEqual(self.db.find("pr", "24677"), "skipped")
                self.db.try_pop(state, "pr", "24677s3")
        self.db.push("reviewed", "pr", "24677s3", {
            "review": {"classification": "minor_issues_approve"},
            "expected_updated_at": "2026-10-05T20:40:08Z",
            "expected_head_sha": "9339818f362ffb2e7c68f3980dc2431405f2dbce"})
        self.scan([pr])  # a sample of an older head
        self.assertEqual(self.db.find("pr", "24677"), "queued")

    def test_closure_cancel_from_a_short_listing_revives(self) -> None:
        # a transient pagination glitch cancels with reason "not open";
        # when the item is listed again the verdict work must resume --
        # only operator cancels stick
        self.db.push("cancelled", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "reason": "not open",
            "expected_updated_at": "2026-07-19T10:00:00Z"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_operator_cancel_sticks_until_new_activity(self) -> None:
        self.db.push("cancelled", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "reason": "operator cancel",
            "expected_updated_at": "2026-07-19T10:00:00Z"})
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "cancelled")
        self.db.try_move("cancelled", "cancelled", "pr", "1",
                         mutate=lambda d: d.update(
                             expected_updated_at="2026-07-01T00:00:00Z"))
        self.scan([make_pr(1)])  # the PR changed since the cancel
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_gate_ticket_records_the_change_guard(self) -> None:
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "ci red", cancelled_ci_contexts=("job1",))
        self.scan([make_pr(1)])
        ticket = self.db.get("ci-blocked", "pr", "1")
        self.assertEqual(ticket["expected_updated_at"], "2026-07-19T10:00:00Z")
        self.assertEqual(ticket["head_branch"], "b1")

    def test_queued_ticket_carries_author_and_head_branch(self) -> None:
        self.scan([make_pr(1)])
        ticket = self.db.get("queued", "pr", "1")
        self.assertEqual(ticket["author"], "a")
        self.assertEqual(ticket["head_branch"], "b1")

    def test_the_opening_description_reaches_queued_and_gate_tickets(self) -> None:
        self.scan([dict(make_pr(1), body="the initial message")])
        self.assertEqual(self.db.get("queued", "pr", "1")["body"],
                         "the initial message")
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "ci red", cancelled_ci_contexts=("job1",))
        self.scan([dict(make_pr(2), body="another opener")])
        self.assertEqual(self.db.get("ci-blocked", "pr", "2")["body"],
                         "another opener")

    def test_a_send_blocked_verdict_awaits_the_operator_in_manual_mode(self) -> None:
        """Production #23863: y was guard-blocked, the next scan's
        re-prepare gate-skipped, and the approve verdict was destroyed.
        A blocked send in manual mode parks the ticket with the
        operator (r/s/Y); nothing may clobber it."""
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "approve", "message": "KEEP"},
            "expected_updated_at": "old", "expected_head_sha": "old",
            "send_blocked": "PR updated_at changed"})
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "reviewed")
        self.assertEqual(self.db.get("reviewed", "pr", "1")
                         ["review"]["message"], "KEEP")

    def test_auto_mode_still_requeues_a_send_blocked_verdict(self) -> None:
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "approve", "message": "m"},
            "expected_updated_at": "old", "expected_head_sha": "old",
            "send_blocked": "PR updated_at changed"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_a_stale_reviewed_verdict_awaits_the_operator_in_manual_mode(self) -> None:
        """Production #21117: the author force-pushed after the review
        and the next scan replaced the verdict awaiting y/s with a
        fresh LLM run -- no operator decision. A stale y is caught by
        the send guard; the scan must not move reviewed/. Only the age
        column's activity stamp follows the item."""
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues", "message": "KEEP"},
            "expected_updated_at": "2026-07-01T00:00:00Z",  # PR changed since
            "expected_head_sha": "old", "last_activity_iso": "old"})
        self.prepare.side_effect = lambda ns, pr, **kw: dataclasses.replace(
            prepared_for(pr), last_activity=NOW)
        self.scan([make_pr(1)])
        data = self.db.get("reviewed", "pr", "1")
        self.assertEqual(data["review"]["message"], "KEEP")
        self.assertEqual(data["expected_head_sha"], "old")
        self.assertEqual(data["last_activity_iso"], NOW.isoformat())

    def test_auto_mode_keeps_a_stale_reviewed_verdict_for_the_send(self) -> None:
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "2026-07-01T00:00:00Z",  # PR changed since
            "expected_head_sha": "old"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def held_verdict(self, number: str, **fields) -> None:
        self.db.push("reviewed", "pr", number, {
            "review": {"classification": "moderate_issues", "message": "KEEP"},
            "expected_updated_at": "2026-07-01T00:00:00Z",  # PR changed since
            "expected_head_sha": "old",
            "vetting": {"hold_for_human_inspection": True, "reason": ""}, **fields})

    def test_vetted_auto_mode_keeps_a_stale_passed_verdict_for_the_send(self) -> None:
        self.ns.vetted_auto_mode = True
        self.held_verdict("1", vetting={"hold_for_human_inspection": False, "reason": ""})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("reviewed", "pr", "1")["review"]["message"], "KEEP")

    def test_vetted_auto_mode_reviews_a_held_verdict_again_over_new_commits(self) -> None:
        self.ns.vetted_auto_mode = True
        self.held_verdict("1")
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_a_held_verdict_stands_without_new_commits_or_past_a_gate_skip(self) -> None:
        self.ns.vetted_auto_mode = True
        self.held_verdict("1", expected_head_sha=fairy.get_pr_head_sha(make_pr(1)))
        self.held_verdict("2")
        self.prepare.side_effect = lambda ns, pr, **kw: \
            gate_skip(pr) if pr["number"] == 2 else prepared_for(pr)
        self.scan([make_pr(1), make_pr(2)])
        for number in ("1", "2"):
            self.assertEqual(self.db.get("reviewed", "pr", number)["review"]["message"], "KEEP")

    def test_manual_mode_keeps_a_held_verdict_over_new_commits(self) -> None:
        self.held_verdict("1")
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("reviewed", "pr", "1")["review"]["message"], "KEEP")

    def test_s_and_x_during_the_slow_prepare_are_not_clobbered(self) -> None:
        # Same race as the y test below, for the decline actions: the
        # operator said no during the prepare; the fresh queued ticket
        # must not resurrect the item. Only auto mode requeues a stale
        # reviewed/ verdict, so the race exists only there.
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "old", "expected_head_sha": "old"})

        def prepare_and_skip(ns, pr, **kw):
            self.db.try_move("reviewed", "skipped", "pr", str(pr["number"]),
                             mutate=lambda d: d.update(reason="operator skip"))
            return prepared_for(pr)

        self.prepare.side_effect = prepare_and_skip
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "skipped")

    def test_y_press_during_the_slow_prepare_is_not_clobbered(self) -> None:
        # The in-flight check runs before prepare; prepare takes seconds.
        # An operator y (reviewed -> outgoing) in that window must not be
        # popped by the requeue routing: the pending send would vanish.
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "old", "expected_head_sha": "old"})

        def prepare_and_y(ns, pr, **kw):
            self.db.try_move("reviewed", "outgoing", "pr", str(pr["number"]))
            return prepared_for(pr)

        self.prepare.side_effect = prepare_and_y
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "outgoing")


    def test_outgoing_is_served_between_scanned_items(self) -> None:
        """A y pressed during a scan must not wait for the scan's end."""
        seen: list[tuple[int, str | None]] = []

        def prepare(ns, pr, **kw):
            if pr["number"] == 1:
                self.db.push("outgoing", "pr", "5", verdict_ticket(5))
            seen.append((pr["number"], self.db.find("pr", "5")))
            return prepared_for(pr)

        self.prepare.side_effect = prepare
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.scan([make_pr(1), make_pr(2)],
                      fetch=lambda ns, n: dict(make_pr(n), state="open"))
        self.assertEqual(seen, [(1, "outgoing"), (2, "posted")])

    def test_outgoing_is_served_between_the_pages_of_the_open_listing(self) -> None:
        """A y pressed during the listing must not wait for its end."""
        def list_open_prs(ns, between_pages):
            self.db.push("outgoing", "pr", "5", verdict_ticket(5))
            between_pages()
            self.assertEqual(self.db.find("pr", "5"), "posted")
            return []

        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.scan(list_open_prs,
                      fetch=lambda ns, n: dict(make_pr(n), state="open"))
        self.assertEqual(self.db.find("pr", "5"), "posted")

    def test_answering_a_request_does_not_post_a_verdict_on_its_closed_item(self) -> None:
        self.ns.force_review_non_open = True
        self.db.push("requests", "pr", "5", {"action": "rerun"})

        def fetch(ns, n):
            if self.db.find("pr", "5") == "requests":
                self.db.push("outgoing", "pr", "5", verdict_ticket(5))
            return dict(make_pr(n), state="closed")

        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.scan([], fetch=fetch)
        submit.assert_not_called()

    def test_requests_are_served_between_scanned_items(self) -> None:
        """An r pressed during a scan must not wait for the scan's end."""
        seen: list[tuple[int, str | None]] = []

        def prepare(ns, pr, **kw):
            if pr["number"] == 1:
                self.db.push("requests", "pr", "9", {"action": "rerun"})
            seen.append((pr["number"], self.db.find("pr", "9")))
            return prepared_for(pr)

        self.prepare.side_effect = prepare
        self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(seen, [(1, "requests"), (9, "requests"),
                               (2, "queued")])
        self.assertIsNone(self.db.get("requests", "pr", "9"))

    def test_a_request_served_before_its_item_is_scanned_keeps_its_ticket(self) -> None:
        def prepare(ns, pr, **kw):
            if pr["number"] == 1:
                self.db.push("requests", "pr", "5", {"action": "rerun"})
            return prepared_for(pr) if pr["number"] in ns.force_review_prs | {1} \
                else gate_skip(pr)

        self.prepare.side_effect = prepare
        self.scan([make_pr(1), make_pr(5)])
        self.assertTrue(self.db.get("queued", "pr", "5")["forced"])
        self.assertEqual([call.args[1]["number"]
                          for call in self.prepare.call_args_list], [1, 5])

    def test_a_late_request_does_not_scan_the_force_review_items_again(self) -> None:
        self.ns.force_review_prs = {7}

        def prepare(ns, pr, **kw):
            if pr["number"] == 1:
                self.db.push("requests", "pr", "9", {"action": "rerun"})
            return prepared_for(pr)

        self.prepare.side_effect = prepare
        self.scan([make_pr(1), make_pr(2), make_pr(7)])
        self.assertEqual(sorted(call.args[1]["number"]
                                for call in self.prepare.call_args_list),
                         [1, 2, 7, 9])


class LifecycleTests(AgentCase):
    def test_closed_item_is_cancelled_with_its_fate(self) -> None:
        """Production #23913: the operator merged a fairy-approved PR
        and the row read plain cancelled -- the success case must be
        named. A vanished item's fate comes from one fetch."""
        self.db.push("queued", "pr", "9", {"title": "gone"})
        self.db.push("merge-ready", "pr", "8", {"title": "merged meanwhile"})
        fates = {9: dict(make_pr(9), state="closed"),
                 8: dict(make_pr(8), state="closed", merged=True),
                 1: make_pr(1)}
        self.scan([make_pr(1)], fetch=lambda ns, n: fates[n])
        self.assertEqual(self.db.get("cancelled", "pr", "9")["reason"],
                         "closed without merge")
        self.assertEqual(self.db.get("cancelled", "pr", "8")["reason"],
                         "merged")

    def test_a_transient_listing_glitch_cancels_nothing(self) -> None:
        """The fate fetch says the item is still open: the short
        listing lied, and the ticket must survive untouched."""
        self.db.push("queued", "pr", "9", {"title": "still here"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "9"), "queued")

    def test_a_failed_fate_fetch_keeps_the_revivable_reason(self) -> None:
        self.db.push("queued", "pr", "9", {"title": "gone"})

        def fetch(ns, n):
            if n == 9:
                raise RuntimeError("forge 500")
            return make_pr(n)

        self.scan([make_pr(1)], fetch=fetch)
        self.assertEqual(self.db.get("cancelled", "pr", "9")["reason"],
                         "not open")

    def test_crash_remnant_is_swept_in_every_state(self) -> None:
        # reviving an archived item writes queued/ and then unlinks
        # posted/; a crash between the two leaves the worker a ticket
        # for an item find() reports as posted, and the review it runs
        # lands in a reviewed/ file the same precedence hides
        self.db.push("posted", "pr", "9", {"title": "sent"})
        self.db.push("queued", "pr", "9", {"title": "revived"})
        self.prepare.side_effect = lambda ns, pr, **kw: (
            gate_skip(pr) if pr["number"] == 9 else prepared_for(pr))
        self.scan([make_pr(1), make_pr(9)])
        self.assertIsNone(self.db.get("queued", "pr", "9"))
        self.assertEqual(self.db.find("pr", "9"), "posted")

    def test_request_forces_a_ticket_past_gates_and_limit(self) -> None:
        self.ns.limit = 1
        self.db.push("requests", "pr", "3", {"action": "rerun"})
        # gates would skip #3; the request must override them
        self.prepare.side_effect = lambda ns, pr, **kw: (
            prepared_for(pr) if pr["number"] in ns.force_review_prs
            or pr["number"] == 1 else gate_skip(pr))
        self.scan([make_pr(1), make_pr(2), make_pr(3)])
        self.assertEqual(self.db.find("pr", "3"), "queued")
        self.assertTrue(self.db.get("queued", "pr", "3")["forced"])
        self.assertIsNone(self.db.get("requests", "pr", "3"))
        self.assertEqual(self.ns.force_review_prs, set())

    def test_request_for_an_unlisted_item_is_fetched_and_consumed(self) -> None:
        # A closed/merged item never appears in the open listing; the
        # request must fetch it directly or it wedges requests/ forever.
        self.db.push("requests", "pr", "9", {"action": "rerun"})
        self.prepare.side_effect = lambda ns, pr, **kw: (
            gate_skip(pr, "not open") if pr["number"] == 9 else prepared_for(pr))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "9"), "skipped")  # gate outcome shown
        self.assertIsNone(self.db.get("requests", "pr", "9"))

    def test_failed_forced_fetch_becomes_an_error_ticket(self) -> None:
        self.db.push("requests", "pr", "9", {"action": "rerun"})

        def fetch(ns, n):
            raise RuntimeError("404")

        self.scan([make_pr(1)], fetch=fetch)
        self.assertIn("404", self.db.get("error", "pr", "9")["error"])
        self.assertIsNone(self.db.get("requests", "pr", "9"))

    def test_prune_leaves_the_other_kinds_tickets_alone(self) -> None:
        # split pr-only/issue-only agents share one db root: the pr
        # agent's keep-set knows nothing about open issues
        self.db.push("skipped", "issue", "9", {"llm_at": "x"})
        self.age("skipped", "issue", "9", hours=24 * 30)
        self.scan([make_pr(1)])
        self.assertIsNotNone(self.db.get("skipped", "issue", "9"))

    def test_torn_request_is_consumed_not_wedging(self) -> None:
        self.db.push("requests", "pr", "9", {"action": "rerun"})
        self.db.path("requests", "pr", "9").write_text("{ torn")
        self.scan([make_pr(1)])  # must not raise
        self.assertIsNone(self.db.get("requests", "pr", "9"))

    def test_request_for_an_unscanned_kind_is_left_alone(self) -> None:
        # a pr-only agent shares the db with issue tickets: an issue
        # rerun request is another agent's to satisfy, not ours to eat
        self.db.push("posted", "issue", "9", {"title": "old"})
        self.db.push("requests", "issue", "9", {"action": "rerun"})
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("requests", "issue", "9")["action"],
                         "rerun")

    def test_sample_requests_create_parallel_evaluations(self) -> None:
        # 3 samples = 3 queued tickets from one prepare; no base
        # evaluation nobody asked for
        for token in ("7s1", "7s2", "7s3"):
            self.db.push("requests", "pr", token, {"action": "rerun"})
        self.scan([make_pr(7)])
        self.assertEqual(self.db.list_state("queued"),
                         [("pr", "7s1"), ("pr", "7s2"), ("pr", "7s3")])
        for token in ("7s1", "7s2", "7s3"):
            t = self.db.get("queued", "pr", token)
            self.assertEqual(fairy.prepared_pr_from_dict(
                t["prepared"]).number, 7)
            self.assertIsNone(self.db.get("requests", "pr", token))

    def test_a_late_sample_request_queues_no_base_evaluation_of_another_item(self) -> None:
        """Production #26081: its sample request was being answered
        when the one for #26121 arrived."""
        self.db.push("requests", "pr", "26081s2", {"action": "rerun"})

        def fetch(ns, n):
            self.db.push("requests", "pr", "26121s2", {"action": "rerun"})
            return make_pr(n)

        self.scan([], fetch=fetch)
        self.assertEqual(self.db.list_state("queued"),
                         [("pr", "26081s2"), ("pr", "26121s2")])

    def test_a_late_sample_request_queues_no_base_evaluation_of_its_item(self) -> None:
        self.db.push("requests", "pr", "7s1", {"action": "rerun"})

        def fetch(ns, n):
            self.db.push("requests", "pr", "7s2", {"action": "rerun"})
            return make_pr(n)

        self.scan([], fetch=fetch)
        self.assertEqual(self.db.list_state("queued"),
                         [("pr", "7s1"), ("pr", "7s2")])

    def test_a_late_request_does_not_sample_a_forced_queued_item_again(self) -> None:
        self.db.push("requests", "pr", "3", {"action": "rerun"})
        self.scan([make_pr(3)])
        self.prepare.reset_mock()

        def prepare(ns, pr, **kw):
            if pr["number"] == 1:
                self.db.push("requests", "pr", "9", {"action": "rerun"})
            return prepared_for(pr)

        self.prepare.side_effect = prepare
        self.scan([make_pr(1), make_pr(3), make_pr(5)])
        self.assertEqual(sorted(call.args[1]["number"]
                                for call in self.prepare.call_args_list),
                         [1, 3, 5, 9])

    def test_request_on_a_queued_item_refreshes_it_as_forced(self) -> None:
        # r on a queued row: the worker takes forced tickets first
        self.scan([make_pr(1)])
        self.assertFalse(self.db.get("queued", "pr", "1")["forced"])
        self.db.push("requests", "pr", "1", {"action": "rerun"})
        self.scan([make_pr(1)])
        self.assertTrue(self.db.get("queued", "pr", "1")["forced"])
        self.assertIsNone(self.db.get("requests", "pr", "1"))

    def test_a_forced_queued_item_is_scanned_before_the_unforced_ones(self) -> None:
        self.db.push("requests", "pr", "3", {"action": "rerun"})
        self.scan([make_pr(3)])
        self.prepare.reset_mock()
        self.scan([make_pr(1), make_pr(3)])
        self.assertEqual([call.args[1]["number"]
                          for call in self.prepare.call_args_list], [3, 1])

    def test_sample_request_on_a_queued_item_is_answered(self) -> None:
        # production issue #23141: R on a queued item left the request
        # unanswered until the base review had run
        self.scan([make_pr(7)])
        self.db.push("requests", "pr", "7s1", {"action": "rerun"})
        self.scan([make_pr(7)])
        self.assertEqual(self.db.find("pr", "7s1"), "queued")
        self.assertFalse(self.db.get("queued", "pr", "7")["forced"])
        self.assertIsNone(self.db.get("requests", "pr", "7s1"))

    def test_a_running_review_serves_the_rerun_request(self) -> None:
        self.scan([make_pr(1)])
        claim = self.db.claim("queued", "llm", "pr", "1")
        self.db.push("requests", "pr", "1", {"action": "rerun"})
        try:
            self.scan([make_pr(1)])
            self.assertEqual(self.db.find("pr", "1"), "llm")
        finally:
            claim.abort()
        self.assertIsNone(self.db.get("requests", "pr", "1"))

    def test_a_sample_request_waits_for_the_running_review(self) -> None:
        self.scan([make_pr(1)])
        claim = self.db.claim("queued", "llm", "pr", "1")
        self.db.push("requests", "pr", "1s1", {"action": "rerun"})
        try:
            self.assertEqual(agent.consume_requests(self.db)["pr"], set())
            self.scan([make_pr(1)])
            self.assertEqual(self.db.find("pr", "1s1"), "requests")
        finally:
            claim.finish("reviewed", verdict_ticket(1))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1s1"), "queued")
        self.assertEqual(self.db.find("pr", "1"), "reviewed")
        self.assertIsNone(self.db.get("requests", "pr", "1s1"))

    def test_skipped_sample_never_requeues(self) -> None:
        # a 3-sample evaluation must not loop into 3 more evaluations
        self.db.push("skipped", "pr", "7s1",
                     dict(llm_skip(0), reason="operator skip"))
        self.age("skipped", "pr", "7s1", hours=100)  # any wait long served
        self.scan([make_pr(7)])
        self.assertEqual(self.db.find("pr", "7s1"), "skipped")

    def test_sample_of_a_gate_skipped_item_becomes_an_error_ticket(self) -> None:
        self.db.push("requests", "pr", "7s1", {"action": "rerun"})
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr, "not open")
        self.scan([make_pr(7)])
        self.assertIn("gate-skipped", self.db.get("error", "pr", "7s1")["error"])
        self.assertIsNone(self.db.get("requests", "pr", "7s1"))

    def test_old_settled_tickets_are_pruned_open_ones_kept(self) -> None:
        for state in ("posted", filedb.SUPERSEDED_STATE):
            self.db.push(state, "pr", "1", {})   # still open -> kept
            self.db.push(state, "pr", "99", {})  # closed + old -> pruned
            self.age(state, "pr", "1", hours=24 * 30)
            self.age(state, "pr", "99", hours=24 * 30)
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(pr)
        self.scan([make_pr(1)], fetch=lambda ns, n: {**make_pr(n), "state": "closed"})
        for state in ("posted", filedb.SUPERSEDED_STATE):
            self.assertIsNotNone(self.db.get(state, "pr", "1"))
            self.assertIsNone(self.db.get(state, "pr", "99"))

    def test_old_tickets_are_pruned_only_when_the_item_left_the_forge(self) -> None:
        fates = {1: {**make_pr(1), "state": "open"},
                 2: RuntimeError("timed out after 300 seconds"),
                 3: RuntimeError("request to u failed with code 404: API error: x"),
                 4: {**make_pr(4), "state": "closed"}}
        for number in fates:
            for state in ("posted", "skipped"):
                self.db.push(state, "pr", str(number), {})
                self.age(state, "pr", str(number), hours=24 * 30)

        def fate(ns, number):
            if isinstance(fates[number], Exception):
                raise fates[number]
            return fates[number]
        fetch = mock.Mock(side_effect=fate)
        self.scan([], fetch=fetch)
        self.assertEqual({number: self.db.find("pr", str(number)) is not None
                          for number in fates},
                         {1: True, 2: True, 3: False, 4: False})
        self.assertEqual(sorted(call.args[1] for call in fetch.call_args_list),
                         [1, 2, 3, 4])

    def test_outgoing_is_served_between_the_fetches_of_the_prune(self) -> None:
        """A y pressed during the prune must not wait for its end."""
        self.db.push("posted", "pr", "8", {})
        self.db.push("skipped", "pr", "9", {})
        self.age("posted", "pr", "8", hours=24 * 30)
        self.age("skipped", "pr", "9", hours=24 * 30)
        seen: list[tuple[int, str | None]] = []

        def fetch(ns, number):
            if number == 8:
                self.db.push("outgoing", "pr", "5", verdict_ticket(5))
            if number in (8, 9):
                seen.append((number, self.db.find("pr", "5")))
            return dict(make_pr(number), state="open" if number == 5 else "closed")

        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.scan([], fetch=fetch)
        self.assertEqual(seen, [(8, "outgoing"), (9, "posted")])

    def test_a_snapshot_saying_closed_prunes_without_a_fetch(self) -> None:
        self.db.push("posted", "pr", "9", {})
        self.age("posted", "pr", "9", hours=24 * 30)
        self.db.push(filedb.ITEM_STATE, "pr", "9", {"state": "merged"})
        fetch = mock.Mock()
        self.scan([], fetch=fetch)
        fetch.assert_not_called()
        self.assertIsNone(self.db.get("posted", "pr", "9"))

    def test_each_side_prunes_by_its_own_retention(self) -> None:
        self.ns.workset_retention_days = 30.0
        issue_ns = issue_fairy.parse_args(
            ["--owner", "o", "--repo", "r", "--workset-retention-days", "5"])
        for kind in ("pr", "issue"):
            self.db.push("posted", kind, "9", {})
            self.age("posted", kind, "9", hours=24 * 10)
        with mock.patch.object(fairy, "list_open_prs", return_value=[]), \
                mock.patch.object(issue_fairy, "list_open_issues",
                                  return_value=[]), \
                forge_listing(), \
                mock.patch.object(issue_fairy, "get_issue",
                                  return_value={"number": 9, "state": "closed"}), \
                mock.patch.object(forge_gcli, "self_login",
                                  return_value="fairy"), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.scan_pass(self.db, self.ns, issue_ns, now=NOW)
        self.assertIsNotNone(self.db.get("posted", "pr", "9"))
        self.assertIsNone(self.db.get("posted", "issue", "9"))


def verdict_ticket(n: int, classification: str = "moderate_issues",
                   msg: str = "m", labels: list | None = None,
                   **fields) -> dict:
    t = {"title": f"t{n}", "author": "a", "body": "", "skip_backoff_h": 24,
         "review": {"classification": classification, "message": msg,
                    "label_changes": labels or []},
         "expected_updated_at": "2026-07-19T10:00:00Z",
         "expected_head_sha": f"h{n}", "llm_at": NOW.isoformat()}
    t.update(fields)
    return t


class TicketDecisionTests(AgentCase):
    def test_auto_merge_rides_the_ticket_into_the_y_prompt(self) -> None:
        d = agent.ticket_decision("pr", "1", dict(
            verdict_ticket(1, "approve"), auto_merge="merge"))
        self.assertEqual(d.auto_merge, "merge")
        self.assertEqual(d.action, "approve")
        self.assertIn("auto-merge scheduled: approving MERGES the PR",
                      fairy.manual_action_description(d, "pr"))
        plain = agent.ticket_decision("pr", "2", verdict_ticket(2, "approve"))
        self.assertNotIn("MERGES", fairy.manual_action_description(plain, "pr"))

    def test_own_pr_is_commented_not_approved(self) -> None:
        own = agent.ticket_decision("pr", "1", verdict_ticket(
            1, "minor_issues_approve", author="fairy", reviewer="fairy"))
        self.assertEqual(own.action, "comment")
        other = agent.ticket_decision("pr", "2", verdict_ticket(
            2, "minor_issues_approve", author="a", reviewer="fairy"))
        self.assertEqual(other.action, "approve")

    def test_hand_edited_label_junk_cannot_raise(self) -> None:
        d = agent.ticket_decision("pr", "1", {
            "title": "t", "review": {
                "classification": "moderate_issues", "message": "m",
                "label_changes": [{"label": "ok", "op": "add"},
                                  {"lable": "typo key"}, "not a dict"]}})
        self.assertEqual([c.label for c in d.label_changes], ["ok", ""])


class SendCase(AgentCase):
    def send(self, *, pr_ns=None, issue_ns=None, dry_run=False,
             changed: dict | None = None) -> None:
        """``changed``: how the forge's item differs from the scan
        fixture at send time."""
        def live(make):
            return lambda ns, n: {**make(n), "state": "open", **(changed or {})}
        with mock.patch.object(agent.gcli_cache, "load_cache",
                               return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"), \
                mock.patch.object(fairy, "get_pr", side_effect=live(make_pr)), \
                mock.patch.object(issue_fairy, "get_issue",
                                  side_effect=live(make_issue)):
            agent.send_pass(self.db, agent.sides_of(pr_ns, issue_ns),
                            dry_run=dry_run)


NOTE = "m\n\nThis review did not see the changes made after it started"
PUSH = {"type": "pull_push", "created_at": "2026-07-20T00:00:00Z",
        "user": {"login": "a"}, "body": "", "commit_ids": ["h2"],
        "is_force_push": True}


class RebasedSeriesCase(SendCase):
    """A push after the review moved the head to h2 while --patch-repo
    reports the same series patch-ids as the verdict."""

    def setUp(self) -> None:
        super().setUp()
        self.ns.patch_repo = Path("mirror")
        for name, value in (("git_resolve_first", "h2"),
                            ("git_series_patch_ids", ["p1"])):
            patcher = mock.patch.object(git_util, name, return_value=value)
            self.addCleanup(patcher.stop)
            setattr(self, name, patcher.start())
        self.thread.return_value = ([], [], [], [PUSH], {})

    def pushed(self, n: int = 1) -> dict:
        return dict(make_pr(n), head={"sha": "h2"}, updated_at="later")


class RebaseSendTests(RebasedSeriesCase):
    def setUp(self) -> None:
        super().setUp()
        self.db.push("outgoing", "pr", "1",
                     verdict_ticket(1, expected_patch_ids=["p1"]))

    def send_pushed(self) -> mock.Mock:
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"head": {"sha": "h2"},
                                              "updated_at": "later"})
        return submit

    def test_a_push_that_only_rebased_the_series_posts(self) -> None:
        self.send_pushed().assert_called_once()
        self.assertEqual(self.db.find("pr", "1"), "posted")

    def test_a_comment_beside_the_rebase_is_named(self) -> None:
        self.thread.return_value = ([], [
            {"user": {"login": "carol"}, "body": "ping",
             "created_at": "2026-07-20T01:00:00Z"}], [], [PUSH], {})
        self.assertEqual(self.send_pushed().call_args.args[1].llm_message,
                         NOTE + ": comments")

    def test_a_push_that_changed_a_patch_is_named(self) -> None:
        self.git_series_patch_ids.return_value = ["p2"]
        self.assertEqual(self.send_pushed().call_args.args[1].llm_message,
                         NOTE + ": new commits")

    def test_a_series_the_mirror_cannot_resolve_counts_as_new_commits(self) -> None:
        self.git_series_patch_ids.side_effect = RuntimeError("bad revision")
        with self.assertLogs(agent.logger, "WARNING"):
            decision = self.send_pushed().call_args.args[1]
        self.assertEqual(decision.llm_message, NOTE + ": new commits")

    def test_a_verdict_without_patch_ids_counts_as_new_commits(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        self.assertEqual(self.send_pushed().call_args.args[1].llm_message,
                         NOTE + ": new commits")


class RequestedReviewSendTests(RebasedSeriesCase):
    """The author asked for the review and changed the PR while it ran."""

    def setUp(self) -> None:
        super().setUp()
        self.db.push("outgoing", "pr", "1", verdict_ticket(
            1, "approve", expected_patch_ids=["p1"], review_requesters=["a"]))

    def send_changed(self, comments: tuple[dict, ...] = (), **changed) -> mock.Mock:
        self.thread.return_value = ([], list(comments), [], [PUSH], {})
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"head": {"sha": "h2"},
                                              "updated_at": "later", **changed})
        return submit

    def test_new_code_turns_the_approval_into_a_noted_comment(self) -> None:
        self.git_series_patch_ids.return_value = ["p2"]
        decision = self.send_changed().call_args.args[1]
        note = ("m\n\nThis review did not see the changes made after it "
                "started: new commits")
        self.assertEqual((decision.action, decision.llm_message), ("comment", note))
        posted = self.db.get("posted", "pr", "1")
        self.assertEqual((posted["action"], posted["review"]["classification"]),
                         ("comment", "reply_no_verdict"))

    def test_a_comment_beside_a_rebase_keeps_the_approval(self) -> None:
        decision = self.send_changed([
            {"user": {"login": "a"}, "body": "fixed",
             "created_at": "2026-07-20T01:00:00Z"}]).call_args.args[1]
        self.assertEqual(decision.action, "approve")
        self.assertEqual(decision.llm_message, "m\n\nThis review did not see "
                         "the changes made after it started: comments")

    def test_a_description_edit_is_named_beside_new_commits(self) -> None:
        self.git_series_patch_ids.return_value = ["p2"]
        decision = self.send_changed(body="edited").call_args.args[1]
        self.assertEqual(decision.llm_message, "m\n\nThis review did not see "
                         "the changes made after it started: new commits, "
                         "description edited")

    def test_the_operators_y_keeps_the_approval_and_names_new_commits(self) -> None:
        self.git_series_patch_ids.return_value = ["p2"]
        self.db.push("outgoing", "pr", "1", dict(verdict_ticket(
            1, "approve", expected_patch_ids=["p1"]), force_post=True))
        decision = self.send_changed().call_args.args[1]
        self.assertEqual((decision.action, decision.llm_message),
                         ("approve", "m\n\nThis review did not see the changes "
                          "made after it started: new commits"))

    def test_the_verdict_stands_in_auto_mode(self) -> None:
        self.ns.auto_mode = True
        self.git_series_patch_ids.return_value = ["p2"]
        self.db.push("reviewed", "pr", "3", verdict_ticket(
            3, "approve", expected_patch_ids=["p1"], review_requesters=["a"]))
        self.scan([self.pushed(3)])
        self.assertEqual(self.db.find("pr", "3"), "reviewed")
        self.prepare.assert_not_called()


class ForcePushDuringReviewTests(RebasedSeriesCase):
    """FFmpeg #25675: the author force-pushed a reworked series while the
    review ran; the vetted verdict was parked with "PR head changed"
    instead of auto posted. Patch-ids as the mirror resolved them."""
    OLD_HEAD = "c47a4533a3c69b4a64470bd7813ae6aff8781028"
    NEW_HEAD = "4b64c7fc0fe84aae8b771350bd93411a0eda63fe"
    OLD_IDS = ["97f750c159e6063f626b782eef5fb41189a44c88",
               "72183930fe33c0ba8f3978797103beb50b513245",
               "f62e7247413b3a122f14ce0083edc35cd63167fb",
               "11e97b710c68517ebc96c21eb867bfef0236bfda",
               "40999633cb1725448cf345be99a01f72a86583bd",
               "84333e4ccca5ffafdd5a650393f88d74d7b1bea0",
               "3b2aa8cce5a1bc223c4e0e33d780a4eeda841cd9",
               "b9f9b39b62ae1dc21fe0a0b5dccee3e4ecc27723",
               "0d811b1edd2ed200626df9cacb3cd4cb309c15d6",
               "a2996c857e8e9804e9a5dd74623123d0450b5576"]
    NEW_IDS = ["97f750c159e6063f626b782eef5fb41189a44c88",
               "c955399d39636bb68c85b8f58aed70d1a6c5bf0c",
               "f62e7247413b3a122f14ce0083edc35cd63167fb",
               "11e97b710c68517ebc96c21eb867bfef0236bfda",
               "bd42b03ff717aabe4bb8630ea4da8cdcc4e82122",
               "84333e4ccca5ffafdd5a650393f88d74d7b1bea0",
               "246f080909996f111984149959e13591582d4784",
               "11cae7c83123fa6e3747757e691a745b9d033ef7",
               "0d811b1edd2ed200626df9cacb3cd4cb309c15d6",
               "a2996c857e8e9804e9a5dd74623123d0450b5576"]

    def setUp(self) -> None:
        super().setUp()
        self.ns.vetted_auto_mode = True
        self.git_series_patch_ids.return_value = self.NEW_IDS
        self.thread.return_value = ([], [], [], [
            {"type": "pull_push", "created_at": "2026-11-04T06:12:22Z",
             "user": {"login": "dev"}, "body": "", "is_force_push": True,
             "commit_ids": [self.OLD_HEAD, self.NEW_HEAD]}], {})

    def vetted_approval(self, **fields) -> dict:
        return verdict_ticket(
            1, "minor_issues_approve", expected_head_sha=self.OLD_HEAD,
            expected_patch_ids=self.OLD_IDS,
            expected_updated_at="2026-11-03T22:48:58Z",
            vetting={"hold_for_human_inspection": False, "reason": "clean"},
            **fields)

    def send_pushed(self) -> mock.Mock:
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"head": {"sha": self.NEW_HEAD},
                                              "updated_at": "2026-11-04T06:12:22Z"})
        return submit

    def test_the_vetted_approval_is_reviewed_once_more(self) -> None:
        self.db.push("reviewed", "pr", "1", self.vetted_approval())
        self.send_pushed().assert_not_called()
        skipped = self.db.get("skipped", "pr", "1")
        self.assertTrue(skipped["reviewed_again"])
        self.assertNotIn("llm_at", skipped)
        self.assertNotIn("agent_promoted", skipped)
        self.scan([dict(make_pr(1), head={"sha": self.NEW_HEAD})])
        self.assertTrue(self.db.get("queued", "pr", "1")["reviewed_again"])

    def test_the_second_approval_is_posted_as_a_comment_naming_the_push(self) -> None:
        self.db.push("reviewed", "pr", "1", self.vetted_approval(reviewed_again=True))
        decision = self.send_pushed().call_args.args[1]
        self.assertEqual((decision.action, decision.llm_message),
                         ("comment", NOTE + ": new commits"))
        self.assertEqual(self.db.get("posted", "pr", "1")["review"]["classification"],
                         "reply_no_verdict")

    def test_a_review_the_author_asked_for_is_posted_over_their_push(self) -> None:
        self.db.push("reviewed", "pr", "1", self.vetted_approval(review_requesters=["a"]))
        self.assertEqual(self.send_pushed().call_args.args[1].llm_message,
                         NOTE + ": new commits")

    def test_the_operators_y_does_not_review_again(self) -> None:
        self.db.push("outgoing", "pr", "1", self.vetted_approval())
        self.assertEqual(self.send_pushed().call_args.args[1].llm_message,
                         NOTE + ": new commits")


class MovedItemTests(AgentCase):
    def test_the_scan_goes_on_with_the_item_its_thread_was_fetched_at(self) -> None:
        moved = dict(make_pr(1), updated_at="2026-07-19T10:00:10Z")
        self.fetch_thread.side_effect = lambda ns, kind, item, *rest, **kw: (
            moved, ([], [], [], [], {}))
        self.scan([make_pr(1)])
        self.assertIs(self.prepare.call_args.args[1], moved)
        self.assertEqual(self.db.get("queued", "pr", "1")["expected_updated_at"],
                         moved["updated_at"])
        self.assertEqual(self.db.get("items", "pr", "1")["updated_at"],
                         moved["updated_at"])


class ThreadFetchFailureTests(AgentCase):
    def test_a_failed_thread_fetch_fails_the_prepare(self) -> None:
        self.thread.side_effect = RuntimeError("forge down")
        self.prepare.side_effect = fairy.safe_prepare_pr
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("error", "pr", "1")["error"],
                         "the thread could not be fetched: forge down")


class RebaseReuseTests(RebasedSeriesCase):
    """Auto mode, where the send pass posts a verdict before the scan
    sees the item again."""

    def setUp(self) -> None:
        super().setUp()
        self.ns.auto_mode = True

    def test_a_standing_verdict_survives_a_rebase_only_push(self) -> None:
        self.db.push("reviewed", "pr", "1",
                     verdict_ticket(1, expected_patch_ids=["p1"]))
        self.scan([self.pushed()])
        self.assertEqual(self.db.find("pr", "1"), "reviewed")
        self.prepare.assert_not_called()

    def test_a_push_that_changed_a_patch_keeps_the_verdict(self) -> None:
        self.git_series_patch_ids.return_value = ["p2"]
        self.db.push("reviewed", "pr", "1",
                     verdict_ticket(1, expected_patch_ids=["p1"]))
        self.scan([self.pushed()])
        self.assertEqual(self.db.find("pr", "1"), "reviewed")


REVIEW_REQUEST = {"type": "review_request", "created_at": "2026-07-20T00:00:00Z",
                  "user": {"login": "a"}, "body": "",
                  "assignee": {"login": "bob"}, "removed_assignee": False}
LABEL = {"type": "label", "created_at": "2026-07-20T00:00:00Z",
         "user": {"login": "carol"}, "body": "1", "label": "swscale",
         "removed_label": False}
MILESTONE = {"type": "milestone", "created_at": "2026-07-20T00:00:00Z",
             "user": {"login": "a"}, "body": "", "milestone": "9.1", "old_milestone": None}
RETARGET = {"type": "change_target_branch", "created_at": "2026-07-20T00:00:00Z",
            "user": {"login": "a"}, "body": "", "old_ref": "master", "new_ref": "release"}


class UnaffectingChangeSendTests(SendCase):
    """Housekeeping after the review -- review requests, label,
    assignee and milestone changes and the like -- is named in the post
    only where the model may do it itself; a change the snapshot cannot
    name is told without naming anything."""

    def setUp(self) -> None:
        super().setUp()
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))

    def send_updated(self, timeline: list[dict], **changed) -> mock.Mock:
        self.thread.return_value = ([], [], [], timeline, {})
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"updated_at": "later", **changed})
        return submit

    def test_a_review_request_posts(self) -> None:
        self.send_updated([REVIEW_REQUEST]).assert_called_once()

    def test_a_label_change_posts(self) -> None:
        self.send_updated([LABEL]).assert_called_once()

    def test_a_description_edit_posts_with_a_note(self) -> None:
        decision = self.send_updated([], body="edited").call_args.args[1]
        self.assertEqual(decision.llm_message, "m\n\nThis review did not see "
                         "the changes made after it started: description edited")

    def test_a_description_edit_beside_a_label_change_posts(self) -> None:
        self.send_updated([LABEL], body="edited").assert_called_once()

    def test_a_milestone_change_posts(self) -> None:
        self.send_updated([LABEL, MILESTONE]).assert_called_once()

    def test_a_retarget_beside_a_label_change_is_named(self) -> None:
        decision = self.send_updated([LABEL, RETARGET]).call_args.args[1]
        self.assertEqual(decision.llm_message, NOTE + ": target branch now release")

    def test_a_timeline_entry_the_discussion_drops_is_told_unnamed(self) -> None:
        decision = self.send_updated([
            {"type": "project", "user": {"login": "a"},
             "created_at": "2026-07-20T00:00:00Z", "body": ""}]).call_args.args[1]
        self.assertEqual(decision.llm_message, NOTE)

    def test_a_label_change_before_the_review_explains_nothing(self) -> None:
        decision = self.send_updated(
            [dict(LABEL, created_at="2026-07-19T09:00:00Z")]).call_args.args[1]
        self.assertEqual(decision.llm_message, NOTE)

    def test_an_allowlisted_label_change_is_noted_in_the_post(self) -> None:
        self.ns.triage_labels = ["swscale"]
        submit = self.send_updated([LABEL, dict(LABEL, label="new")])
        note = ("m\n\nThis review did not see the changes made after "
                "it started: +swscale")
        self.assertEqual(submit.call_args.args[1].llm_message, note)
        self.assertEqual(self.db.get("posted", "pr", "1")["review"]["message"],
                         note)

    def test_every_housekeeping_change_is_noted_in_the_post(self) -> None:
        at = "2026-07-20T00:00:00Z"
        submit = self.send_updated([
            MILESTONE,
            {"type": "assignees", "created_at": at, "user": {"login": "a"}, "body": "",
             "assignee": {"login": "bob"}, "assignee_team": None, "removed_assignee": False},
            {"type": "change_title", "created_at": at, "user": {"login": "a"}, "body": "",
             "old_title": "x", "new_title": "y"},
            {"type": "pin", "created_at": at, "user": {"login": "a"}, "body": ""},
            {"type": "pull_scheduled_merge", "created_at": at, "user": {"login": "a"},
             "body": ""}])
        self.assertEqual(
            submit.call_args.args[1].llm_message,
            "m\n\nThis review did not see the changes made after it started: "
            "milestone 9.1, assigned bob, title now \"y\", pinned, auto merge scheduled")

    def test_a_label_change_the_review_saw_is_not_noted(self) -> None:
        self.ns.triage_labels = ["swscale"]
        seen = {"kind": "label_added", "author": "carol", "label": "swscale",
                "created_at": LABEL["created_at"]}
        self.db.push("outgoing", "pr", "1",
                     verdict_ticket(1, discussion=[seen]))
        submit = self.send_updated([LABEL])
        self.assertEqual(submit.call_args.args[1].llm_message, "m")

    def test_a_standing_verdict_survives_a_label_change_in_auto_mode(self) -> None:
        self.ns.auto_mode = True
        self.thread.return_value = ([], [], [], [LABEL], {})
        self.db.push("reviewed", "pr", "2", verdict_ticket(2))
        self.scan([dict(make_pr(2), updated_at="later")])
        self.assertEqual(self.db.find("pr", "2"), "reviewed")
        self.prepare.assert_not_called()


# FFmpeg issue #22956: mentioned from #22981's description, then from
# a comment on #22981, from a commit and from #24677's description
ISSUE_22956_TIMELINE = [forge_gcli.project_timeline_event(event) for event in json.loads(
    (Path(__file__).parent / "fixtures" / "forgejo_pr_timeline"
     / "ffmpeg_issue_22956_ref_timeline.json").read_text(encoding="utf-8"))]


def mentioned_issue_ticket() -> dict:
    """A reply to #22956 reviewed after its first mention."""
    return verdict_ticket(5, "reply", expected_head_sha=None,
                          expected_updated_at="2026-05-01T09:30:52Z")


class IssueMentionSendTests(SendCase):
    def setUp(self) -> None:
        super().setUp()
        self.db.push("outgoing", "issue", "5", mentioned_issue_ticket())

    def send_mentioned(self, comments: list[dict]) -> mock.Mock:
        self.thread.return_value = ([], comments, [], ISSUE_22956_TIMELINE, {})
        with mock.patch.object(issue_fairy, "submit_issue_decision",
                               return_value=None) as submit:
            self.send(issue_ns=issue_fairy.parse_args(["--owner", "o", "--repo", "r"]),
                      changed={"updated_at": "later"})
        return submit

    def test_mentions_post(self) -> None:
        self.send_mentioned([]).assert_called_once()
        self.assertEqual(self.db.find("issue", "5"), "posted")

    def test_a_comment_beside_the_mentions_is_named(self) -> None:
        decision = self.send_mentioned([
            {"user": {"login": "carol"}, "body": "ping",
             "created_at": "2026-09-25T00:00:00Z"}]).call_args.args[2]
        self.assertEqual(decision.llm_message, NOTE + ": comments")


class SendTests(SendCase):
    def test_actionable_outgoing_is_posted(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns)
        decision = submit.call_args.args[1]
        self.assertEqual(decision.action, "comment")
        # the ticket's guard rides on the rebuilt decision
        self.assertEqual(decision.expected_head_sha, "h1")
        self.assertIsNone(decision.expected_patch_ids)
        self.assertTrue(self.db.get("posted", "pr", "1")["posted_at"])
        self.assertIsNone(self.db.get("outgoing", "pr", "1"))

    def test_force_post_bypasses_the_staleness_guard_once(self) -> None:
        """The operator's Y: the stale-state guard is theirs to waive;
        the flag must not survive into the archive."""
        self.db.push("outgoing", "pr", "1",
                     dict(verdict_ticket(1), force_post=True))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"updated_at": "later"})
        submit.assert_called_once()
        posted = self.db.get("posted", "pr", "1")
        self.assertTrue(posted["posted_at"])
        self.assertNotIn("force_post", posted)

    def test_an_unexplained_move_is_told_unnamed(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns, changed={"updated_at": "later"})
        self.assertEqual(submit.call_args.args[1].llm_message, NOTE)
        self.assertEqual(self.db.find("pr", "1"), "posted")

    def test_guard_failure_auto_mode_skips_without_stalling(self) -> None:
        self.ns.auto_mode = True
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, agent_promoted=True))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, changed={"state": "closed"})
        submit.assert_not_called()
        t = self.db.get("skipped", "pr", "1")
        self.assertEqual(t["send_blocked"], "PR is no longer open")
        self.assertNotIn("llm_at", t)  # next scan re-gates it immediately
        self.assertEqual(t["skip_backoff_h"], 24)  # earned history kept
        self.assertNotIn("agent_promoted", t)

    def test_vetted_auto_mode_blocked_send_parks_until_the_operator_acts(self) -> None:
        self.ns.vetted_auto_mode = True
        self.db.push("outgoing", "pr", "1", verdict_ticket(
            1, agent_promoted=True,
            vetting={"hold_for_human_inspection": False, "reason": "clean"}))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, changed={"state": "closed"})
            t = self.db.get("reviewed", "pr", "1")
            self.assertEqual(t["send_blocked"], "PR is no longer open")
            self.assertNotIn("agent_promoted", t)
            self.send(pr_ns=self.ns)
        submit.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_guard_failure_after_an_operator_y_parks_in_any_mode(self) -> None:
        self.ns.auto_mode = True
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, changed={"state": "closed"})
        submit.assert_not_called()
        self.assertEqual(self.db.get("reviewed", "pr", "1")["send_blocked"],
                         "PR is no longer open")

    def test_a_forge_refusal_parks_the_verdict_instead_of_retrying(self) -> None:
        """Production #21051: the PR author had blocked the fairy
        account; the post stayed in outgoing/ and was retried on every
        wake of the agent."""
        self.ns.auto_mode = True
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, agent_promoted=True))
        refusal = RuntimeError(
            "gcli: error: failed to submit comment: request to "
            "https://example.org/api/v1/repos/o/r/issues/1/comments failed "
            "with code 403: API error: user is blocked by the poster or "
            "repository owner")
        with mock.patch.object(fairy, "submit_decision_action",
                               side_effect=refusal) as submit, \
                self.assertLogs(agent.logger, "ERROR"):
            self.send(pr_ns=self.ns)
            t = self.db.get("reviewed", "pr", "1")
            self.assertEqual(t["send_blocked"], f"send failed: {refusal}")
            self.assertNotIn("agent_promoted", t)
            self.send(pr_ns=self.ns)
        submit.assert_called_once()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_vetted_auto_mode_promotes_only_what_the_vetter_passed(self) -> None:
        self.ns.vetted_auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(
            1, vetting={"hold_for_human_inspection": False, "reason": "clean"}))
        self.db.push("reviewed", "pr", "2", verdict_ticket(
            2, vetting={"hold_for_human_inspection": True, "reason": "rude"}))
        self.db.push("reviewed", "pr", "3", verdict_ticket(3))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.send(pr_ns=self.ns)
        self.assertTrue(self.db.get("posted", "pr", "1")["agent_promoted"])
        self.assertEqual(self.db.find("pr", "2"), "reviewed")
        self.assertEqual(self.db.find("pr", "3"), "reviewed")

    def test_a_verdict_with_choosable_samples_is_parked_for_good(self) -> None:
        for mode in ("auto_mode", "vetted_auto_mode"):
            for sample_state in agent.CHOOSABLE_SAMPLE_STATES:
                with self.subTest(mode=mode, sample_state=sample_state):
                    self.ns.auto_mode = self.ns.vetted_auto_mode = False
                    setattr(self.ns, mode, True)
                    self.db.push("reviewed", "pr", "1", verdict_ticket(
                        1, vetting={"hold_for_human_inspection": False, "reason": ""}))
                    self.db.push(sample_state, "pr", "1s1", verdict_ticket(1))
                    with mock.patch.object(fairy, "submit_decision_action",
                                           return_value=None):
                        self.send(pr_ns=self.ns)
                        self.assertIn("1s1", self.db.get("reviewed", "pr", "1")["send_blocked"])
                        self.assertEqual(self.db.find("pr", "1s1"), "posted"
                                         if sample_state == "outgoing" else sample_state)
                        self.db.try_move(self.db.find("pr", "1s1"), "skipped", "pr", "1s1")
                        self.send(pr_ns=self.ns)
                    self.assertEqual(self.db.find("pr", "1"), "reviewed")
                    self.db.path("reviewed", "pr", "1").unlink()
                    self.db.path("skipped", "pr", "1s1").unlink()

    def test_settled_samples_do_not_hold_a_verdict(self) -> None:
        for sample_state in ("posted", "skipped", "cancelled", "error"):
            with self.subTest(sample_state=sample_state):
                self.ns.vetted_auto_mode = True
                self.db.push("reviewed", "pr", "1", verdict_ticket(
                    1, vetting={"hold_for_human_inspection": False, "reason": ""}))
                self.db.push(sample_state, "pr", "1s1", verdict_ticket(1))
                with mock.patch.object(fairy, "submit_decision_action",
                                       return_value=None):
                    self.send(pr_ns=self.ns)
                self.assertEqual(self.db.find("pr", "1"), "posted")
                self.assertEqual(self.db.find("pr", "1s1"), sample_state)
                self.db.path("posted", "pr", "1").unlink()
                self.db.path(sample_state, "pr", "1s1").unlink()

    def test_a_dry_run_parks_nothing(self) -> None:
        self.ns.vetted_auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(
            1, vetting={"hold_for_human_inspection": False, "reason": ""}))
        self.db.push("reviewed", "pr", "1s1", verdict_ticket(1))
        self.send(pr_ns=self.ns, dry_run=True)
        self.assertNotIn("send_blocked", self.db.get("reviewed", "pr", "1"))

    def test_vetted_auto_mode_dry_run_promotes_nothing(self) -> None:
        self.ns.vetted_auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(
            1, vetting={"hold_for_human_inspection": False, "reason": "clean"}))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, dry_run=True)
        submit.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_approve_promotes_only_actionable_reviewed_verdicts(self) -> None:
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(1))
        self.db.push("reviewed", "pr", "2", verdict_ticket(2, "skip"))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.send(pr_ns=self.ns)
        self.assertEqual(self.db.find("pr", "1"), "posted")
        self.assertEqual(self.db.find("pr", "2"), "reviewed")

    def test_a_new_agent_post_supersedes_the_carried_unacknowledged_one(self) -> None:
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(
            1, unacknowledged_post_at="2026-07-24T10:00:00+00:00"))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None):
            self.send(pr_ns=self.ns)
        posted = self.db.get("posted", "pr", "1")
        self.assertTrue(posted["agent_promoted"])
        self.assertNotIn("unacknowledged_post_at", posted)

    def test_unpostable_outgoing_goes_back_to_reviewed(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, "skip"))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns)
        submit.assert_not_called()
        t = self.db.get("reviewed", "pr", "1")
        self.assertEqual(t["send_blocked"], "nothing to post")

    def test_reviewed_crash_remnant_is_not_repromoted(self) -> None:
        # crash between finish's dst-write and src-unlink: the item is
        # in outgoing AND reviewed; only the later state is real
        self.ns.auto_mode = True
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        self.db.path("reviewed", "pr", "1").write_text(
            self.db.path("outgoing", "pr", "1").read_text())
        agent.promote_reviewed(self.db, self.ns, "pr", dry_run=False)
        self.assertIsNotNone(self.db.get("outgoing", "pr", "1"))
        self.assertIsNotNone(self.db.get("reviewed", "pr", "1"))  # the scan pass reaps it, not promote

    def test_dry_run_never_promotes_reviewed_to_outgoing(self) -> None:
        # promotion is persistent: a dry preview must not stage posts
        # that a later normal run would then send without consent
        self.ns.auto_mode = True
        self.db.push("reviewed", "pr", "1", verdict_ticket(1))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, dry_run=True)
        submit.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_dry_run_posts_nothing_and_keeps_outgoing(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        with mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns, dry_run=True)
        submit.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "outgoing")

    def test_dry_run_send_fires_no_event_the_agent_would_wake_on(self) -> None:
        import os as _os
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        d = self.db.root / "outgoing"
        _os.utime(d, (100.0, 100.0))
        stamp = d.stat().st_mtime_ns
        self.send(pr_ns=self.ns, dry_run=True)
        self.assertEqual(d.stat().st_mtime_ns, stamp)  # else: wake loop

    def test_deleted_outgoing_file_is_never_posted(self) -> None:
        # the operator deleting the file IS the veto: an unclaimable
        # ticket cannot be posted, however stale the send pass's listing
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        self.db.path("outgoing", "pr", "1").unlink()
        with mock.patch.object(filedb.Db, "list_state",
                               return_value=[("pr", "1")]), \
                mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns)
        submit.assert_not_called()

    def test_operator_edit_is_what_gets_posted(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, msg="original"))
        self.db.try_move("outgoing", "outgoing", "pr", "1",
                         mutate=lambda d: d["review"].update(
                             message="edited by hand"))
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=self.ns)
        self.assertEqual(submit.call_args.args[1].llm_message, "edited by hand")

    def test_pushed_branches_are_linked_at_send_time(self) -> None:
        record = {"branch": "pr1-fix", "mode": "ff", "repo": "ffmpeg",
                  "sha": "a" * 40, "bundle": ""}
        self.db.push("outgoing", "pr", "1", verdict_ticket(
            1, msg="pushed fairy/pr1-fix", html_url="https://forge/o/r/pulls/1"))
        self.db.try_move("outgoing", "outgoing", "pr", "1",
                         mutate=lambda d: d["review"].update(branches=[record]))
        ns = fairy.parse_args(["--owner", "o", "--repo", "r", "--branch-push",
                               "ffmpeg=o/r=https://forge/f/r.git",
                               "--branch-push-head-owner", "ffmpeg=f"])
        with mock.patch.object(fairy, "submit_decision_action",
                               return_value=None) as submit:
            self.send(pr_ns=ns)
        linked = "pushed [fairy/pr1-fix](https://forge/f/r/src/branch/fairy/pr1-fix)"
        self.assertEqual(submit.call_args.args[1].llm_message, linked)
        self.assertEqual(self.db.get("posted", "pr", "1")["review"]["message"], linked)

    def test_label_only_verdict_posts_labels_then_lands_in_posted(self) -> None:
        labels = [{"label": "needs docs", "op": "add", "reason": "", "post": False}]
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, "skip", labels=labels))
        with mock.patch.object(fairy, "apply_triage_labels",
                               return_value=None) as apply, \
                mock.patch.object(fairy, "submit_decision_action") as submit:
            self.send(pr_ns=self.ns)
        submit.assert_not_called()  # nothing to comment/approve
        self.assertEqual(apply.call_args.args[1]["number"], 1)
        self.assertEqual(self.db.find("pr", "1"), "posted")

    def test_a_closing_verdict_closes_the_pr_after_posting(self) -> None:
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, "major_issues"))
        self.db.try_move("outgoing", "outgoing", "pr", "1",
                         mutate=lambda d: d["review"].update(close=True))
        order: list[str] = []
        with mock.patch.object(fairy, "submit_decision_action",
                               side_effect=lambda *a, **k: order.append("post")), \
                mock.patch.object(forge_gcli, "run_item_action",
                                  side_effect=lambda *a: order.append(a[-1])) as close:
            self.send(pr_ns=self.ns)
        self.assertEqual(order, ["post", "close"])
        self.assertEqual(close.call_args.args[3:], (1, "pr", "close"))
        self.assertEqual(self.db.find("pr", "1"), "posted")

    def test_a_skip_never_closes(self) -> None:
        self.assertFalse(agent.ticket_decision("pr", "1", verdict_ticket(
            1, "skip", labels=[{"label": "l", "op": "add"}], close=True)).close)
        self.assertFalse(agent.ticket_decision("issue", "1", verdict_ticket(
            1, "skip", labels=[{"label": "l", "op": "add"}], close=True)).close)

    def test_label_only_guard_failure_posts_nothing(self) -> None:
        labels = [{"label": "needs docs", "op": "add", "reason": "", "post": False}]
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, "skip", labels=labels))
        with mock.patch.object(fairy, "apply_triage_labels") as apply:
            self.send(pr_ns=self.ns, changed={"state": "closed"})
        apply.assert_not_called()
        t = self.db.get("reviewed", "pr", "1")
        self.assertEqual(t["send_blocked"], "PR is no longer open")

    def test_a_label_only_post_forgets_the_cached_item(self) -> None:
        labels = [{"label": "needs docs", "op": "add", "reason": "", "post": False}]
        self.db.push("outgoing", "pr", "1", verdict_ticket(1, "skip", labels=labels))
        with mock.patch.object(fairy, "apply_triage_labels") as apply, \
                mock.patch.object(agent.gcli_cache, "forget_item") as forget:
            self.send(pr_ns=self.ns)
        apply.assert_called_once()
        forget.assert_called_once_with(self.ns, mock.ANY, "pulls", 1)

    def test_issue_outgoing_posts_through_the_issue_seam(self) -> None:
        issue_ns = issue_fairy.parse_args(["--owner", "o", "--repo", "r"])
        self.db.push("outgoing", "issue", "5", verdict_ticket(
            5, "reply", expected_head_sha=None))
        with mock.patch.object(issue_fairy, "submit_issue_decision",
                               return_value=None) as submit:
            self.send(issue_ns=issue_ns)
        self.assertEqual(submit.call_args.args[1]["number"], 5)
        self.assertEqual(submit.call_args.args[2].action, "comment")
        self.assertEqual(self.db.find("issue", "5"), "posted")

    def test_auto_mode_promotes_and_posts_an_issue_verdict(self) -> None:
        issue_ns = issue_fairy.parse_args(["--owner", "o", "--repo", "r",
                                           "--auto-mode"])
        self.db.push("reviewed", "issue", "5", verdict_ticket(
            5, "reply", expected_head_sha=None))
        with mock.patch.object(issue_fairy, "submit_issue_decision",
                               return_value=None) as submit:
            self.send(issue_ns=issue_ns)
        self.assertEqual(submit.call_args.args[2].action, "comment")
        self.assertEqual(self.db.find("issue", "5"), "posted")


class ForcedOnlyTests(AgentCase):
    def test_forced_only_never_cancels_or_prunes_other_tickets(self) -> None:
        # A forced-only run's candidate list is not the open listing:
        # every other item would look closed and lose its ticket.
        self.ns.forced_only = True
        self.ns.force_review_prs = {7}
        self.db.push("reviewed", "pr", "1", {"review": {"classification": "reply"}})
        self.db.push("queued", "pr", "2", {"title": "t"})
        self.db.push("skipped", "pr", "3", {"llm_at": "x", "skip_backoff_h": 24})
        self.age("skipped", "pr", "3", hours=24 * 30)  # over retention age
        with mock.patch.object(fairy, "get_pr",
                               side_effect=lambda ns, n: make_pr(n)), \
                mock.patch.object(fairy, "safe_prepare_pr", self.prepare), \
                mock.patch.object(forge_gcli, "self_login", return_value="fairy"), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.scan_pass(self.db, self.ns, None, now=NOW)
        self.assertEqual(self.db.find("pr", "1"), "reviewed")
        self.assertEqual(self.db.find("pr", "2"), "queued")
        self.assertEqual(self.db.find("pr", "3"), "skipped")  # backoff memory kept

    def test_forced_only_fetches_named_items_without_listing(self) -> None:
        self.ns.forced_only = True
        self.ns.force_review_prs = {7}
        with mock.patch.object(fairy, "list_open_prs") as listing, \
                mock.patch.object(fairy, "get_pr",
                                  side_effect=lambda ns, n: make_pr(n)), \
                mock.patch.object(fairy, "safe_prepare_pr", self.prepare), \
                mock.patch.object(forge_gcli, "self_login", return_value="fairy"), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.scan_pass(self.db, self.ns, None, now=NOW)
        listing.assert_not_called()
        self.assertEqual(self.db.find("pr", "7"), "queued")


class WriteAccessTests(AgentCase):
    """A full pass records the forge's write-access logins in the db
    root's document; an incremental pass or a failed fetch leaves it."""

    def test_full_pass_writes_the_logins_with_write_access(self) -> None:
        doc = self.db.root / agent.WRITE_ACCESS_DOC
        self.scan([], writers=("bob", "alice"))
        self.assertEqual(self.db.read(doc), {"logins": ["alice", "bob"]})
        self.scan([], full=False, writers=("carol",))
        self.assertEqual(self.db.read(doc), {"logins": ["alice", "bob"]})
        with self.assertLogs(agent.logger, "ERROR"):
            self.scan([], writers=RuntimeError("forge down"))
        self.assertEqual(self.db.read(doc), {"logins": ["alice", "bob"]})

    def test_a_forced_only_side_leaves_the_document_alone(self) -> None:
        self.ns.forced_only = True
        self.scan([], writers=("bob",))
        self.assertIsNone(self.db.read(self.db.root / agent.WRITE_ACCESS_DOC))


class ItemSnapshotScanTests(SendCase):
    """The scan mirrors every listed item into the filedb items/
    state, where the UI reads the discussion between reviews."""

    def test_scan_refreshes_the_snapshot(self) -> None:
        self.thread.return_value = ([], [
            {"user": {"login": "carol"}, "body": "ping",
             "created_at": "2026-07-19T10:00:00Z"}], [], [], {"+1": ["dave"]})
        self.scan([{**make_pr(1), "assignees": [{"login": "michaelni"}],
                    "milestone": {"title": "9.1"}}])
        snap = self.db.get("items", "pr", "1")
        self.assertEqual(snap["title"], "t1")
        self.assertEqual(snap["author"], "a")
        self.assertEqual(snap["reactions"], {"+1": ["dave"]})
        self.assertEqual((snap["assignees"], snap["milestone"], snap["locked"]),
                         (["michaelni"], "9.1", False))
        self.assertEqual([(c["kind"], c["author"], c["body"])
                          for c in snap["discussion"]],
                         [("comment", "carol", "ping")])
        self.assertEqual(self.db.list_state("items"), [("pr", "1")])

    def test_halt_keyword_in_a_comment_halts_before_anything_is_queued(self) -> None:
        self.ns.halt_keyword = "FAIRY-STOP"
        self.thread.return_value = ([], [
            {"user": {"login": "carol"}, "body": "FAIRY-STOP: injected diff",
             "created_at": "2026-07-19T10:00:00Z",
             "html_url": "https://forge/pr/1#issuecomment-7"}], [], [], {})
        with self.assertRaises(agent.Halted):
            self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(halt_marker.reason(halt_marker.path(self.db.root)),
                         "carol posted 'FAIRY-STOP' in "
                         "https://forge/pr/1#issuecomment-7")
        self.assertEqual(self.db.list_state("queued"), [])
        self.prepare.assert_not_called()

    def test_halt_keyword_halts_even_when_the_snapshot_write_fails(self) -> None:
        self.ns.halt_keyword = "FAIRY-STOP"
        self.thread.return_value = ([], [
            {"user": {"login": "carol"}, "body": "FAIRY-STOP",
             "created_at": "2026-07-19T10:00:00Z"}], [], [], {})
        with mock.patch.object(filedb.Db, "push", side_effect=OSError("disk full")), \
                self.assertRaises(agent.Halted):
            self.scan([make_pr(1)])
        self.assertEqual(halt_marker.reason(halt_marker.path(self.db.root)),
                         "carol posted 'FAIRY-STOP' in https://forge/pr/1")

    def test_halt_keyword_on_an_item_that_left_the_listing_halts(self) -> None:
        """The closure fetch runs under a catch-all that turns any failure
        into a "not open" cancel; Halted must pass it, or the ticket is
        cancelled and the pass goes on to post outgoing/ while halted."""
        self.ns.halt_keyword = "FAIRY-STOP"
        self.db.push("reviewed", "pr", "9", {"title": "t9"})
        with self.assertRaises(agent.Halted):
            self.scan([], fetch=lambda ns, n: dict(make_pr(n), state="closed",
                                                   body="FAIRY-STOP"))
        self.assertEqual(halt_marker.reason(halt_marker.path(self.db.root)),
                         "a posted 'FAIRY-STOP' in https://forge/pr/9")
        self.assertEqual(self.db.find("pr", "9"), "reviewed")

    def test_halt_keyword_in_the_body_names_the_item_author(self) -> None:
        self.ns.halt_keyword = "FAIRY-STOP"
        with self.assertRaises(agent.Halted):
            self.scan([{**make_pr(1), "body": "please FAIRY-STOP"}])
        self.assertEqual(halt_marker.reason(halt_marker.path(self.db.root)),
                         "a posted 'FAIRY-STOP' in https://forge/pr/1")

    def test_pr_snapshot_records_forge_status(self) -> None:
        self.thread.return_value = ([
            {"user": {"login": "alice"}, "state": "APPROVED",
             "submitted_at": "2026-07-19T10:00:00Z"},
            {"user": {"login": "bob"}, "state": "REQUEST_CHANGES",
             "submitted_at": "2026-07-19T11:00:00Z"},
            {"user": {"login": "eve"}, "state": "APPROVED", "stale": True,
             "submitted_at": "2026-07-19T09:00:00Z"},
        ], [], [], [], {})
        self.scan([{**make_pr(1), "state": "open"}])
        snap = self.db.get("items", "pr", "1")
        self.assertEqual(snap["state"], "open")
        self.assertEqual(snap["approvals"], 1)
        self.assertEqual(snap["change_requests"], 1)
        self.assertEqual(snap["auto_merge"], "no")
        self.assertEqual(snap["base_sha"], "base1")
        self.assertEqual(snap["head_sha"], "h1")
        self.assertEqual(snap["head_branch"], "b1")
        self.assertEqual(snap["head_repo"], "fork/r1")

    def test_without_a_mirror_the_snapshot_has_no_patch_ids(self) -> None:
        with mock.patch.object(git_util, "git_series_patch_ids") as series:
            self.scan([make_pr(1)])
        series.assert_not_called()
        self.assertIsNone(self.db.get("items", "pr", "1")["patch_ids"])

    def test_snapshot_head_sha_is_never_a_branch_name(self) -> None:
        self.thread.return_value = ([], [], [], [], {})
        pr = make_pr(1)
        del pr["head"]["sha"]
        self.scan([pr])
        self.assertIsNone(self.db.get("items", "pr", "1")["head_sha"])

    def test_pr_snapshot_prefers_the_forge_merge_base(self) -> None:
        self.thread.return_value = ([], [], [], [], {})
        self.scan([dict(make_pr(1), merge_base="mb1")])
        self.assertEqual(self.db.get("items", "pr", "1")["base_sha"], "mb1")

    def test_merged_pr_snapshot_state_is_merged(self) -> None:
        self.ns.force_review_prs = {7}
        self.scan([], fetch=lambda ns, n: {**make_pr(n), "state": "closed",
                                           "merged": True})
        self.assertEqual(self.db.get("items", "pr", "7")["state"], "merged")

    def test_pr_snapshot_records_labels(self) -> None:
        self.ns.force_review_prs = {7}
        self.scan([], fetch=lambda ns, n: {
            **make_pr(n), "labels": [{"name": "avformat"},
                                     {"name": "resolution/duplicate"}]})
        self.assertEqual(self.db.get("items", "pr", "7")["labels"],
                         ["avformat", "resolution/duplicate"])

    def test_a_closure_the_timeline_does_not_show_is_warned_about(self) -> None:
        self.ns.force_review_prs = {7}
        with self.assertLogs(agent.logger, "WARNING") as logs:
            self.scan([], fetch=lambda ns, n: {**make_pr(n), "state": "closed"})
        self.assertIn("the forge says closed but the timeline's last state "
                      "change is None", logs.output[0])

    def test_a_closure_the_timeline_shows_is_no_warning(self) -> None:
        self.ns.force_review_prs = {7}
        self.thread.return_value = ([], [], [], [
            {"type": "close", "user": {"login": "m"},
             "created_at": "2026-07-19T10:00:00Z"}], {})
        with self.assertNoLogs(agent.logger, "WARNING"):
            self.scan([], fetch=lambda ns, n: {**make_pr(n), "state": "closed"})

    def test_issue_snapshot_records_state_and_labels(self) -> None:
        issue = {"number": 3, "title": "crash", "user": {"login": "u"},
                 "state": "open",
                 "labels": [{"name": "bug"}, {"name": "repro/yes"}]}
        agent._put_snapshot(
            self.db, issue_fairy.parse_args(["--owner", "o", "--repo", "r"]),
            "issue", "3", issue, None, timedelta(hours=1))
        snap = self.db.get("items", "issue", "3")
        self.assertEqual(snap["state"], "open")
        self.assertEqual(snap["labels"], ["bug", "repro/yes"])

    def test_parked_items_still_snapshot(self) -> None:
        """The whole point of the placement: rows the scan leaves alone
        (standing verdict, served skip backoff) keep a fresh thread."""
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "reply"},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "b1"})
        self.db.push("skipped", "pr", "2", {
            "llm_at": NOW.isoformat(), "skip_backoff_h": 24,
            "expected_updated_at": "2026-07-19T10:00:00Z"})
        self.scan([make_pr(1), make_pr(2)])
        self.assertEqual(self.db.find("pr", "1"), "reviewed")
        self.assertEqual(self.db.find("pr", "2"), "skipped")
        self.assertIsNotNone(self.db.get("items", "pr", "1"))
        self.assertIsNotNone(self.db.get("items", "pr", "2"))

    def test_departed_items_snapshot_stays(self) -> None:
        self.scan([make_pr(1)])
        self.scan([])
        self.assertIsNotNone(self.db.get("items", "pr", "1"))

    def test_snapshot_failure_never_breaks_the_scan(self) -> None:
        self.thread.side_effect = RuntimeError("forge down")
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")
        self.assertIsNone(self.db.get("items", "pr", "1"))

    def test_forced_closed_items_snapshot_too(self) -> None:
        self.ns.force_review_prs = {7}
        self.scan([], fetch=lambda ns, n: {**make_pr(n), "state": "closed"})
        self.assertEqual(self.db.get("items", "pr", "7")["title"], "t7")

    def test_closed_snapshots_serve_the_operator_between_items(self) -> None:
        """Production 2026-09-20: a y pressed while the first pass after
        a restart snapshotted 1400 closed PRs waited for that loop's
        end."""
        served = mock.Mock()
        agent.snapshot_closed(self.db, self.ns, "pr",
                              [dict(make_pr(n), state="closed") for n in (1, 2)],
                              mock.Mock(), served)
        self.assertEqual(served.call_count, 2)

    def test_the_send_refreshes_the_snapshot(self) -> None:
        """Production #23820: the send saw a comment the mirror would
        not show until the next scan, so the post named a change the
        UI could not display."""
        self.db.push("outgoing", "pr", "1", verdict_ticket(1))
        self.thread.return_value = ([], [
            {"user": {"login": "carol"}, "body": "addressed",
             "created_at": "2026-07-19T11:00:00Z"}], [], [], {})
        with mock.patch.object(fairy, "submit_decision_action", return_value=None):
            self.send(pr_ns=self.ns, changed={"updated_at": "later"})
        self.assertEqual(self.db.find("pr", "1"), "posted")
        self.assertEqual([c["body"] for c in
                          self.db.get("items", "pr", "1")["discussion"]],
                         ["addressed"])

    def test_closure_refreshes_the_snapshot(self) -> None:
        self.db.push("queued", "pr", "9", {"title": "gone"})
        self.scan([], fetch=lambda ns, n: dict(make_pr(n), state="closed",
                                               merged=True))
        self.assertEqual(self.db.get("items", "pr", "9")["state"], "merged")


class PatchRepoFetchTests(AgentCase):
    """Production, 2026-09-24: PR #24625 was pushed three minutes before
    a scan. The snapshot named the new head while the mirror's
    fforge/pr/24625 still pointed at the previous push, and every
    reader of the snapshot failed on the unfetched sha."""
    HEAD = "2050184c671890785eca4fbcb00b19a60114a429"
    PREVIOUS = "001dc33e553f7ec25c706fd3a11fba8855140c23"

    def setUp(self) -> None:
        super().setUp()
        self.ns.patch_repo = Path("mirror")
        self.fetch = self.patched(git_util, "git_fetch")
        self.patched(git_util, "git_forge_remote", return_value="fforge")
        self.ref = self.patched(git_util, "git_resolve_first",
                                return_value=self.PREVIOUS)
        self.series = self.patched(git_util, "git_series_patch_ids",
                                   return_value=["p1", "p2"])

    def patched(self, module, name: str, **kw) -> mock.Mock:
        patcher = mock.patch.object(module, name, **kw)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def snapshot(self, head: str = HEAD) -> dict:
        pr = dict(make_pr(24625), head={"sha": head, "ref": "h261"})
        agent._put_snapshot(self.db, self.ns, "pr", "24625", pr, None,
                            timedelta(hours=1))
        return self.db.get("items", "pr", "24625")

    def test_a_ref_behind_the_forge_head_fetches_the_forge_remote(self) -> None:
        """The forge remote alone, with a timeout: --all would reach
        remotes the agent holds no keys for, and a stalled transfer
        would hold the single-threaded loop."""
        self.assertEqual(self.snapshot()["head_sha"], self.HEAD)
        self.fetch.assert_called_once_with(Path("mirror"), "fforge",
                                           timeout_s=120.0)

    def test_the_scan_listing_path_fetches_before_queueing(self) -> None:
        """Reviews are queued from the open-PR listing, which never
        passes ingest_item; the fetch must sit on that path."""
        self.scan([dict(make_pr(24625), head={"sha": self.HEAD, "ref": "h261"})])
        self.fetch.assert_called_once_with(Path("mirror"), "fforge",
                                           timeout_s=120.0)
        self.assertEqual(self.db.get("items", "pr", "24625")["head_sha"],
                         self.HEAD)

    def test_a_ref_at_the_forge_head_does_not_fetch(self) -> None:
        self.ref.return_value = self.HEAD
        self.snapshot()
        self.fetch.assert_not_called()

    def test_simulate_past_never_fetches_into_the_prepped_mirror(self) -> None:
        self.ns.simulate_past = NOW
        self.snapshot()
        self.fetch.assert_not_called()

    def test_a_failed_fetch_still_writes_the_snapshot(self) -> None:
        self.fetch.side_effect = RuntimeError(
            "git fetch fforge in mirror failed: Could not resolve host")
        with self.assertLogs(agent.logger, "WARNING") as logs:
            self.assertEqual(self.snapshot()["head_sha"], self.HEAD)
        self.assertIn("Could not resolve host", logs.output[0])

    def test_a_timed_out_fetch_still_writes_the_snapshot(self) -> None:
        self.fetch.side_effect = subprocess.TimeoutExpired("git", 120.0)
        with self.assertLogs(agent.logger, "WARNING"):
            self.assertEqual(self.snapshot()["head_sha"], self.HEAD)

    def test_a_fetch_that_brings_no_head_still_writes_the_snapshot(self) -> None:
        """Nothing guarantees the fetch: the forge can report a head its
        git backend does not serve yet. The snapshot names it anyway,
        the log shows where the ref stayed, and the next scan checks
        again."""
        with self.assertLogs(agent.logger, "INFO") as logs:
            self.assertEqual(self.snapshot()["head_sha"], self.HEAD)
        self.fetch.assert_called_once()
        self.assertIn(f"is now {self.PREVIOUS[:12]}", logs.output[-1])


    def test_the_snapshot_carries_the_series_patch_ids(self) -> None:
        self.assertEqual(self.snapshot()["patch_ids"], ["p1", "p2"])
        self.series.assert_called_once_with(Path("mirror"), "base24625",
                                            self.HEAD)

    def test_patch_ids_stand_with_the_head_and_follow_a_new_one(self) -> None:
        self.snapshot()
        self.snapshot()
        self.series.assert_called_once()
        self.series.return_value = ["p1", "p3"]
        self.assertEqual(self.snapshot(head="f" * 40)["patch_ids"], ["p1", "p3"])
        self.assertEqual(self.series.call_count, 2)

    def test_an_unfetched_head_leaves_the_patch_ids_unknown_until_it_arrives(self) -> None:
        self.series.side_effect = RuntimeError("bad revision")
        with self.assertLogs(agent.logger, "WARNING") as logs:
            self.assertIsNone(self.snapshot()["patch_ids"])
        self.assertIn("bad revision", logs.output[-1])
        self.series.side_effect = None
        self.assertEqual(self.snapshot()["patch_ids"], ["p1", "p2"])

    def test_simulate_past_computes_no_patch_ids(self) -> None:
        self.ns.simulate_past = NOW
        self.assertIsNone(self.snapshot()["patch_ids"])
        self.series.assert_not_called()


class DiscussionWiringTests(unittest.TestCase):
    """agent._fetch_thread returns the per-kind fetches in
    build_llm_discussion's argument order, which _put_snapshot relies
    on when it builds the snapshot's discussion."""

    FIXTURES = Path(__file__).parent / "fixtures" / "issue_fairy"

    def test_pr_fetchers_in_argument_order(self) -> None:
        comments = json.loads(
            (self.FIXTURES / "ffmpeg_issue_23738_comments.json")
            .read_text(encoding="utf-8"))
        ns = fairy.parse_args(["--owner", "o", "--repo", "r"])
        cache = object()
        pr = {"number": 1}
        with mock.patch.object(fairy, "get_pr_thread",
                               return_value=(pr, ([], comments, [], []))) as fetch:
            got = agent._fetch_thread(ns, "pr", pr, cache,
                                      timedelta(hours=24))
        self.assertEqual(got, (pr, ([], comments, [], [])))
        self.assertIs(fetch.call_args.kwargs["cache"], cache)
        self.assertEqual(fetch.call_args.kwargs["cache_max_age"],
                         timedelta(hours=24))

    def test_a_pr_thread_is_one_cache_round_trip(self) -> None:
        """Separate discussion and timeline gets each paid their own
        updated_at refetch per PR; the thread fetch must stay a single
        get carrying all five fields."""
        ns = fairy.parse_args(["--owner", "o", "--repo", "r"])
        with mock.patch.object(fairy.gcli_cache, "get", side_effect=lambda
                               cache, args, kind, owner, repo, item, *fields,
                               **kw: (item, dict.fromkeys(fields, ()))) as get:
            agent._fetch_thread(
                ns, "pr", {"number": 1, "updated_at": "2026-08-23T00:00:00Z"},
                object(), timedelta(hours=24))
        get.assert_called_once()
        self.assertEqual(set(get.call_args.args[6:]),
                         {"reviews", "issue_comments", "review_comments",
                          "timeline", "reactions"})
        self.assertEqual(get.call_args.kwargs["reactions_max_age"], timedelta(hours=168))
        with mock.patch.object(fairy.gcli_cache, "get", side_effect=lambda
                               cache, args, kind, owner, repo, item, *fields,
                               **kw: (item, dict.fromkeys(fields, ()))) as get:
            agent._fetch_thread(
                ns, "pr", {"number": 1, "updated_at": "2026-08-23T00:00:00Z"},
                object(), timedelta(hours=24), fresh_reactions=True)
        self.assertEqual(get.call_args.kwargs["reactions_max_age"], timedelta(0))

    def test_issue_fetchers_in_argument_order(self) -> None:
        comments = json.loads(
            (self.FIXTURES / "ffmpeg_issue_23738_comments.json")
            .read_text(encoding="utf-8"))
        timeline = json.loads(
            (self.FIXTURES / "ffmpeg_issue_23738_timeline.json")
            .read_text(encoding="utf-8"))
        ns = issue_fairy.parse_args(["--owner", "o", "--repo", "r"])
        issue = {"number": 1}
        with mock.patch.object(issue_fairy, "get_issue_discussion",
                               return_value=(issue, (comments, timeline, {}))):
            got = agent._fetch_thread(ns, "issue", issue, object(),
                                      timedelta(hours=24))
        self.assertEqual(got, (issue, ([], comments, [], timeline, {})))


class BackoffMathTests(unittest.TestCase):
    def test_floor_and_doubling(self) -> None:  # cutover audit G8
        self.assertEqual(agent.backoff_wait_h(0), 24.0)
        self.assertEqual(agent.backoff_wait_h(None), 24.0)
        self.assertEqual(agent.backoff_wait_h(24), 48.0)
        self.assertEqual(agent.backoff_wait_h(48), 96.0)


class PortedGateContractTests(AgentCase):
    """Ports from the deleted pipeline tests (cutover audit G2-G15)."""

    def test_limit_zero_queues_every_pr(self) -> None:
        self.ns.limit = 0
        self.scan([make_pr(n) for n in range(1, 6)])
        self.assertEqual(len(self.db.list_state("queued")), 5)

    def test_gate_outcomes_never_consume_limit_slots(self) -> None:
        # the --limit invariant: it caps LLM entries, so items the gates
        # turn away must not eat slots
        self.ns.limit = 2
        self.prepare.side_effect = lambda ns, pr, **kw: (
            gate_skip(pr) if pr["number"] % 2 else prepared_for(pr))
        self.scan([make_pr(n) for n in (1, 2, 3, 4, 5, 6)])
        self.assertEqual(self.db.list_state("queued"), [("pr", "2"), ("pr", "4")])
        self.assertEqual(len(self.db.list_state("skipped")), 3)
        self.assertIsNone(self.db.find("pr", "6"))  # over limit: nothing written

    def test_forced_number_reruns_despite_standing_verdict(self) -> None:
        self.db.push("reviewed", "pr", "1", {
            "review": {"classification": "moderate_issues"},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": "h1"})
        self.ns.force_review_prs = {1}
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_gate_skip_ticket_never_serves_a_backoff_wait(self) -> None:
        self.db.push("skipped", "pr", "1", {"reason": "no activity"})  # no llm_at
        self.scan([make_pr(1)])
        self.prepare.assert_called_once()
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_forced_number_bypasses_a_served_backoff_window(self) -> None:
        self.db.push("skipped", "pr", "1", llm_skip(24))
        self.age("skipped", "pr", "1", hours=1)
        self.ns.force_review_prs = {1}
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_error_retry_is_paced_not_forgotten(self) -> None:
        self.db.push("error", "pr", "1", {"error": "boom"})
        self.age("error", "pr", "1", hours=1)
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()  # within the error backoff: no spend
        self.assertEqual(self.db.find("pr", "1"), "error")
        self.age("error", "pr", "1", hours=25)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")  # and never forgotten
        self.assertEqual(self.db.get("queued", "pr", "1")["error_backoff_h"], 24)

    def test_error_backoff_doubles_per_served_wait(self) -> None:
        self.db.push("error", "pr", "1",
                     {"error": "boom", "error_backoff_h": 24})
        self.age("error", "pr", "1", hours=25)  # within the 48h doubled wait
        self.scan([make_pr(1)])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.find("pr", "1"), "error")
        self.age("error", "pr", "1", hours=49)
        self.scan([make_pr(1)])
        self.assertEqual(self.db.get("queued", "pr", "1")["error_backoff_h"], 48)

    def test_corrupt_timestamps_fail_open(self) -> None:
        self.db.push("skipped", "pr", "1", dict(llm_skip(24), llm_at="garbage"))
        self.scan([make_pr(1)])
        self.assertEqual(self.db.find("pr", "1"), "queued")

    def test_naive_timestamps_never_crash_the_scan(self) -> None:
        # a hand-edited timestamp without timezone must not TypeError
        self.db.push("skipped", "pr", "1",
                     dict(llm_skip(24), llm_at="2026-01-01T00:00:00"))
        self.scan([make_pr(1)])  # months old: window served long ago
        self.assertEqual(self.db.find("pr", "1"), "queued")


def make_issue(n: int) -> dict:
    return {"number": n, "title": f"i{n}",
            "updated_at": "2026-07-19T10:00:00Z", "html_url": f"u{n}"}


class IssueSideScanTests(AgentCase):
    """The kind-specific seams of the shared scan (cutover audit
    G13/G14): issues have no head guard and their own prepare."""

    def scan_issues(self, issues: list[dict], prepare) -> None:
        ins = issue_fairy.parse_args(["--owner", "o", "--repo", "r"])
        ins.limit = 1
        with mock.patch.object(issue_fairy, "list_open_issues",
                               return_value=issues), \
                forge_listing(), \
                mock.patch.object(issue_fairy, "prepare_issue",
                                  side_effect=prepare) as self.prepare_issue, \
                mock.patch.object(forge_gcli, "self_login", return_value="fairy"), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.scan_pass(self.db, None, ins, now=NOW)

    def test_issue_scan_gates_limit_and_ticket_shape(self) -> None:
        def prepare(ns, issue, **kw):
            if issue["number"] == 1:
                return fairy.Decision(1, "i1", "a", "-", "skip", "too new", None)
            return issue_fairy.PreparedIssue(
                issue=issue, number=issue["number"], title=issue["title"],
                author="a", last_activity=None, base_reason="stale",
                discussion=[], reviewer_username="fairy")

        self.scan_issues([make_issue(n) for n in (1, 2, 3)], prepare)
        self.assertEqual(self.db.list_state("queued"), [("issue", "2")])
        self.assertEqual(self.db.list_state("skipped"), [("issue", "1")])
        self.assertIsNone(self.db.find("issue", "3"))  # over --limit 1
        prepared = issue_fairy.prepared_issue_from_dict(
            self.db.get("queued", "issue", "2")["prepared"])
        self.assertEqual(prepared.number, 2)

    def test_issue_standing_verdict_reused_without_head_guard(self) -> None:
        self.db.push("reviewed", "issue", "1", {
            "review": {"classification": "reply"},
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "expected_head_sha": None})
        self.scan_issues([make_issue(1)], prepare=AssertionError)
        self.prepare_issue.assert_not_called()
        self.assertEqual(self.db.find("issue", "1"), "reviewed")

    def test_issue_standing_verdict_survives_mentions(self) -> None:
        self.db.push("reviewed", "issue", "5", mentioned_issue_ticket())
        self.thread.return_value = ([], [], [], ISSUE_22956_TIMELINE, {})
        self.scan_issues([dict(make_issue(5), updated_at="later")],
                         prepare=AssertionError)
        self.prepare_issue.assert_not_called()
        self.assertEqual(self.db.find("issue", "5"), "reviewed")

    def test_a_failed_prepare_answers_the_sample_requests(self) -> None:
        self.db.push("requests", "issue", "1s1", {"action": "rerun"})
        self.scan_issues([make_issue(1)], prepare=RuntimeError("boom"))
        self.assertEqual(self.db.get("error", "issue", "1s1"),
                         {"error": "prepare failed: boom"} | {
                             "state_changed_at": mock.ANY})
        self.assertIsNone(self.db.get("requests", "issue", "1s1"))

    def test_a_failed_thread_fetch_shows_its_cause(self) -> None:
        self.thread.side_effect = RuntimeError("forge down")
        self.scan_issues([dict(make_issue(1), user={"login": "u"}, body="b1")],
                         prepare=issue_fairy.prepare_issue)
        ticket = self.db.get("error", "issue", "1")
        self.assertEqual(ticket["error"],
                         "prepare failed: the thread could not be fetched: forge down")
        self.assertEqual((ticket["author"], ticket["body"]), ("u", "b1"))


class LogSummaryTests(AgentCase):
    def test_summary_names_appliable_verdicts_and_ci_details(self) -> None:
        self.db.push("reviewed", "pr", "5", dict(verdict_ticket(5),
                                               action="approve", title="t5"))
        self.db.push("reviewed", "issue", "8", dict(
            verdict_ticket(8), action="skip", title="t8",
            review={"label_changes": [{"label": "bug", "op": "add"}]}))
        self.db.push("merge-ready", "pr", "6", {"title": "t6"})
        self.db.push("ci-blocked", "pr", "7", {
            "title": "t7", "cancelled_ci_contexts": ["job1"],
            "blocked_ci_contexts": ["job2"]})
        with self.assertLogs(agent.logger, level="INFO") as logs:
            agent.log_summary(self.db)
        text = "\n".join(logs.output)
        self.assertIn("awaiting you: 2", text)
        self.assertIn("approve", text)
        self.assertIn("approved, ready to apply", text)
        self.assertIn("t6", text)
        self.assertIn("job1, job2", text)


class AskPassTests(AgentCase):
    """--ask: the pre-TUI prompt flow over actionable reviewed/ verdicts."""

    def ask(self, answers: list[str]) -> None:
        with mock.patch("builtins.input", side_effect=answers):
            agent.ask_pass(self.db, {"pr"})

    def test_answers_route_the_verdicts(self) -> None:
        for n in (1, 2, 3, 4, 6):
            self.db.push("reviewed", "pr", str(n), verdict_ticket(n))
        self.db.push("reviewed", "pr", "5", verdict_ticket(5, "skip"))  # unpostable: never asked
        self.ask(["y", "s", "l", "x", "S"])
        self.assertEqual(self.db.find("pr", "1"), "outgoing")
        skipped = self.db.get("skipped", "pr", "2")
        self.assertEqual(skipped["reason"], "operator skip")
        self.assertNotIn("llm_at", skipped)  # one-shot: next scan reconsiders
        self.assertNotIn("snoozed_at", skipped)
        self.assertEqual(self.db.find("pr", "3"), "reviewed")  # later
        self.assertEqual(self.db.find("pr", "4"), "cancelled")
        self.assertEqual(self.db.find("pr", "5"), "reviewed")
        snoozed = self.db.get("skipped", "pr", "6")
        self.assertEqual(snoozed["reason"], "operator snooze")
        self.assertTrue(snoozed["snoozed_at"])  # S: the >=24h doubling wait

    def test_quit_and_eof_stop_asking(self) -> None:
        for n in (1, 2):
            self.db.push("reviewed", "pr", str(n), verdict_ticket(n))
        self.ask(["q"])
        self.assertEqual(self.db.find("pr", "2"), "reviewed")  # never asked
        self.ask([EOFError, "y"])  # EOF (^D) stops like q
        self.assertEqual(self.db.find("pr", "1"), "reviewed")

    def test_garbage_answer_reprompts(self) -> None:
        self.db.push("reviewed", "pr", "1", verdict_ticket(1))
        self.ask(["bogus", "y"])
        self.assertEqual(self.db.find("pr", "1"), "outgoing")

    def test_retry_reviews_again_and_reasks(self) -> None:
        self.db.push("reviewed", "pr", "1", verdict_ticket(1))

        def fresh_review():
            self.assertEqual(self.db.get("requests", "pr", "1")["action"],
                             "rerun")  # the request precedes the cycle
            self.db.push("reviewed", "pr", "1", verdict_ticket(1, title="fresh"))

        with mock.patch("builtins.input", side_effect=["r", "y"]):
            agent.ask_pass(self.db, {"pr"}, retry=fresh_review)
        self.assertEqual(self.db.get("outgoing", "pr", "1")["title"], "fresh")

    def test_retry_without_inline_worker_files_the_request(self) -> None:
        self.db.push("reviewed", "pr", "1", verdict_ticket(1))
        self.ask(["r"])
        self.assertEqual(self.db.get("requests", "pr", "1")["action"], "rerun")
        self.assertEqual(self.db.find("pr", "1"), "reviewed")  # verdict kept


class RequestsPassTests(AgentCase):
    """An r/f press must not rescan the whole forge (production: one
    request cost a ~74s full pass); the requests pass fetches only the
    named items."""

    def test_only_the_requested_item_is_fetched(self) -> None:
        self.db.push("requests", "pr", "7", {"action": "rerun"})
        args = agent.make_parser().parse_args(["--db-root", "x"])
        with mock.patch.object(fairy, "list_open_prs",
                               side_effect=AssertionError("full listing")), \
                mock.patch.object(fairy, "get_pr",
                                  side_effect=lambda ns, n: make_pr(n)), \
                mock.patch.object(fairy, "safe_prepare_pr", self.prepare), \
                mock.patch.object(forge_gcli, "self_login",
                                  return_value="fairy"), \
                mock.patch.object(agent.gcli_cache, "load_cache",
                                  return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"):
            agent.requests_pass(self.db, self.ns, None, args)
        self.assertEqual(self.db.find("pr", "7"), "queued")
        self.assertIsNone(self.db.get("requests", "pr", "7"))
        self.assertFalse(self.ns.forced_only)  # the clone flips, not ours


class OverrideTests(unittest.TestCase):
    def test_cli_overrides_replace_config_values(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_config.write_config(Path(tmp.name), "o/r", set(),
                               {"owner": "o", "repo": "r",
                                "min-age-days": "5"}, None)
        captured: dict = {}

        def one_pass(db, pr_ns, issue_ns, args, **kw) -> None:
            captured["pr"] = pr_ns

        with mock.patch.object(agent, "one_pass", side_effect=one_pass), \
                mock.patch.object(agent, "send_pass"), \
                mock.patch.object(agent, "setup_logging"), \
                mock.patch.object(sys, "argv",
                                  ["agent.py", "--db-root", tmp.name,
                                   "--min-age-days", "99"]):
            agent.main()
        self.assertEqual(captured["pr"].min_age_days, 99)

    def test_dash_h_as_an_option_value_stays_a_value(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_config.write_config(Path(tmp.name), "o/r", set(),
                               {"owner": "o", "repo": "r"}, None)
        captured: dict = {}

        def one_pass(db, pr_ns, issue_ns, args, **kw) -> None:
            captured["pr"] = pr_ns

        with mock.patch.object(agent, "one_pass", side_effect=one_pass), \
                mock.patch.object(agent, "send_pass"), \
                mock.patch.object(agent, "setup_logging"), \
                mock.patch.object(sys, "argv",
                                  ["agent.py", "--db-root", tmp.name,
                                   "--approve-message", "-h"]):
            agent.main()
        self.assertEqual(captured["pr"].approve_message, "-h")

    def test_help_lists_the_overridable_side_options(self) -> None:
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["agent.py", "--help"]), \
                contextlib.redirect_stdout(buf), \
                self.assertRaises(SystemExit) as ctx:
            agent.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--llm-review-cmd", buf.getvalue())
        self.assertIn("--force-review", buf.getvalue())
        self.assertIn("--min-age-days", buf.getvalue())
        self.assertIn("review execution options", buf.getvalue())


class ColorTests(unittest.TestCase):
    def test_a_hand_broken_config_is_rejected_at_startup(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_config.write_config(Path(tmp.name), "o/r", set(),
                               {"owner": "o", "repo": "r",
                                "llm-review-cmd": "wrapper"}, None)
        with mock.patch.object(agent, "setup_logging"), \
                mock.patch.object(agent, "one_pass"), \
                mock.patch.object(sys, "argv",
                                  ["agent.py", "--db-root", tmp.name]), \
                self.assertRaises(SystemExit) as ctx:
            agent.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_side_color_reaches_setup_logging(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_config.write_config(Path(tmp.name), "o/r", set(),
                               {"owner": "o", "repo": "r", "color": "never"},
                               None)
        argv = ["agent.py", "--db-root", tmp.name]
        with mock.patch.object(agent, "setup_logging") as logging_setup, \
                mock.patch.object(agent, "one_pass"), \
                mock.patch.object(sys, "argv", argv):
            agent.main()
        self.assertEqual(logging_setup.call_args.kwargs["color"], "never")


class ForgeOutageTests(AgentCase):
    """Open pull requests with tickets, and a forge that fails every
    request."""

    PRS = [make_pr(n) for n in range(1, 21)]
    DOWN = RuntimeError("request failed: curl error: Couldn't connect to server")

    def setUp(self) -> None:
        super().setUp()
        self.prepare.side_effect = lambda ns, pr, **kw: gate_skip(
            pr, "approved", merge_ready=True)
        self.scan(self.PRS)
        self.tickets = {n: self.db.get("merge-ready", "pr", str(n))
                        for n in range(1, 21)}
        self.thread.reset_mock()
        self.prepare.reset_mock()

    def assert_tickets_untouched(self) -> None:
        self.assertEqual(self.tickets, {n: self.db.get("merge-ready", "pr", str(n))
                                        for n in range(1, 21)})

    def test_a_failed_thread_fetch_ends_the_pass_at_the_first_pull_request(self) -> None:
        self.thread.side_effect = self.DOWN
        with self.assertRaises(agent.ForgeDown), self.assertLogs(agent.logger):
            self.scan(self.PRS, probe=self.DOWN)
        self.thread.assert_called_once()
        self.assert_tickets_untouched()

    def test_a_failed_prepare_ends_the_pass_at_the_first_pull_request(self) -> None:
        self.prepare.side_effect = lambda ns, pr, **kw: fairy.Decision(
            pr["number"], pr["title"], "a", "-", "error", str(self.DOWN), None)
        with self.assertRaises(agent.ForgeDown):
            self.scan(self.PRS, probe=self.DOWN)
        self.prepare.assert_called_once()
        self.assert_tickets_untouched()

    def test_the_pass_after_the_outage_gates_every_pull_request(self) -> None:
        self.thread.side_effect = self.DOWN
        with self.assertRaises(agent.ForgeDown), self.assertLogs(agent.logger):
            self.scan(self.PRS, probe=self.DOWN)
        self.thread.side_effect = None
        self.scan(self.PRS)
        self.assertEqual(self.prepare.call_count, 20)
        self.assertEqual(self.db.list_state("error"), [])

    def test_a_failed_send_ends_the_send_pass_at_the_first_ticket(self) -> None:
        for n in range(1, 21):
            self.db.push("outgoing", "pr", str(n), verdict_ticket(n))
        with mock.patch.object(agent.gcli_cache, "load_cache",
                               return_value=mock.Mock()), \
                mock.patch.object(agent.gcli_cache, "save_cache"), \
                mock.patch.object(fairy, "get_pr", side_effect=self.DOWN) as get_pr, \
                forge_listing(probe=self.DOWN), \
                self.assertRaises(agent.ForgeDown), self.assertLogs(agent.logger):
            agent.send_pass(self.db, {"pr": self.ns})
        get_pr.assert_called_once()
        self.assertEqual(len(self.db.list_state("outgoing")), 20)

    def test_a_request_only_one_item_fails_is_that_item_s_error(self) -> None:
        self.prepare.side_effect = lambda ns, pr, **kw: fairy.Decision(
            pr["number"], pr["title"], "a", "-", "error", "timeline: code 500", None) \
            if pr["number"] == 3 else gate_skip(pr, "approved", merge_ready=True)
        self.scan(self.PRS)
        self.assertEqual(self.db.list_state("error"), [("pr", "3")])
        self.assertEqual(self.prepare.call_count, 20)


class _StopLoop(BaseException):
    """Sentinel to end a daemon loop; a BaseException so the loop's own
    ``except Exception`` cannot swallow it."""


class LoopTests(unittest.TestCase):
    """--loop N is the daemon contract: keep passing, and survive a
    failed pass. Without it one pass runs and an error is fatal, so
    cron sees the failure in the exit code."""

    def run_main(self, flags: str, outcomes: list,
                 wait=None, watched: bool = True) -> list[bool]:
        """Runs main; returns whether each pass was a full one."""
        import shlex
        import time
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_config.write_config(Path(tmp.name), "o/r", set(),
                               {"owner": "o", "repo": "r"}, None)
        self.db_root = Path(tmp.name)
        argv = ["agent.py", "--db-root", tmp.name] + shlex.split(flags)
        calls = self.calls = []

        def one_pass(*args, full: bool) -> None:
            calls.append(full)
            outcome = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
            if callable(outcome):
                outcome()
            elif outcome is not None:
                raise outcome

        wake = mock.Mock()
        wake.wait.side_effect = wait or (
            lambda timeout=None: time.sleep(timeout or 0))
        with mock.patch.object(agent, "one_pass", side_effect=one_pass), \
                mock.patch.object(agent, "send_pass") as self.send_pass, \
                mock.patch.object(agent, "setup_logging"), \
                mock.patch.object(agent, "watch_paths",
                                  return_value=mock.Mock() if watched
                                  else None) as self.watch, \
                mock.patch.object(agent, "Event", return_value=wake), \
                mock.patch.object(sys, "argv", argv):
            self.rc = agent.main()
        return calls

    def test_a_verdict_arriving_in_reviewed_wakes_the_loop(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [_StopLoop()])
        self.assertIn(self.db_root / "reviewed", self.watch.call_args[0][0])

    def test_loop_keeps_scanning(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [None, None, _StopLoop()])
        self.assertEqual(len(self.calls), 3)

    def test_without_loop_a_single_pass_returns(self) -> None:
        self.assertEqual(self.run_main("", [None]), [True])
        self.assertEqual(self.rc, 0)

    def test_the_first_pass_is_full_then_incremental_until_the_hour(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [None, None, _StopLoop()])
        self.assertEqual(self.calls, [True, False, False])

    def test_a_full_pass_runs_hourly(self) -> None:
        with mock.patch.object(agent, "FULL_PASS_S", 0.0), \
                self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [None, None, _StopLoop()])
        self.assertEqual(self.calls, [True, True, True])

    def test_a_failed_full_pass_is_not_repeated_before_the_hour(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [RuntimeError("forge 500"), None,
                                          _StopLoop()])
        self.assertEqual(self.calls, [True, False, False])

    def test_the_hour_starts_when_the_full_pass_ends(self) -> None:
        import time
        with mock.patch.object(agent, "FULL_PASS_S", 0.2), \
                self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [lambda: time.sleep(0.3), None,
                                          _StopLoop()])
        self.assertEqual(self.calls, [True, False, False])

    def test_a_failed_pass_does_not_kill_the_daemon(self) -> None:
        """A transient forge/gcli error costs one interval, not the
        whole service."""
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 0.01", [RuntimeError("forge 500"),
                                          _StopLoop()])
        self.assertEqual(len(self.calls), 2)

    def test_a_failed_pass_does_not_park_the_operator_files(self) -> None:
        """The retry comes after PASS_RETRY_S, not after the whole
        --loop, and the operator passes run in between."""
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            if len(waits) == 2:
                raise _StopLoop()

        with mock.patch.object(agent, "PASS_RETRY_S", 5.0), \
                self.assertRaises(_StopLoop):
            self.run_main("--loop 100", [RuntimeError("forge 500")],
                          wait=wait)
        self.assertEqual(waits[0], 5.0)
        self.assertEqual(len(self.calls), 1)
        self.send_pass.assert_called_once()

    def test_a_pass_a_forge_that_is_down_ended_is_retried_after_the_hold(self) -> None:
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            raise _StopLoop()

        with self.assertRaises(_StopLoop), self.assertLogs(agent.logger, "WARNING"):
            self.run_main("--loop 10000", [agent.ForgeDown("the forge does not answer")],
                          wait=wait)
        self.assertAlmostEqual(waits[0], agent.UNRESPONSIVE_HOST_HOLD_S, delta=5)
        self.assertLess(waits[0], 600)

    def test_a_wake_while_the_forge_is_down_asks_it_nothing(self) -> None:
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            if len(waits) == 3:
                raise _StopLoop()

        with self.assertRaises(_StopLoop), self.assertLogs(agent.logger, "WARNING"):
            self.run_main("--loop 10000", [agent.ForgeDown("the forge does not answer")],
                          wait=wait)
        self.assertEqual(len(self.calls), 1)
        self.send_pass.assert_not_called()

    def request_scan_then_stop(self, stop_at_wait: int):
        """A wait() that requests a scan on its first call and stops
        the loop on call ``stop_at_wait``."""
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            if len(waits) == stop_at_wait:
                raise _StopLoop()
            if len(waits) == 1:
                (self.db_root / "requests" / agent.SCAN_REQUEST).touch()
        return wait

    def test_a_scan_request_is_answered_before_the_next_tick(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 100", [None],
                          wait=self.request_scan_then_stop(2))
        self.assertEqual(self.calls, [True, False])
        self.assertEqual(list((self.db_root / "requests").iterdir()), [])

    def test_a_scan_request_survives_a_failed_pass(self) -> None:
        with self.assertRaises(_StopLoop):
            self.run_main("--loop 100", [None, RuntimeError("forge 500"),
                                         None],
                          wait=self.request_scan_then_stop(3))
        self.assertEqual(self.calls, [True, False, False])

    def test_without_a_watch_the_operator_files_are_polled(self) -> None:
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            raise _StopLoop()

        with self.assertRaises(_StopLoop):
            self.run_main("--loop 100", [None], wait=wait, watched=False)
        self.assertEqual(waits, [agent.WATCH_FALLBACK_POLL_S])

    def test_the_scan_interval_is_jittered(self) -> None:
        """A tick at exactly --loop seconds would tell an attacker when
        to show fairy a doctored ticket."""
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            raise _StopLoop()

        with mock.patch.object(agent.secrets, "SystemRandom") as rng, \
                self.assertRaises(_StopLoop):
            rng.return_value.uniform.return_value = 1.1
            self.run_main("--loop 100", [None], wait=wait)
        rng.return_value.uniform.assert_called_once_with(0.9, 1.1)
        self.assertTrue(109.0 < waits[0] <= 110.0, waits)

    def test_a_failed_pass_is_fatal_in_one_shot_mode(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_main("", [RuntimeError("forge 500")])


class OnePassTests(unittest.TestCase):
    def _run(self, argv: list[str]) -> list[str]:
        import worker
        calls: list[str] = []
        args = agent.make_parser().parse_args(argv)
        with mock.patch.object(agent, "scan_pass",
                               side_effect=lambda *a, **k: calls.append("scan")), \
                mock.patch.object(worker, "drain",
                                  side_effect=lambda *a, **k: calls.append("drain")), \
                mock.patch.object(agent, "send_pass",
                                  side_effect=lambda *a, **k: calls.append("send")), \
                mock.patch.object(agent, "log_summary"):
            agent.one_pass(mock.Mock(), mock.Mock(), None, args)
        return calls

    def test_drain_runs_the_worker_between_scan_and_send(self) -> None:
        self.assertEqual(self._run(["--db-root", "x", "--drain"]),
                         ["scan", "drain", "send"])

    def test_without_drain_the_agent_never_reviews(self) -> None:
        self.assertEqual(self._run(["--db-root", "x"]), ["scan", "send"])

    def test_ask_gets_an_inline_retry_only_with_drain(self) -> None:
        retries = []
        with mock.patch.object(agent, "ask_pass",
                               side_effect=lambda db, kinds, retry=None:
                               retries.append(retry)):
            self._run(["--db-root", "x", "--ask", "--drain"])
            self._run(["--db-root", "x", "--ask"])
        self.assertIsNotNone(retries[0])
        self.assertIsNone(retries[1])


if __name__ == "__main__":
    unittest.main()


class FinishRequestsUnderClaimTests(AgentCase):
    def test_request_is_consumed_while_the_worker_holds_the_item(self) -> None:
        """Production pr #23914: the lease made the request survive
        every pass, re-forcing the item and destroying each fresh
        verdict."""
        self.db.push("requests", "pr", "5", {"action": "rerun"})
        self.db.push("queued", "pr", "5", {"title": "t"})
        claim = self.db.claim("queued", "llm", "pr", "5")
        try:
            agent.finish_requests(self.db, {"pr": {"5"}, "issue": set()},
                                  {"pr"})
            self.assertIsNone(self.db.get("requests", "pr", "5"))
        finally:
            claim.abort()


class IncrementalScanTests(AgentCase):
    """--loop passes between the hourly full ones list what the forge
    updated since the side's stamp, the newest updated_at the last
    successful listing saw, and gate only what the snapshots have not
    seen yet."""
    OLD = "2026-07-19T11:00:00Z"
    NEW = "2026-07-19T12:00:00Z"

    def stamps(self) -> dict:
        return self.db.read(self.db.root / agent.SCAN_STAMPS_DOC) or {}

    def test_a_quiet_tick_costs_one_listing_and_gates_nothing(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("items", "pr", "1", {"updated_at": self.OLD})
        self.db.push("skipped", "pr", "1", {"reason": "no activity"})
        self.scan([make_pr(1)], full=False, changed=[dict(make_pr(1), updated_at=self.OLD)])
        self.since.assert_called_once()
        self.prepare.assert_not_called()
        self.login.assert_not_called()
        self.assertEqual(self.stamps(), {"pr": self.OLD})

    def test_an_incremental_pass_gates_only_what_moved(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.scan([make_pr(1), make_pr(2)], full=False,
                  changed=[dict(make_pr(2), updated_at=self.NEW)])
        self.assertEqual([c.args[1]["number"] for c in self.prepare.call_args_list],
                         [2])
        self.assertEqual(self.since.call_args.args[2],
                         datetime(2026, 7, 19, 10, 55, tzinfo=timezone.utc))
        self.assertEqual(self.since.call_args.kwargs, {"state": "all"})
        self.assertEqual(self.stamps(), {"pr": self.NEW})

    def test_a_full_pass_gates_every_open_item(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.scan([make_pr(1), make_pr(2)], full=True, probe=self.NEW,
                  changed=[make_pr(2)])
        self.assertEqual([c.args[1]["number"] for c in self.prepare.call_args_list],
                         [1, 2])

    def test_a_failed_listing_keeps_the_stamp_and_finishes_the_pass(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("requests", "pr", "4", {"action": "rerun"})
        self.scan([], full=False, probe=self.NEW, changed=RuntimeError("502"))
        self.assertEqual(self.stamps(), {"pr": self.OLD})
        self.assertEqual(self.prepare.call_args.args[1]["number"], 4)
        self.assertIsNone(self.db.get("requests", "pr", "4"))

    def test_a_forced_number_on_a_merged_item_is_not_cancelled(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.ns.force_review_prs = {9}
        merged = {**make_pr(9), "state": "closed", "merged": True}
        self.scan([], full=False, changed=[merged], fetch=lambda ns, n: merged)
        self.assertEqual(self.db.find("pr", "9"), "queued")

    def test_a_pending_ci_item_inside_the_overlap_is_still_refetched(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("items", "pr", "3", {"updated_at": self.NEW})
        self.db.push("skipped", "pr", "3", {"ci_pending": True})
        self.scan([], full=False, changed=[dict(make_pr(3), updated_at=self.NEW)])
        self.assertEqual(self.prepare.call_args.args[1]["number"], 3)

    def test_an_item_without_a_ticket_is_gated_although_its_snapshot_is_current(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("items", "pr", "2", {"updated_at": self.NEW})
        self.scan([], full=False, changed=[dict(make_pr(2), updated_at=self.NEW)])
        self.assertEqual(self.prepare.call_args.args[1]["number"], 2)

    def test_a_merged_state_counts_as_closed(self) -> None:
        """GitLab reports a merged request with state ``merged``."""
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("reviewed", "pr", "2", verdict_ticket(2))
        self.scan([], full=False, changed=[{
            **make_pr(2), "state": "merged", "merged_at": self.NEW,
            "updated_at": self.NEW}])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.get("cancelled", "pr", "2")["reason"], "merged")

    def test_an_empty_repository_records_no_stamp(self) -> None:
        self.scan([], full=False, probe=None)
        self.assertEqual(self.stamps(), {})
        self.scan([make_pr(1)], full=False, probe=self.NEW)
        self.assertEqual(self.prepare.call_args.args[1]["number"], 1)
        self.assertEqual(self.stamps(), {"pr": self.NEW})

    def test_a_listed_closure_cancels_the_ticket(self) -> None:
        self.db.push("reviewed", "pr", "2", verdict_ticket(2))
        self.scan([], full=False, probe=self.NEW,
                  changed=[{**make_pr(2), "state": "closed", "merged": True}])
        self.assertEqual(self.db.get("cancelled", "pr", "2")["reason"], "merged")

    def test_an_incremental_pass_never_cancels_by_absence(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("reviewed", "pr", "2", verdict_ticket(2))
        self.scan([], full=False, probe=self.NEW)
        self.assertEqual(self.db.find("pr", "2"), "reviewed")

    def test_without_a_stamp_an_incremental_pass_scans_like_a_full_one(self) -> None:
        self.db.push("reviewed", "pr", "2", verdict_ticket(2))
        self.scan([make_pr(1)], full=False, probe=self.NEW,
                  fetch=lambda ns, n: dict(make_pr(n), state="closed"))
        self.assertEqual([c.args[1]["number"] for c in self.prepare.call_args_list],
                         [1])
        self.assertEqual(self.db.find("pr", "2"), "cancelled")
        self.assertEqual(self.stamps(), {"pr": self.NEW})

    def test_a_ticket_with_pending_ci_is_looked_at_again(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("skipped", "pr", "3", {"ci_pending": True})
        self.db.push("skipped", "pr", "4", {"ci_pending": False})
        self.scan([make_pr(3), make_pr(4)], full=False, probe=self.OLD)
        self.assertEqual([c.args[1]["number"] for c in self.prepare.call_args_list],
                         [3])

    def test_a_configured_forced_number_is_gated_with_the_login(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.ns.force_review_prs = {42}
        self.scan([], full=False, probe=self.OLD)
        self.assertEqual(self.prepare.call_args.args[1]["number"], 42)
        self.assertEqual(self.prepare.call_args.kwargs["self_login"], "fairy")

    def test_a_closed_item_with_pending_ci_is_cancelled_not_regated(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.db.push("merge-ready", "pr", "7", {"ci_pending": True})
        self.scan([], full=False, probe=self.NEW,
                  changed=[{**make_pr(7), "state": "closed", "merged": True}])
        self.prepare.assert_not_called()
        self.assertEqual(self.db.get("cancelled", "pr", "7")["reason"], "merged")

    def test_a_full_pass_survives_a_failing_listing(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.scan([make_pr(1)], full=True, probe=self.NEW,
                  changed=RuntimeError("502"))
        self.assertEqual([c.args[1]["number"] for c in self.prepare.call_args_list],
                         [1])
        self.assertEqual(self.stamps(), {"pr": self.OLD})

    def test_every_pass_lists_since_the_stamp(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.scan([], full=True, probe=self.OLD)
        self.assertEqual(self.since.call_args.args[2],
                         datetime(2026, 7, 19, 10, 55, tzinfo=timezone.utc))

    def test_a_listed_row_without_a_number_is_ignored(self) -> None:
        self.db.write(self.db.root / agent.SCAN_STAMPS_DOC, {"pr": self.OLD})
        self.scan([], full=False, probe=self.NEW, changed=[{"state": "open"}])
        self.prepare.assert_not_called()
        self.assertEqual(self.stamps(), {"pr": self.NEW})

    def test_listing_cutoff(self) -> None:
        cutoff = agent.listing_cutoff
        self.assertEqual(cutoff(self.ns, None, NOW), NOW)
        self.assertEqual(cutoff(self.ns, self.OLD, NOW),
                         datetime(2026, 7, 19, 10, 55, tzinfo=timezone.utc))
        self.ns.scan_closed_days = 7.0
        self.assertEqual(cutoff(self.ns, None, NOW), NOW - timedelta(days=7))
        self.assertEqual(cutoff(self.ns, "2026-07-01T00:00:00Z", NOW),
                         NOW - timedelta(days=7))
        self.assertEqual(cutoff(self.ns, NOW.isoformat(), NOW),
                         NOW - agent.LISTING_OVERLAP)


class LandingTests(AgentCase):
    """A pull request closed after its patches were pushed by hand is
    told from a rejected one by content, see pr_landing."""

    def setUp(self) -> None:
        super().setUp()
        self.ns.patch_repo = Path("mirror")
        self.ns.scan_closed_days = 30
        tip = pr_landing.Commit("fix", 1, 2)
        self.fetch = self.patch(git_util, "git_fetch")
        self.patch(git_util, "git_forge_remote", return_value="fforge")
        self.patch(git_util, "git_resolve_first",
                   side_effect=lambda repo, refs: "h" + refs[0].rsplit("/", 1)[1])
        self.patch(git_util, "git_series_patch_ids", return_value=[])
        self.patch(git_util, "git_rev_list", return_value=[])
        self.patch(pr_landing, "log_commits",
                   return_value={"h9": tip, "h8": tip._replace(subject="other")})
        self.patch(git_util, "git_patch_ids", return_value={"h9": "p9", "h8": "p8"})
        self.patch(pr_landing, "forge_commits",
                   return_value=({"m1": tip}, {"m1": "p9"}))

    def patch(self, target, name: str, **kw) -> mock.Mock:
        patcher = mock.patch.object(target, name, **kw)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_a_closure_is_verified_against_a_fresh_mirror(self) -> None:
        for n in (7, 8, 9):
            self.db.push("queued", "pr", str(n), {"title": "closed"})
        self.scan([make_pr(1)],
                  changed=[dict(make_pr(n), state="closed") for n in (7, 8, 9)])
        self.fetch.assert_called_once_with(Path("mirror"), "fforge", timeout_s=120.0)
        self.assertEqual(self.db.get("cancelled", "pr", "9")["reason"], "merged")
        self.assertEqual(self.db.get("cancelled", "pr", "8")["reason"],
                         "closed without merge")
        landed, rejected, unknown = (self.db.get("items", "pr", str(n))
                                     for n in (9, 8, 7))
        self.assertEqual((landed["landed_sha"], landed["landed_signature"]),
                         ("m1", "PSAC"))
        self.assertIsNone(rejected["landed_sha"])
        self.assertEqual(rejected["landing_verified_at"],
                         self.db.read(self.db.root / agent.FETCH_STAMP_DOC)["fetched_at"])
        self.assertNotIn("landing_verified_at", unknown)

    def test_a_full_pass_rechecks_closed_snapshots_without_a_fetch(self) -> None:
        self.db.push("items", "pr", "9", {"state": "closed", "head_sha": "h9"})
        self.db.push("items", "pr", "6", {"state": "closed", "head_sha": "h6",
                                          "landed_sha": "m0"})
        self.db.write(self.db.root / agent.FETCH_STAMP_DOC, {
            "fetched_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()})
        self.scan([make_pr(1)], now=datetime.now(timezone.utc))
        self.fetch.assert_not_called()
        self.assertEqual(self.db.get("items", "pr", "9")["landed_sha"], "m1")
        pr_landing.log_commits.assert_called_once_with(Path("mirror"), stdin=["h9"])

    def test_a_refreshed_snapshot_keeps_the_verdict_at_the_same_head(self) -> None:
        self.db.push("items", "pr", "9", {
            "state": "closed", "head_sha": "h9", "updated_at": "old",
            "landed_sha": "m1", "landed_signature": "PSAC",
            "landing_verified_at": "t"})
        self.scan([], changed=[dict(make_pr(9), state="closed")])
        self.fetch.assert_not_called()
        snapshot = self.db.get("items", "pr", "9")
        self.assertEqual((snapshot["landed_sha"], snapshot["landing_verified_at"]),
                         ("m1", "t"))


class SettleHoursTests(AgentCase):
    def test_full_pass_with_a_stamp_recomputes_the_hours(self) -> None:
        self.ns.patch_repo = Path("mirror")
        self.ns.scan_closed_days = 30
        with mock.patch.object(pr_landing, "forge_commits",
                               return_value=({}, {"sha1": "p1"})) as landed, \
                mock.patch.object(author_settle, "settle_hours",
                                  return_value={"alice": 48.0}) as hours:
            self.scan([make_pr(1)])
            self.assertEqual(self.ns.settle_hours, {})
            self.scan([make_pr(1)], full=False)
            self.assertEqual(self.ns.settle_hours, {})
            self.scan([make_pr(1)], writers=["carol"])
        self.assertEqual(self.ns.settle_hours, {"alice": 48.0})
        landed.assert_called_once_with(self.db, Path("mirror"),
                                       NOW - timedelta(days=60))
        hours.assert_called_once_with(self.db, "fairy", {"p1"}, ["carol"])
