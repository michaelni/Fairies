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

fairy_tui: headless model round-trips over a filedb and a paint smoke."""

from __future__ import annotations

import base64
import contextlib
import io
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent  # noqa: E402
import blessed  # noqa: E402
import diff_render  # noqa: E402
import fairy_tui  # noqa: E402
import filedb  # noqa: E402
import llm_review_api  # noqa: E402
import halt_marker  # noqa: E402
import tui_core  # noqa: E402

R1, R2 = "o/r", "o/r2"


class Key(str):
    """Keystroke stand-in: dispatch() reads the str value and .name."""
    name = None


def NamedKey(name: str) -> Key:
    k = Key("")
    k.name = name
    return k


def make_term(stream: io.StringIO | None = None, cols: int = 100) -> blessed.Terminal:
    """Headless terminal fixture of a fixed size: blessed reads the size
    from the tty behind sys.__stdout__ when the tests run in a real
    terminal, so it is pinned on the instance rather than through
    COLUMNS/LINES."""
    term = blessed.Terminal(kind="xterm-256color", stream=stream or io.StringIO(),
                            force_styling=True)
    term._height_and_width = lambda: blessed.terminal.WINSZ(40, cols, None, None)
    return term


def verdict(n: int, classification: str = "moderate_issues", msg: str = "m",
            labels: list | None = None, **fields) -> dict:
    t = {"title": "from disk", "author": "a", "html_url": "u",
         "review": {"classification": classification, "message": msg,
                    "label_changes": labels or []},
         "expected_updated_at": "2026-07-19T10:00:00Z",
         "sampled_at": "2026-07-19T12:00:00+00:00",
         "expected_head_sha": f"h{n}", "llm_at": "2026-07-20T00:00:00+00:00"}
    t.update(fields)
    return t


def make_ui(model: fairy_tui.Model, stream: io.StringIO | None = None,
            cols: int = 100, save_dir: Path = Path(".")) -> fairy_tui.UILoop:
    ring = tui_core.RingBuffer()
    sink = fairy_tui.OutputSink(ring, model.dirty, None)
    return fairy_tui.UILoop(make_term(stream, cols), model, ring, save_dir,
                            fairy_tui.LogTail([], sink))


class DbCase(unittest.TestCase):
    """Base: a Model over two temp filedbs, plus ticket writers."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = filedb.Db(Path(tmp.name) / "r")
        self.db2 = filedb.Db(Path(tmp.name) / "r2")
        self.model = fairy_tui.Model([(R1, self.db), (R2, self.db2)])

    def keys(self) -> list:
        with self.model.lock:
            return [(it.repo, it.number) for it in self.model.visible()]


class PollTests(DbCase):
    """poll() drives rows purely from the state directories."""

    def test_rows_are_files_and_state_is_the_directory(self) -> None:
        self.db.push("queued", "pr", "5", dict(verdict(5), prepared={"pr": {}}))
        self.model.poll()
        item = self.model.items[(R1, "pr", "5")]
        self.assertEqual(item.state, "queued")
        self.assertEqual(item.data["title"], "from disk")
        self.assertNotIn("prepared", item.data)  # multi-MB, never shown
        self.db.try_move("queued", "llm", "pr", "5",
                     mutate=lambda d: d.update(stage="triage"))
        self.model.poll()
        self.assertEqual(item.state, "llm")
        self.assertEqual(item.data["stage"], "triage")

    def test_invalid_file_flags_the_row_and_recovers(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        path = self.db.path("reviewed", "pr", "5")
        path.write_text("{ broken", encoding="utf-8")
        os.utime(path, (200.0, 200.0))
        self.model.poll()
        item = self.model.items[(R1, "pr", "5")]
        self.assertEqual(item.state, fairy_tui.INVALID)
        self.assertTrue(item.error)
        self.assertEqual(item.data["review"]["message"], "m")  # last good parse
        self.assertIn((R1, "5"), self.keys())
        self.db.push("reviewed", "pr", "5", verdict(5))  # operator fixed it
        self.model.poll()
        self.assertEqual(item.state, "reviewed")
        self.assertEqual(item.error, "")

    def test_removed_file_drops_the_row_after_the_grace_polls(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.db.try_pop("reviewed", "pr", "5")
        for _ in range(fairy_tui.GONE_POLLS - 1):
            self.model.poll()
        self.assertIn((R1, "pr", "5"), self.model.items)
        with self.assertLogs("fairy_tui", level="INFO"):
            self.model.poll()
        self.assertNotIn((R1, "pr", "5"), self.model.items)

    def test_a_reappearing_ticket_resets_the_miss_counter(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.db.try_pop("reviewed", "pr", "5")
        for _ in range(fairy_tui.GONE_POLLS - 1):
            self.model.poll()
        self.db.push("llm", "pr", "5", verdict(5))
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "llm")
        self.assertNotIn((R1, "pr", "5"), self.model.missing)

    def test_a_merged_cancellation_shows_merged_not_cancelled(self) -> None:
        self.db.push("cancelled", "pr", "5",
                     dict(verdict(5), reason="merged"))
        self.model.poll()
        with self.model.lock:
            self.model.filter_mode = "all"
        ui = make_ui(self.model)
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertTrue(any("merged" in t and "cancelled" not in t
                            for t in rows), rows)

    def test_a_missing_ticket_is_marked_in_the_list(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.db.try_pop("reviewed", "pr", "5")
        self.model.poll()
        ui = make_ui(self.model)
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertTrue(any("reviewed?" in t for t in rows), rows)

    def test_crash_remnant_shows_the_later_state(self) -> None:
        self.db.push("queued", "pr", "5", verdict(5))
        self.db.push("posted", "pr", "5", verdict(5))
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "posted")

    def test_relevant_filter_hides_only_unseen_settled_rows(self) -> None:
        self.db.push("skipped", "pr", "1", verdict(
            1, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))  # old backlog
        self.db.push("posted", "pr", "2", verdict(2))            # old backlog
        self.db.push("ci-blocked", "pr", "3", verdict(3))        # attention
        self.db.push("reviewed", "pr", "4", verdict(4))
        self.db.push("error", "pr", "6", {"error": "boom"})
        self.model.poll()
        self.assertEqual(self.keys(), [(R1, "3"), (R1, "4"), (R1, "6")])
        with self.model.lock:
            self.model.filter_mode = "all"
        self.assertEqual(self.keys(), [(R1, "1"), (R1, "2"), (R1, "3"), (R1, "4"), (R1, "6")])

    def test_a_skip_beside_another_evaluation_of_its_item_is_hidden(self) -> None:
        for token in ("24942", "24942s1", "24942s2", "7"):
            self.db.push("llm", "pr", token, verdict(filedb.forge_number(token)))
        self.model.poll()
        self.db.try_move("llm", "skipped", "pr", "24942", mutate=lambda d: d.update(
            action="skip", reason="already approved by Forgejo_Fairy"))
        self.db.try_move("llm", "posted", "pr", "24942s1")
        self.db.try_move("llm", "cancelled", "pr", "24942s2")
        self.db.try_move("llm", "skipped", "pr", "7")
        self.model.poll()
        self.assertCountEqual(self.keys(), [(R1, "7"), (R1, "24942s1")])
        with self.model.lock:
            self.model.filter_mode = "all"
        self.assertCountEqual(self.keys(), [(R1, "7"), (R1, "24942"),
                                            (R1, "24942s1"), (R1, "24942s2")])

    def test_a_row_seen_live_stays_listed_after_it_settles(self) -> None:
        # The operator watched this item head into the LLM and wants to
        # inspect why it skipped; without the session memory the row
        # would vanish the moment the verdict lands in skipped/.
        self.db.push("llm", "pr", "5", verdict(5))
        self.model.poll()
        self.db.try_move("llm", "skipped", "pr", "5")
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "skipped")
        self.assertIn((R1, "5"), self.keys())

    def test_an_agent_post_stays_listed_until_acknowledged(self) -> None:
        self.db.push("posted", "pr", "5", verdict(5, agent_promoted=True))
        self.model.poll()
        self.assertIn((R1, "5"), self.keys())
        with self.model.lock:
            self.model.filter_mode = "review"
        self.assertIn((R1, "5"), self.keys())
        self.model.act("apply")
        self.assertTrue(self.db.get("posted", "pr", "5")["acknowledged_at"])
        self.assertIn((R1, "5"), self.keys())
        self.model = fairy_tui.Model([(R1, self.db), (R2, self.db2)])
        self.model.poll()
        self.assertEqual(self.keys(), [])

    def test_one_press_acknowledges_a_settled_row_that_also_carries_a_post(self) -> None:
        self.db.push("skipped", "pr", "5", verdict(
            5, "skip", unacknowledged_post_at="2026-07-24T10:00:00+00:00"))
        self.model.poll()
        self.model.act("skip")
        ticket = self.db.get("skipped", "pr", "5")
        self.assertNotIn("unacknowledged_post_at", ticket)
        self.assertTrue(ticket["acknowledged_at"])
        self.model.poll()
        self.assertFalse(fairy_tui._unacknowledged(self.model.items[(R1, "pr", "5")]))

    def test_a_carried_agent_post_is_acknowledged_before_the_row_acts(self) -> None:
        self.db.push("queued", "pr", "5", verdict(
            5, unacknowledged_post_at="2026-07-24T10:00:00+00:00"))
        self.model.poll()
        self.assertTrue(fairy_tui._unacknowledged(self.model.items[(R1, "pr", "5")]))
        self.model.act("skip")
        ticket = self.db.get("queued", "pr", "5")
        self.assertNotIn("unacknowledged_post_at", ticket)
        self.assertNotIn("acknowledged_at", ticket)
        self.model.poll()
        self.assertFalse(fairy_tui._unacknowledged(self.model.items[(R1, "pr", "5")]))

    def test_an_llm_skip_stays_listed_until_acknowledged(self) -> None:
        self.db.push("skipped", "pr", "5", verdict(5, "skip", reason="LLM skip: quiet"))
        self.model.poll()
        self.assertIn((R1, "5"), self.keys())
        self.model.act("skip")
        self.assertTrue(self.db.get("skipped", "pr", "5")["acknowledged_at"])
        self.model = fairy_tui.Model([(R1, self.db), (R2, self.db2)])
        self.model.poll()
        self.assertEqual(self.keys(), [])

    def test_acknowledging_waits_for_the_scans_transition(self) -> None:
        """The scan moves error/ to queued/ under the item's transition
        lock; a y pressed meanwhile must see the move, not write the
        error/ ticket back beside the queued/ one."""
        self.db.push("error", "pr", "5", {"error": "boom"})
        self.model.poll()
        reading = Event()

        def scan_moves_it() -> None:
            reading.wait()
            with self.db.lock("pr", "5"):
                self.db.write(self.db.path("queued", "pr", "5"), {"error": "boom"})
                self.db.path("error", "pr", "5").unlink()
        scan = Thread(target=scan_moves_it)
        scan.start()
        real_datetime = fairy_tui.datetime

        class Clock:
            """The acknowledgement stamps the ticket between reading and
            writing it; the scan's move lands in that gap."""
            @staticmethod
            def now(tz):
                reading.set()
                time.sleep(0.2)
                return real_datetime.now(tz)
        with mock.patch.object(fairy_tui, "datetime", Clock):
            self.model.act("apply")
        scan.join()
        self.assertIsNone(self.db.get("error", "pr", "5"))
        self.assertEqual(self.db.find("pr", "5"), "queued")

    def test_an_error_stays_listed_until_acknowledged(self) -> None:
        self.db.push("error", "pr", "5", {"error": "boom"})
        self.model.poll()
        with self.model.lock:
            self.model.filter_mode = "review"
        self.assertIn((R1, "5"), self.keys())
        self.model.act("apply")
        self.assertTrue(self.db.get("error", "pr", "5")["acknowledged_at"])
        self.model = fairy_tui.Model([(R1, self.db), (R2, self.db2)])
        self.model.poll()
        self.assertEqual(self.keys(), [])
        with self.model.lock:
            self.model.filter_mode = "actionable"
        self.assertIn((R1, "5"), self.keys())

    def test_s_skips_an_error_in_one_press(self) -> None:
        self.db.push("error", "pr", "5", {
            "error": "boom", "llm_at": "2026-07-21T00:00:00+00:00",
            "unacknowledged_post_at": "2026-07-20T00:00:00+00:00"})
        self.model.poll()
        self.model.act("skip")
        self.assertIsNone(self.db.get("error", "pr", "5"))
        ticket = self.db.get("skipped", "pr", "5")
        self.assertEqual(ticket["reason"], "operator skip")
        self.assertNotIn("llm_at", ticket)
        self.assertNotIn("unacknowledged_post_at", ticket)

    def test_operator_skips_and_snoozes_need_no_acknowledgement(self) -> None:
        operator_skip = verdict(5, reason="operator skip")
        del operator_skip["llm_at"]
        self.db.push("skipped", "pr", "5", operator_skip)
        self.db.push("skipped", "pr", "6", verdict(
            6, reason="operator snooze", snoozed_at="2026-07-21T00:00:00+00:00"))
        self.model.poll()
        self.assertEqual(self.keys(), [])


class DirMtimeGateTests(DbCase):
    """Unchanged state dirs are not re-listed: every filedb write lands
    by rename into its dir, so the dir mtime is the change signal."""

    def age_dirs(self, seconds: float = 10) -> None:
        for db in (self.db, self.db2):
            for state in (*filedb.STATES, filedb.ITEM_STATE):
                t = time.time() - seconds
                os.utime(db.root / state, (t, t))

    def listing_calls(self) -> list[str]:
        calls: list[str] = []
        orig = filedb.Db.list_state_stat
        with mock.patch.object(
                filedb.Db, "list_state_stat", autospec=True,
                side_effect=lambda db, s: (calls.append(s), orig(db, s))[1]):
            self.model.poll()
        return calls

    def test_unchanged_aged_dirs_skip_the_rescan(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.age_dirs()
        self.model.poll()  # caches every (old enough) dir listing
        self.assertEqual(self.listing_calls(), [])
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "reviewed")

    def test_renames_are_seen_through_the_gate(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.age_dirs()
        self.model.poll()
        self.db.try_move("reviewed", "outgoing", "pr", "5")  # bumps both dirs
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "outgoing")

    def test_a_recently_modified_dir_is_never_trusted(self) -> None:
        # Coarse file timestamps: a rename in the same clock tick as the
        # scan can leave the dir mtime unchanged, so fresh mtimes must
        # not enter the cache.
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()  # dir mtimes are "now": nothing may be cached
        self.assertIn("reviewed", self.listing_calls())

    def test_a_vanished_root_still_counts_misses(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.age_dirs()
        self.model.poll()
        shutil.rmtree(self.db.root)
        for _ in range(fairy_tui.GONE_POLLS):
            self.model.poll()
        self.assertNotIn((R1, "pr", "5"), self.model.items)

    def test_a_crash_remnant_recovers_when_the_shadow_dies(self) -> None:
        self.db.push("queued", "pr", "5", verdict(5))
        self.db.push("skipped", "pr", "5", verdict(5))
        self.age_dirs()
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "skipped")
        # hand cleanup deletes the shadow; queued/ itself stays quiet
        self.db.path("skipped", "pr", "5").unlink()
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "queued")


class ActTests(DbCase):
    """y/s/x/r/f are file operations on the cursor row's db."""

    def test_apply_moves_reviewed_to_outgoing(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.model.act("apply")
        self.assertEqual(self.db.find("pr", "5"), "outgoing")
        self.assertIn((R1, "pr", "5"), self.model.acted)

    def test_force_apply_flags_the_ticket_for_a_guardless_send(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.model.act("apply-force")
        self.assertEqual(self.db.find("pr", "5"), "outgoing")
        self.assertTrue(self.db.get("outgoing", "pr", "5")["force_post"])

    def test_apply_stages_a_sample_verdict_like_the_base(self) -> None:
        """y works on a sample row: the send pass posts under the forge
        number either way, and the sample may hold the fresher verdict
        (the base reviewed before the latest discussion)."""
        self.db.push("reviewed", "pr", "5s1", verdict(5))
        self.model.poll()
        self.model.act("apply")
        self.assertEqual(self.db.find("pr", "5s1"), "outgoing")

    def test_R_adds_evaluations_without_clobbering_earlier_ones(self) -> None:
        """Each R takes the next free sample slot: a verdict for 5s1 on
        disk plus a pending 5s2 request mean R asks for 5s3."""
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("skipped", "pr", "5s1", verdict(5, "skip"))
        self.model.poll()
        self.model.act("sample")
        self.assertIsNotNone(self.db.get("requests", "pr", "5s2"))
        self.model.act("sample")
        self.assertIsNotNone(self.db.get("requests", "pr", "5s3"))
        self.assertIsNone(self.db.get("requests", "pr", "5"))

    def test_R_lists_the_evaluation_next_to_its_item(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("reviewed", "pr", "6", verdict(6))
        self.model.poll()
        self.model.act("sample")
        self.model.poll()
        self.assertEqual(self.keys(), [(R1, "5"), (R1, "5s1"), (R1, "6")])

    def test_apply_on_a_skip_verdict_says_nothing_to_post(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, "skip"))
        self.model.poll()
        with self.assertLogs(fairy_tui.logger, level="INFO") as logs:
            self.model.act("apply")
        self.assertEqual(self.db.find("pr", "5"), "reviewed")
        self.assertTrue(any("nothing to post" in ln for ln in logs.output))

    def test_apply_refused_while_a_worker_holds_the_item(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        claim = self.db.claim("reviewed", "reviewed", "pr", "5")
        try:
            self.model.act("apply")
        finally:
            claim.abort()
        self.assertEqual(self.db.find("pr", "5"), "reviewed")

    def test_rerun_writes_a_request_whatever_the_state(self) -> None:
        for state in ("reviewed", "queued"):
            self.db.push(state, "pr", "5", verdict(5))
            self.model.poll()
            self.model.act("rerun")
            self.assertEqual(self.db.try_pop("requests", "pr", "5")["action"],
                             "rerun")
            self.db.try_pop(state, "pr", "5")

    def test_rerun_keeps_the_displaced_verdict(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="keep me"))
        self.db.push("reviewed", "pr", "5s1", verdict(5, msg="sample"))
        self.model.poll()
        self.model.act("rerun")
        self.assertEqual(self.db.get(filedb.SUPERSEDED_STATE, "pr", "5")
                         ["review"]["message"], "keep me")
        self.assertIsNone(self.db.get(filedb.SUPERSEDED_STATE, "pr", "5s1"))
        self.model.act("rerun", 2)
        self.assertEqual(self.db.get(filedb.SUPERSEDED_STATE, "pr", "5s1")
                         ["review"]["message"], "sample")
        self.assertIsNone(self.db.get(filedb.SUPERSEDED_STATE, "pr", "5s2"))

    def test_skip_and_cancel_move_with_a_reason(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("merge-ready", "pr", "6", {"title": "t"})
        self.model.poll()
        self.model.act("skip")
        skipped = self.db.get("skipped", "pr", "5")
        self.assertEqual(skipped["reason"], "operator skip")
        self.assertNotIn("snoozed_at", skipped)  # one-shot: no snooze
        self.assertNotIn("llm_at", skipped)  # next scan reconsiders it
        self.model.poll()
        with self.model.lock:
            self.model._move_cursor_to((R1, "pr", "6"))
        self.model.act("cancel")
        self.assertEqual(self.db.get("cancelled", "pr", "6")["reason"],
                         "operator cancel")

    def test_snooze_stamps_the_press_time(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.model.act("snooze")
        skipped = self.db.get("skipped", "pr", "5")
        self.assertEqual(skipped["reason"], "operator snooze")
        self.assertTrue(skipped["snoozed_at"])  # the snooze starts at the press

    def test_x_on_a_running_review_requests_the_cancel(self) -> None:
        self.db.push("llm", "pr", "5", verdict(5))
        self.model.poll()
        self.model.act("cancel")
        t = self.db.get("llm", "pr", "5")
        self.assertTrue(t["cancel"])
        self.assertEqual(t["reason"], "operator cancel")
        self.assertEqual(self.db.find("pr", "5"), "llm")

    def test_act_advances_to_the_next_reviewed_row(self) -> None:
        self.db.push("reviewed", "pr", "1", verdict(1))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.model.poll()
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "1"))
        self.model.act("apply")
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))

    def test_s_acknowledges_an_agent_post_and_advances(self) -> None:
        self.db.push("posted", "pr", "1", verdict(1, agent_promoted=True))
        self.db.push("posted", "pr", "2", verdict(2, agent_promoted=True))
        self.model.poll()
        self.model.act("skip")
        self.assertEqual(self.db.find("pr", "1"), "posted")
        self.assertTrue(self.db.get("posted", "pr", "1")["acknowledged_at"])
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))

    def test_applied_row_stays_listed_through_posted(self) -> None:
        # After y the agent moves the file to posted/; the row must not
        # vanish, or the operator cannot verify the post landed.
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.model.act("apply")
        self.db.try_move("outgoing", "posted", "pr", "5")  # the agent's send pass
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "posted")
        self.assertIn((R1, "5"), self.keys())


class MultiSideTests(DbCase):
    """N repos: items are keyed per repo and actions stay side-local."""

    def test_same_number_in_two_repos_is_two_rows(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db2.push("queued", "pr", "5", verdict(5))
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "reviewed")
        self.assertEqual(self.model.items[(R2, "pr", "5")].state, "queued")

    def test_act_works_on_the_cursor_rows_db(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db2.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        with self.model.lock:
            self.model._move_cursor_to((R2, "pr", "5"))
        self.model.act("apply")
        self.assertEqual(self.db2.find("pr", "5"), "outgoing")
        self.assertEqual(self.db.find("pr", "5"), "reviewed")

    def test_stats_show_what_could_be_applied(self) -> None:
        self.db.push("reviewed", "pr", "5", dict(verdict(5), action="comment"))
        self.db.push("reviewed", "pr", "6", dict(verdict(6), action="approve"))
        self.db.push("reviewed", "pr", "7", verdict(7, "skip"))  # not appliable
        self.db.push("reviewed", "issue", "8", dict(
            verdict(8, "skip", labels=[{"label": "bug", "op": "add"}]), action="skip"))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.stats_lines(120))
        self.assertIn("awaiting you: approve=1, comment=1, labels=1", text)

    def test_stats_count_the_reviews_with_a_container_on_each_host(self) -> None:
        self.db.push("llm", "pr", "5", {"title": "t", "container_hosts": [
            "fairy@h", "fairy@h:2222"]})
        self.db.push("llm", "pr", "6", {"title": "t",
                                        "container_hosts": ["fairy@h"]})
        self.db.push("llm", "issue", "7", {"title": "t"})
        self.db.push("reviewed", "pr", "8", dict(
            verdict(8), container_hosts=["fairy@h"]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.stats_lines(120))
        self.assertIn("llm hosts: fairy@h=2, fairy@h:2222=1", text)

    def test_stats_tile_one_block_per_repo(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db2.push("queued", "issue", "7", verdict(7))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            wide = fairy_tui._plain(ui.stats_lines(120)).split("\n")
            narrow = fairy_tui._plain(ui.stats_lines(24)).split("\n")
        # Wide: both repo headings land on the same tiled line (short
        # repo display names, as in the list column).
        self.assertTrue(any("r " in ln and "r2 " in ln for ln in wide), wide)
        # Narrow: the blocks stack, one heading per line.
        self.assertTrue(any("r2 " in ln and " r " not in ln for ln in narrow),
                        narrow)

    def _rows_text(self, model: fairy_tui.Model) -> list[str]:
        ui = make_ui(model)
        with model.lock:
            rows = ui.list_rows()
        return fairy_tui._plain(rows).split("\n")

    def test_a_dash_classification_stays_out_of_the_stats(self) -> None:
        self.db.push("skipped", "pr", "5", verdict(5, classification="-"))
        self.model.poll()
        with self.model.lock:
            self.assertEqual(self.model.side_stats()[R1]["cls"], {})

    def test_repo_column_only_when_sides_span_repos(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db2.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        rows = self._rows_text(self.model)
        self.assertIn("PR    r  #5", rows[0])   # short name, padded to "r2"
        self.assertIn("PR    r2 #5", rows[1])
        single = fairy_tui.Model([(R1, self.db)])
        single.poll()
        self.assertIn("PR    #5", self._rows_text(single)[0])

    def test_colliding_short_names_fall_back_to_owner_repo(self) -> None:
        model = fairy_tui.Model([("a/x", self.db), ("b/x", self.db2),
                                 ("c/y", self.db)])
        ui = make_ui(model)
        self.assertEqual(ui._repo_disp,
                         {"a/x": "a/x", "b/x": "b/x", "c/y": "y"})

    def test_visible_stats_export_matches_the_painted_pane(self) -> None:
        # e must export what is on screen: the tiled layout depends on
        # the pane width, which the draggable divider controls.
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db2.push("queued", "pr", "7", verdict(7))
        self.model.poll()
        save = tempfile.TemporaryDirectory()
        self.addCleanup(save.cleanup)
        ui = make_ui(self.model, cols=160, save_dir=Path(save.name))
        ui.focus = "tl"
        ui.layout.fx_top = 0.15  # narrow stats pane: blocks stack on screen
        rects = ui.layout.rects(ui.term.width, max(3, ui.term.height - 1))
        with self.model.lock:
            painted = fairy_tui._plain(
                ui.stats_lines(ui._text_width(rects["tl"])))
        ui.export(full=False)
        out = next(Path(save.name).glob("fairy_tui-stats-*.txt"))
        expected = painted.split("\n")[:ui._page() + 1]
        self.assertEqual(out.read_text().rstrip("\n").split("\n"), expected)

    def test_pr_and_issue_kinds_share_one_db(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("queued", "issue", "5", verdict(5))
        self.model.poll()
        self.assertEqual(self.model.items[(R1, "pr", "5")].state, "reviewed")
        self.assertEqual(self.model.items[(R1, "issue", "5")].state, "queued")


class SideBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()

    def root(self, name: str, label: str, log_files: set[Path]) -> Path:
        root = self.base / name
        root.mkdir()
        fairy_tui.db_config.write_config(root, label, log_files, None, None)
        return root

    def test_sides_come_from_each_roots_config(self) -> None:
        x = self.root("a~x", "a/x", {self.base / "x.log"})
        y = self.root("a~y", "a/y", {self.base / "y.log"})
        args = fairy_tui.parse_args(
            ["--db-root", str(x), "--db-root", str(y),
             "--db-root", str(x),
             "--tail", str(self.base / "nosuch" / ".." / "x.log"),
             "--tail", "extra.log"])
        sides, tails, patch_repos, halt_markers = fairy_tui.build_sides(args)
        self.assertEqual([label for label, _ in sides], ["a/x", "a/y"])
        self.assertEqual([db.root for _, db in sides], [x, y])
        self.assertEqual(tails, [self.base / "x.log", self.base / "y.log",
                                 Path("extra.log")])
        self.assertEqual(patch_repos, {})
        self.assertEqual(halt_markers, {"a/x": x / "halted", "a/y": y / "halted"})

    def test_the_pr_sides_patch_repo_is_returned_per_label(self) -> None:
        root = self.base / "a~x"
        root.mkdir()
        fairy_tui.db_config.write_config(
            root, "a/x", set(), {"patch-repo": "mirror"}, None)
        args = fairy_tui.parse_args(["--db-root", str(root)])
        _, _, patch_repos, _ = fairy_tui.build_sides(args)
        self.assertEqual(patch_repos, {"a/x": Path("mirror")})

    def test_the_halt_file_comes_from_either_side(self) -> None:
        root = self.base / "a~x"
        root.mkdir()
        fairy_tui.db_config.write_config(
            root, "a/x", set(), None, {"halt-file": "shared"})
        args = fairy_tui.parse_args(["--db-root", str(root)])
        _, _, _, halt_markers = fairy_tui.build_sides(args)
        self.assertEqual(halt_markers, {"a/x": Path("shared")})

    def test_missing_config_names_a_case_sibling(self) -> None:
        self.root("FFmpeg~web", "FFmpeg/web", set())
        args = fairy_tui.parse_args(["--db-root", str(self.base / "ffmpeg~Web")])
        with self.assertRaisesRegex(SystemExit, "FFmpeg~web exists"):
            fairy_tui.build_sides(args)

    def test_existing_root_without_config_does_not_blame_its_own_case(self) -> None:
        (self.base / "a~x").mkdir()
        args = fairy_tui.parse_args(["--db-root", str(self.base / "a~x")])
        with self.assertRaises(SystemExit) as ctx:
            fairy_tui.build_sides(args)
        self.assertNotIn("check the case", str(ctx.exception))


class SortTests(DbCase):
    """t cycles the visible-list sort; sorts are stable over arrival."""

    def _numbers(self) -> list[filedb.TicketId]:
        return [n for _, n in self.keys()]

    def test_status_sort_bubbles_actionable_rows_stably(self) -> None:
        for n, state in ((1, "queued"), (2, "reviewed"),
                         (3, "queued"), (4, "reviewed")):
            self.db.push(state, "pr", str(n), verdict(n))
        self.model.poll()
        self.assertEqual(self._numbers(), ["1", "2", "3", "4"])
        self.assertEqual(self.model.cycle_sort(), "status")
        # reviewed first; repo order preserved within equal status.
        self.assertEqual(self._numbers(), ["2", "4", "1", "3"])

    def test_tickets_of_an_item_stay_together_in_forge_number_order(self) -> None:
        for token in ("123", "1230", "123s1", "99"):
            self.db.push("queued", "pr", token, verdict(filedb.forge_number(token)))
        self.model.poll()
        self.assertEqual(self._numbers(), ["99", "123", "123s1", "1230"])

    def test_arrival_sort_is_by_sampling_time_and_survives_a_restart(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(
            5, sampled_at="2026-07-21T00:00:00+00:00"))
        self.db.push("reviewed", "pr", "6", verdict(
            6, sampled_at="2026-07-20T00:00:00.5+00:00"))
        self.db.push("reviewed", "pr", "7", verdict(
            7, sampled_at="2026-07-20T00:00:00+00:00"))
        self.model.poll()
        self.model.act("sample")
        for model in (self.model, fairy_tui.Model(self.model.sides)):
            model.poll()
            model.sort_mode = "arrival"
            with model.lock:
                self.assertEqual([it.number for it in model.visible()],
                                 ["7", "6", "5", "5s1"])

    def test_repo_and_number_modes(self) -> None:
        tmp3 = tempfile.TemporaryDirectory()
        self.addCleanup(tmp3.cleanup)
        db3 = filedb.Db(Path(tmp3.name))
        self.model.sides.append(("z/AA", db3))
        self.db.push("queued", "pr", "5", verdict(5))
        self.db.push("queued", "pr", "9", verdict(9))
        self.db2.push("queued", "pr", "7", verdict(7))
        self.db2.push("queued", "issue", "5", verdict(5))
        self.db2.push("queued", "pr", "5", verdict(5))
        db3.push("queued", "pr", "3", verdict(3))
        self.model.poll()

        def rows(mode: str) -> list:
            self.model.sort_mode = mode
            with self.model.lock:
                return [(it.repo, it.kind, it.number)
                        for it in self.model.visible()]
        self.assertEqual(rows("repo"), [
            (R1, "pr", "5"), (R1, "pr", "9"), (R2, "issue", "5"),
            (R2, "pr", "5"), (R2, "pr", "7"), ("z/AA", "pr", "3")])
        self.assertEqual(rows("number"), [
            ("z/AA", "pr", "3"), (R1, "pr", "5"), (R2, "issue", "5"),
            (R2, "pr", "5"), (R2, "pr", "7"), (R1, "pr", "9")])

    def test_title_mode_ignores_case(self) -> None:
        for n, title in ((1, "b"), (2, "A"), (3, "a"), (4, "C")):
            self.db.push("queued", "pr", str(n), verdict(n, title=title))
        self.model.poll()
        self.model.sort_mode = "title"
        self.assertEqual(self._numbers(), ["2", "3", "1", "4"])

    def test_cursor_follows_its_item_when_a_poll_reorders(self) -> None:
        """The cursor IS a key, not an index: a status flip elsewhere
        must never move the selection off its PR."""
        self.db.push("queued", "pr", "1", verdict(1))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.model.poll()
        self.model.sort_mode = "status"
        with self.model.lock:
            self.model._move_cursor_to((R1, "pr", "2"))
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
        self.db.try_move("queued", "reviewed", "pr", "1")  # bubbles above #2
        self.model.poll()
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
            self.assertEqual(self.model.cursor, 1)

    def test_cursor_stays_through_a_transient_rename_blip(self) -> None:
        """A poll racing a rename can see the item in no state dir for
        a tick; the grace polls keep the row alive and the sticky key
        keeps the cursor on it -- it never visits a neighbour."""
        self.db.push("reviewed", "pr", "1", verdict(1))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.model.poll()
        with self.model.lock:
            self.model._move_cursor_to((R1, "pr", "2"))
        self.db.try_pop("reviewed", "pr", "2")
        self.model.poll()
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
        self.db.push("llm", "pr", "2", verdict(2))
        self.model.poll()
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
            self.assertEqual(self.model.items[(R1, "pr", "2")].state, "llm")

    def test_cycle_wraps_back_to_repo(self) -> None:
        for expected in ("status", "number", "title", "arrival", "repo"):
            self.assertEqual(self.model.cycle_sort(), expected)

    def test_every_state_has_a_sort_priority(self) -> None:
        # A filedb state missing from _SORT_STATES would KeyError on
        # the UI thread the first time t reaches status mode.
        self.assertEqual(set(fairy_tui._SORT_STATES),
                         set(filedb.STATES) | {fairy_tui.INVALID})

    def test_t_key_keeps_the_cursor_on_its_row_and_labels_the_bar(self) -> None:
        self.db.push("queued", "pr", "1", verdict(1))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.model.poll()
        stream = io.StringIO()
        ui = make_ui(self.model, stream, cols=160)
        self.model.cursor = 1            # on #2 in repo order
        ui.dispatch(Key("t"))            # -> status sort: #2 is first
        self.assertEqual(self.model.sort_mode, "status")
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
        self.assertEqual(self.model.cursor, 0)
        ui.paint()
        self.assertIn("sort:status", stream.getvalue())


class WheelTests(DbCase):
    """The wheel moves the view; only cursor keys and clicks move the
    cursor, and the window stops chasing it until the next cursor move.

    On a real tty blessed reads the ioctl window size, not the COLUMNS/
    LINES the fixture sets, so coordinates and row counts are derived
    from the actual layout instead of hardcoded."""

    def _mouse(self, ui, name: str):
        rects = ui.layout.rects(ui.term.width, max(3, ui.term.height - 1))
        k = NamedKey(name)
        k.mouse_yx = (rects["tr"].y + 1, rects["tr"].x + 2)
        return k

    def _ui_with_rows(self):
        ui = make_ui(self.model)
        for n in range(1, ui._page() + 13):
            self.db.push("reviewed", "pr", str(n), verdict(n))
        self.model.poll()
        return ui

    def test_wheel_scrolls_the_view_and_leaves_the_cursor(self) -> None:
        ui = self._ui_with_rows()
        with self.model.lock:
            self.model.select_index(0)
        ui.paint()
        key = self.model.cursor_key
        ui.dispatch(self._mouse(ui, "MOUSE_SCROLL_DOWN"))
        self.assertEqual(ui.list_top, 3)
        self.assertEqual(self.model.cursor_key, key)
        ui.paint()
        self.assertEqual(ui.list_top, 3)  # timer repaints do not snap back

    def test_message_pane_arrows_step_the_list_cursor(self) -> None:
        ui = self._ui_with_rows()
        ui.focus = "br"
        ui.scroll["br"] = 4
        with self.model.lock:
            self.model.select_index(1)
        ui.dispatch(NamedKey("KEY_RIGHT"))
        with self.model.lock:
            self.model._sync_cursor()
            self.assertEqual(self.model.cursor, 2)
        self.assertEqual(ui.scroll["br"], 0)  # the next ticket reads from its top
        ui.dispatch(NamedKey("KEY_LEFT"))
        ui.dispatch(NamedKey("KEY_LEFT"))
        with self.model.lock:
            self.model._sync_cursor()
            self.assertEqual(self.model.cursor, 0)

    def test_logs_pane_arrows_step_the_list_cursor_too(self) -> None:
        ui = self._ui_with_rows()
        ui.focus = "bl"
        ui.scroll["bl"] = 4
        with self.model.lock:
            self.model.select_index(1)
        ui.dispatch(NamedKey("KEY_RIGHT"))
        with self.model.lock:
            self.model._sync_cursor()
            self.assertEqual(self.model.cursor, 2)
        self.assertEqual(ui.scroll["bl"], 0)

    def test_home_and_end_jump_the_cursor(self) -> None:
        ui = self._ui_with_rows()
        with self.model.lock:
            self.model.select_index(3)
        ui.dispatch(NamedKey("KEY_END"))
        with self.model.lock:
            vis = self.model._sync_cursor()
            self.assertEqual(self.model.cursor, len(vis) - 1)
        ui.dispatch(NamedKey("KEY_HOME"))
        with self.model.lock:
            self.model._sync_cursor()
            self.assertEqual(self.model.cursor, 0)

    def test_an_arrow_after_wheeling_returns_the_view_to_the_cursor(self) -> None:
        ui = self._ui_with_rows()
        with self.model.lock:
            self.model.select_index(0)
        ui.paint()
        ui.dispatch(self._mouse(ui, "MOUSE_SCROLL_DOWN"))
        ui.dispatch(self._mouse(ui, "MOUSE_SCROLL_DOWN"))
        ui.dispatch(NamedKey("KEY_DOWN"))
        ui.paint()
        self.assertLessEqual(ui.list_top, 1)
        with self.model.lock:
            self.assertIsNotNone(self.model._cursor_key())
            self.assertEqual(self.model.cursor, 1)


class CopyMessageTests(DbCase):
    def test_clicking_the_message_title_copies_the_raw_message(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="full **body**"))
        self.model.poll()
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui.paint()
        self.assertIn("⧉", stream.getvalue())
        rect = ui._shown["br"][0]
        sent: list[str] = []
        with mock.patch.object(ui, "_to_clipboard",
                               side_effect=lambda t, d: sent.append(t)):
            ui._copy_click("br", rect.x + 2, rect.y)
        self.assertEqual(sent, ["full **body**"])

    def test_an_error_ticket_copies_the_plain_pane_text(self) -> None:
        self.db.push("error", "pr", "5", {"title": "t", "error": "boom"})
        self.model.poll()
        ui = make_ui(self.model)
        ui.paint()
        rect = ui._shown["br"][0]
        sent: list[str] = []
        with mock.patch.object(ui, "_to_clipboard",
                               side_effect=lambda t, d: sent.append(t)):
            ui._copy_click("br", rect.x + 2, rect.y)
        self.assertEqual(len(sent), 1)
        self.assertIn("boom", sent[0])


class ReviewProgressColumnTests(DbCase):
    def test_the_review_stage_shows_one_glyph_per_reviewer(self) -> None:
        self.db.push("llm", "pr", "5", {
            "title": "t", "stage": "review",
            "reviewer_progress": ["pending", "running", "done", "failed"]})
        self.db.push("llm", "pr", "6", {"title": "t", "stage": "triage"})
        self.db.push("llm", "pr", "7", {"title": "t", "stage": "combine",
                                        "stage_running": True})
        self.model.poll()
        ui = make_ui(self.model)
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertTrue(any(" .oOx " in t for t in rows), rows)
        self.assertTrue(any(" triage . " in t for t in rows), rows)
        self.assertTrue(any(" combine o " in t for t in rows), rows)
        self.assertEqual(set(fairy_tui._REVIEWER_PROGRESS_GLYPH),
                         set(llm_review_api.REVIEWER_PROGRESS_STATES))


class ErrorAgeColumnTests(DbCase):
    def test_error_rows_show_the_errors_age_in_the_llm_column(self) -> None:
        from datetime import datetime, timedelta, timezone
        stamp = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        self.db.push("error", "pr", "5", {"title": "t", "error": "boom",
                                        "llm_at": stamp})
        self.model.poll()
        ui = make_ui(self.model)
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertTrue(any("err=2d" in t for t in rows), rows)


class LlmColumnStyleTests(DbCase):
    def test_moderate_and_major_verdicts_are_bold(self) -> None:
        for n, cls in enumerate(("approve", "moderate_issues", "major_issues"), 5):
            self.db.push("reviewed", "pr", str(n), verdict(n, cls))
        self.model.poll()
        with self.model.lock:
            self.model.cursor_key = ("none", "pr", "0")
        styles = {text.strip(): style for r in make_ui(self.model).list_rows()
                  for style, text in r}
        self.assertEqual(styles["ok"], "llm")
        self.assertEqual(styles["moderate"], "llm_issues")
        self.assertEqual(styles["major"], "llm_issues")


class StatusColumnTests(DbCase):
    """The letter cluster between #number and state is drawn from the
    items/ snapshot's status fields, with the cancelled ticket's reason
    taking over once the item is closed and no longer snapshotted."""

    def rows(self) -> list[str]:
        ui = make_ui(self.model)
        return ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]

    def test_open_pr_shows_automerge_and_review_counts(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t", "state": "open", "auto_merge": "merge",
            "approvals": 2, "change_requests": 1, "discussion": []})
        self.model.poll()
        self.assertIn("#5       a21", self.rows()[0])

    def writers(self, *logins: str) -> None:
        self.db.write(self.db.root / agent.WRITE_ACCESS_DOC,
                      {"logins": list(logins)})

    def test_the_second_age_is_the_last_activity_of_a_merger(self) -> None:
        """A merger is whoever merged a PR in the snapshots and holds
        write access per the agent's document; the age comes from the
        snapshot's discussion and events, so all of it is right as soon
        as the files land."""
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        day = lambda n: (now - timedelta(days=n)).isoformat()
        for n in (5, 6):
            self.db.push("reviewed", "pr", str(n), verdict(n))
        self.db.push("items", "pr", "5", {
            "state": "open",
            "discussion": [{"kind": "comment", "author": "alice",
                            "created_at": day(3)},
                           {"kind": "review", "author": "bob",
                            "submitted_at": day(1)},
                           {"kind": "comment", "author": "carol",
                            "created_at": day(5)},
                           {"kind": "label_added", "author": "alice",
                            "created_at": day(2)}]})
        self.db.push("items", "pr", "6", {
            "state": "open",
            "discussion": [{"kind": "comment", "author": "bob",
                            "created_at": day(1)},
                           {"kind": "mentioned_in_comment", "author": "alice",
                            "created_at": day(0)},
                           {"kind": "mentioned_in_commit", "author": "alice",
                            "created_at": day(0)}]})
        self.db.push("items", "pr", "7", {
            "state": "merged", "author": "carol",
            "discussion": [{"kind": "state", "state": "merged",
                            "author": "alice", "created_at": day(9)}]})
        self.model.poll()
        self.assertIn("  1d       ", self.rows()[0])
        self.writers("alice", "bob", "carol")
        self.model.poll()
        self.assertIn("  1d   2d  ", self.rows()[0])
        self.assertIn("  1d       ", self.rows()[1])
        self.db.push("items", "pr", "8", {
            "state": "merged", "author": "bob",
            "discussion": [{"kind": "state", "state": "merged",
                            "author": "bob", "created_at": day(8)}]})
        self.model.poll()
        self.assertIn("  1d   1d  ", self.rows()[0])
        self.assertIn("  1d   1d  ", self.rows()[1])
        self.writers("alice")
        self.model.poll()
        self.assertIn("  1d   2d  ", self.rows()[0])
        self.assertIn("  1d       ", self.rows()[1])

    def test_mergers_names_are_styled_brighter(self) -> None:
        self.db.push("reviewed", "pr", "4", dict(
            verdict(4, discussion=[{"kind": "comment", "author": "bob",
                                    "created_at": "2026-07-27T04:15:00Z",
                                    "body": "hi"}]),
            author="dave"))
        self.db.push("reviewed", "pr", "5", dict(verdict(5), author="alice"))
        self.db.push("reviewed", "pr", "6", dict(verdict(6), author="bob"))
        self.db.push("items", "pr", "7", {
            "state": "merged", "author": "carol",
            "discussion": [{"kind": "state", "state": "merged",
                            "author": "bob"}]})
        names = ("alice", "bob", "dave")

        def list_styles() -> dict[str, str]:
            return {text.strip(): style
                    for row in make_ui(self.model).list_rows()[1:]
                    for style, text in row if text.strip() in names}
        self.model.poll()
        self.assertEqual(list_styles(), {"alice": "label", "bob": "label"})
        self.writers("bob", "carol")
        self.model.poll()
        ui = make_ui(self.model)
        self.assertEqual(list_styles(), {"alice": "label", "bob": "merger"})
        styles = {text: style for line in ui.detail_lines(100)
                  for style, text in line if text in names}
        self.assertEqual(styles, {"dave": "text", "bob": "merger"})

    def test_sample_tickets_share_the_base_items_status(self) -> None:
        self.db.push("reviewed", "pr", "5s2", verdict(5))
        self.db.push("items", "pr", "5", {
            "state": "open", "approvals": 1, "change_requests": 0})
        self.model.poll()
        self.assertIn("#5s2     " + " 10", self.rows()[0])

    def test_a_long_sample_token_keeps_the_columns_aligned(self) -> None:
        self.db.push("reviewed", "pr", "21684s1", verdict(21684))
        self.db.push("reviewed", "pr", "9", verdict(9))
        self.model.poll()
        self.assertEqual(len({r.index("reviewed") for r in self.rows()}), 1)

    def test_merged_pr_distinguishes_auto_from_manual(self) -> None:
        self.db.push("cancelled", "pr", "5",
                     dict(verdict(5), reason="merged", auto_merge="merge"))
        self.db.push("cancelled", "pr", "6", dict(verdict(6), reason="merged"))
        self.db.push("cancelled", "pr", "7",
                     dict(verdict(7), reason="closed without merge"))
        with self.model.lock:
            self.model.filter_mode = "all"
        self.model.poll()
        clusters = [r[19:23] for r in self.rows()]
        self.assertEqual(clusters, ["M   ", "m   ", "C   "])

    def test_a_closed_pr_is_rejected_only_once_the_mirror_lacks_it(self) -> None:
        for n, verdict_fields in ((5, {"landed_sha": None, "landing_verified_at": "t"}),
                                  (6, {"landed_sha": "m1", "landing_verified_at": "t"}),
                                  (7, {})):
            self.db.push("cancelled", "pr", str(n),
                         dict(verdict(n), reason="closed without merge"))
            self.db.push("items", "pr", str(n), {"state": "closed", **verdict_fields})
        with self.model.lock:
            self.model.filter_mode = "all"
        self.model.poll()
        self.assertEqual([r[19:23] for r in self.rows()], ["R   ", "m   ", "C   "])
        self.assertEqual([r[23:36].strip() for r in self.rows()],
                         ["cancelled", "merged", "cancelled"])

    def test_a_pr_shows_its_resolution_label_like_an_issue(self) -> None:
        self.db.push("cancelled", "pr", "5",
                     dict(verdict(5), reason="closed without merge"))
        self.db.push("items", "pr", "5", {
            "state": "closed", "landed_sha": None, "landing_verified_at": "t",
            "labels": ["avformat", "resolution/duplicate"]})
        self.db.push("reviewed", "pr", "6", verdict(6, expected_patch_ids=["p1"]))
        self.db.push("items", "pr", "6", {
            "state": "open", "approvals": 0, "change_requests": 0,
            "head_sha": "moved", "patch_ids": ["p2"],
            "labels": ["resolution/duplicate"]})
        self.db.push("reviewed", "pr", "7", verdict(7))
        self.db.push("items", "pr", "7", {
            "state": "open", "approvals": 0, "change_requests": 0,
            "head_sha": "h7", "labels": ["resolution/duplicate"]})
        self.db.push("reviewed", "issue", "8", verdict(8))
        self.db.push("items", "issue", "8", {
            "state": "closed", "labels": ["resolution/duplicate"]})
        with self.model.lock:
            self.model.filter_mode = "all"
        self.model.poll()
        self.assertEqual([r[19:23] for r in self.rows()],
                         ["C  d", "R  d", " 00P", " 00d"])

    def test_issue_letters_come_from_labels_and_state(self) -> None:
        self.db.push("reviewed", "issue", "3", verdict(3))
        self.db.push("items", "issue", "3", {
            "state": "open",
            "labels": ["bug", "repro/yes", "resolution/fixed"]})
        self.db.push("reviewed", "issue", "4", verdict(4))
        self.db.push("items", "issue", "4", {
            "state": "closed", "labels": ["enhancement", "repro/no(env)",
                                          "resolution/wontfix"]})
        self.model.poll()
        clusters = [r[19:23] for r in self.rows()]
        self.assertEqual(clusters, ["OBYf", "CEnw"])

    def test_forced_reviews_carry_a_plus_through_queued_and_llm(self) -> None:
        self.db.push("queued", "pr", "5", dict(verdict(5), forced=True))
        self.db.push("queued", "pr", "6", dict(verdict(6), forced=False))
        self.model.poll()
        self.assertIn("queued+", self.rows()[0])
        self.assertIn("queued ", self.rows()[1])
        self.db.try_move("queued", "llm", "pr", "5",
                         mutate=lambda d: d.update(stage="triage"))
        self.model.poll()
        self.assertIn("llm+", self.rows()[0])

    def test_a_push_after_the_review_marks_the_row(self) -> None:
        for n, head, patch_ids in ((5, "moved", ["p2"]), (6, "moved", ["p1"]),
                                   (7, "moved", None), (8, "h8", ["p2"])):
            self.db.push("reviewed", "pr", str(n),
                         verdict(n, expected_patch_ids=["p1"]))
            self.db.push("items", "pr", str(n), {
                "state": "open", "approvals": 0, "change_requests": 0,
                "head_sha": head, "patch_ids": patch_ids})
        self.db.push("queued", "pr", "9", dict(verdict(9), prepared={"pr": {}}))
        self.db.push("items", "pr", "9", {
            "state": "open", "approvals": 0, "change_requests": 0,
            "head_sha": "moved", "patch_ids": ["p1"]})
        self.model.poll()
        self.assertEqual([r[19:23] for r in self.rows()],
                         [" 00P", " 00r", " 00P", " 00 ", " 00 "])
        cells = [seg for row in make_ui(self.model).list_rows()[1:]
                 for seg in row if seg in (("sc_rebased", "r"), ("sc_bad", "P"))]
        self.assertEqual(cells, [("sc_rebased", "r"), ("sc_bad", "P")])

    def test_without_a_snapshot_the_cluster_is_blank(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        self.assertIn("#5             reviewed", self.rows()[0])

    def test_a_snapshot_rewrite_updates_the_status(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {"state": "open", "approvals": 0,
                                          "change_requests": 0})
        self.model.poll()
        self.assertIn("#5        00", self.rows()[0])
        self.db.push("items", "pr", "5", {"state": "open", "approvals": 3,
                                          "change_requests": 0})
        self.model.poll()
        self.assertIn("#5        30", self.rows()[0])


class AuthorColumnTests(DbCase):
    def test_the_author_precedes_the_title_at_a_fixed_width(self) -> None:
        self.db.push("reviewed", "pr", "5", dict(verdict(5), author="alice"))
        self.db.push("reviewed", "pr", "6",
                     dict(verdict(6), author="mallory" * 2))
        self.db.push("requests", "pr", "7", {"title": "from disk"})
        self.db.push("items", "pr", "7", {"state": "open", "author": "carol"})
        self.model.poll()
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in make_ui(self.model).list_rows()]
        self.assertEqual([r[-20:] for r in rows],
                         ["alice      from disk", "mallorymal from disk",
                          "carol      from disk"])


def _branch_verdict(n: int, pr: dict | None = None) -> dict:
    v = verdict(n)
    v["review"]["branches"] = [{
        "branch": "fix-x", "mode": "force", "pr": pr, "repo": "r",
        "sha": "a" * 40, "old_sha": "e" * 40, "bundle": "QUJD",
        "objects_repo": "/client/r", "diff_base_sha": "b" * 40}]
    return v


@contextlib.contextmanager
def _fake_store(record, *, extra_objects=None):
    yield Path("/store/record.git")


class BranchMarkerTests(DbCase):
    """A review that persists branches is marked in the list and its
    detail shows each branch with the diff it would publish."""

    def rows(self) -> list[str]:
        ui = make_ui(self.model)
        return ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]

    def test_a_deletion_renders_without_a_diff(self) -> None:
        v = verdict(6, msg="Deleted branch `fairy/stale`.")
        v["review"]["branches"] = [{
            "branch": "stale", "mode": "delete", "pr": None, "repo": "r",
            "sha": "c" * 40, "old_sha": "c" * 40, "bundle": "",
            "objects_repo": "/client/r", "diff_base_sha": None}]
        self.db.push("reviewed", "pr", "6", v)
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               side_effect=AssertionError("diffed")), \
                self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(100))
        self.assertIn("delete fairy/stale", text)
        self.assertIn("deleted when the review is sent (y)", text)

    def test_list_rows_mark_reviews_with_branches(self) -> None:
        self.db.push("reviewed", "pr", "5", _branch_verdict(5))
        self.db.push("reviewed", "pr", "6", _branch_verdict(
            6, pr={"title": "Fix x", "body": "", "target": "master"}))
        self.db.push("reviewed", "pr", "7", verdict(7))
        self.model.poll()
        by_number = {row.split("#", 1)[1].split()[0]: row.split("#", 1)[1][12]
                     for row in self.rows()}
        self.assertEqual(by_number["5"], "»")
        self.assertEqual(by_number["6"], "»")
        self.assertEqual(by_number["7"], " ")

    def test_pr_marker_uses_the_red_style(self) -> None:
        # ticket 4 exists to absorb the cursor, whose row renders as one
        # plain string without per-cell styles
        self.db.push("reviewed", "pr", "4", verdict(4))
        self.db.push("reviewed", "pr", "5", _branch_verdict(5))
        self.db.push("reviewed", "pr", "6", _branch_verdict(
            6, pr={"title": "Fix x", "body": "", "target": "master"}))
        self.model.poll()
        ui = make_ui(self.model)
        by_number = {}
        for row in ui.list_rows():
            if isinstance(row, list):
                number = next(t for _, t in row if t.startswith("#"))
                by_number[number.lstrip("#").split()[0]] = row[8][0]
        self.assertEqual(by_number["5"], "br_mark")
        self.assertEqual(by_number["6"], "br_pr_mark")

    def test_detail_shows_branch_block_and_diff(self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(
            6, pr={"title": "Fix x", "body": "Adds the missing bounds check.",
                   "target": "master"}))
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  return_value=b"commit " + b"a" * 40
                                  + b"\nAuthor: Jane Doe <jane@example.org>\n"
                                    b"\n    fix\n") as patches, \
                self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(100))
        self.assertIn("fairy/fix-x", text)
        self.assertIn("force", text)
        self.assertIn('PR "Fix x" into master', text)
        self.assertIn("Adds the missing bounds check.", text)
        self.assertIn("not named in the message: y leaves it unpublished", text)
        self.assertIn(f"branch commits {'b' * 12}..{'a' * 12}", text)
        self.assertIn("Jane Doe", text)
        patches.assert_called_once()

    def test_range_diff_mode_shows_a_force_pushs_rewrite(self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("/patch/repo")}
        ui.branch_diff_mode = "range-diff"
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_resolve_first",
                                  return_value="e" * 40) as resolve, \
                mock.patch.object(fairy_tui.git_util, "git_range_diff",
                                  return_value=b"1:  abc ! 1:  def rework"), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream") as patches, \
                self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(100))
        self.assertIn(f"range-diff {'e' * 12}...{'a' * 12}", text)
        self.assertIn("rework", text)
        patches.assert_not_called()
        # the published tip may live on a dedicated fork remote
        self.assertIn("fairy/fairy/fix-x", resolve.call_args.args[1])

    def test_b_toggles_a_force_push_between_commits_and_range_diff(
            self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("/patch/repo")}
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  return_value=b"+x"), \
                mock.patch.object(fairy_tui.git_util, "git_resolve_first",
                                  return_value="e" * 40), \
                mock.patch.object(fairy_tui.git_util, "git_range_diff",
                                  return_value=b"1:  abc ! 1:  def rework"), \
                self.model.lock:
            self.assertIn("branch commits",
                          fairy_tui._plain(ui.detail_lines(100)))
            ui.dispatch(Key("b"))
            self.assertIn("range-diff",
                          fairy_tui._plain(ui.detail_lines(100)))
            ui.dispatch(Key("b"))
            self.assertIn("branch commits",
                          fairy_tui._plain(ui.detail_lines(100)))

    def test_bundles_are_not_kept_resident_in_the_model(self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        item = next(iter(self.model.items.values()))
        self.assertNotIn("bundle", fairy_tui._ticket_branches(item.data)[0])

    def test_diff_body_rereads_the_bundle_from_the_ticket(self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        ui = make_ui(self.model)
        item = next(iter(self.model.items.values()))
        seen: list[object] = []

        @contextlib.contextmanager
        def store(record, *, extra_objects=None):
            seen.append(record.get("bundle"))
            yield Path("/store/record.git")

        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               store), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  return_value=b"+x"):
            ui._branch_diff_body(
                item, fairy_tui._ticket_branches(item.data)[0])
        self.assertEqual(seen, ["QUJD"])

    def test_a_failing_branch_preview_is_logged_once(self) -> None:
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        ui = make_ui(self.model)
        item = next(iter(self.model.items.values()))
        record = fairy_tui._ticket_branches(item.data)[0]
        failing = mock.patch.object(
            fairy_tui.branch_persist, "materialized_record",
            side_effect=RuntimeError("lacks prerequisite"))
        with failing, mock.patch.object(fairy_tui.time, "monotonic",
                                        side_effect=[0, 100, 100]), \
                self.assertLogs(fairy_tui.logger, level="ERROR") as logs:
            ui._branch_diff_body(item, record)
            ui._branch_diff_body(item, record)
        self.assertEqual(len(logs.output), 1)
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  return_value=b"+x"), \
                mock.patch.object(fairy_tui.time, "monotonic",
                                  return_value=200):
            ui._branch_diff_body(item, record)
        with failing, self.assertLogs(fairy_tui.logger, level="ERROR") as logs:
            ui._diff_cache.clear()
            ui._branch_diff_body(item, record)
        self.assertEqual(len(logs.output), 1)

    def test_issue_branch_diffs_are_warmed_before_paint(self) -> None:
        v = _branch_verdict(9)
        self.db.push("reviewed", "issue", "9", v)
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.object(ui, "_branch_diff_body",
                               return_value=tui_core.Chain()) as body:
            ui._warm_diff_cache()
        body.assert_called_once()

    def test_range_diff_failure_falls_back_to_the_commits(self) -> None:
        """The published tip may resolve in the patch repo while its
        objects are absent from the materialized record; the preview
        must degrade to the recorded diff base, not to a git error."""
        self.db.push("reviewed", "pr", "6", _branch_verdict(6))
        self.model.poll()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("/patch/repo")}
        ui.branch_diff_mode = "range-diff"
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_resolve_first",
                                  return_value="e" * 40), \
                mock.patch.object(fairy_tui.git_util, "git_range_diff",
                                  side_effect=RuntimeError("missing objects")), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  return_value=b"+one line") as patches, \
                self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(100))
        self.assertIn(f"branch commits {'b' * 12}..{'a' * 12}", text)
        patches.assert_called_once()

    def _baseless_detail(self, bundle: bytes, patches: mock.Mock) -> str:
        v = _branch_verdict(6)
        v["review"]["branches"][0].update(
            diff_base_sha=None, bundle=base64.b64encode(bundle).decode())
        self.db.push("reviewed", "pr", "6", v)
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.object(fairy_tui.branch_persist, "materialized_record",
                               _fake_store), \
                mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                                  patches), \
                self.model.lock:
            return fairy_tui._plain(ui.detail_lines(100))

    def test_an_orphan_branch_shows_its_whole_history(self) -> None:
        patches = mock.Mock(return_value=b"+x")
        text = self._baseless_detail(
            b"# v2 git bundle\n" + b"a" * 40 + b" refs/heads/fix-x\n\nPACK",
            patches)
        self.assertIn(f"orphan branch ..{'a' * 12}  shares no history", text)
        self.assertIsNone(patches.call_args.args[1])

    def test_a_branch_without_a_derivable_base_stays_baseless(self) -> None:
        patches = mock.Mock()
        text = self._baseless_detail(
            b"# v2 git bundle\n-" + b"b" * 40 + b" one\n-" + b"c" * 40
            + b" two\n" + b"a" * 40 + b" refs/heads/fix-x\n\nPACK", patches)
        self.assertIn("no diff base recorded", text)
        patches.assert_not_called()

    def test_a_branch_without_a_bundle_stays_baseless(self) -> None:
        patches = mock.Mock()
        text = self._baseless_detail(b"", patches)
        self.assertIn("no diff base recorded", text)
        patches.assert_not_called()


class HelpTests(DbCase):
    """? renders README-TUI.md full-screen until any non-scroll key."""

    def test_help_opens_scrolls_and_any_key_returns(self) -> None:
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui.dispatch(Key("?"))
        self.assertIn("fairy_tui.py", ui.help_text)
        ui.paint()
        self.assertIn("README-TUI.md", stream.getvalue())
        ui.dispatch(NamedKey("KEY_UP"))
        self.assertEqual(ui.help_scroll, 0)  # never above the top
        ui.dispatch(NamedKey("KEY_DOWN"))
        self.assertEqual(ui.help_scroll, 1)
        ui.dispatch(Key("q"))
        self.assertIsNone(ui.help_text)
        self.assertFalse(ui.model.quit_flag)  # q closed help, not the app


class PauseTests(DbCase):
    """p freezes the session's agents/workers; a second p thaws them."""

    def test_session_pids_finds_marked_siblings_with_children(self) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c",
             "import subprocess, sys, time\n"
             "p = subprocess.Popen([sys.executable, '-c',"
             " 'import time; time.sleep(30)'])\n"
             "print(p.pid, flush=True)\n"
             "time.sleep(30)",
             "agent.py"],
            stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.kill)
        self.addCleanup(child.stdout.close)
        grandchild = int(child.stdout.readline())
        self.addCleanup(lambda: os.kill(grandchild, signal.SIGKILL))
        other = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(other.kill)
        pids = fairy_tui.session_pids(parent=os.getpid())
        self.assertIn(child.pid, pids)
        self.assertIn(grandchild, pids)
        self.assertNotIn(other.pid, pids)
        self.assertNotIn(os.getpid(), pids)

    def test_shift_p_stops_the_tree_and_a_second_one_continues_it(self) -> None:
        ui = make_ui(self.model)
        sent: list[tuple[int, int]] = []
        with mock.patch.object(fairy_tui, "session_pids",
                               return_value=[111, 222]), \
                mock.patch.object(fairy_tui.os, "kill",
                                  side_effect=lambda p, s: sent.append((p, s))):
            ui.dispatch(Key("P"))
            self.assertEqual(sent, [(111, signal.SIGSTOP),
                                    (222, signal.SIGSTOP)])
            self.assertEqual(ui.hard_paused, [111, 222])
            self.assertIn("HARD PAUSED",
                          fairy_tui._plain(ui.stats_lines(80)))
            sent.clear()
            ui.dispatch(Key("P"))
            self.assertEqual(sent, [(111, signal.SIGCONT),
                                    (222, signal.SIGCONT)])
            self.assertEqual(ui.hard_paused, [])

    def test_p_pauses_every_repo_until_pressed_again(self) -> None:
        ui = make_ui(self.model)
        markers = [db.root / "queued" / filedb.PAUSE_MARKER
                   for db in (self.db, self.db2)]
        ui.dispatch(Key("p"))
        self.assertTrue(all(m.exists() for m in markers))
        self.assertIn("PAUSED", fairy_tui._plain(ui.stats_lines(80)))
        ui = make_ui(self.model)
        self.assertIn("p resume", ui._status_plain)
        ui.dispatch(Key("p"))
        self.assertFalse(any(m.exists() for m in markers))
        self.assertNotIn("PAUSED", fairy_tui._plain(ui.stats_lines(80)))

    def test_f_requests_a_forge_scan_of_every_repo(self) -> None:
        make_ui(self.model).dispatch(Key("f"))
        for db in (self.db, self.db2):
            self.assertTrue(
                (db.root / "requests" / agent.SCAN_REQUEST).exists())
        self.model.poll()
        self.assertEqual(self.keys(), [])

    def test_a_halted_side_is_announced_in_the_header(self) -> None:
        ui = make_ui(self.model)
        halt_marker.halt(halt_marker.path(self.db2.root),
                         "carol posted 'STOP' in https://forge/pr/1")
        self.assertIn(f"HALTED {ui._repo_disp[R2]}: carol posted 'STOP' in "
                      "https://forge/pr/1",
                      fairy_tui._plain(ui.stats_lines(120)))

    def test_quit_thaws_paused_processes(self) -> None:
        """A frozen daemon never sees the launcher's exit-trap SIGTERM,
        so quitting the TUI while paused must thaw first."""
        ui = make_ui(self.model)
        ui.hard_paused = [111]
        self.model.quit_all()
        sent: list[tuple[int, int]] = []
        with mock.patch.object(fairy_tui, "Thread"), \
                mock.patch.object(fairy_tui.os, "kill",
                                  side_effect=lambda p, s: sent.append((p, s))):
            ui.run()
        self.assertEqual(sent, [(111, signal.SIGCONT)])
        self.assertEqual(ui.hard_paused, [])


class DetailTests(DbCase):
    """The detail pane renders everything from the ticket dict."""

    def _detail_text(self) -> str:
        ui = make_ui(self.model)
        with self.model.lock:
            return fairy_tui._plain(ui.detail_lines(100))

    def test_reviewed_ticket_renders_message_and_action(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="persisted body"))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("persisted body", text)
        self.assertIn("state reviewed", text)
        self.assertIn("comment", text)  # rebuilt decision's action

    def test_an_unacknowledged_agent_post_says_how_to_clear_it(self) -> None:
        self.db.push("posted", "pr", "5", verdict(5, agent_promoted=True))
        self.model.poll()
        self.assertIn("posted by the agent — y or s acknowledges",
                      self._detail_text())

    def test_an_acknowledged_error_says_how_to_clear_it(self) -> None:
        self.db.push("error", "issue", "5s2", {"error": "LLM analysis failed",
                                               "acknowledged_at": "2026-01-01T00:00:00+00:00"})
        self.model.filter_mode = "actionable"
        self.model.poll()
        self.assertIn("state error (s skips, r retries, x drops)", self._detail_text())

    def test_a_cross_reference_line_names_the_mentioning_item(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "mentioned_in_comment", "author": "fairy", "number": 24049,
             "repository": "o/other", "title": "the other one",
             "action": "closes", "body": "fixed by this",
             "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(90))
        self.assertIn("fairy", text)
        self.assertIn("mentioned this in a comment on o/other#24049 the other one (closes)", text)
        self.assertNotIn("fixed by this", text)

    def test_clicking_a_mention_header_unfolds_its_text(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "mentioned_in_comment", "author": "fairy", "number": 24049,
             "repository": "o/other", "title": "the other one",
             "action": "none", "body": "the other review, at length",
             "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        ui = make_ui(self.model)
        ui.paint()
        rect, gutter, rows = ui._shown["br"]
        header = next(i for i, r in enumerate(rows) if r.startswith("▸ fairy"))
        self.assertNotIn("at length", "\n".join(rows))
        sent: list[str] = []
        with mock.patch.object(ui, "_to_clipboard",
                               side_effect=lambda t, d: sent.append(t)):
            ui._copy_click("br", rect.x + gutter + rows[header].index("#24049"),
                           rect.y + 1 + header)
            ui.paint()
            rows = ui._shown["br"][2]
            self.assertIn("▾ fairy", rows[header])
            self.assertIn("the other review, at length", rows[header + 1])
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header)
            ui.paint()
        self.assertNotIn("at length", "\n".join(ui._shown["br"][2]))
        self.assertEqual(sent, [])

    def test_clicking_a_details_header_unfolds_the_entry(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg=(
            "LLM-X\n1. <details><summary><b>Minor</b> — the `reconnect_at_eof` claim</summary>\n"
            "\n   the folded evidence\n   </details>\n"
            "<details><summary><b>Verification</b></summary>\n\nran fate\n</details>\n")))
        self.model.poll()
        ui = make_ui(self.model)
        ui.paint()
        rect, gutter, rows = ui._shown["br"]
        self.assertNotIn("folded evidence", "\n".join(rows))
        header = next(i for i, r in enumerate(rows) if r.startswith("1. ▸ Minor"))
        with mock.patch.object(ui, "_to_clipboard", side_effect=AssertionError):
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header)
            ui.paint()
            rows = ui._shown["br"][2]
            self.assertIn("1. ▾ Minor — the reconnect_at_eof claim", rows[header])
            self.assertIn("the folded evidence", rows[header + 1])
            self.assertIn("▸ Verification", rows[header + 2])
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header + 2)
            ui.paint()
            rows = ui._shown["br"][2]
            self.assertIn("▾ Verification", rows[header + 2])
            self.assertIn("ran fate", rows[header + 3])
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header)
            ui.paint()
        rows = ui._shown["br"][2]
        self.assertNotIn("folded evidence", "\n".join(rows))
        self.assertIn("ran fate", rows[header + 2])

    def test_nested_details_headers_show_and_toggle_inside_their_unfolded_block(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg=(
            "LLM-X\n<details><summary><b>Dropped claims</b></summary>\n\n"
            "1. <details><summary><b>Dropped</b> — the CI claim</summary>\n\n"
            "   the dropped evidence\n   </details>\n</details>\n")))
        self.model.poll()
        ui = make_ui(self.model)
        ui.paint()
        rect, gutter, rows = ui._shown["br"]
        self.assertNotIn("the CI claim", "\n".join(rows))
        header = next(i for i, r in enumerate(rows) if r.startswith("▸ Dropped claims"))
        with mock.patch.object(ui, "_to_clipboard", side_effect=AssertionError):
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header)
            ui.paint()
            rows = ui._shown["br"][2]
            self.assertIn("1. ▸ Dropped — the CI claim", rows[header + 1])
            ui._copy_click("br", rect.x + gutter, rect.y + 1 + header + 1)
            ui.paint()
        rows = ui._shown["br"][2]
        self.assertIn("1. ▾ Dropped — the CI claim", rows[header + 1])
        self.assertIn("the dropped evidence", rows[header + 2])

    def test_a_click_on_a_list_row_still_copies_its_number(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        ui = make_ui(self.model)
        ui.paint()
        rect, gutter, rows = ui._shown["tr"]
        sent: list[str] = []
        with mock.patch.object(ui, "_to_clipboard",
                               side_effect=lambda t, d: sent.append(t)):
            ui._copy_click("tr", rect.x + gutter + rows[0].index("#5"), rect.y + 1)
        self.assertEqual(sent, ["5"])

    def test_the_typed_event_lines(self) -> None:
        at = "2026-07-19T09:00:00Z"
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "unassigned", "author": "a", "assignee": "dowu", "created_at": at},
            {"kind": "milestone_changed", "author": "a", "old_milestone": "9.0",
             "new_milestone": "9.1", "created_at": at},
            {"kind": "milestone_removed", "author": "a", "milestone": "9.1", "created_at": at},
            {"kind": "title_changed", "author": "a", "old_title": "x", "new_title": "y", "created_at": at},
            {"kind": "target_branch_changed", "author": "a", "old_ref": "master",
             "new_ref": "release", "created_at": at},
            {"kind": "head_branch_deleted", "author": "a", "branch": "fix", "created_at": at},
            {"kind": "head_branch_deleted", "author": "a", "created_at": at},
            {"kind": "target_branch_changed", "author": "a", "created_at": at},
            {"kind": "dependency_added", "author": "a", "repository": "o/r", "number": 9,
             "title": "blocker", "created_at": at},
            {"kind": "review_dismissed", "author": "a", "reason": "stale now", "created_at": at},
            {"kind": "due_date_changed", "author": "a", "old_date": "2026-12-01",
             "new_date": "2026-12-24", "created_at": at},
            {"kind": "locked", "author": "a", "reason": "too heated", "created_at": at}]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(90))
        for line in ("unassigned dowu", "changed the milestone from 9.0 to 9.1",
                     "removed the milestone 9.1", 'changed the title from "x" to "y"',
                     "changed the target branch from master to release",
                     "deleted the head branch fix", "added a dependency on o/r#9 blocker",
                     "dismissed a review: stale now",
                     "changed the due date from 2026-12-01 to 2026-12-24",
                     "locked the discussion: too heated"):
            self.assertIn(line, text)
        self.assertNotIn("None", text)

    def test_the_descriptions_reactions_render_under_it(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t", "author": "a", "body": "the ask",
            "reactions": {"+1": ["dave"]}, "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertLess(text.index("the ask"), text.index("+1 dave"))

    def test_the_byline_names_assignees_and_milestone(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t", "author": "a", "assignees": ["michaelni", "dowu"],
            "milestone": "9.1", "locked": True, "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("assignee michaelni, dowu   milestone 9.1   locked",
                      self._detail_text())

    def test_the_descriptions_attachments_render_under_it(self) -> None:
        self.db.push("reviewed", "issue", "5", verdict(5))
        self.db.push("items", "issue", "5", {
            "title": "t", "author": "a", "body": "crash", "discussion": [],
            "attachment_urls": [{"name": "sample.mkv", "size": 7,
                                 "url": "https://forge/attachments/9"}]})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("https://forge/attachments/9  sample.mkv", self._detail_text())

    def test_reactions_render_under_the_body(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "comment", "author": "a", "body": "a claim",
             "reactions": {"+1": ["michaelni", "dowu"], "-1": ["cibado"]},
             "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(90))
        self.assertIn("+1 michaelni, dowu  -1 cibado", text)

    def test_a_commit_reference_line_names_the_commit(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "mentioned_in_commit", "author": "michaelni", "sha": "b" * 40,
             "body": "the fix", "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(90))
        self.assertIn("▸ michaelni  mentioned this from commit bbbbbbbbbb", text)
        self.assertNotIn("the fix", text)

    def test_a_review_request_line_names_requester_and_reviewer(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "review_request", "author": "michaelni",
             "reviewer": "fairy", "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        ui = make_ui(self.model)
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(90))
        self.assertIn("michaelni", text)
        self.assertIn("requested a review from fairy", text)

    def test_a_label_line_names_the_label(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "label_added", "author": "ffmpeg-devel", "label": "swscale",
             "created_at": "2026-07-19T09:00:00Z"},
            {"kind": "label_removed", "author": "michaelni", "label": "new",
             "created_at": "2026-07-19T09:01:00Z"}]))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("ffmpeg-devel  added the label swscale", text)
        self.assertIn("michaelni  removed the label new", text)

    def test_a_state_line_names_who_closed_the_item(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "state", "author": "michaelni", "state": "closed",
             "created_at": "2026-07-19T09:00:00Z"}]))
        self.model.poll()
        self.assertIn("michaelni  closed", self._detail_text())

    def test_the_opening_description_leads_the_thread(self) -> None:
        """An item whose only text is its description (no comments yet)
        showed an empty thread while the forge web UI showed the post."""
        self.db.push("reviewed", "pr", "5", verdict(
            5, body="the initial message", discussion=[
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "ack"}]))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("discussion (2)", text)
        self.assertIn("a  description", text)
        self.assertIn("the initial message", text)
        self.assertLess(text.index("the initial message"), text.index("ack"))

    def test_the_review_renders_at_the_threads_end_marked_unposted(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(
            5, msg="persisted body", discussion=[
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"}]))
        self.model.poll()
        text = self._detail_text()
        self.assertLess(text.index("please rebase"),
                        text.index("persisted body"))
        self.assertLess(text.index("NOT POSTED"), text.index("persisted body"))

    def test_a_posted_review_loses_the_unposted_mark(self) -> None:
        self.model.filter_mode = "all"  # posted rows hide from "relevant"
        self.db.push("posted", "pr", "5", verdict(
            5, msg="persisted body",
            posted_at="2026-07-21T00:00:00+00:00"))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("persisted body", text)
        self.assertIn("review  2026-07-21", text)
        self.assertNotIn("NOT POSTED", text)

    def test_an_unposted_review_says_it_closes_the_pr(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="superseded by #6"))
        self.db.try_move("reviewed", "reviewed", "pr", "5",
                         mutate=lambda d: d["review"].update(close=True))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("comment + CLOSES the PR", text)
        self.assertIn("ago)  CLOSES the PR", text)

    def test_a_posted_review_says_it_closed_the_issue(self) -> None:
        self.model.filter_mode = "all"
        self.db.push("posted", "issue", "7", verdict(
            7, "reply", msg="duplicate of #1", expected_head_sha=None,
            posted_at="2026-07-21T00:00:00+00:00"))
        self.db.try_move("posted", "posted", "issue", "7",
                         mutate=lambda d: d["review"].update(close=True))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("comment + CLOSES the issue", text)
        self.assertIn("ago)  closed the issue", text)

    def test_a_posted_review_renders_where_it_was_sent(self) -> None:
        self.model.filter_mode = "all"
        self.db.push("posted", "pr", "5", verdict(
            5, msg="persisted body", posted_at="2026-07-21T00:00:00+00:00",
            discussion=[
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"},
                {"kind": "push", "author": "a", "commit_ids": ["abcdef1234"],
                 "created_at": "2026-08-07T12:00:00Z", "head_sha": "abcdef1234"},
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-08-10T09:00:00Z", "body": "rebased"}]))
        self.model.poll()
        text = self._detail_text()
        self.assertLess(text.index("please rebase"), text.index("persisted body"))
        self.assertLess(text.index("persisted body"), text.index("pushed 1 commit"))
        self.assertLess(text.index("pushed 1 commit"), text.index("rebased"))

    def test_the_unposted_review_renders_below_the_thread(self) -> None:
        disc = [
            {"kind": "comment", "author": "carol",
             "created_at": "2026-07-18T09:00:00Z", "body": "please **rebase**",
             "attachment_urls": [{"name": "log.txt", "size": 12,
                                 "url": "https://forge/attachments/1"}]},
            {"kind": "review", "author": "dave", "state": "APPROVED",
             "submitted_at": "2026-07-18T10:00:00Z", "body": "LGTM"},
            {"kind": "review_comment", "author": "erin",
             "created_at": "2026-07-18T11:00:00Z", "path": "src/x.c",
             "line": 42, "body": "off by one"},
            {"kind": "push", "author": "a",
             "created_at": "2026-07-18T12:00:00Z",
             "head_sha": "abcdef1234567890", "is_force_push": True,
             "commit_ids": ["0123456789abcdef", "abcdef1234567890"]},
        ]
        self.db.push("reviewed", "pr", "5",
                     verdict(5, msg="persisted body", discussion=disc))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("discussion (4)", text)
        self.assertIn("carol  comment  2026-07-18", text)
        self.assertIn("rebase", text)
        self.assertIn("https://forge/attachments/1  log.txt", text)
        self.assertIn("dave  review APPROVED", text)
        self.assertIn("erin  review_comment  src/x.c:42", text)
        self.assertIn("a  force-pushed 2 commit(s) abcdef1234", text)
        self.assertLess(text.index("carol"), text.index("persisted body"))

    def test_queued_ticket_shows_the_thread_from_its_prepared_payload(self) -> None:
        self.db.push("queued", "pr", "5", {"title": "t", "prepared": {
            "discussion": [{"kind": "comment", "author": "carol",
                            "created_at": "2026-07-18T09:00:00Z",
                            "body": "still applies?"}]}})
        self.model.poll()
        text = self._detail_text()
        self.assertIn("discussion (1)", text)
        self.assertIn("still applies?", text)

    def test_author_and_branch_are_shown(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, head_branch="fix-lavc"))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("author a", text)
        self.assertIn("branch fix-lavc", text)

    def test_error_ticket_shows_reason_and_its_age(self) -> None:
        """An error without a date reads as current; the operator must
        see whether it predates their retry (production: #23903)."""
        self.db.push("error", "pr", "5", {
            "title": "t", "error": "LLM exploded",
            "llm_at": "2026-07-27T04:15:00+00:00"})
        self.model.poll()
        text = self._detail_text()
        self.assertIn("ago): LLM exploded", text)
        self.assertIn("2026-07-27", text)

    def test_gate_ticket_shows_attention_context(self) -> None:
        self.db.push("ci-blocked", "pr", "5", {
            "title": "t", "reason": "ci red",
            "cancelled_ci_contexts": ["job1"], "blocked_ci_contexts": []})
        self.model.poll()
        text = self._detail_text()
        self.assertIn("reason: ci red", text)
        self.assertIn("cancelled ci contexts: job1", text)

    def test_posted_ticket_marks_its_ci_contexts_as_sampled(self) -> None:
        self.model.filter_mode = "all"
        self.db.push("posted", "pr", "5", verdict(
            5, blocked_ci_contexts=["Lint / Pre-Commit"],
            posted_at="2026-07-20T01:00:00+00:00"))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("blocked ci contexts (sampled for the review 2026-07-19",
                      text)
        self.assertIn("): Lint / Pre-Commit", text)

    def test_review_age_is_shown(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        text = self._detail_text()
        self.assertIn("reviewed 2026-07-20", text)
        self.assertIn("ago)", text)

    def test_failed_reviewers_are_shown(self) -> None:
        """Production #23901: the GPT reviewer died (provider content
        flag), the verdict silently came from GLM alone."""
        self.db.push("reviewed", "pr", "5", verdict(
            5, failed_reviewers=["codex:gpt-5.6-sol: content flagged"]))
        self.model.poll()
        self.assertIn("reviewer failed: codex:gpt-5.6-sol: content flagged",
                      self._detail_text())

    def test_vetting_result_is_shown(self) -> None:
        for vetting, line in (
                ({"hold_for_human_inspection": False, "reason": "clean"},
                 "vetted, may be posted: clean"),
                ({"hold_for_human_inspection": True, "reason": "rude"},
                 "vetted, hold for human inspection: rude")):
            with self.subTest(vetting=vetting):
                self.db.push("reviewed", "pr", "5", verdict(5, vetting=vetting))
                self.model.poll()
                self.assertIn(line, self._detail_text())

    def test_long_error_wraps_instead_of_clipping(self) -> None:
        """Regression (review finding): the error line was clipped at
        terminal width, hiding the provider's actual failure text
        behind ~190 chars of prefixes (observed with the cybersecurity
        content flag)."""
        error = ("LLM analysis failed: LLM review gave up: provider-ended "
                 "turns exhausted the wrapper's in-run retry budget: "
                 "codex:gpt-5.6-sol: codex exec produced no final message "
                 '(rc=1); errors: {"type": "error", "message": "This '
                 "content was flagged for possible cybersecurity risk. If "
                 "this seems wrong, try rephrasing your request. To get "
                 "authorized for security work, join the Trusted Access "
                 'for Cyber program: https://chatgpt.com/cyber"}')
        self.db.push("reviewed", "pr", "5", verdict(5, error=error))
        self.model.poll()
        text = " ".join(self._detail_text().split())
        self.assertIn("flagged for possible cybersecurity risk", text)
        self.assertIn("https://chatgpt.com/cyber", text)

    def test_send_blocked_note_is_shown(self) -> None:
        self.db.push("reviewed", "pr", "5",
                     verdict(5, send_blocked="PR updated_at changed"))
        self.model.poll()
        self.assertIn("send blocked: PR updated_at changed",
                      self._detail_text())

    def test_send_blocked_note_names_the_forge_update_time(self) -> None:
        self.db.push("reviewed", "pr", "5",
                     verdict(5, send_blocked="PR updated_at changed"))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-20T09:00:00Z", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("send blocked: PR updated_at changed, forge updated "
                      "2026-07-20", self._detail_text())

    def test_snapshot_replaces_the_thread_with_a_separator(self) -> None:
        old = {"kind": "comment", "author": "carol",
               "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"}
        new = {"kind": "comment", "author": "dave",
               "created_at": "2026-07-20T09:00:00Z", "body": "rebased now"}
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[old]))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "the initial message",
            "updated_at": "2026-07-20T09:00:00Z", "discussion": [old, new]})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertIn("discussion (3)", text)  # description + both comments
        self.assertIn("rebased now", text)
        self.assertLess(text.index("please rebase"),
                        text.index("sampled for the review"))
        self.assertLess(text.index("sampled for the review"),
                        text.index("rebased now"))

    def test_the_forges_copy_of_a_posted_verdict_is_not_shown_twice(self) -> None:
        """The scan after a post mirrors fairy's own review into the
        snapshot's thread, where it would render right beside the
        ticket's review entry (production: FFmpeg #24509)."""
        self.model.filter_mode = "all"
        self.db.push("posted", "pr", "5", verdict(
            5, msg="the verdict", posted_at="2026-07-21T00:00:01+00:00"))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-21T00:00:00Z", "discussion": [
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"},
                {"kind": "review", "author": "fairy", "state": "APPROVED",
                 "submitted_at": "2026-07-21T00:00:00Z", "body": "the verdict"}]})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertEqual(text.count("the verdict"), 1)
        self.assertIn("discussion (1)", text)

    def test_separator_trails_a_thread_without_new_activity(self) -> None:
        old = [{"kind": "comment", "author": "carol",
                "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"},
               {"kind": "comment", "author": "carol",
                "created_at": "2026-07-18T10:00:00Z", "body": "last word"}]
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=old))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": old})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertLess(text.index("last word"),
                        text.index("sampled for the review"))

    def test_edited_comment_stays_above_the_separator(self) -> None:
        """A comment edit bumps the comment's updated_at but not the
        item's (see gcli_cache), so the sampling watermark can predate
        the edit; placement goes by arrival, keeping the comment above
        the separator. Times from FFmpeg issue #22240."""
        edited = {"kind": "comment", "author": "carol",
                  "created_at": "2026-02-22T09:29:02Z",
                  "updated_at": "2026-02-22T09:30:32Z", "body": "edited later"}
        self.db.push("reviewed", "pr", "5", verdict(
            5, expected_updated_at="2026-02-22T09:29:02Z",
            discussion=[edited]))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": [edited]})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertLess(text.index("edited later"),
                        text.index("sampled for the review"))

    def test_separator_names_the_sampling_time_not_the_forge_update(self) -> None:
        """FFmpeg/FFmpeg #24724: pushed 2026-10-02T22:16:34Z, queued
        for its review 2026-10-03T05:05:04Z, pushed again after it."""
        pushes = [{"kind": "push", "author": "a", "commit_ids": [sha],
                   "head_sha": sha, "created_at": at}
                  for sha, at in (("a3d3717d68", "2026-10-02T22:16:34Z"),
                                  ("e8ef341ff9", "2026-10-03T06:43:37Z"))]
        self.db.push("reviewed", "pr", "5", verdict(
            5, expected_updated_at="2026-10-02T22:16:34Z",
            sampled_at="2026-10-03T05:05:04+00:00", discussion=pushes[:1]))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": pushes})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        from datetime import datetime, timezone
        local = datetime(2026, 10, 3, 5, 5, 4, tzinfo=timezone.utc).astimezone()
        self.assertIn(f"── sampled for the review {local:%Y-%m-%d %H:%M} (", text)
        self.assertLess(text.index("a3d3717d68"),
                        text.index("sampled for the review"))
        self.assertLess(text.index("sampled for the review"),
                        text.index("e8ef341ff9"))

    def test_no_review_row_gets_the_plain_sampled_wording(self) -> None:
        self.db.push("merge-ready", "pr", "5", {
            "title": "t", "reason": "approved",
            "expected_updated_at": "2026-07-19T10:00:00Z",
            "sampled_at": "2026-07-19T12:00:00+00:00"})
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": [
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "hi"}]})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertIn("── sampled 2026-07-19", text)
        self.assertNotIn("sampled for the review", text)

    def test_no_separator_without_a_sampling_stamp(self) -> None:
        self.db.push("queued", "pr", "5", {"title": "t"})
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": [
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "hi"}]})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertNotIn("sampled", self._detail_text())

    def test_empty_thread_renders_no_lone_separator(self) -> None:
        self.db.push("reviewed", "pr", "5",
                     verdict(5, body="", discussion=[]))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertNotIn("sampled", self._detail_text())

    def test_junk_entries_do_not_shift_the_separator(self) -> None:
        disc = [{"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T09:00:00Z", "body": "old one"},
                "junk",
                {"kind": "comment", "author": "carol",
                 "created_at": "2026-07-18T10:00:00Z", "body": "old two"},
                {"kind": "comment", "author": "dave",
                 "created_at": "2026-07-20T09:00:00Z", "body": "new one"}]
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": disc})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertLess(text.index("old two"), text.index("sampled"))
        self.assertLess(text.index("sampled"), text.index("new one"))

    def test_description_edit_shows_as_a_diff_after_the_separator(self) -> None:
        """A description edit moves the forge's updated_at and blocks
        the send, but shows up nowhere in the thread (production:
        FFmpeg #24761, edited 00:29 to 00:35 while the review ran)."""
        self.db.push("reviewed", "pr", "5", verdict(
            5, body="Put the six files in one directory.\nPinned by sha256.",
            expected_updated_at="2026-09-29T00:29:28Z",
            send_blocked="PR updated_at changed"))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "jake",
            "body": "Put the six [attached](https://example.org/a) files in "
                    "one directory.\nPinned by sha256.",
            "updated_at": "2026-09-29T00:35:57Z", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertIn("discussion (2)", text)
        self.assertLess(text.index("Put the six files"),
                        text.index("sampled for the review"))
        self.assertLess(text.index("sampled for the review"),
                        text.index("jake  edited the description  "))
        self.assertIn("-Put the six files in one directory.", text)
        self.assertIn("+Put the six [attached](https://example.org/a) files",
                      text)

    def test_description_survives_an_emptied_snapshot_body(self) -> None:
        self.db.push("reviewed", "pr", "5",
                     verdict(5, body="the initial message"))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("the initial message", self._detail_text())

    def test_header_prefers_the_snapshot_title(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))  # title "from disk"
        self.db.push("items", "pr", "5", {
            "title": "renamed since", "author": "a", "body": "",
            "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertIn("renamed since", text)
        self.assertNotIn("from disk", text.split("\n")[0])

    def test_without_a_snapshot_the_ticket_thread_renders(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, discussion=[
            {"kind": "comment", "author": "carol",
             "created_at": "2026-07-18T09:00:00Z", "body": "please rebase"}]))
        self.model.poll()
        self.model.poll_snapshot()
        text = self._detail_text()
        self.assertIn("please rebase", text)
        self.assertNotIn("sampled for the review", text)

    def test_sample_ticket_reads_the_base_items_snapshot(self) -> None:
        self.db.push("reviewed", "pr", "5s1", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-19T10:00:00Z", "discussion": [
                {"kind": "comment", "author": "dave",
                 "created_at": "2026-07-20T09:00:00Z", "body": "fresh word"}]})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("fresh word", self._detail_text())

    def test_closed_snapshots_keep_serving_the_pane(self) -> None:
        self.model.filter_mode = "all"  # cancelled rows hide from "relevant"
        self.db.push("cancelled", "pr", "5", verdict(5, reason="merged"))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-19T10:00:00Z", "discussion": [
                {"kind": "comment", "author": "dave",
                 "created_at": "2026-07-18T09:00:00Z", "body": "final word"}]})
        self.model.poll()
        self.model.poll_snapshot()
        self.assertIn("final word", self._detail_text())

    def test_poll_snapshot_is_quiet_while_nothing_changes(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-19T10:00:00Z", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.model.dirty.clear()
        self.model.poll_snapshot()
        self.assertFalse(self.model.dirty.is_set())
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "",
            "updated_at": "2026-07-21T00:00:00Z", "discussion": []})
        self.model.poll_snapshot()
        self.assertTrue(self.model.dirty.is_set())

    def test_invalid_file_shows_reason(self) -> None:
        self.db.path("reviewed", "pr", "5").write_text("{ broken",
                                                     encoding="utf-8")
        self.model.poll()
        self.assertIn("file invalid:", self._detail_text())


class DiffViewTests(DbCase):
    """m cycles the message pane through the git patch views."""

    def push_pr(self, **fields) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, **fields))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "state": "open",
            "base_sha": "b1", "head_sha": "h5", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()

    def detail_text(self, ui: fairy_tui.UILoop) -> str:
        with self.model.lock:
            return fairy_tui._plain(ui.detail_lines(100))

    def test_m_cycles_the_modes_and_resets_the_scroll(self) -> None:
        ui = make_ui(self.model)
        ui.scroll["br"] = 7
        ui.dispatch(Key("m"))
        self.assertEqual(ui.detail_mode, "patches")
        self.assertEqual(ui.scroll["br"], 0)
        ui.dispatch(Key("m"))
        self.assertEqual(ui.detail_mode, "merge diff")
        ui.dispatch(Key("m"))
        self.assertEqual(ui.detail_mode, "message")

    def test_the_diff_replaces_the_message_and_is_cached(self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "merge diff"
        diff = ("diff --git a/f.c b/f.c\nindex 1..2 100644\n--- a/f.c\n"
                "+++ b/f.c\n@@ -1 +1 @@\n-int a;\n+int b;\n").encode()
        with mock.patch.object(fairy_tui.git_util, "git_diff",
                               return_value=diff) as run:
            with self.model.lock:
                lines = ui.detail_lines(100)
                ui.detail_lines(100)
        run.assert_called_once_with(Path("mirror"), "b1", "h5")
        text = fairy_tui._plain(lines)
        self.assertIn("+int b;", text)
        self.assertNotIn("state reviewed", text)
        minus = next(line for line in lines
                     if fairy_tui._plain([line]) == "-int a;")
        self.assertTrue(all(s.startswith("df_del") for s, _ in minus))

    def test_patches_mode_runs_git_log(self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               return_value=b"") as run:
            self.assertIn("(empty diff)", self.detail_text(ui))
        run.assert_called_once_with(Path("mirror"), "b1", "h5")

    def test_the_diff_view_keeps_errors_and_send_blocks_visible(self) -> None:
        self.push_pr(error="reviewer crashed",
                     send_blocked="the item changed since the review")
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "merge diff"
        with mock.patch.object(fairy_tui.git_util, "git_diff",
                               return_value=b""):
            text = self.detail_text(ui)
        self.assertIn("reviewer crashed", text)
        self.assertIn("send blocked:", text)
        self.assertIn("(empty diff)", text)

    def test_a_failed_git_call_shows_the_error(self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        with mock.patch.object(
                fairy_tui.git_util, "git_patch_stream",
                side_effect=RuntimeError("git log b1..h5 failed")):
            text = self.detail_text(ui)
        self.assertIn("git log b1..h5 failed", text)

    def test_a_git_failure_is_retried_once_the_agent_can_have_fetched(
            self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               side_effect=RuntimeError("bad object h5")) as fail:
            self.assertIn("bad object h5", self.detail_text(ui))
            self.assertIn("bad object h5", self.detail_text(ui))
        fail.assert_called_once()
        later = time.monotonic() + 6
        with mock.patch.object(fairy_tui.time, "monotonic",
                               return_value=later), \
                mock.patch.object(fairy_tui.git_util,
                                  "git_patch_stream",
                                  return_value=b"") as run:
            self.assertIn("(empty diff)", self.detail_text(ui))
        run.assert_called_once()

    def test_without_a_patch_repo_the_view_warns_instead_of_running_git(
            self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.detail_mode = "patches"
        self.assertIn("no patch-repo", self.detail_text(ui))

    def test_without_a_snapshot_the_view_warns(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        self.assertIn("no item snapshot", self.detail_text(ui))

    def test_issue_items_keep_the_message_view(self) -> None:
        self.db.push("reviewed", "issue", "9", verdict(9, msg="issue body"))
        self.model.poll()
        ui = make_ui(self.model)
        ui.detail_mode = "patches"
        self.assertIn("issue body", self.detail_text(ui))

    def test_d_cycles_the_logs_modes_and_flips_bl_scroll_semantics(
            self) -> None:
        ui = make_ui(self.model)
        ui.scroll["bl"] = 7
        ui.dispatch(Key("d"))
        self.assertEqual(ui.logs_mode, "patches")
        self.assertEqual(ui.scroll["bl"], 0)
        # a diff scrolls from the top, the log tail from its end
        ui._scroll_pane("bl", 3)
        self.assertEqual(ui.scroll["bl"], 3)
        ui.dispatch(Key("d"))
        ui.dispatch(Key("d"))
        self.assertEqual(ui.logs_mode, "logs")
        ui.scroll["bl"] = 3
        ui._scroll_pane("bl", 3)
        self.assertEqual(ui.scroll["bl"], 0)

    def test_the_logs_pane_shows_the_cursor_prs_diff(self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.logs_mode = "merge diff"
        diff = b"diff --git a/f.c b/f.c\n@@ -1 +1 @@\n-int a;\n+int b;\n"
        with mock.patch.object(fairy_tui.git_util, "git_diff",
                               return_value=diff) as run:
            with self.model.lock:
                text = fairy_tui._plain(ui._logs_diff_lines())
        run.assert_called_once_with(Path("mirror"), "b1", "h5")
        self.assertIn("+int b;", text)

    def test_both_panes_diffs_stay_cached_side_by_side(self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        ui.logs_mode = "merge diff"
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               return_value=b"") as patches, \
                mock.patch.object(fairy_tui.git_util, "git_diff",
                                  return_value=b"") as merge:
            with self.model.lock:
                for _ in range(3):
                    ui.detail_lines(100)
                    ui._logs_diff_lines()
        patches.assert_called_once()
        merge.assert_called_once()

    def test_a_shown_diff_survives_flipping_through_other_tickets(
            self) -> None:
        self.push_pr()
        ui = make_ui(self.model)
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "patches"
        with self.model.lock:
            item = self.model.items[self.model._cursor_key()]
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               return_value=b"") as run:
            self.detail_text(ui)
            for n in range(4):
                ui._diff_body(item, {"base_sha": f"b{n}",
                                     "head_sha": f"h{n}"}, "patches")
                self.detail_text(ui)
            self.detail_text(ui)
        # one render for the shown diff, one per flipped-through ticket;
        # the repeated shows must all hit the cache
        self.assertEqual(run.call_count, 5)

    def test_paint_renders_the_diff_outside_the_model_lock(self) -> None:
        self.push_pr()
        ui = make_ui(self.model, io.StringIO())
        ui.patch_repos = {R1: Path("mirror")}
        ui.detail_mode = "merge diff"
        ui.logs_mode = "patches"
        locked_during_git = []

        def record(*args) -> bytes:
            locked_during_git.append(self.model.lock.locked())
            return b""

        with mock.patch.object(fairy_tui.git_util, "git_diff",
                               side_effect=record), \
                mock.patch.object(fairy_tui.git_util,
                                  "git_patch_stream",
                                  side_effect=record):
            ui.paint()
        self.assertEqual(locked_during_git, [False, False])

    def test_paint_highlights_the_diff_outside_the_model_lock(self) -> None:
        self.push_pr()
        diff = (b"diff --git a/f.c b/f.c\n--- a/f.c\n+++ b/f.c\n"
                b"@@ -1 +1 @@\n-int a;\n+int b;\n")
        real = diff_render._render_hunk
        # 10**9 is where an End jump parks the scroll until paint clamps
        for scroll in (0, 10 ** 9):
            with self.subTest(scroll=scroll):
                ui = make_ui(self.model, io.StringIO())
                ui.patch_repos = {R1: Path("mirror")}
                ui.detail_mode = "merge diff"
                ui.scroll["br"] = scroll
                locked_during_render = []

                def record(body, lexer):
                    locked_during_render.append(self.model.lock.locked())
                    return real(body, lexer)

                with mock.patch.object(fairy_tui.git_util, "git_diff",
                                       return_value=diff), \
                        mock.patch.object(diff_render, "_render_hunk",
                                          side_effect=record):
                    ui.paint()
                self.assertEqual(locked_during_render, [False])

    def test_the_logs_diff_without_a_pr_says_so(self) -> None:
        self.db.push("reviewed", "issue", "9", verdict(9))
        self.model.poll()
        ui = make_ui(self.model)
        ui.logs_mode = "patches"
        with self.model.lock:
            text = fairy_tui._plain(ui._logs_diff_lines())
        self.assertIn("no PR selected", text)


class PatchNavTests(DbCase):
    """[ ] and { } step a diff pane by patch and by hunk."""

    SERIES = "".join(
        f"commit {n:040x}\n"
        f"Author: Michael Niedermayer <michael@example.com>\n\n"
        f"    change {n}\n\n"
        f"diff --git a/f{n}.c b/f{n}.c\n--- a/f{n}.c\n+++ b/f{n}.c\n"
        f"@@ -1 +1 @@\n-int a;\n+int b;\n"
        f"@@ -9 +9 @@\n-int c;\n+int d;\n\n"
        for n in range(3)).encode()

    def setUp(self) -> None:
        super().setUp()
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "state": "open",
            "base_sha": "b1", "head_sha": "h5", "discussion": []})
        self.model.poll()
        self.model.poll_snapshot()
        self.ui = make_ui(self.model, io.StringIO())
        self.ui.patch_repos = {R1: Path("mirror")}

    def painted(self, mode: str, style: str = "diff_commit") -> list[int]:
        self.ui.detail_mode = mode
        with mock.patch.object(fairy_tui.git_util, "git_patch_stream",
                               return_value=self.SERIES):
            self.ui.paint()
        lines = self.ui._painted["br"]
        return lines.sections(style) if hasattr(lines, "sections") else []

    def test_a_click_on_a_commit_header_copies_that_patch(self) -> None:
        starts = self.painted("patches")
        rect, gutter, rows = self.ui._shown["br"]
        self.assertTrue(rows[starts[0]].startswith("⧉ "))
        copied: list[str] = []
        with mock.patch.object(
                self.ui, "_to_clipboard",
                side_effect=lambda text, desc: copied.append(text)):
            self.ui._copy_click("br", rect.x + gutter,
                                rect.y + 1 + starts[1])
        self.assertEqual(len(copied), 1)
        self.assertTrue(copied[0].startswith(f"commit {1:040x}"))
        self.assertIn("+int b;", copied[0])
        self.assertNotIn(f"commit {2:040x}", copied[0])

    def test_a_click_on_the_hash_still_copies_only_the_hash(self) -> None:
        starts = self.painted("patches")
        rect, gutter, _ = self.ui._shown["br"]
        copied: list[str] = []
        with mock.patch.object(
                self.ui, "_to_clipboard",
                side_effect=lambda text, desc: copied.append(text)):
            self.ui._copy_click("br", rect.x + gutter + 10,
                                rect.y + 1 + starts[0])
        self.assertEqual(copied, [f"{0:040x}"])

    def test_the_keys_step_between_the_patches_of_the_series(self) -> None:
        starts = self.painted("patches")
        self.assertEqual(len(starts), 3)
        for expected in starts:
            self.ui.dispatch(Key("]"))
            self.assertEqual(self.ui.scroll["br"], expected)
        for expected in reversed(starts[:-1]):
            self.ui.dispatch(Key("["))
            self.assertEqual(self.ui.scroll["br"], expected)

    def test_the_braces_step_by_hunk_instead(self) -> None:
        """A hunk inside the pane's last screen is already on show and
        cannot become its top line, so the walk ends short of the tail
        -- but it still makes more stops than there are patches."""
        patches = self.painted("patches")
        hunks = self.painted("patches", "diff_hunk")
        self.assertEqual((len(patches), len(hunks)), (3, 6))
        stops = []
        for _ in range(len(hunks)):
            self.ui.dispatch(Key("}"))
            if self.ui.scroll["br"] not in stops:
                stops.append(self.ui.scroll["br"])
        self.assertEqual(stops, hunks[:len(stops)])
        self.assertGreater(len(stops), len(patches))

    def test_stepping_past_an_end_stays_on_the_outermost_patch(self) -> None:
        starts = self.painted("patches")
        for _ in range(len(starts) + 2):
            self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.scroll["br"], starts[-1])
        for _ in range(len(starts) + 2):
            self.ui.dispatch(Key("["))
        self.assertEqual(self.ui.scroll["br"], starts[0])

    def test_a_count_skips_that_many_patches(self) -> None:
        starts = self.painted("patches")
        self.ui.dispatch(Key("2"))
        self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.scroll["br"], starts[1])

    def test_the_keys_reach_a_diff_pane_the_focus_is_not_on(self) -> None:
        starts = self.painted("patches")
        self.assertEqual(self.ui.focus, "tr")
        self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.scroll["br"], starts[0])

    def test_the_message_view_has_no_patches_to_step_to(self) -> None:
        self.assertEqual(self.painted("message"), [])
        self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.scroll["br"], 0)

    def test_a_count_of_zero_steps_nowhere(self) -> None:
        self.painted("patches")
        self.ui.dispatch(Key("0"))
        self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.scroll["br"], 0)

    def test_a_pane_switched_off_its_diff_in_the_same_batch_is_left_alone(
            self) -> None:
        """Every queued key is dispatched before the next paint, so a
        d pressed just ahead of a ] would have the logs pane stepped
        against the diff it no longer shows -- writing a diff line
        offset into a scroll that counts back from the log tail."""
        self.ui.detail_mode = "message"
        self.ui.logs_mode = "merge diff"
        with mock.patch.object(fairy_tui.git_util, "git_diff",
                               return_value=self.SERIES):
            self.ui.paint()
            self.assertTrue(self.ui._painted["bl"].sections("diff_file"))
            self.ui.dispatch(Key("d"))
            self.ui.dispatch(Key("]"))
        self.assertEqual(self.ui.logs_mode, "logs")
        self.assertEqual(self.ui.scroll["bl"], 0)


class EditReviewTests(DbCase):
    def test_o_key_round_trips_the_message_through_the_editor(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="original"))
        self.model.poll()

        def fake_call(cmd, **kw):
            Path(cmd[-1]).write_text("edited body", encoding="utf-8")
            return 0

        ui = make_ui(self.model)
        with mock.patch.dict(os.environ, {"EDITOR": "myeditor"}), \
                mock.patch.object(fairy_tui.subprocess, "call",
                                  side_effect=fake_call) as call:
            ui.edit_review()
        self.assertEqual(call.call_args.args[0][0], "myeditor")
        self.assertEqual(self.db.get("reviewed", "pr", "5")["review"]["message"],
                         "edited body")

    def test_edit_refused_while_a_worker_holds_the_item(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="original"))
        self.model.poll()

        def fake_call(cmd, **kw):
            Path(cmd[-1]).write_text("edited body", encoding="utf-8")
            return 0

        ui = make_ui(self.model)
        claim = self.db.claim("reviewed", "reviewed", "pr", "5")
        try:
            with mock.patch.dict(os.environ, {"EDITOR": "e"}), \
                    mock.patch.object(fairy_tui.subprocess, "call",
                                      side_effect=fake_call):
                ui.edit_review()
        finally:
            claim.abort()
        self.assertEqual(self.db.get("reviewed", "pr", "5")["review"]["message"],
                         "original")

    def test_i_key_appends_a_note_the_thread_shows_at_its_time(self) -> None:
        self.db.push("reviewed", "pr", "5s1", verdict(5))
        self.db.push("items", "pr", "5", {
            "title": "t5", "author": "a", "body": "", "discussion": [
                {"kind": "comment", "author": "dave",
                 "created_at": "2026-07-20T09:00:00Z", "body": "fresh word"}]})
        self.model.poll()

        def fake_call(cmd, **kw):
            Path(cmd[-1]).write_text("check #1234 first\n", encoding="utf-8")
            return 0

        ui = make_ui(self.model)
        with mock.patch.dict(os.environ, {"EDITOR": "e"}), \
                mock.patch.object(fairy_tui.subprocess, "call",
                                  side_effect=fake_call):
            ui.dispatch(Key("i"))
            ui.dispatch(Key("i"))
        notes = self.db.get(filedb.NOTE_STATE, "pr", "5")["discussion"]
        self.assertEqual([n["body"] for n in notes], ["check #1234 first"] * 2)
        self.assertEqual(notes[0]["kind"], "operator_note")
        self.model.poll_snapshot()
        with self.model.lock:
            text = fairy_tui._plain(ui.detail_lines(100))
        self.assertIn("discussion (3)", text)
        self.assertLess(text.index("fresh word"), text.index("check #1234"))

    def test_an_empty_note_is_dropped(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5))
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.dict(os.environ, {"EDITOR": "e"}), \
                mock.patch.object(fairy_tui.subprocess, "call",
                                  side_effect=lambda cmd, **kw: 0):
            ui.add_note()
        self.assertIsNone(self.db.get(filedb.NOTE_STATE, "pr", "5"))

    def test_an_editor_that_cannot_start_leaves_the_tui_running(self) -> None:
        self.db.push("reviewed", "pr", "5", verdict(5, msg="original"))
        self.model.poll()
        ui = make_ui(self.model)
        with mock.patch.dict(os.environ, {"EDITOR": "no-such-editor"}), \
                self.assertLogs(fairy_tui.logger, "WARNING") as logs:
            ui.edit_review()
        self.assertIn("failed to start", logs.output[0])
        self.assertEqual(self.db.get("reviewed", "pr", "5")["review"]["message"],
                         "original")

    def test_the_editor_gets_stdin_while_the_input_thread_waits(self) -> None:
        """The input thread sits in inkey() on the same tty the editor
        reads: launched while it is in there, the editor and the thread
        split the keystrokes. Its current read has to return first and
        the thread stays out until the editor exits."""
        self.db.push("reviewed", "pr", "5", verdict(5, msg="original"))
        self.model.poll()
        ui = make_ui(self.model)
        in_inkey = Event()

        def fake_inkey(timeout=None):
            in_inkey.set()
            time.sleep(timeout)
            in_inkey.clear()
            return blessed.keyboard.Keystroke("")

        editor_ran_while_reading = []
        with mock.patch.dict(os.environ, {"EDITOR": "e"}), \
                mock.patch.object(ui.term, "inkey", side_effect=fake_inkey), \
                mock.patch.object(
                    fairy_tui.subprocess, "call",
                    side_effect=lambda cmd, **kw: editor_ran_while_reading.append(
                        in_inkey.is_set()) or 0):
            thread = Thread(target=ui._read_keys, daemon=True)
            thread.start()
            self.assertTrue(in_inkey.wait(1.0))
            editing = Thread(target=ui.edit_review, daemon=True)
            editing.start()
            editing.join(2.0)
            self.assertFalse(editing.is_alive())
            resumed = in_inkey.wait(1.0)
            self.model.quit_flag = True
            thread.join(2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(editor_ran_while_reading, [False])
        self.assertTrue(resumed)


class FilterToggleTests(DbCase):
    def test_a_cycles_the_lenses_and_each_shows_its_states(self) -> None:
        fixtures = (("reviewed", "1"), ("merge-ready", "2"), ("ci-blocked", "3"),
                    ("awaiting-approver", "4"), ("posted", "5"), ("queued", "6"),
                    ("llm", "7"), ("outgoing", "8"))
        for state, n in fixtures:
            self.db.push(state, "pr", str(n), verdict(n))
        self.model.poll()
        expect = {
            "relevant": ["1", "2", "3", "4", "6", "7", "8"],  # settled posted/ hidden
            "review": ["1", "3", "6", "7", "8"],      # pipeline around reviewed/
            "merge": ["2", "4"],                  # merge-ready and merge-ready*
            "ci": ["3"],
            "actionable": ["1", "2", "3", "4"],
            "all": ["1", "2", "3", "4", "5", "6", "7", "8"],
        }
        for mode in fairy_tui.FILTER_MODES[1:] + ("relevant",):
            self.assertEqual(self.model.cycle_filter(), mode)
            self.assertEqual([n for _, n in self.keys()], expect[mode], mode)

    def test_cursor_follows_selection_across_the_a_lens_cycle(self) -> None:
        self.db.push("skipped", "pr", "1", verdict(
            1, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.db.push("skipped", "pr", "3", verdict(
            3, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))
        self.model.poll()
        self.model.filter_mode = "all"
        ui = make_ui(self.model)

        with self.model.lock:
            self.model.select_index(1)   # on #2 in the "all" view
        ui.dispatch(Key("a"))            # all -> relevant: only #2 visible
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))
        self.assertEqual(self.model.cursor, 0)
        ui.dispatch(Key("a"))            # relevant -> review lens: #2 remains
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))

    def test_a_lens_hiding_the_key_hides_the_cursor_until_it_returns(self) -> None:
        """The invariant: the highlight only ever sits on the key's own
        row. A lens that hides the key shows NO cursor, actions refuse,
        and the key survives to be highlighted again -- never a
        neighbour."""
        self.db.push("skipped", "pr", "1", verdict(
            1, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.db.push("skipped", "pr", "3", verdict(
            3, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))
        self.model.poll()
        self.model.filter_mode = "all"
        ui = make_ui(self.model)
        with self.model.lock:
            self.model.select_index(2)
        ui.dispatch(Key("a"))
        with self.model.lock:
            self.assertIsNone(self.model._cursor_key())
            self.assertFalse(self.model.cursor_shown)
        self.model.act("apply")
        self.assertEqual(self.db.find("pr", "2"), "reviewed")
        for _ in range(len(fairy_tui.FILTER_MODES) - 1):
            ui.dispatch(Key("a"))
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "3"))

    def test_arrow_summons_a_hidden_cursor_at_its_old_spot(self) -> None:
        self.db.push("skipped", "pr", "1", verdict(
            1, "skip", acknowledged_at="2026-07-21T00:00:00+00:00"))
        self.db.push("reviewed", "pr", "2", verdict(2))
        self.model.poll()
        self.model.filter_mode = "all"
        ui = make_ui(self.model)
        with self.model.lock:
            self.model.select_index(0)
        ui.dispatch(Key("a"))
        ui.dispatch(NamedKey("KEY_DOWN"))
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "2"))


class FsWatchTests(DbCase):
    def test_watch_paths_fires_on_new_files(self) -> None:
        import common
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fired = Event()
        observer = common.watch_paths([Path(tmp.name)], fired.set)
        if observer is None:
            self.skipTest("watchdog not installed")
        self.addCleanup(observer.stop)
        (Path(tmp.name) / "pr-1.json").write_text("{}", encoding="utf-8")
        self.assertTrue(fired.wait(2.0), "no event within 2s")

    def test_reading_a_watched_file_is_no_event(self) -> None:
        import common
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ticket = Path(tmp.name) / "pr-1.json"
        ticket.write_text("{}", encoding="utf-8")
        fired = Event()
        observer = common.watch_paths([Path(tmp.name)], fired.set)
        if observer is None:
            self.skipTest("watchdog not installed")
        self.addCleanup(observer.stop)
        list(Path(tmp.name).iterdir())
        ticket.read_text(encoding="utf-8")
        self.assertFalse(fired.wait(1.0))

    def test_a_state_directory_is_seen_through_its_root(self) -> None:
        """Watching each state directory cost one inotify instance per
        state per side -- 85 for seven sides, against the 128 a user
        gets for every program they run, which is what
        ``fs.inotify.max_user_instances`` refused. One recursive watch
        on the db root has to see the same change for that to hold."""
        import common
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for state in filedb.STATES:
            (root / state).mkdir()
        fired = Event()
        observer = common.watch_paths([root], fired.set, recursive=True)
        if observer is None:
            self.skipTest("watchdog not installed")
        self.addCleanup(observer.stop)
        (root / "queued" / "pr-1.json").write_text("{}", encoding="utf-8")
        self.assertTrue(fired.wait(2.0), "no event within 2s")

    def test_without_recursion_the_root_sees_nothing_below_it(self) -> None:
        import common
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "queued").mkdir()
        fired = Event()
        observer = common.watch_paths([root], fired.set)
        if observer is None:
            self.skipTest("watchdog not installed")
        self.addCleanup(observer.stop)
        (root / "queued" / "pr-1.json").write_text("{}", encoding="utf-8")
        self.assertFalse(fired.wait(1.0))

    def test_an_unwatchable_path_means_polling(self) -> None:
        import common
        try:
            import watchdog.observers
        except ImportError:
            self.skipTest("watchdog not installed")
        observer = mock.Mock()
        observer.schedule.side_effect = OSError("inotify instance limit")
        with mock.patch.object(watchdog.observers, "Observer",
                               return_value=observer), \
                self.assertLogs("common", level="ERROR"):
            self.assertIsNone(common.watch_paths([Path("/nowhere")],
                                                 Event().set))
        observer.start.assert_not_called()

    def test_needs_poll_wakes_the_poll_thread(self) -> None:
        ui = make_ui(self.model)
        polled = Event()
        with mock.patch.object(self.model, "poll", side_effect=polled.set):
            thread = Thread(target=ui._poll_loop, daemon=True)
            thread.start()
            ui.needs_poll.set()
            self.assertTrue(polled.wait(2.0), "poll thread did not wake")
            self.model.quit_flag = True
            ui.needs_poll.set()
            thread.join(2.0)
        self.assertFalse(thread.is_alive())

    def test_the_poll_thread_survives_a_poll_exception(self) -> None:
        ui = make_ui(self.model)
        calls: list[int] = []

        def poll() -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("bad ticket json")

        with mock.patch.object(self.model, "poll", side_effect=poll):
            thread = Thread(target=ui._poll_loop, daemon=True)
            thread.start()
            for _ in range(200):
                if len(calls) >= 2:
                    break
                ui.needs_poll.set()
                time.sleep(0.01)
            self.model.quit_flag = True
            ui.needs_poll.set()
            thread.join(2.0)
        self.assertGreaterEqual(len(calls), 2)


class CountAndSearchTests(DbCase):
    def setUp(self) -> None:
        super().setUp()
        for n, title in ((1, "hevc sao fix"), (2, "rtp muxer"), (3, "lut parse")):
            self.db.push("reviewed", "pr", str(n), verdict(n, msg=title, title=title))
        self.model.poll()
        self.ui = make_ui(self.model)

    def test_an_unknown_control_sequence_reaches_no_key_handler(self) -> None:
        """blessed's keymap comes from terminfo, which describes no
        shift-Up: for rxvt-unicode's ESC [ a it returns the bare CSI
        introducer and hands out the rest as ordinary keys, so the "a"
        would arrive at dispatch() as the lens key."""
        self.ui.term.ungetch("\x1b[a")
        self.assertIsNone(self.ui._read_key())
        self.assertEqual(str(self.ui.term.inkey(timeout=0)), "")

    def test_a_known_escape_sequence_still_arrives(self) -> None:
        self.ui.term.ungetch("\x1b[A")
        self.assertEqual(self.ui._read_key().name, "KEY_UP")

    def test_a_key_queued_behind_an_unknown_sequence_survives(self) -> None:
        """Alt+[ is the bare introducer with no tail of its own, so
        the arrow behind it is what blessed resolves next; draining it
        as part of the sequence would eat it."""
        self.ui.term.ungetch("\x1b[\x1b[A")
        self.assertIsNone(self.ui._read_key())
        self.assertEqual(self.ui._read_key().name, "KEY_UP")

    def test_count_prefix_spawns_n_sample_requests(self) -> None:
        self.ui.dispatch(Key("3"))
        self.ui.dispatch(Key("r"))
        self.assertEqual([n for k, n in self.db.list_state("requests")],
                         ["1s1", "1s2", "1s3"])
        self.assertEqual(self.ui.count_buf, "")

    def test_count_ten_or_more_is_refused(self) -> None:
        self.ui.dispatch(Key("1"))
        self.ui.dispatch(Key("0"))
        with self.assertLogs(fairy_tui.logger, level="ERROR"):
            self.ui.dispatch(Key("r"))
        self.assertEqual(self.db.list_state("requests"), [])

    def test_backspace_edits_the_count(self) -> None:
        self.ui.dispatch(Key("1"))
        self.ui.dispatch(Key("0"))
        self.ui.dispatch(NamedKey("KEY_BACKSPACE"))
        self.ui.dispatch(Key("r"))  # count 1: plain rerun of the row
        self.assertEqual([n for k, n in self.db.list_state("requests")], ["1"])

    def test_count_scrolls_by_n_lines(self) -> None:
        self.ui.focus = "tr"
        self.model.cursor = 0
        self.ui.dispatch(Key("2"))
        self.ui.dispatch(NamedKey("KEY_DOWN"))
        self.assertEqual(self.model.cursor, 2)

    def test_search_over_an_empty_list_reports_no_match(self) -> None:
        for n in (1, 2, 3):
            self.db.try_pop("reviewed", "pr", str(n))
        self.model.poll()
        for ch in "/11":
            self.ui.dispatch(Key(ch))
        with self.assertLogs(fairy_tui.logger, level="INFO"):
            self.ui.dispatch(NamedKey("KEY_ENTER"))

    def test_search_with_a_stale_cursor_still_wraps(self) -> None:
        self.model.cursor = 99
        for ch in "/lut":
            self.ui.dispatch(Key(ch))
        self.ui.dispatch(NamedKey("KEY_ENTER"))
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "3"))

    def test_search_jumps_and_n_repeats(self) -> None:
        self.model.cursor = 0
        for ch in "/lut":
            self.ui.dispatch(Key(ch))
        self.ui.dispatch(NamedKey("KEY_ENTER"))
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "3"))
        self.ui.dispatch(Key("n"))  # wraps: only one match, stays
        with self.model.lock:
            self.assertEqual(self.model._cursor_key(), (R1, "pr", "3"))


class LogTailTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "agent.log"
        self.ring = tui_core.RingBuffer()
        self.sink = fairy_tui.OutputSink(self.ring, Event(), None)
        self.tail = fairy_tui.LogTail([self.path], self.sink)

    def lines(self) -> list:
        return list(self.ring.view(0, 100))

    def test_appended_lines_arrive_with_parsed_levels(self) -> None:
        self.tail.poll()  # file does not exist yet: retried, not fatal
        self.path.write_text("2026-07-24T10:00:00 I hello\n")
        self.tail.poll()
        with open(self.path, "a") as fh:
            fh.write("2026-07-24T10:00:01 W look out\n")
        self.tail.poll()
        tags = {text: tag for tag, text in self.lines()}
        self.assertEqual(tags["agent: 2026-07-24T10:00:00 I hello"], logging.INFO)
        self.assertEqual(tags["agent: 2026-07-24T10:00:01 W look out"],
                         logging.WARNING)

    def test_partial_line_is_withheld_until_complete(self) -> None:
        self.path.write_text("2026-07-24T10:00:00 I hel")
        self.tail.poll()
        self.assertEqual(self.lines(), [])
        with open(self.path, "a") as fh:
            fh.write("lo\n")
        self.tail.poll()
        self.assertEqual([t for _, t in self.lines()],
                         ["agent: 2026-07-24T10:00:00 I hello"])

    def test_truncation_restarts_from_the_top(self) -> None:
        self.path.write_text("2026-07-24T10:00:00 I one\n")
        self.tail.poll()
        self.path.write_text("2026-07-24T11:00:00 I 2\n")  # rotated, shorter
        self.tail.poll()
        self.assertIn("agent: 2026-07-24T11:00:00 I 2",
                      [t for _, t in self.lines()])

    def test_source_tags_align_in_one_column(self) -> None:
        base = self.path.parent
        paths = [base / f"{n}.log" for n in ("web", "fateserver", "fairies")]
        for p in paths:
            p.write_text("2026-07-24T10:00:00 I hi\n")
        tail = fairy_tui.LogTail(paths, self.sink)
        tail.poll()
        prefixes = {t.split(": ", 1)[0] for _, t in self.lines()}
        self.assertEqual(prefixes, {"web    ", "fateser", "fairies"})

    def test_tag_width_is_unique_prefix_plus_four_capped(self) -> None:
        self.assertEqual(
            fairy_tui._tag_width(["web", "fateserver", "fairies"]), 7)
        self.assertEqual(
            fairy_tui._tag_width(["ffmpeg", "fairies", "fairy_tui"]), 9)
        self.assertEqual(fairy_tui._tag_width(["agent"]), 5)
        self.assertEqual(fairy_tui._tag_width([]), 0)


class AgeColumnTests(DbCase):
    def test_age_formats_days_and_hours(self) -> None:
        from datetime import datetime, timezone
        now = datetime(2026, 7, 27, 12, 0, tzinfo=timezone.utc)
        self.assertEqual(fairy_tui._age("2026-07-15T12:00:00+00:00", now), "12d")
        self.assertEqual(fairy_tui._age("2026-07-27T07:00:00+00:00", now), "5h")
        self.assertEqual(fairy_tui._age("2026-07-14T19:57:30Z", now), "12d")
        self.assertEqual(fairy_tui._age(None, now), "")
        self.assertEqual(fairy_tui._age("garbage", now), "")

    def test_rows_show_activity_age_and_approval_age(self) -> None:
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        self.db.push("reviewed", "pr", "1", verdict(1))
        self.db.push("items", "pr", "1", {
            "state": "open", "discussion": [{
                "kind": "comment", "author": "alice",
                "created_at": (now - timedelta(hours=5)).isoformat()}]})
        self.db.push("merge-ready", "pr", "2", {
            "title": "t", "approved_at": (now - timedelta(days=12)).isoformat()})
        self.db.push("items", "pr", "2", {
            "state": "open", "updated_at": (now - timedelta(days=3)).isoformat()})
        self.model.poll()
        ui = make_ui(self.model)
        texts = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                 for r in ui.list_rows()]
        self.assertTrue(any(" 5h  " in t for t in texts), texts)
        merge_row = next(t for t in texts if "merge-ready" in t)
        self.assertIn("appr=12d", merge_row)
        self.assertIn(" 3d  ", merge_row)


class StatsWrapTests(DbCase):
    def test_state_counts_wrap_to_the_pane_width(self) -> None:
        states = ("ci-blocked", "merge-ready", "queued",
                  "posted", "skipped")
        for n, state in enumerate(states, 1):
            self.db.push(state, "pr", str(n), verdict(n))
        self.model.poll()
        with self.model.lock:
            self.model.filter_mode = "all"
        ui = make_ui(self.model)
        texts = ["".join(t for _, t in ln) for ln in ui.stats_lines(24)]
        for state in states:
            self.assertTrue(any(f"{state}=1" in t for t in texts), state)
        count_lines = [t for t in texts if "=1" in t]
        self.assertGreater(len(count_lines), 1)
        for t in count_lines:
            self.assertLessEqual(len(t.rstrip()), 24, t)

    def test_awaiting_approver_folds_into_merge_ready(self) -> None:
        self.db.push("merge-ready", "pr", "1", verdict(1))
        self.db.push("merge-ready", "pr", "2", verdict(2))
        self.db.push("awaiting-approver", "pr", "3", verdict(3))
        self.model.poll()
        ui = make_ui(self.model)
        joined = "\n".join("".join(t for _, t in ln)
                           for ln in ui.stats_lines(80))
        self.assertIn("merge-ready=2/1", joined)
        self.assertNotIn("awaiting-approver", joined)
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        approver_row = next(t for t in rows if "#3" in t)
        self.assertIn("merge-ready*", approver_row)
        self.assertNotIn("awaiting-approver", approver_row)

    def test_a_critical_line_stays_under_the_header_until_c(self) -> None:
        ui = make_ui(self.model)
        ui.tail.sink.line("ffmpeg: 2026-09-27T01:08:26 E [wrapper pr=#1] "
                          "reviewer zai:glm-5.3 failed", logging.ERROR)
        ui.tail.sink.line(
            "ffmpeg: 2026-09-27T01:08:27 C [wrapper issue=#2] codex: "
            "credentials rejected; /tmp/codex/auth.json set aside as "
            "auth.json.invalid so no further logins are attempted until a "
            "human runs `codex login`", logging.CRITICAL)
        stats = " ".join(fairy_tui._plain(ui.stats_lines(40)).split())
        self.assertIn("credentials rejected;", stats)
        self.assertIn("until a human runs `codex login` c clears", stats)
        self.assertNotIn("zai", stats)
        ui.dispatch(Key("c"))
        self.assertNotIn("codex", fairy_tui._plain(ui.stats_lines(40)))


class PaintSmokeTests(DbCase):
    def test_paint_one_frame_headless(self) -> None:
        self.db.push("reviewed", "pr", "1",
                     verdict(1, msg="# Head\n**bold** and `code`",
                             title="hello title"))
        self.model.poll()
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui.ring.append("a log line")
        ui.ring.append("a warning line", tag=logging.WARNING)
        ui.paint()
        out = stream.getvalue()
        for expected in ("stats", "logs", "message", "#1", "a log line", "Head"):
            self.assertIn(expected, out)
        self.assertIn("\x1b[33ma warning line", out)

    def _palette(self, colors: int) -> set[str]:
        """_styles' names for a terminal reporting ``colors`` colors;
        forced through the property because blessed reports truecolor
        whenever COLORTERM is set, whatever TERM says."""
        term = make_term()
        with mock.patch.object(type(term), "number_of_colors",
                               new_callable=mock.PropertyMock,
                               return_value=colors):
            return set(fairy_tui._styles(term))

    def test_palette_covers_every_markdown_style(self) -> None:
        # "text" deliberately has no entry: it means unstyled.
        for colors in (256, 8):
            self.assertLessEqual(tui_core.MARKDOWN_STYLES - {"text"},
                                 self._palette(colors))

    def test_palette_covers_every_diff_style(self) -> None:
        for colors in (256, 8):
            self.assertLessEqual(diff_render.DIFF_STYLES - {"text"},
                                 self._palette(colors))

    def test_paint_strips_hostile_escape_sequences(self) -> None:
        self.db.push("reviewed", "pr", "2",
                     verdict(2, msg="body\x1b]0;pwned\x07text",
                             title="evil\x1b]0;pwned\x07title"))
        self.model.poll()
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui.ring.append("wrapper says \x1b]0;pwned\x07hi")
        ui.paint()
        out = stream.getvalue()
        self.assertNotIn("\x1b]0;", out)
        self.assertNotIn("\x07", out)

    def test_log_scrollback_stops_at_the_oldest_line(self) -> None:
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        for i in range(5):
            ui.ring.append(f"line{i}")
        ui.scroll["bl"] = 10_000
        ui.paint()
        out = stream.getvalue()
        self.assertLessEqual(ui.scroll["bl"], 5)
        self.assertIn("line0", out)

    def test_new_log_lines_move_the_view_only_at_the_newest_line(self) -> None:
        ui = make_ui(self.model)
        for i in range(200):
            ui.ring.append(f"line{i}")
        ui.paint()
        for scrolled_up, lines_above_newest in ((0, 0), (20, 27)):
            with self.subTest(scrolled_up=scrolled_up):
                ui.scroll["bl"] = scrolled_up
                ui.paint()
                for i in range(7):
                    ui.ring.append(f"new{i}")
                ui.paint()
                self.assertEqual(lines_above_newest, ui.scroll["bl"])

    def test_label_explanations_wrap_instead_of_clipping(self) -> None:
        reason = ("the reproduction requires a sample clip that the reporter "
                  "has not attached and cannot be synthesized locally")
        self.db.push("reviewed", "pr", "1", verdict(
            1, msg="msg", labels=[{"label": "needs sample", "op": "add",
                                   "reason": reason, "post": True}]))
        self.model.poll()
        ui = make_ui(self.model)
        lines = ui.detail_lines(32)
        text = " ".join("".join(t for _, t in ln) for ln in lines)
        for word in ("synthesized", "locally", "[posted]"):
            self.assertIn(word, text)
        self.assertTrue(all(
            sum(len(t) for _, t in ln) <= 32 for ln in lines))

    def test_divider_gutter_keeps_selection_clean(self) -> None:
        # A URL in a right pane must not sit directly against the "│"
        # divider: the terminal's own shift/double-click selection would
        # copy the divider with it. One blank gutter column separates them.
        ui = make_ui(self.model)
        buf: list = []
        ui._blit(buf, tui_core.Rect(10, 0, 20, 3), "br", ["https://x/y"])
        self.assertTrue(buf[1].endswith(" "))          # gutter after divider
        self.assertEqual(buf[2], "https://x/y" + " " * 8)  # 18 wide + right gutter

    def test_wide_characters_fill_two_columns_each(self) -> None:
        ui = make_ui(self.model)
        for rect_w, painted in ((20, "宽字符 wide" + " " * 8),
                                (8, "宽字符 "),
                                (7, "宽字  ")):
            for line in ("宽字符 wide", ("log_debug", "宽字符 wide"),
                         [("text", "宽字"), ("bold", "符 wide")]):
                with self.subTest(rect_w=rect_w, line=line):
                    buf: list = []
                    ui._blit(buf, tui_core.Rect(10, 0, rect_w, 2), "br", [line])
                    self.assertEqual(ui.term.strip_seqs(buf[2]), painted)

    def test_wide_search_text_keeps_the_status_line_on_its_row(self) -> None:
        for cols in (100, 400):
            with self.subTest(cols=cols):
                stream = io.StringIO()
                ui = make_ui(self.model, stream, cols)
                ui.search_mode, ui.search_buf = True, "宽字符"
                ui.paint()
                status = stream.getvalue().rpartition(
                    ui.term.move_xy(0, ui.term.height - 1))[2]
                self.assertEqual(ui.term.length(status), cols)

    def test_click_copies_url_via_osc52(self) -> None:
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui._clip_cmd = None  # pin the terminal-escape fallback path
        buf: list = []
        # pane narrower than the URL: the copy must still be whole
        ui._blit(buf, tui_core.Rect(10, 0, 16, 4), "br",
                 ["see https://ffmpeg.org/very/long now"])
        ui._copy_click("br", 10 + 1 + 6, 1)   # inside the URL, row 0
        ui._copy_click("br", 10 + 1 + 1, 1)   # on plain text: no-op
        payload = fairy_tui.base64.b64encode(
            b"https://ffmpeg.org/very/long").decode()
        self.assertEqual(stream.getvalue().count("\x1b]52;c;"), 1)
        self.assertIn(f"\x1b]52;c;{payload}\x07", stream.getvalue())

    def test_click_prefers_the_external_clipboard_helper(self) -> None:
        # xclip/wl-copy work in terminals without OSC 52 support (rxvt).
        stream = io.StringIO()
        ui = make_ui(self.model, stream)
        ui._clip_cmd = ["xclip", "-selection", "primary"]
        buf: list = []
        ui._blit(buf, tui_core.Rect(10, 0, 20, 4), "br", ["see 5144acb now"])
        with mock.patch.object(fairy_tui.subprocess, "run") as run:
            ui._copy_click("br", 10 + 1 + 5, 1)
        self.assertEqual(run.call_args.args[0], ["xclip", "-selection", "primary"])
        self.assertEqual(run.call_args.kwargs["input"], b"5144acb")
        self.assertNotIn("\x1b]52;", stream.getvalue())  # no fallback needed

    def test_clipboard_helper_targets_the_primary_selection(self) -> None:
        with mock.patch.dict(os.environ,
                             {"DISPLAY": ":0", "WAYLAND_DISPLAY": ""}), \
             mock.patch.object(fairy_tui.shutil, "which",
                               lambda n: "/usr/bin/xclip" if n == "xclip" else None):
            self.assertEqual(fairy_tui._clipboard_cmd(),
                             ["xclip", "-selection", "primary"])

    def test_export_failure_is_logged_not_fatal(self) -> None:
        ui = make_ui(self.model, save_dir=Path("/proc/no-such-dir"))
        with self.assertLogs(fairy_tui.logger, level="ERROR") as logs:
            ui.export(full=True)  # must not raise
        self.assertIn("export", logs.output[0])


if __name__ == "__main__":
    unittest.main()


class RequestedBadgeTests(DbCase):
    def test_a_pending_rerun_request_shows_on_the_row(self) -> None:
        """Production #20893: r created the request but the row was
        pixel-identical until the agent's next full scan."""
        self.db.push("skipped", "pr", "5", verdict(5, "skip"))
        self.model.poll()
        with self.model.lock:
            self.model.filter_mode = "all"
        ui = make_ui(self.model)
        self.db.request("pr", "5", {"action": "rerun"})
        self.model.poll()
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertTrue(any("requested" in t for t in rows), rows)
        self.db.try_pop("requests", "pr", "5")
        self.model.poll()
        rows = ["".join(t for _, t in r) if isinstance(r, list) else r[1]
                for r in ui.list_rows()]
        self.assertFalse(any("requested" in t for t in rows), rows)
