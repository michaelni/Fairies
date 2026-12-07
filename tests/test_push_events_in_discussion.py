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

Regression tests for ``pull_push`` events surfacing in the LLM
discussion.

Bug history: on 2026-05-26 the triage LLM skipped PR #23197 with the
reason "I already left a blocking review comment on the current head,
and there hasn't been any new author activity or new commit addressing
those points yet." A force-push to the PR head had landed ~3 hours
earlier (``b8cec2c36b87`` -> ``97ca45b95f55``). The triage payload
exposed the new ``head_sha`` and the bot's own prior comment ("I did a
deep pass on b8cec2c36b87 ...") but provided NO direct push-event
signal, so the LLM was forced to speculate by comparing SHAs across
free-form text -- and speculated wrong.

The fix is to pull ``pull_push`` events out of the typed
``/issues/{n}/timeline`` payload and inject them as
``kind="push"`` items into the same discussion list the LLM already
consumes. These tests pin both halves of the fix:

* ``timeline_events`` extracts the right fields, in the
  right shape, from a real Forgejo timeline (``ffmpeg_pr_23197``).
* ``build_llm_discussion`` merges push items with comments / reviews
  and keeps them in chronological order so the LLM can reason about
  "what happened after my last comment".

Fixture ``ffmpeg_pr_23197_timeline.json`` is an unmodified capture from
code.ffmpeg.org so the test pins the actual Forgejo wire shape, not a
hand-written approximation.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import forge_gcli  # noqa: E402
import forge_item  # noqa: E402
import llm_prompt  # noqa: E402
from prompt_budget import CUT_MARK  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "forgejo_pr_timeline"

# The exact SHAs / timestamps the live PR exhibited; pinned so a future
# re-capture of the fixture cannot silently move the bug under our feet.
PR_23197_INITIAL_SHA = "b8cec2c36b877caf65e8705333993569b97a6a3a"
PR_23197_NEW_HEAD_SHA = "97ca45b95f55c79185e89423d893623ea5a5e52f"
PR_23197_INITIAL_PUSH_AT = "2026-05-21T21:23:41Z"
PR_23197_FORCE_PUSH_AT = "2026-05-25T21:46:48Z"


def _project(events: list[dict]) -> list[dict]:
    """Raw capture -> what ``forge_gcli.list_issue_timeline`` hands out."""
    return [forge_gcli.project_timeline_event(e) for e in events]


def _load_timeline(name: str) -> list[dict]:
    with (FIXTURES / name).open() as f:
        return _project(json.load(f))


class PushEventsFromTimelineTests(unittest.TestCase):

    def test_pr_23197_yields_two_push_events_in_order(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_23197_timeline.json")
        pushes = [i for i in forge_item.timeline_events(timeline) if i["kind"] == "push"]

        self.assertEqual(
            [p["created_at"] for p in pushes],
            [PR_23197_INITIAL_PUSH_AT, PR_23197_FORCE_PUSH_AT],
        )
        self.assertEqual(
            [p["kind"] for p in pushes], ["push", "push"],
        )
        self.assertEqual(
            [p["author"] for p in pushes], ["michaelni", "michaelni"],
        )
        self.assertEqual(
            [p["is_force_push"] for p in pushes], [False, True],
        )
        # The force-push event carries both the prior head and the new
        # head in ``commit_ids``; we surface the LAST one as ``head_sha``
        # because that is the SHA the LLM will compare against the
        # current ``pull_request.head_sha``.
        self.assertEqual(pushes[0]["head_sha"], PR_23197_INITIAL_SHA)
        self.assertEqual(pushes[1]["head_sha"], PR_23197_NEW_HEAD_SHA)
        self.assertEqual(pushes[0]["commit_ids"], [PR_23197_INITIAL_SHA])
        self.assertEqual(len(pushes[1]["commit_ids"]), 2)

    def test_empty_timeline_yields_no_push_events(self) -> None:
        self.assertEqual(forge_item.timeline_events([]), [])

    def test_non_push_events_are_ignored(self) -> None:
        timeline = [
            {"type": "comment", "created_at": "2026-04-01T00:00:00Z"},
            {"type": "review",  "created_at": "2026-04-03T00:00:00Z"},
        ]
        self.assertEqual(forge_item.timeline_events(_project(timeline)), [])

    def test_malformed_push_body_is_skipped(self) -> None:
        # If Forgejo ever changes the body encoding we must not crash.
        # Skipping the bad entry and surfacing the rest is the desired
        # degradation (better an incomplete LLM signal than a hard
        # review failure that prevents posting any review at all).
        timeline = [
            {"type": "pull_push", "created_at": "2026-04-01T00:00:00Z",
             "body": "this is not json",
             "user": {"login": "alice"}},
            {"type": "pull_push", "created_at": "2026-04-02T00:00:00Z",
             "body": json.dumps({
                 "is_force_push": False,
                 "commit_ids": ["deadbeef" * 5],
             }),
             "user": {"login": "bob"}},
        ]
        pushes = forge_item.timeline_events(_project(timeline))
        self.assertEqual(len(pushes), 1)
        self.assertEqual(pushes[0]["author"], "bob")
        self.assertEqual(pushes[0]["head_sha"], "deadbeef" * 5)


class BuildLlmDiscussionSortTests(unittest.TestCase):
    def test_edited_comment_sorts_by_creation_not_edit(self) -> None:
        """An edit must not move a comment past a later arrival: the
        list claims chronological order to the LLM prompt, and the
        TUI's sampled separator is placed by counting arrivals in
        list order. Creation/edit stamps from FFmpeg issue #22240."""
        edited = {"user": {"login": "a"}, "body": "edited",
                  "created_at": "2026-02-22T09:29:02Z",
                  "updated_at": "2026-02-22T09:30:32Z"}
        later = {"user": {"login": "b"}, "body": "later",
                 "created_at": "2026-02-22T09:30:00Z",
                 "updated_at": "2026-02-22T09:30:00Z"}
        items = forge_item.build_llm_discussion([], [later, edited], [])
        self.assertEqual([i["body"] for i in items], ["edited", "later"])


class BuildLlmDiscussionWithTimelineTests(unittest.TestCase):
    """Pin that the push events show up in the discussion list AND in
    chronological order relative to comments / reviews -- the bug was
    fundamentally about ordering ("after our last reply, was there a
    push?")."""

    def test_push_event_after_bot_comment_appears_after_it_in_list(self) -> None:
        # Mirrors PR #23197: bot commented at 01:52 about the old head,
        # then the author force-pushed at 21:46.
        timeline = _load_timeline("ffmpeg_pr_23197_timeline.json")
        comments = [
            {
                "user": {"login": "Forgejo_Fairy"},
                "created_at": "2026-05-25T01:52:46Z",
                "updated_at": "2026-05-25T01:52:46Z",
                "body": (
                    "LLM review: I did a deep pass on "
                    f"{PR_23197_INITIAL_SHA[:12]} over ..."
                ),
            },
        ]

        items = forge_item.build_llm_discussion(
            reviews=[], comments=comments, review_comments=[],
            timeline=timeline,
        )

        kinds = [(i["kind"], i.get("created_at") or i.get("submitted_at"))
                 for i in items]
        # Expected order: initial push and the review request (same
        # second, 2026-05-21), auto-merge schedule, milestone -> labels
        # -> bot comment (2026-05-25 01:52) -> labels -> force-push
        # (2026-05-25 21:46).
        self.assertEqual(
            kinds,
            [
                ("push",           PR_23197_INITIAL_PUSH_AT),
                ("review_request", PR_23197_INITIAL_PUSH_AT),
                ("auto_merge_scheduled", "2026-05-21T21:23:46Z"),
                ("milestone_set",  "2026-05-21T21:23:49Z"),
                ("label_added",    "2026-05-21T21:23:51Z"),
                ("label_added",    "2026-05-21T21:23:51Z"),
                ("comment",        "2026-05-25T01:52:46Z"),
                ("label_added",    "2026-05-25T01:52:47Z"),
                ("label_added",    "2026-05-25T01:52:47Z"),
                ("label_added",    "2026-05-25T01:52:47Z"),
                ("label_removed",  "2026-05-25T01:52:56Z"),
                ("push",           PR_23197_FORCE_PUSH_AT),
            ],
        )
        # And the LATEST item is the force-push to the new head -- the
        # signal the triager needs to NOT skip with "waiting on author".
        self.assertEqual(items[-1]["head_sha"], PR_23197_NEW_HEAD_SHA)
        self.assertTrue(items[-1]["is_force_push"])

    def test_omitting_timeline_keeps_legacy_behavior(self) -> None:
        # Existing call sites that have not yet been updated must still
        # work; the parameter is optional and absence means "no push
        # events", matching pre-fix behavior.
        comments = [{
            "user": {"login": "alice"},
            "created_at": "2026-05-25T01:52:46Z",
            "body": "hello",
        }]
        items_default = forge_item.build_llm_discussion(
            reviews=[], comments=comments, review_comments=[],
        )
        items_explicit_none = forge_item.build_llm_discussion(
            reviews=[], comments=comments, review_comments=[], timeline=None,
        )
        items_empty = forge_item.build_llm_discussion(
            reviews=[], comments=comments, review_comments=[], timeline=[],
        )
        self.assertEqual(items_default, items_explicit_none)
        self.assertEqual(items_default, items_empty)
        self.assertEqual([i["kind"] for i in items_default], ["comment"])


class ReviewRequestEventsTests(unittest.TestCase):
    """The review_request timeline entry (real capture: FFmpeg #23197,
    michaelni requested a review from kaweno) reaches the discussion."""

    def test_pr_23197_yields_the_review_request(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_23197_timeline.json")
        requests = [i for i in forge_item.timeline_events(timeline)
                    if i["kind"] == "review_request"]
        self.assertEqual(requests, [{
            "kind": "review_request",
            "author": "michaelni",
            "reviewer": "kaweno",
            "created_at": "2026-05-21T21:23:41Z",
        }])

    def test_the_request_reaches_the_built_discussion(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_23197_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        self.assertEqual(
            [(d["author"], d["reviewer"]) for d in disc
             if d["kind"] == "review_request"],
            [("michaelni", "kaweno")])

    def test_pr_23197_yields_the_label_changes(self) -> None:
        """Real capture: the labeler added ``new`` and removed it again."""
        timeline = _load_timeline("ffmpeg_pr_23197_timeline.json")
        self.assertEqual(
            [(i["author"], i["label"], i["kind"])
             for i in forge_item.timeline_events(timeline) if i["kind"].startswith("label_")],
            [("ffmpeg-devel", "avfilter", "label_added"),
             ("ffmpeg-devel", "new", "label_added"),
             ("Forgejo_Fairy", "kogeduha/bug", "label_added"),
             ("Forgejo_Fairy", "important", "label_added"),
             ("Forgejo_Fairy", "ciwezeme caso", "label_added"),
             ("ffmpeg-devel", "new", "label_removed")])

    def test_a_bare_verdict_is_kept_bare_noise_is_not(self) -> None:
        reviews = [
            {"user": {"login": "alice"}, "state": "APPROVED",
             "submitted_at": "2026-05-22T00:00:00Z", "body": ""},
            {"user": {"login": "bob"}, "state": "COMMENTED",
             "submitted_at": "2026-05-22T01:00:00Z", "body": ""},
            {"user": {"login": "carol"}, "state": "REQUEST_REVIEW",
             "submitted_at": "2026-05-22T02:00:00Z", "body": ""},
        ]
        disc = forge_item.build_llm_discussion(reviews, [], [])
        self.assertEqual([(d["author"], d["state"], d["body"]) for d in disc],
                         [("alice", "APPROVED", "")])


class StateEventsTests(unittest.TestCase):
    """The close, reopen and merge_pull timeline entries (real capture:
    FFmpeg #22268, closed, reopened and finally merged by michaelni)
    reach the discussion as state items, in that order."""

    def test_pr_22268_yields_its_three_state_changes(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_22268_state_timeline.json")
        self.assertEqual(forge_item.timeline_events(timeline), [
            {"kind": "state", "author": "michaelni", "state": "closed",
             "created_at": "2026-03-03T13:28:58Z"},
            {"kind": "state", "author": "michaelni", "state": "reopened",
             "created_at": "2026-05-30T17:40:14Z"},
            {"kind": "state", "author": "michaelni", "state": "merged",
             "created_at": "2026-06-12T00:31:34Z"},
        ])

    def test_the_state_changes_reach_the_built_discussion(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_22268_state_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        self.assertEqual([d["state"] for d in disc if d["kind"] == "state"],
                         ["closed", "reopened", "merged"])


def _cross_references(timeline: list[dict]) -> list[tuple]:
    return [(e["type"], e["user"]["login"], e["created_at"], e["ref_issue"],
             e["ref_origin"], e["ref_action"], e["ref_comment"])
            for e in timeline if e["type"] in forge_gcli.CROSS_REFERENCE_EVENTS]


class CrossReferenceProjectionTests(unittest.TestCase):
    """Real captures: FFmpeg #24702 was mentioned twice from comments on
    #24049, the second time by the fairy's own review there; FFmpeg
    issue #22956 was mentioned from issue #22981's description, from a
    comment on #22981, from a commit and from pull request #24677's
    description."""

    def test_pr_24702_keeps_the_mentioning_comments(self) -> None:
        timeline = _load_timeline("ffmpeg_pr_24702_comment_ref_timeline.json")
        pr_24049 = {"number": 24049, "state": "open", "is_pull": True,
                    "repository": "FFmpeg/FFmpeg"}
        self.assertEqual(_cross_references(timeline), [
            ("comment_ref", "dowu", "2026-09-26T01:41:39Z",
             {**pr_24049, "title": "tivi"}, "comment", "none", "cikuji hujoko pavoju"),
            ("comment_ref", "Forgejo_Fairy", "2026-09-26T13:17:33Z",
             {**pr_24049, "title": "woca wutina"}, "comment", "none", "metehocu soruladu")])
        self.assertNotIn("ref_issue", timeline[0])

    def test_issue_22956_keeps_description_mentions(self) -> None:
        timeline = _load_timeline("ffmpeg_issue_22956_ref_timeline.json")
        issue_22981 = {"number": 22981, "state": "closed", "is_pull": False,
                       "repository": "FFmpeg/FFmpeg"}
        self.assertEqual(_cross_references(timeline), [
            ("issue_ref", "veziditi", "2026-05-01T09:30:52Z",
             {**issue_22981, "title": "jocibewa jakufu wezuki"}, "description", "none", None),
            ("comment_ref", "Forgejo_Fairy", "2026-09-06T23:52:14Z",
             {**issue_22981, "title": "mobuli"}, "comment", "none", "suna"),
            ("pull_ref", "michaelni", "2026-09-24T19:16:44Z",
             {"number": 24677, "title": "wobonoja lemovutu", "state": "open",
              "is_pull": True, "repository": "FFmpeg/FFmpeg"}, "description", "none", None)])
        self.assertEqual(
            [(e["type"], e["user"]["login"], e["ref_commit_sha"], e["body"])
             for e in timeline if "ref_issue" not in e],
            [("commit_ref", "michaelni",
              "48e0046c0a0688b330b374d40333a2615dd68ddf", "zawiza cuhulugo")])

    def test_the_mentions_reach_the_built_discussion(self) -> None:
        timeline = _load_timeline("ffmpeg_issue_22956_ref_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        self.assertEqual([d["kind"] for d in disc],
                         ["mentioned_in_description", "mentioned_in_comment",
                          "mentioned_in_commit", "mentioned_in_description"])
        self.assertEqual(disc[3], {
            "kind": "mentioned_in_description", "author": "michaelni",
            "created_at": "2026-09-24T19:16:44Z", "repository": "FFmpeg/FFmpeg",
            "number": 24677, "title": "wobonoja lemovutu", "state": "open",
            "is_pull": True, "action": "none"})
        self.assertEqual(disc[1]["body"], "suna")
        self.assertNotIn("body", disc[0])
        self.assertEqual(disc[2], {
            "kind": "mentioned_in_commit", "author": "michaelni",
            "created_at": "2026-09-24T19:12:29Z",
            "sha": "48e0046c0a0688b330b374d40333a2615dd68ddf",
            "body": "zawiza cuhulugo"})

    def test_the_prompt_cuts_the_longest_mentioned_text_to_the_limit(self) -> None:
        timeline = _load_timeline("ffmpeg_issue_22956_ref_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        disc[1]["body"] *= 5000
        disc[2]["body"] *= 300
        disc.append({"kind": "comment", "body": "x" * 20000})
        request = {"discussion": disc}
        for text in (llm_prompt.make_issue_user_text(request),
                     llm_prompt.make_triage_user_text(request, False)):
            shown = json.loads(text.split(" discussion:\n")[1])
            self.assertEqual(shown[:1] + shown[2:], disc[:1] + disc[2:])
            self.assertEqual(
                len(shown[1]["body"]),
                llm_prompt.REFERENCED_TEXT_MAX_BYTES - len(disc[2]["body"]))
            self.assertIn(CUT_MARK, shown[1]["body"])

    def test_mentions_by_the_reviewer_get_what_those_by_others_leave(self) -> None:
        timeline = _load_timeline("ffmpeg_issue_22956_ref_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        disc[1] = {**disc[1], "author": "fairy", "body": "own " * 5000}
        disc[2]["body"] = "other " * 1500
        request = {"discussion": disc, "reviewer_username": "fairy"}
        for text in (llm_prompt.make_issue_user_text(request),
                     llm_prompt.make_triage_user_text(request, False)):
            shown = json.loads(text.split(" discussion:\n")[1])
            self.assertEqual(disc[2], shown[2])
            self.assertEqual(llm_prompt.REFERENCED_TEXT_MAX_BYTES - 9000, len(shown[1]["body"]))

    def test_a_cut_mention_keeps_the_text_around_the_item_it_names(self) -> None:
        timeline = _load_timeline("ffmpeg_issue_22956_ref_timeline.json")
        disc = forge_item.build_llm_discussion([], [], [], timeline)
        disc[1]["body"] = ("<!-- #22956\nhidden -->" + "a" * 20000
                           + " as in #229567 and #22956, " + "b" * 20000)
        disc[2]["body"] = "/22956 " + "c" * 20000
        for text in (
                llm_prompt.make_issue_user_text({"discussion": disc, "issue": {"number": 22956}}),
                llm_prompt.make_triage_user_text(
                    {"discussion": disc, "pull_request": {"number": 22956}}, False)):
            shown = json.loads(text.split(" discussion:\n")[1])
            share = llm_prompt.REFERENCED_TEXT_MAX_BYTES // 2
            window = share - 2 * len(CUT_MARK)
            self.assertRegex(
                shown[1]["body"],
                f"^{re.escape(CUT_MARK)}a+ as in #229567 and #22956, b+{re.escape(CUT_MARK)}$")
            self.assertEqual(len(shown[1]["body"]), share)
            self.assertEqual(shown[1]["body"].count("b"), window // 2 - len("#22956, "))
            self.assertEqual(shown[2]["body"], "/22956 " + "c" * (window - 7) + CUT_MARK)


class TypedEventTests(unittest.TestCase):
    """Real captures: FFmpeg PR #24623 (milestone, auto-merge schedule,
    merge and head-branch deletion, all by its author), PR #21598 (a
    review dismissal), issue #23845 (an assignment) and issue #20035
    (a title change)."""

    def test_pr_24623_carries_its_typed_events(self) -> None:
        disc = forge_item.build_llm_discussion(
            [], [], [], _load_timeline("ffmpeg_pr_24623_timeline.json"))
        self.assertEqual(
            [d for d in disc if d["kind"] not in ("push", "label_added", "label_removed")],
            [{"kind": "milestone_set", "author": "michaelni", "milestone": "gato vibe",
              "created_at": "2026-09-22T01:32:48Z"},
             {"kind": "auto_merge_scheduled", "author": "michaelni",
              "created_at": "2026-09-23T19:03:24Z"},
             {"kind": "state", "author": "michaelni", "state": "merged",
              "created_at": "2026-09-28T11:47:45Z"},
             {"kind": "head_branch_deleted", "author": "michaelni", "branch": "soni",
              "created_at": "2026-09-28T11:47:45Z"}])

    def test_single_entry_captures(self) -> None:
        for name, expected in (
            ("ffmpeg_pr_21598_dismiss_review_timeline.json",
             {"kind": "review_dismissed", "author": "michaelni", "reason": "huropehe",
              "created_at": "2026-02-26T18:14:43Z"}),
            ("ffmpeg_issue_23845_assignees_timeline.json",
             {"kind": "assigned", "author": "cibado", "assignee": "cibado",
              "created_at": "2026-07-19T12:46:46Z"}),
            ("ffmpeg_issue_22631_change_issue_ref_timeline.json",
             {"kind": "issue_ref_changed", "author": "michaelni", "new_ref": "master",
              "created_at": "2026-03-26T20:04:44Z"}),
            ("ffmpeg_issue_20035_change_title_timeline.json",
             {"kind": "title_changed", "author": "raleve", "author_full_name": "gesageru mazonale",
              "old_title": "firuno",
              "new_title": "vikumu dibomule rugu", "created_at": "2025-07-26T21:59:33Z"}),
        ):
            with self.subTest(name):
                self.assertEqual(
                    forge_item.build_llm_discussion([], [], [], _load_timeline(name)),
                    [expected])

    def test_time_tracking(self) -> None:
        """No capture of ours; the types and bodies are as FFmpeg PR 20001's
        timeline carries them."""
        disc = forge_item.build_llm_discussion([], [], [], [
            forge_gcli.project_timeline_event(
                {"type": kind, "user": {"login": "michaelni"}, "created_at": at, "body": body})
            for kind, at, body in (("start_tracking", "2025-01-22T14:05:00Z", ""),
                                   ("stop_tracking", "2025-01-22T14:05:33Z", "33 seconds"),
                                   ("cancel_tracking", "2025-01-22T14:06:00Z", ""))])
        self.assertEqual([{k: v for k, v in item.items() if k not in ("author", "created_at")}
                          for item in disc],
                         [{"kind": "time_tracking_started"},
                          {"kind": "time_tracking_stopped", "duration": "33 seconds"},
                          {"kind": "time_tracking_cancelled"}])

    def test_a_dependency_on_a_deleted_issue_projects_empty(self) -> None:
        disc = forge_item.build_llm_discussion([], [], [], [
            forge_gcli.project_timeline_event(
                {"type": "remove_dependency", "user": {"login": "michaelni"},
                 "created_at": "2026-07-28T12:00:00Z", "dependent_issue": None})])
        self.assertEqual((disc[0]["kind"], disc[0]["number"]), ("dependency_removed", None))

    def test_dependency_and_team_request(self) -> None:
        """No capture; the entries follow the Forgejo timeline comment
        structure (modules/structs/issue_comment.go)."""
        item = {"number": 9, "title": "the blocker", "state": "open",
                "repository": {"full_name": "o/r"}, "pull_request": None}
        disc = forge_item.build_llm_discussion([], [], [], [
            forge_gcli.project_timeline_event(
                {"type": "add_dependency", "user": {"login": "michaelni"},
                 "created_at": "2026-07-28T12:00:00Z", "dependent_issue": item}),
            forge_gcli.project_timeline_event(
                {"type": "review_request", "user": {"login": "michaelni"},
                 "created_at": "2026-07-28T12:00:01Z", "assignee": None,
                 "assignee_team": {"name": "maintainers"}, "removed_assignee": False})])
        self.assertEqual(disc, [
            {"kind": "dependency_added", "author": "michaelni", "number": 9,
             "title": "the blocker", "state": "open", "repository": "o/r",
             "is_pull": False, "created_at": "2026-07-28T12:00:00Z"},
            {"kind": "review_request", "author": "michaelni", "reviewer": "maintainers",
             "created_at": "2026-07-28T12:00:01Z"}])

    def test_due_dates_and_a_milestone_change(self) -> None:
        """No capture; Forgejo writes a deadline comment's content as the
        date, or ``new|old`` for a change (models/issues/comment.go)."""
        entries = [
            {"type": "added_deadline", "body": "2026-12-01"},
            {"type": "modified_deadline", "body": "2026-12-24|2026-12-01"},
            {"type": "removed_deadline", "body": "2026-12-24"},
            {"type": "milestone", "milestone": {"title": "9.1"},
             "old_milestone": {"title": "9.0"}},
            {"type": "lock", "body": "too heated"}]
        disc = forge_item.build_llm_discussion([], [], [], [
            forge_gcli.project_timeline_event(
                {"user": {"login": "michaelni"}, "created_at": "2026-07-28T12:00:00Z", **e})
            for e in entries])
        self.assertEqual(
            [{k: v for k, v in d.items() if k not in ("author", "created_at")} for d in disc],
            [{"kind": "due_date_set", "date": "2026-12-01"},
             {"kind": "due_date_changed", "new_date": "2026-12-24", "old_date": "2026-12-01"},
             {"kind": "due_date_removed", "date": "2026-12-24"},
             {"kind": "milestone_changed", "old_milestone": "9.0", "new_milestone": "9.1"},
             {"kind": "locked", "reason": "too heated"}])


class ReactionTests(unittest.TestCase):
    def test_reactions_are_grouped_by_content(self) -> None:
        comment = {"user": {"login": "a"}, "created_at": "2026-07-28T12:00:00Z",
                   "body": "x", "reactions": [
                       {"user": "michaelni", "content": "+1"},
                       {"user": "dowu", "content": "+1"},
                       {"user": None, "content": "-1"}]}
        review_comment = {**comment, "path": "f.c", "reactions": []}
        disc = forge_item.build_llm_discussion([], [comment], [review_comment], [])
        self.assertEqual(disc[0]["reactions"], {"+1": ["michaelni", "dowu"], "-1": ["?"]})
        self.assertNotIn("reactions", disc[1])


if __name__ == "__main__":
    unittest.main()
