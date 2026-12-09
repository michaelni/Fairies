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

account_fallback: an account over its allowance limit is held and not
chosen, a reviewer runs on its first usable account, and a fallback
stands in only for the failures it is configured for."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from account_fallback import (Account, Attempt, Choice, Outcome,  # noqa: E402
                              PeakHours, next_account, usable_at)

EXHAUSTED, CYBER, FAILED = (Outcome.ALLOWANCE_EXHAUSTED, Outcome.CYBER_FLAGGED,
                            Outcome.TURN_FAILED)
LOGIN = Outcome.LOGIN_FAILED
NOW = 1_000_000.0
MINUTE, HOUR, WEEK = 60, 3600, 7 * 24 * 3600


def _use(remaining: float | None, *, ago: float = 0,
         resets_in: float | None = None) -> Attempt:
    return Attempt(
        time=NOW - ago, remaining_allowance=remaining,
        allowance_resets_at=None if resets_in is None else NOW - ago + resets_in)


def _account(name: str, fallback: int = 0, fallback_for: tuple[Outcome, ...] = (),
             *log: Attempt, limit: float = 1.0, turn_attempts: int = 4) -> Account:
    return Account(name=name, fallback=fallback, fallback_for=frozenset(fallback_for),
                   turn_attempts=turn_attempts if not fallback else 1,
                   allowance_limit=limit, log=log)


class UsableAtTests(unittest.TestCase):
    def test_an_account_within_its_limit_is_usable(self) -> None:
        for log, limit in (((), 1.0), ((_use(None),), 0.9), ((_use(0.5),), 0.9),
                           ((_use(0.11),), 0.9), ((_use(0.01),), 1.0),
                           ((_use(0.0), _use(None)), 1.0)):
            with self.subTest(log=log, limit=limit):
                self.assertEqual(0, usable_at(log, limit))

    def test_an_account_over_its_limit_is_tried_again_before_its_reset(self) -> None:
        for uses, hold in ((1, 15 * MINUTE), (2, 30 * MINUTE), (5, 4 * HOUR),
                           (6, 5 * HOUR), (40, 5 * HOUR)):
            for remaining, limit in ((0.1, 0.9), (0.0, 1.0)):
                with self.subTest(uses=uses, limit=limit):
                    self.assertEqual(NOW + hold, usable_at(
                        (_use(remaining, resets_in=5 * HOUR),) * uses, limit))

    def test_a_limit_above_1_holds_only_a_refused_account(self) -> None:
        spent = _use(0.0, resets_in=5 * HOUR)
        refused = spent.model_copy(update={"error": "plan usage limit reached"})
        self.assertEqual(0, usable_at((spent,) * 3, 1.5))
        self.assertEqual(0, usable_at((refused, spent), 1.5))
        self.assertEqual(NOW + 30 * MINUTE, usable_at((spent, refused, refused), 1.5))

    def test_a_reset_within_15_minutes_is_not_tried_before_them(self) -> None:
        self.assertEqual(NOW + 15 * MINUTE,
                         usable_at((_use(0.0), _use(0.0, resets_in=MINUTE)), 1.0))

    def test_without_a_reset_the_hold_doubles_per_use_over_the_limit(self) -> None:
        for uses, hold in ((1, 15 * MINUTE), (2, 30 * MINUTE), (5, 4 * HOUR),
                           (40, 12 * HOUR)):
            with self.subTest(uses=uses):
                self.assertEqual(NOW + hold, usable_at((_use(0.0),) * uses, 1.0))
        self.assertEqual(NOW + WEEK, usable_at((_use(0.07),) * 40, 0.9))

    def test_a_use_within_the_limit_ends_the_doubling(self) -> None:
        self.assertEqual(NOW + 15 * MINUTE,
                         usable_at((_use(0.0), _use(0.0), _use(0.5), _use(0.0)), 1.0))

    def test_a_reset_that_passed_leaves_the_doubling(self) -> None:
        self.assertEqual(NOW + 30 * MINUTE,
                         usable_at((_use(0.0), _use(0.0, resets_in=-HOUR)), 1.0))


def _utc(day: int, hour: int, minute: int = 0) -> float:
    """A moment of December 2026, whose 7th is a Monday."""
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc).timestamp()


class PeakHoursTests(unittest.TestCase):
    def test_the_hours_end_at_their_end(self) -> None:
        for peak_hours, now, end in (
                ("6-10", _utc(8, 6), _utc(8, 10)),
                ("6-10", _utc(8, 9, 59), _utc(8, 10)),
                ("6-10", _utc(8, 5, 59), 0),
                ("6-10", _utc(8, 10), 0),
                ("22-2", _utc(8, 23), _utc(9, 2)),
                ("22-2", _utc(9, 1), _utc(9, 2)),
                ("22-2", _utc(9, 2), 0),
                ("0-24", _utc(8, 12), _utc(9, 0)),
                ("7-7", _utc(8, 6), _utc(8, 7)),
                ("6-10/mon-fri", _utc(11, 9), _utc(11, 10)),
                ("6-10/mon-fri", _utc(12, 9), 0),
                ("6-10/sat-mon", _utc(13, 9), _utc(13, 10)),
                ("6-10/sat-mon", _utc(14, 9), _utc(14, 10)),
                ("6-10/sat-mon", _utc(15, 9), 0),
                ("22-2/fri-fri", _utc(12, 1), _utc(12, 2)),
                ("22-2/fri-fri", _utc(12, 23), 0)):
            with self.subTest(peak_hours=peak_hours, now=now):
                self.assertEqual(end, PeakHours.parse(peak_hours).end_at(now))

    def test_hours_that_are_none_are_rejected(self) -> None:
        for peak_hours in ("", "6", "6-", "10-25", "24-2", "-1-4", "6-10-12", "a-b",
                           "6-10/", "6-10/mon", "6-10/mon-friday", "6-10/1-5"):
            with self.subTest(peak_hours=peak_hours), self.assertRaises(ValueError):
                PeakHours.parse(peak_hours)


class NextAccountTests(unittest.TestCase):
    """The stage: a reviewer on two logins, the second limited to 90% of
    its allowance, a cyber fallback and a fallback for every failure."""

    def _stage(self, first: tuple[Attempt, ...] = (), second: tuple[Attempt, ...] = (),
               cyber: tuple[Attempt, ...] = (), last: tuple[Attempt, ...] = ()
               ) -> list[Account]:
        return [_account("codex:sol", 0, (), *first),
                _account("codex:sol+second", 0, (), *second, limit=0.9),
                _account("codex:luna", 1, (CYBER,), *cyber),
                _account("openai:sol", 2, (EXHAUSTED, CYBER, FAILED), *last)]

    def test_the_first_account_within_its_allowance_runs(self) -> None:
        spent, over_limit = (_use(0.0, resets_in=HOUR),), (_use(0.05, resets_in=HOUR),)
        for stage, index, held in (
                (self._stage(), 0, ()),
                (self._stage(first=spent), 1, (0,)),
                (self._stage(first=spent, second=(_use(0.2),)), 1, (0,)),
                (self._stage(first=spent, second=over_limit), 3, (0, 1)),
                (self._stage(first=(_use(0.05),), second=over_limit), 0, ())):
            with self.subTest(index=index):
                self.assertEqual(Choice(index=index, held=held), next_account(stage, [], NOW))

    def test_a_hold_that_ended_frees_the_account(self) -> None:
        stage = self._stage(first=(_use(0.0, ago=2 * HOUR, resets_in=HOUR),))
        self.assertEqual(Choice(index=0), next_account(stage, [], NOW))

    def test_an_account_in_its_peak_hours_is_held(self) -> None:
        stage = self._stage()[:2]
        stage[0] = stage[0].model_copy(update={"peak_hours": PeakHours.parse("6-10")})
        self.assertEqual(Choice(index=1, held=(0,)), next_account(stage, [], _utc(8, 7)))
        self.assertEqual(Choice(index=0), next_account(stage, [], _utc(8, 11)))
        self.assertEqual(Choice(index=None, held=(0,)),
                         next_account(stage[:1], [], _utc(8, 7)))

    def test_every_account_held_names_them(self) -> None:
        spent = (_use(0.0, resets_in=HOUR),)
        self.assertEqual(
            Choice(index=None, held=(0, 1, 3)),
            next_account(self._stage(first=spent, second=spent, last=spent), [], NOW))

    def test_an_exhaustion_of_this_stage_outweighs_the_log(self) -> None:
        self.assertEqual(Choice(index=1, held=(0,)),
                         next_account(self._stage(), [(0, EXHAUSTED)], NOW))
        self.assertEqual(Choice(index=3, held=(0, 1)),
                         next_account(self._stage(), [(0, EXHAUSTED), (1, EXHAUSTED)], NOW))

    def test_a_failed_login_leaves_the_reviewers_next_account(self) -> None:
        spent = (_use(0.0, resets_in=HOUR),)
        self.assertEqual(Choice(index=1), next_account(self._stage(), [(0, LOGIN)], NOW))
        self.assertEqual(Choice(index=3, held=(0,)),
                         next_account(self._stage(first=spent), [(1, LOGIN)], NOW))
        self.assertEqual(Choice(index=None, held=(0,)),
                         next_account(self._stage(first=spent)[:2], [(1, LOGIN)], NOW))
        self.assertEqual(Choice(index=1),
                         next_account(self._stage(), [(0, FAILED), (0, LOGIN)], NOW))

    def test_a_failed_turn_is_tried_again_until_the_attempts_are_spent(self) -> None:
        self.assertEqual(Choice(index=0), next_account(self._stage(), [(0, FAILED)] * 3, NOW))
        self.assertEqual(Choice(index=3), next_account(self._stage(), [(0, FAILED)] * 4, NOW))

    def test_the_attempts_count_across_the_reviewers_accounts(self) -> None:
        attempts = [(0, FAILED), (0, FAILED), (0, EXHAUSTED), (1, FAILED)]
        self.assertEqual(Choice(index=1, held=(0,)), next_account(self._stage(), attempts, NOW))
        self.assertEqual(Choice(index=3),
                         next_account(self._stage(), [*attempts, (1, FAILED)], NOW))

    def test_a_cyber_flag_goes_to_the_cyber_fallback_at_once(self) -> None:
        self.assertEqual(Choice(index=2), next_account(self._stage(), [(0, CYBER)], NOW))

    def test_a_cyber_fallback_out_of_allowance_leaves_the_next_one(self) -> None:
        stage = self._stage(cyber=(_use(0.0, resets_in=HOUR),))
        self.assertEqual(Choice(index=3, held=(2,)), next_account(stage, [(0, CYBER)], NOW))
        self.assertEqual(Choice(index=3, held=(2,)),
                         next_account(self._stage(), [(0, CYBER), (2, EXHAUSTED)], NOW))

    def test_a_cyber_flag_without_a_fallback_for_it_is_tried_again(self) -> None:
        stage = self._stage()[:2]
        self.assertEqual(Choice(index=0), next_account(stage, [(0, CYBER)] * 3, NOW))
        self.assertEqual(Choice(index=None), next_account(stage, [(0, CYBER)] * 4, NOW))

    def test_a_fallback_gets_one_attempt_and_the_stage_moves_forward_only(self) -> None:
        self.assertEqual(Choice(index=3),
                         next_account(self._stage(), [(0, CYBER), (2, CYBER)], NOW))
        self.assertEqual(Choice(index=3),
                         next_account(self._stage(), [(0, CYBER), (2, FAILED)], NOW))
        self.assertEqual(Choice(index=None),
                         next_account(self._stage(), [(0, CYBER), (2, FAILED), (3, FAILED)],
                                      NOW))
        self.assertEqual(Choice(index=None),
                         next_account(self._stage(), [(0, EXHAUSTED), (1, EXHAUSTED),
                                                      (3, FAILED)], NOW))

    def test_a_draft_reviewer_out_of_allowance_has_no_one_to_stand_in(self) -> None:
        stage = self._stage()[:3]
        self.assertEqual(Choice(index=None, held=(0, 1)),
                         next_account(stage, [(0, EXHAUSTED), (1, EXHAUSTED)], NOW))


if __name__ == "__main__":
    unittest.main()
