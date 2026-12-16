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

service_log: a service that is down is attempted at the pace of its
failures, whatever the number of callers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import service_log  # noqa: E402
from common import UNRESPONSIVE_HOST_HOLD_S  # noqa: E402

HOST = "ssh fairy@h:22"


def use_own_log(test: unittest.TestCase) -> Path:
    """Give ``test`` an empty service log; returns its directory."""
    directory = Path(test.enterContext(tempfile.TemporaryDirectory())) / "service_log"
    test.enterContext(mock.patch.object(service_log, "_directory", directory))
    return directory


class ServiceLogCase(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 1_800_000_000.0
        self.up = False
        self.contacts = 0
        self.directory = use_own_log(self)
        self.enterContext(mock.patch.object(
            service_log, "time", mock.Mock(time=lambda: self.now)))

    def attempt(self, service: str = HOST) -> bool:
        """One caller's try: whether it got through to the service."""
        if service_log.begin_attempt(service):
            return False
        self.contacts += 1
        service_log.end_attempt(service, self.up)
        return self.up

    def pass_time(self, seconds: int, callers: int, step: int = 30) -> int:
        """``callers`` try every ``step`` seconds; returns how many of
        them have got through."""
        through: set[int] = set()
        for _ in range(seconds // step):
            through |= {caller for caller in range(callers)
                        if caller not in through and self.attempt()}
            self.now += step
        return len(through)


class OutageTests(ServiceLogCase):
    def test_a_service_that_answers_is_never_held(self) -> None:
        self.up = True
        self.assertEqual(self.pass_time(60, callers=50), 50)
        self.assertIsNone(service_log.next_attempt_at())

    def test_the_wait_doubles_up_to_the_hold(self) -> None:
        waits = []
        for _ in range(7):
            self.assertFalse(self.attempt())
            waits.append(service_log.next_attempt_at() - self.now)
            self.now = service_log.next_attempt_at()
        self.assertEqual(waits, [15, 30, 60, 120, 240, 240, 240])
        self.assertEqual(waits[-1], UNRESPONSIVE_HOST_HOLD_S)

    def test_fifty_callers_do_not_make_fifty_contacts_while_it_is_down(self) -> None:
        self.assertEqual(self.pass_time(3600, callers=50), 0)
        self.assertLessEqual(self.contacts, 5 + 3600 // UNRESPONSIVE_HOST_HOLD_S)

    def test_after_a_long_outage_every_caller_is_through_within_ten_minutes(self) -> None:
        for since_the_last_attempt in range(0, UNRESPONSIVE_HOST_HOLD_S, 60):
            with self.subTest(since_the_last_attempt=since_the_last_attempt):
                self.setUp()
                self.pass_time(3600 + since_the_last_attempt, callers=20)
                self.up, self.contacts = True, 0
                self.assertEqual(self.pass_time(600, callers=20), 20)
                self.assertEqual(self.contacts, 20)

    def test_callers_at_the_same_moment_make_one_attempt(self) -> None:
        self.assertFalse(self.attempt())
        self.now += 15
        callers = ThreadPoolExecutor(20)
        self.addCleanup(callers.shutdown)
        begun = list(callers.map(service_log.begin_attempt, [HOST] * 20))
        self.assertEqual(sorted(begun), [0] + [self.now + 15] * 19)

    def test_failures_at_the_same_moment_are_one_failed_attempt(self) -> None:
        for _ in range(5):
            service_log.end_attempt(HOST, False)
        self.assertEqual(service_log.next_attempt_at(), self.now + 15)

    def test_a_retry_time_that_has_passed_is_not_the_next(self) -> None:
        self.assertFalse(self.attempt())
        self.now += 16
        self.assertIsNone(service_log.next_attempt_at())

    def test_a_write_that_never_finished_is_no_outage(self) -> None:
        self.assertFalse(self.attempt())
        (self.directory / "ssh-fairy-other-22.0123456789ab.x1y2.tmp").write_text(
            service_log.Outage(service="ssh fairy@other:22", failures=9,
                               last_attempt=self.now).model_dump_json())
        self.up = True
        self.now += 15
        self.assertTrue(self.attempt())
        self.assertIsNone(service_log.next_attempt_at())

    def test_without_a_directory_nothing_is_held(self) -> None:
        with mock.patch.object(service_log, "_directory", None):
            self.assertFalse(self.attempt())
            self.assertEqual(service_log.begin_attempt(HOST), 0)
            self.assertIsNone(service_log.next_attempt_at())

    def test_one_service_being_down_holds_no_other(self) -> None:
        self.assertFalse(self.attempt())
        self.up = True
        self.assertTrue(self.attempt("ssh fairy@other:22"))
        self.assertFalse(self.attempt())

    def test_an_attempt_that_never_ends_is_followed_by_the_next_after_the_wait(self) -> None:
        self.assertFalse(self.attempt())
        self.now += 15
        self.assertEqual(service_log.begin_attempt(HOST), 0)
        self.assertEqual(service_log.begin_attempt(HOST), self.now + 15)
        self.now += 15
        self.assertEqual(service_log.begin_attempt(HOST), 0)


if __name__ == "__main__":
    unittest.main()
