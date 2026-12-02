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
llm_review_api's quota hold: ensure_quota passes an account without a
log, quota_exhausted logs the exhaustion and the next ensure_quota of any
process raises QuotaExhausted due when the log says, a reset the server
named stretches that, passes meeting the same exhaustion count it once, a
repeat after the hold doubles it, and a success leaving the account over
its allowance limit holds it for the reviewers with that limit.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import account_log  # noqa: E402
import llm_review_api  # noqa: E402
from llm_review_api import (QuotaExhausted, allowance_left,  # noqa: E402
                            ensure_quota, quota_exhausted)
from test_account_log import isolate  # noqa: E402

MINUTE = 60


class QuotaHoldTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate(self)

    def test_an_exhaustion_holds_the_account_until_due(self) -> None:
        ensure_quota("codex/home")
        exc = quota_exhausted("codex/home", "plan usage limit reached")
        self.assertEqual("plan usage limit reached", str(exc))
        self.assertAlmostEqual(time.time() + 15 * MINUTE, exc.due_at, delta=2)
        with self.assertRaises(QuotaExhausted) as held:
            ensure_quota("codex/home")
        self.assertAlmostEqual(exc.due_at, held.exception.due_at, delta=2)
        self.assertRegex(str(held.exception),
                         "^BACKOFF, no provider call: .*plan usage limit reached")
        ensure_quota("zai/ZAI_API_KEY")

    def test_the_servers_reset_ends_a_longer_wait(self) -> None:
        reset = time.time() + 20 * MINUTE
        with mock.patch.object(llm_review_api.time, "time",
                               return_value=time.time() - 15 * MINUTE - 1):
            quota_exhausted("zai/ZAI_API_KEY", "[1308]", reset)
        self.assertAlmostEqual(reset, quota_exhausted("zai/ZAI_API_KEY", "[1308]", reset).due_at,
                               delta=2)
        with self.assertRaises(QuotaExhausted) as held:
            ensure_quota("zai/ZAI_API_KEY")
        self.assertAlmostEqual(reset, held.exception.due_at, delta=2)

    def test_passes_in_flight_together_count_one_exhaustion(self) -> None:
        for _ in range(4):
            quota_exhausted("grok/home", "402 Payment Required")
        self.assertEqual(1, len(account_log.read("grok/home")))
        self.assertAlmostEqual(time.time() + 15 * MINUTE,
                               quota_exhausted("grok/home", "402").due_at, delta=2)

    def test_a_repeat_after_the_hold_doubles_it(self) -> None:
        with mock.patch.object(llm_review_api.time, "time",
                               return_value=time.time() - 15 * MINUTE - 1):
            quota_exhausted("grok/home", "402 Payment Required")
        ensure_quota("grok/home")
        exc = quota_exhausted("grok/home", "402 Payment Required")
        self.assertEqual(2, len(account_log.read("grok/home")))
        self.assertAlmostEqual(time.time() + 30 * MINUTE, exc.due_at, delta=2)
        with self.assertRaises(QuotaExhausted) as held:
            ensure_quota("grok/home")
        self.assertAlmostEqual(exc.due_at, held.exception.due_at, delta=2)

    def test_a_success_releases_the_account(self) -> None:
        quota_exhausted("grok/home", "402 Payment Required")
        allowance_left("grok/home")
        ensure_quota("grok/home")

    def test_use_over_the_allowance_limit_holds_the_account(self) -> None:
        reset = time.time() + 5 * 3600
        allowance_left("codex/home", 0.9, 0.5, reset)
        ensure_quota("codex/home", 0.9)
        allowance_left("codex/home", 0.9, 0.08, reset)
        with self.assertRaisesRegex(QuotaExhausted, "8% of its allowance left") as held:
            ensure_quota("codex/home", 0.9)
        self.assertAlmostEqual(time.time() + 15 * MINUTE, held.exception.due_at, delta=2)
        ensure_quota("codex/home")

    def test_an_exhaustion_of_an_account_held_at_its_limit_is_not_counted_again(self) -> None:
        allowance_left("codex/home", 0.9, 0.08)
        exc = quota_exhausted("codex/home", "plan usage limit reached", allowance_limit=0.9)
        self.assertEqual(1, len(account_log.read("codex/home")))
        self.assertAlmostEqual(time.time() + 15 * MINUTE, exc.due_at, delta=2)


if __name__ == "__main__":
    unittest.main()
