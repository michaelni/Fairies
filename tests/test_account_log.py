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

account_log: a use is appended to the account's log or replaces it, and
a line that is no use reads as absent."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import account_log  # noqa: E402
from account_fallback import Attempt  # noqa: E402

_EXHAUSTED = Attempt(time=1000.0, remaining_allowance=0.0, allowance_resets_at=5000.0,
                     error="plan usage limit reached")
_OK = Attempt(time=2000.0, remaining_allowance=0.5)


def isolate(test: unittest.TestCase) -> Path:
    """Point account_log at a temporary directory for ``test``; returns
    the directory the logs land in."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    test.enterContext(mock.patch.object(
        account_log, "default_cache_path", lambda name: Path(tmp.name) / name))
    return Path(tmp.name) / "account_log"


class AccountLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logs = isolate(self)

    def test_an_unknown_account_has_an_empty_log(self) -> None:
        self.assertEqual((), account_log.read("codex/home"))

    def test_uses_are_read_back_oldest_first_per_account(self) -> None:
        account_log.record("codex/home", _EXHAUSTED, forget_earlier=False)
        account_log.record("codex/home", _OK, forget_earlier=False)
        account_log.record("codex/other home", _OK, forget_earlier=False)
        self.assertEqual((_EXHAUSTED, _OK), account_log.read("codex/home"))
        self.assertEqual((_OK,), account_log.read("codex/other home"))

    def test_forgetting_leaves_the_use_as_the_only_entry(self) -> None:
        account_log.record("codex/home", _EXHAUSTED, forget_earlier=False)
        account_log.record("codex/home", _OK, forget_earlier=True)
        self.assertEqual((_OK,), account_log.read("codex/home"))

    def test_a_line_that_is_no_use_reads_as_absent(self) -> None:
        account_log.record("codex/home", _EXHAUSTED, forget_earlier=False)
        log, = self.logs.iterdir()
        with log.open("a", encoding="utf-8") as f:
            f.write('{"time": 3000\n')
        with self.assertLogs(account_log.logger, "WARNING"):
            self.assertEqual((_EXHAUSTED,), account_log.read("codex/home"))


if __name__ == "__main__":
    unittest.main()
