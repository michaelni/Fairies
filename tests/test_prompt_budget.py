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

prompt_budget: strings are cut to the budget, the longest first, around
a mark; everything else is kept."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prompt_budget import CUT_MARK, fit_strings, string_bytes


class StringBytesTests(unittest.TestCase):
    def test_counts_the_utf8_bytes_of_nested_strings_only(self) -> None:
        self.assertEqual(
            2 + 3 + 1,
            string_bytes({"key": ["ab", {"k": "\u20ac"}, 7, None, True], "x": "c"}))


class FitStringsTests(unittest.TestCase):
    def test_a_value_within_the_budget_is_unchanged(self) -> None:
        value = {"a": ["text", 1, None], "b": "more"}
        self.assertEqual(value, fit_strings(value, string_bytes(value)))

    def test_a_cut_string_keeps_head_and_tail_around_the_mark(self) -> None:
        fitted = fit_strings("H" * 500 + "T" * 500, 100)
        self.assertEqual(100, len(fitted))
        self.assertEqual("H" * 34 + CUT_MARK + "T" * 33, fitted)

    def test_no_character_is_split(self) -> None:
        for max_bytes in range(len(CUT_MARK), len(CUT_MARK) + 12):
            with self.subTest(max_bytes=max_bytes):
                fitted = fit_strings("\u20ac" * 100, max_bytes)
                self.assertLessEqual(string_bytes(fitted), max_bytes)
                self.assertEqual("", fitted.replace("\u20ac", "").replace(CUT_MARK, ""))

    def test_a_string_with_no_room_for_the_mark_is_dropped(self) -> None:
        self.assertEqual("", fit_strings("x" * 100, len(CUT_MARK) - 1))
        self.assertEqual(["", {"k": ""}, 5], fit_strings(["abc", {"k": "de"}, 5], -1))

    def test_short_members_stay_whole_and_long_ones_share_the_rest(self) -> None:
        fitted = fit_strings(["a" * 1000, "short", {"log": "b" * 3000}, 42], 605)
        self.assertEqual("short", fitted[1])
        self.assertEqual(42, fitted[3])
        self.assertEqual([300, 300],
                         [string_bytes(fitted[0]), string_bytes(fitted[2])])

    def test_members_of_a_member_share_its_share(self) -> None:
        fitted = fit_strings({"patch": "p" * 900,
                              "logs": ["l" * 900, "m" * 900, "tiny"]}, 808)
        self.assertEqual(404, string_bytes(fitted["patch"]))
        self.assertEqual([200, 200, 4], list(map(string_bytes, fitted["logs"])))

    def test_any_budget_is_kept(self) -> None:
        value = {"d": [{"body": "x" * n} for n in (1, 50, 400, 4000)],
                 "p": "y" * 2500, "none": None}
        for max_bytes in range(0, string_bytes(value) + 50, 37):
            with self.subTest(max_bytes=max_bytes):
                self.assertLessEqual(
                    string_bytes(fit_strings(value, max_bytes)), max_bytes)


if __name__ == "__main__":
    unittest.main()
