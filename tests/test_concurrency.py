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

concurrency: slot limits hold across real processes."""

import argparse
import contextlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import concurrency

_CHILD = """
import json, sys, time
sys.path.insert(0, {repo!r})
from pathlib import Path
import common
common.default_cache_path = lambda name: Path({lock_root!r}) / name
import concurrency
concurrency.configure([("prov", {limit})])
with concurrency.slot("prov"):
    start = time.monotonic()
    time.sleep(0.3)
    print(json.dumps([start, time.monotonic()]))
"""


def _max_overlap(intervals: list[tuple[float, float]]) -> int:
    events = [(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals]
    events.sort()
    held = peak = 0
    for _, delta in events:
        held += delta
        peak = max(peak, held)
    return peak


class ParseLimitTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(concurrency.parse_limit("codex:2"), ("codex", 2))

    def test_rejects_malformed(self):
        for bad in ("codex", "codex:", ":2", "codex:0", "codex:x"):
            with self.assertRaises(argparse.ArgumentTypeError):
                concurrency.parse_limit(bad)

    def test_rejects_provider_escaping_the_lock_dir(self):
        for bad in ("../../etc/x:1", "a/b:1", ".:1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                concurrency.parse_limit(bad)


class SlotTest(unittest.TestCase):
    def test_uncapped_provider_passes_through(self):
        concurrency.configure([])
        with concurrency.slot("codex"):
            pass

    def test_on_first_slot_fires_once_the_slot_is_held(self):
        self.addCleanup(concurrency.configure, [])
        fired: list[str] = []
        concurrency.on_first_slot(lambda: fired.append("held"))
        self.assertEqual([], fired)
        concurrency.configure([])
        with concurrency.slot("codex"):
            self.assertEqual(["held"], fired)
        with concurrency.slot("codex"):
            pass
        self.assertEqual(["held"], fired)

    def test_on_first_slot_waits_for_a_capped_slot(self):
        self.addCleanup(concurrency.configure, [])
        concurrency.configure([("prov", 1)])
        fired: list[str] = []
        with tempfile.TemporaryDirectory() as lock_root, mock.patch.object(
                concurrency, "default_cache_path", lambda name: Path(lock_root) / name):
            holder = concurrency.slot("prov")
            holder.__enter__()
            concurrency.on_first_slot(lambda: fired.append("held"))

            def release(_delay):
                self.assertEqual([], fired)
                holder.__exit__(None, None, None)

            with mock.patch.object(concurrency.time, "sleep", release):
                with concurrency.slot("prov"):
                    self.assertEqual(["held"], fired)

    def test_a_wait_is_logged_once(self):
        self.addCleanup(concurrency.configure, [])
        concurrency.configure([("prov", 1)])
        with tempfile.TemporaryDirectory() as lock_root, mock.patch.object(
                concurrency, "default_cache_path", lambda name: Path(lock_root) / name):
            holder = concurrency.slot("prov")
            holder.__enter__()
            rescans = iter(range(3))

            def release_on_third_rescan(_delay):
                if next(rescans) == 2:
                    holder.__exit__(None, None, None)

            with mock.patch.object(concurrency.time, "sleep", release_on_third_rescan), \
                    self.assertLogs(concurrency.logger, "INFO") as logs:
                with concurrency.slot("prov"):
                    pass
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(["prov: all 1 slots busy, waiting"], messages[:-1])
        self.assertRegex(messages[-1], "^prov slot 0/1 acquired after ")

    def test_cap_holds_across_processes(self):
        repo = str(Path(__file__).resolve().parent.parent)
        limit = 2
        with tempfile.TemporaryDirectory() as lock_root:
            script = _CHILD.format(repo=repo, lock_root=lock_root, limit=limit)
            children = [
                subprocess.Popen(
                    [sys.executable, "-c", script],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                for _ in range(6)
            ]
            intervals = []
            for child in children:
                out, err = child.communicate(timeout=60)
                self.assertEqual(child.returncode, 0, err)
                intervals.append(tuple(json.loads(out.strip().splitlines()[-1])))

        self.assertLessEqual(_max_overlap(intervals), limit)
        # must not pass on mere serialization
        self.assertGreater(_max_overlap(intervals), 1)


class PooledIdTest(unittest.TestCase):
    def held(self, *pools: str) -> list[str]:
        with contextlib.ExitStack() as stack:
            return [stack.enter_context(concurrency.PooledId(pool)).value for pool in pools]

    def test_an_id_is_reused_but_never_held_twice(self):
        with tempfile.TemporaryDirectory() as lock_root, mock.patch.object(
                concurrency, "default_cache_path", lambda name: Path(lock_root) / name):
            first, second = self.held("vendor/pool", "vendor/pool")
            self.assertNotEqual(first, second)
            self.assertNotIn(self.held("other pool")[0], (first, second))
            self.assertEqual({first, second}, set(self.held("vendor/pool", "vendor/pool")))

    def test_a_replaced_id_is_not_handed_out_again(self):
        with tempfile.TemporaryDirectory() as lock_root, mock.patch.object(
                concurrency, "default_cache_path", lambda name: Path(lock_root) / name):
            with concurrency.PooledId("pool") as pooled:
                given_up = pooled.value
                replacement = pooled.replace()
            self.assertNotEqual(given_up, replacement)
            self.assertEqual([replacement], self.held("pool"))


if __name__ == "__main__":
    unittest.main()
