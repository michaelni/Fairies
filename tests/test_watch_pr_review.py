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

tools/watch_pr_review.py refuses a PR that fairy's scan has passed.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import db_config  # noqa: E402
import filedb  # noqa: E402
import workset  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "watch_pr_review.py"
SESSION_PID = 1
sys.path.insert(0, str(SCRIPT.parent))
import watch_pr_review  # noqa: E402


def _stored(root: Path, number: str, age: float) -> filedb.Db:
    """A db at ``root`` whose scan stored PR ``number`` ``age`` seconds ago."""
    db = filedb.Db(root)
    db.push(filedb.ITEM_STATE, "pr", number, {"state": "open"})
    stored_at = time.time() - age
    os.utime(db.path(filedb.ITEM_STATE, "pr", number), (stored_at, stored_at))
    return db


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@x", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def _registered(registry: Path, but: int | None = None) -> dict:
    """The registry entry of the watcher of PR 7, once a watcher other
    than pid ``but`` wrote it."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            entry = json.loads(next(registry.glob("7~*")).read_text())
            if entry["pid"] != but:
                return entry
        except (StopIteration, OSError, ValueError):
            pass
        time.sleep(0.01)
    raise AssertionError(f"no watcher registered in {registry}")


def _start(tmp: str, *options: str) -> None:
    """Start a watcher of PR 7 for session 0000 in what _watcher() set up below ``tmp``."""
    subprocess.run([sys.executable, str(SCRIPT), "--pr", "7", "--db-root", str(Path(tmp) / "db"),
                    "--interval", "0.01", "--registry", str(Path(tmp) / "watchers"), *options],
                   cwd=Path(tmp) / "repo", check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, "PATH": f"{Path(tmp) / 'bin'}{os.pathsep}{os.environ['PATH']}",
                        "CLAUDE_CODE_SESSION_ID": "0000",
                        "CLAUDE_CODE_MESSAGING_SOCKET": str(Path(tmp) / "socket")})


@contextlib.contextmanager
def _watcher(tmp: str, *options: str, session_name: str = "work (watcher)", scanned: bool = True):
    """Watch PR 7 for session 0000, running as ``session_name`` with
    pid SESSION_PID, from a new repository below ``tmp``
    with HEAD detached at the PR's head, the tip of branch renamed, for
    the PR's head branch work: the registry and the db, which holds the
    PR when ``scanned``. The forge answers with the PR in ``tmp``'s
    forge-pr.json."""
    repo, registry, db = Path(tmp) / "repo", Path(tmp) / "watchers", filedb.Db(Path(tmp) / "db")
    subprocess.run(["git", "init", "--quiet", "--initial-branch=work", str(repo)], check=True)
    _git(repo, "commit", "--quiet", "--allow-empty", "-m", "c")
    _git(repo, "checkout", "--quiet", "--detach")
    _git(repo, "commit", "--quiet", "--allow-empty", "-m", "pushed")
    _git(repo, "branch", "renamed")
    if scanned:
        db.push(filedb.ITEM_STATE, "pr", "7", {"state": "open", "head_sha": _git(repo, "rev-parse", "HEAD"),
                                               "head_branch": "work"})
    fake_bin = Path(tmp) / "bin"
    fake_bin.mkdir()
    listing = json.dumps([{"sessionId": "0000", "name": session_name, "pid": SESSION_PID}])
    (fake_bin / "claude").write_text(f"#!/bin/sh\ncat <<'EOF'\n{listing}\nEOF\n")
    (fake_bin / "claude").chmod(0o755)
    db_config.write_config(db.root, "own/proj", set(), {"owner": "own", "repo": "proj"}, None)
    (Path(tmp) / "forge-pr.json").write_text(json.dumps({"head": {"sha": _git(repo, "rev-parse", "HEAD")}}))
    (fake_bin / "gcli").write_text(f"#!/bin/sh\ncat {Path(tmp) / 'forge-pr.json'}\n")
    (fake_bin / "gcli").chmod(0o755)
    _start(tmp, *options)
    try:
        yield registry, db
    finally:
        for entry in registry.glob("7~*"):
            with contextlib.suppress(OSError, ValueError):
                os.kill(json.loads(entry.read_text())["pid"], signal.SIGTERM)


class WatchPrReviewTests(unittest.TestCase):
    def test_scan_passed_needs_a_later_item_stored_long_ago(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp:
            db = _stored(Path(tmp) / "old", "10", 2 * watch_pr_review.SCAN_WAIT)
            self.assertTrue(watch_pr_review.scan_passed(db, "9"))
            self.assertFalse(watch_pr_review.scan_passed(db, "10"))
            self.assertFalse(watch_pr_review.scan_passed(_stored(Path(tmp) / "new", "10", 0), "9"))

    @unittest.skipUnless(shutil.which("git"), "git required")
    def test_refuses_a_pr_the_scan_of_its_repository_passed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp:
            db_parent = Path(tmp) / ".fairy" / "db"
            passed = workset.repo_dir(db_parent, forge_type="gitea", account="a", owner="Own", repo="proj")
            _stored(passed, "10", 2 * watch_pr_review.SCAN_WAIT)
            _stored(workset.repo_dir(db_parent, forge_type="gitea", account="a", owner="Own", repo="other"),
                    "2", 2 * watch_pr_review.SCAN_WAIT)
            repo = Path(tmp) / "repo"
            subprocess.run(["git", "init", "--quiet", "--initial-branch=master", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "remote", "add", "forge", "https://forge.example/own/proj.git"],
                           check=True)
            run = subprocess.run([sys.executable, str(SCRIPT), "--pr", "5"], cwd=repo,
                                 capture_output=True, text=True,
                                 env={**os.environ, "HOME": tmp, "CLAUDE_CODE_SESSION_ID": "0000",
                                      "CLAUDE_CODE_MESSAGING_SOCKET": str(Path(tmp) / "socket")})
            self.assertEqual(run.returncode, 2)
            self.assertIn(f"fairy's scan will not see PR 5, it stored later items over an hour ago in {passed}\n",
                          run.stderr)

    def test_needs_review_when_settle_wait_or_unsent_verdict_keeps_the_head_from_a_review(self) -> None:
        snapshot = {"head_sha": "new", "updated_at": "now"}
        passed = {"llm_at": "t", "expected_head_sha": "old", "gate_reason": None, "gate_updated_at": "now"}
        for state, ticket, needed in (
                ("skipped", {"reason": watch_pr_review.SETTLE_REASON, "expected_updated_at": "now"}, True),
                ("skipped", {"reason": watch_pr_review.SETTLE_REASON, "expected_updated_at": "earlier"}, False),
                ("reviewed", passed, True),
                ("reviewed", {**passed, "gate_updated_at": "earlier"}, False),
                ("reviewed", {**passed, "gate_reason": "marked WIP/draft"}, False),
                ("reviewed", {**passed, "expected_head_sha": "new"}, False),
                ("posted", passed, False)):
            with self.subTest(state=state, ticket=ticket), tempfile.TemporaryDirectory() as tmp:
                db = filedb.Db(Path(tmp))
                db.push(state, "pr", "7", ticket)
                self.assertEqual(watch_pr_review.needs_review(db, "7", snapshot, "new", bool), needed)
                self.assertFalse(watch_pr_review.needs_review(db, "7", snapshot, "unpushed", bool))
                self.assertFalse(watch_pr_review.needs_review(db, "7", {"head_sha": "new"}, "new", bool))
                self.assertEqual(watch_pr_review.needs_review(db, "7", snapshot, "new", lambda: True),
                                 ticket.get("expected_head_sha") != "new")

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_watches_the_local_branch_named_as_the_head_branch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, _watcher(tmp) as (registry, _):
            self.assertEqual(_registered(registry)["branch"], "work")

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_requests_the_review_of_the_pushed_branch_that_branch_option_names(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                _watcher(tmp, "--branch", "renamed") as (registry, db):
            self.assertEqual(_registered(registry)["branch"], "renamed")
            db.push("skipped", "pr", "7", {"reason": watch_pr_review.SETTLE_REASON})
            deadline = time.monotonic() + 10
            while not db.list_state("requests") and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(db.list_state("requests"), [("pr", "7s1")])

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_requests_the_review_of_a_pushed_tip_that_fairys_scan_has_not_stored(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                _watcher(tmp, "--interval", "3600") as (registry, db):
            repo, log = Path(tmp) / "repo", registry / "log" / "pr-7.log"
            head, tip = _git(repo, "rev-parse", "HEAD"), _git(repo, "rev-parse", "work")
            for remote, forge_head, logged in (("mirror", head, "the forge has head"),
                                               ("fork", tip, "requested evaluation")):
                (Path(tmp) / "forge-pr.json").write_text(json.dumps({"head": {"sha": forge_head}}))
                _git(repo, "update-ref", f"refs/remotes/{remote}/work", tip)
                deadline = time.monotonic() + 10
                while logged not in log.read_text() and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertEqual([line.split(" ", 2)[2] for line in log.read_text().splitlines()[-3:]], [
                f"pr 7: refs/remotes/mirror/work at {tip}, the forge has head {head}",
                f"pr 7: refs/remotes/fork/work refs/remotes/mirror/work at {tip}, the forge has head {tip}",
                f"pr 7: requested evaluation 7s1 for head {tip}"])
            self.assertEqual(db.list_state("requests"), [("pr", "7s1")])

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_requests_the_review_of_a_pushed_branch_of_a_pr_that_fairys_scan_has_not_seen(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                _watcher(tmp, "--branch", "renamed", scanned=False) as (_, db):
            repo = Path(tmp) / "repo"
            _git(repo, "update-ref", "refs/remotes/fork/pr-branch", _git(repo, "rev-parse", "renamed"))
            deadline = time.monotonic() + 10
            while not db.list_state("requests") and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(db.list_state("requests"), [("pr", "7s1")])

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_requests_a_review_exactly_when_the_local_tip_is_pushed_and_has_none(self) -> None:
        for scanned in (True, False):
            for pushed in (True, False):
                for reviewed in (None, "an earlier head", "the tip"):
                    with self.subTest(scanned=scanned, pushed=pushed, reviewed=reviewed), \
                            tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                            _watcher(tmp, "--branch", "renamed", scanned=scanned) as (registry, db):
                        repo = Path(tmp) / "repo"
                        tip = _git(repo, "rev-parse", "renamed")
                        if reviewed:
                            db.push("reviewed", "pr", "7s1", {
                                "expected_head_sha": tip if reviewed == "the tip" else _git(repo, "rev-parse", "work"),
                                "llm_at": "2026-01-01T00:00:00+00:00",
                                "review": {"classification": "minor_issues_approve"}})
                        if pushed:
                            _git(repo, "update-ref", "refs/remotes/fork/pr-branch", tip)
                        requested = pushed and reviewed != "the tip"
                        deadline = time.monotonic() + (10 if requested else 0.5)
                        while not db.list_state("requests") and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertEqual(bool(db.list_state("requests")), requested)

    @unittest.skipUnless(shutil.which("git"), "git required")
    def test_refuses_a_pr_without_its_local_branch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                self.assertRaises(subprocess.CalledProcessError), _watcher(tmp, "--branch", "gone"):
            pass

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_tags_the_session_watcher_in_place_of_merged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                socket.socket(socket.AF_UNIX) as session_socket:
            session_socket.bind(str(Path(tmp) / f"{SESSION_PID}.sock"))
            session_socket.listen()
            session_socket.settimeout(10)
            with _watcher(tmp, session_name="old work (PR merged)"), session_socket.accept()[0] as received:
                self.assertEqual(json.loads(received.makefile().readline()),
                                 {"type": "control", "action": "rename", "name": "old work (PR watcher)"})

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_tags_the_session_merged_in_place_of_watcher_once_the_pr_is_merged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                socket.socket(socket.AF_UNIX) as session_socket:
            session_socket.bind(str(Path(tmp) / f"{SESSION_PID}.sock"))
            session_socket.listen()
            session_socket.settimeout(10)
            with _watcher(tmp, session_name="work (PR watcher)") as (_, db):
                db.push(filedb.ITEM_STATE, "pr", "7", {"state": "merged"})
                with session_socket.accept()[0] as received:
                    self.assertEqual(json.loads(received.makefile().readline()),
                                     {"type": "control", "action": "rename", "name": "work (PR merged)"})

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_asks_for_a_rebase_of_a_branch_that_conflicts_with_the_base_or_repeats_its_commits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, \
                socket.socket(socket.AF_UNIX) as session_socket:
            session_socket.bind(str(Path(tmp) / f"{SESSION_PID}.sock"))
            session_socket.listen()
            session_socket.settimeout(10)
            with _watcher(tmp, "--forge-interval", "0.01"):
                repo = Path(tmp) / "repo"
                for content, reason in (("base", "conflicts with"), ("work", "repeats commits of")):
                    for branch in ("base", "work"):
                        _git(repo, "checkout", "--quiet", "-B", branch, "renamed")
                        (repo / "file").write_text(content if branch == "base" else "work")
                        _git(repo, "add", "file")
                        _git(repo, "commit", "--quiet", "-m", branch)
                    base = {"ref": "base", "sha": _git(repo, "rev-parse", "base"), "repo": {"clone_url": str(repo)}}
                    (Path(tmp) / "forge-pr.new").write_text(json.dumps({"mergeable": True, "base": base}))
                    os.replace(Path(tmp) / "forge-pr.new", Path(tmp) / "forge-pr.json")
                    with session_socket.accept()[0] as received:
                        self.assertIn(f"{reason} its base branch base at {base['sha']}",
                                      json.loads(received.makefile().readline())["message"]["content"])

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_takes_over_from_the_earlier_watcher_of_the_pr_and_session(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, _watcher(tmp) as (registry, _):
            earlier = _registered(registry)["pid"]
            _start(tmp, "--branch", "renamed")
            self.assertEqual(_registered(registry, but=earlier)["branch"], "renamed")
            self.assertEqual(len(list(registry.glob("7~*"))), 1)
            self.assertIn(f"7~0000~{earlier} is gone, done\n", (registry / "log" / "pr-7.log").read_text())

    @unittest.skipUnless(shutil.which("git") and hasattr(os, "fork"), "git and fork required")
    def test_registers_the_commit_it_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watch-pr-review-") as tmp, _watcher(tmp) as (registry, _):
            self.assertEqual(_registered(registry)["commit"], watch_pr_review.COMMIT)



if __name__ == "__main__":
    unittest.main()
