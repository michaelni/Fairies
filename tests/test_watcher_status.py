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

tools/watcher_status.py reports the watched branches not at their PR
head and the sessions whose name tags or pin disagree with their watcher.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import filedb  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "watcher_status.py"
sys.path.insert(0, str(SCRIPT.parent))
from watch_pr_review import COMMIT  # noqa: E402
SESSIONS = [("aaaaaaaa", "pushed work (watcher)", "idle"), ("bbbbbbbb", "ahead work", "busy"),
            ("cccccccc", "old thing (watcher)", "done"), ("dddddddd", "gone branch (2 Watchers)", "idle"),
            ("eeeeeeee", "two prs (merged)", "done"), ("ffffffff", "done (PR merged)", "done"),
            ("gggggggg", "dead one (watcher)", "stopped"), ("hhhhhhhh", "nothing (watcher)", "idle"),
            ("iiiiiiii", "review-watcher tool", "done"), ("jjjjjjjj", "unseen pr (watcher)", "idle"),
            ("kkkkkkkk", "exited (watcher)", "stopped"), ("llllllll", "plain work", "idle"),
            ("mmmmmmmm", "fixing (watcher)", "working")]
RUNNING = {"cccccccc": 101, "llllllll": 102}


def _git(repo: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@x",
           "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@x",
           "PATH": "/usr/bin:/bin:/usr/local/bin"}
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=True, text=True, env=env).stdout


@unittest.skipUnless(shutil.which("git"), "git required")
class WatcherStatusTests(unittest.TestCase):
    def test_reports_unpushed_branches_and_misnamed_sessions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="watcher-status-") as tmp:
            repo = Path(tmp) / "repo"
            _git(Path(tmp), "init", "--quiet", "--initial-branch=master", str(repo))
            _git(repo, "commit", "-qm", "base", "--allow-empty")
            pushed = _git(repo, "rev-parse", "master").strip()
            _git(repo, "branch", "pushed")
            _git(repo, "commit", "-qm", "unpushed", "--allow-empty")
            unpushed = _git(repo, "rev-parse", "master").strip()
            _git(repo, "branch", "ahead")
            _git(repo, "branch", "sent")
            _git(repo, "update-ref", "refs/remotes/fork/ff-sent", unpushed)
            rewritten = _git(repo, "commit-tree", "-m", "rewritten", "4b825dc642cb6eb9a060e54bf8d69288fbee4904").strip()
            _git(repo, "branch", "rewritten", rewritten)
            _git(repo, "worktree", "add", "--quiet", "-b", "elsewhere", str(Path(tmp) / "other"))
            db = filedb.Db(Path(tmp) / "db")
            registry = Path(tmp) / "watchers"
            (registry / "log").mkdir(parents=True)
            for number, state in ((1, "open"), (2, "open"), (3, "merged"), (4, "open"), (5, "open"), (7, "open"),
                                  (8, "open"), (9, "open"), (10, "open"), (11, "open"), (12, "open"), (13, "open")):
                db.push(filedb.ITEM_STATE, "pr", str(number), {
                    "state": state, "head_sha": pushed,
                    "html_url": f"https://forge.example/pulls/{number}"})
            db.push("skipped", "pr", "2", {"head_branch": "ff-ahead"})
            db.update(filedb.ITEM_STATE, "pr", "5", lambda snapshot: snapshot.update(head_branch="ff-sent"))
            db.push("reviewed", "pr", "1s1", {"llm_at": "2026-07-19T10:00:00+00:00", "expected_head_sha": pushed,
                                              "review": {"classification": "moderate_issues"}})
            db.push("posted", "pr", "1", {"llm_at": "2026-07-18T10:00:00+00:00", "expected_head_sha": pushed,
                                          "review": {"classification": "approve"}})
            db.push("reviewed", "pr", "7s1", {"llm_at": "2026-07-19T10:00:00+00:00", "expected_head_sha": pushed,
                                              "review": {"classification": "major_issues"}})
            db.push("llm", "pr", "10s1", {"expected_head_sha": pushed})
            db.push("queued", "pr", "11", {"expected_head_sha": pushed})
            db.request_sample("pr", "12")
            db.push("reviewed", "pr", "13", {"llm_at": "2026-07-19T10:00:00+00:00", "expected_head_sha": unpushed,
                                             "review": {"classification": "approve"}})
            for number, branch, session in ((1, "pushed", "aaaaaaaa"), (2, "ahead", "bbbbbbbb"),
                                            (4, "gone", "dddddddd"), (5, "sent", "aaaaaaaa"),
                                            (7, "pushed", "mmmmmmmm"), (8, "elsewhere", "mmmmmmmm"),
                                            (9, "rewritten", "mmmmmmmm"), (10, "pushed", "aaaaaaaa"),
                                            (11, "pushed", "aaaaaaaa"), (12, "pushed", "aaaaaaaa"),
                                            (13, "pushed", "aaaaaaaa")):
                (registry / f"{number}~{branch}~{session}-full").write_text(json.dumps(
                    {"pr": number, "branch": branch, "worktree": str(repo), "session": f"{session}-full",
                     "db_root": str(db.root),
                     **({"commit": "30a71c6c" if number == 2 else COMMIT} if number < 4 else {})}))
            (registry / "6~unseen~jjjjjjjj-full").write_text(json.dumps(
                {"pr": 6, "branch": "unseen", "worktree": str(repo), "session": "jjjjjjjj-full",
                 "db_root": None}))
            stamp = "2026-07-19 10:00:00 "
            (registry / "log" / "pr-3.log").write_text("".join(
                f"{stamp}watching pr 3 in {db.root} for session {session}-full, handled {{}}\n"
                for session in ("cccccccc", "eeeeeeee", "ffffffff", "kkkkkkkk", "llllllll"))
                + f"{stamp}pr 3 is merged, done\n")
            (registry / "log" / "pr-1.log").write_text("".join(
                f"{stamp}watching pr 1 in {db.root} for session {session}-full, handled {{}}\n"
                for session in ("eeeeeeee", "gggggggg")) + f"{stamp}pr 1: new posts ['comment x']\n")
            config_dir = Path(tmp) / "claude"
            (config_dir / "jobs").mkdir(parents=True)
            (config_dir / "jobs" / "pins.json").write_text(json.dumps(["cccccccc"]))
            fake_bin = Path(tmp) / "bin"
            fake_bin.mkdir()
            (config_dir / "sessions").mkdir()
            listeners = {}
            for short, pid in RUNNING.items():
                listeners[short] = socket.socket(socket.AF_UNIX)
                self.addCleanup(listeners[short].close)
                listeners[short].bind(str(Path(tmp) / f"{pid}.sock"))
                listeners[short].listen()
                (config_dir / "sessions" / f"{pid}.json").write_text(json.dumps(
                    {"sessionId": f"{short}-full", "messagingSocketPath": str(Path(tmp) / f"{pid}.sock")}))
            (config_dir / "jobs" / "aaaaaaaa").mkdir()
            (config_dir / "jobs" / "aaaaaaaa" / "state.json").write_text(json.dumps({"detail": "fix parked"}))
            listing = json.dumps([{"sessionId": f"{short}-full", "id": short, "name": name,
                                   "pid": RUNNING.get(short),
                                   **({"status": doing} if doing in ("busy", "idle")
                                      else {"status": "idle", "state": doing})}
                                  for short, name, doing in SESSIONS])
            (fake_bin / "claude").write_text(f"#!/bin/sh\ncat <<'EOF'\n{listing}\nEOF\n")
            (fake_bin / "claude").chmod(0o755)

            out = subprocess.run([sys.executable, str(SCRIPT), "--registry", str(registry),
                                  "--config-dir", str(config_dir)],
                                 capture_output=True, text=True, check=True,
                                 env={**os.environ, "PATH": f"{fake_bin}:/usr/bin:/bin"}).stdout
            self.assertEqual([re.split("  +", line.strip()) for line in out.splitlines()], [
                ["Watched PRs"],
                ["PR", "session id", "session state", "PR review state", "watcher code", "push refspec",
                 "worktree", "what the stopped session asks of you"],
                ["#10", "aaaaaaaa", "idle", "review running", "old", "pushed:pushed", str(repo)],
                ["#11", "aaaaaaaa", "idle", "review queued", "old", "pushed:pushed", str(repo)],
                ["#12", "aaaaaaaa", "idle", "review requested", "old", "pushed:pushed", str(repo)],
                ["#13", "aaaaaaaa", "idle", "no review of this head", "old", "pushed:pushed", str(repo)],
                ["#1", "aaaaaaaa", "idle", "session stopped, moderate_issues unfixed", "current",
                 "pushed:pushed", str(repo), "fix parked"],
                ["#2", "bbbbbbbb", "busy", f"push {pushed[:12]}...{unpushed[:12]}", "old 30a71c6c",
                 "ahead:ff-ahead", str(repo)],
                ["#4", "dddddddd", "idle", "local branch missing", "old", "gone:gone", str(repo)],
                ["#5", "aaaaaaaa", "idle", "pushed, not yet seen by fairy", "old", "sent:ff-sent", str(repo)],
                ["#6", "jjjjjjjj", "idle", "waiting for fairy's scan", "old", "unseen", str(repo)],
                ["#7", "mmmmmmmm", "working", "FIX major_issues", "old", "pushed:pushed", str(repo)],
                ["#8", "mmmmmmmm", "working", f"blocked: elsewhere is checked out in {Path(tmp) / 'other'}",
                 "old", "elsewhere:elsewhere", str(repo)],
                ["#9", "mmmmmmmm", "working", f"push {pushed[:12]}...{rewritten[:12]}", "old",
                 "+rewritten:rewritten", str(repo)],
                [""],
                ["Sessions tagged watcher without a running watcher"],
                ["session id", "session state", "watched PRs", "session name"],
                ["gggggggg", "stopped", "#1 open, watcher gone, last log: pr 1: new posts ['comment x']",
                 "dead one (watcher)"],
                ["hhhhhhhh", "idle", "no watcher log mentions this session", "nothing (watcher)"],
                ["kkkkkkkk", "stopped", "#3 merged", "exited (watcher)"],
                [""],
                ["Sessions with a running watcher but not tagged watcher"],
                ["session id", "session state", "watched PR", "session name"],
                ["bbbbbbbb", "busy", "#2", "ahead work"],
                [""],
                ["Sessions of merged PRs"],
                ["session id", "session state", "merged PRs", "session fault", "session name"],
                ["cccccccc", "done", "#3", "pinned", "old thing (merged)"],
                ["kkkkkkkk", "stopped", "#3", "not tagged merged", "exited (watcher)"],
            ])
            renames = {}
            for short, listener in listeners.items():
                with listener.accept()[0] as connection, connection.makefile() as messages:
                    renames[short] = [json.loads(message) for message in messages]
            self.assertEqual(renames, {
                "cccccccc": [{"type": "control", "action": "rename", "name": "old thing (merged)"}],
                "llllllll": [{"type": "control", "action": "rename", "name": "plain work (merged)"}]})

if __name__ == "__main__":
    unittest.main()
