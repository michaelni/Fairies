#!/usr/bin/env python3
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

Report on the PR watchers and their sessions, a section each, with a
line naming the columns and one aligned line per item, each with the session's id, for ``claude attach``,
and its activity as ``claude agents`` reports it: busy, else its state
(working, blocked, done, stopped, ...), so a branch still being worked
on is not pushed.

Every watched open PR is listed with its status: that it is blocked
because its local branch is checked out in another worktree than the
session's, where the session cannot change it; that its local branch
is missing; the revision range to push, for git range-diff, when the
local tip is neither the PR's head as fairy last saw it nor a
remote-tracking ref of the PR's head branch;
that it is pushed but fairy has not seen it; that fairy's scan has not
seen the PR; or fairy's review of the head, as ok, or when it found
moderate or major issues as FIX while the session works on them and as
session stopped, with the headline of its last report, once it does
not, or when it is not finished as
requested, queued or running. The watcher's code is current when
the watcher started from the commit this tool runs from, else old with
the commit it started from, -dirty when that had uncommitted changes.
The push refspec maps the local branch its watcher watches to the PR's
head branch, + prefixed when the push is not a fast-forward. On a
terminal the lines are colored by status.

The other sections list the sessions tagged watcher without a running
watcher, with what the watcher logs say became of it; the sessions a
running watcher is attached to that are not tagged watcher; and the
sessions whose watched PRs are all merged while the session is pinned
or not tagged merged. Of these, a running session not tagged merged is
renamed: watcher in its tag becomes merged, else (merged) is appended.
A tag is a word in the parentheses of the session name, as in
"fix foo (watcher)" or "fix foo (PR merged)":

    Watched PRs
      PR     session id  session state  PR review state                        watcher code  push refspec  worktree  what the stopped session asks of you
      #1242  9c0d1e2f    done           blocked: co is checked out in /main    current       co:co         /wt/co
      #1234  1a2b3c4d    busy           push 0f9e8d7c6b5a...1a2b3c4d5e6f       current       +foo:ff-foo   /wt/foo
      #1235  2b3c4d5e    busy           FIX moderate_issues                    old 30a71c6c  bar:bar       /wt/bar
      #1240  7a8b9c0d    done           session stopped, major_issues unfixed  current       zed:zed       /wt/zed   fix is on zed-v2, push it
      #1238  5e6f7a8b    done           ok minor_issues_approve                current       quux:quux     /wt/quux
      #1236  3c4d5e6f    done           pushed, not yet seen by fairy          current       baz:baz       /wt/baz
      #1237  4d5e6f7a    done           no review of this head                 current       qux:qux       /wt/qux
      #1241  8b9c0d1e    done           review running                         current       run:run       /wt/run
      #1239  6f7a8b9c    done           waiting for fairy's scan               current       new           /wt/new

    Sessions tagged watcher without a running watcher
      session id  session state  watched PRs                                             session name
      1a2b3c4d    done           #1234 merged                                            fix foo (watcher)
      2b3c4d5e    idle           #1235 open, watcher gone, last log: pr 1235: new posts  fix bar (watcher)
      3c4d5e6f    idle           no watcher log mentions this session                    fix baz (watcher)

    Sessions with a running watcher but not tagged watcher
      session id  session state  watched PR  session name
      1a2b3c4d    idle           #1234       fix foo

    Sessions of merged PRs
      session id  session state  merged PRs  session fault              session name
      1a2b3c4d    stopped        #1234       pinned, not tagged merged  fix foo (watcher)

The sessions are those of ``claude agents --json --all`` in every Claude
Code configuration directory, $CLAUDE_CONFIG_DIR and each ~/.claude*
holding a jobs directory, the pins their jobs/pins.json, the reports
their jobs/<id>/state.json, and which PRs
a session watched comes from the registry's log/pr-<pr>.log files.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import filedb  # noqa: E402
from llm_review_api import ISSUE_CLASSIFICATIONS  # noqa: E402
from watch_pr_review import COMMIT, head_branch, retag, send, tagged, tickets, unfinished_review  # noqa: E402

STATUS_COLORS = {"blocked:": "\033[1;97;41m", "session": "\033[1;97;41m", "FIX": "\033[1;31m",
                 "push": "\033[33m", "local": "\033[33m", "ok": "\033[32m"}

WATCHING = re.compile(r"watching pr (\d+) in (\S+) for session (\S+),")


def tag_merged(config_dir: Path, session: dict) -> str:
    """Rename a running session of ``config_dir`` to carry (merged) in
    place of its watcher tag.

    returns: the session's name afterwards, unchanged when it does not run
    """
    name = session.get("name") or ""
    try:
        peer = json.loads((config_dir / "sessions" / f"{session.get('pid')}.json").read_text())
        if peer["sessionId"] != session["sessionId"]:
            return name
        merged = retag(name, "watcher", "merged")
        send(peer["messagingSocketPath"], {"type": "control", "action": "rename", "name": merged})
    except (OSError, ValueError, KeyError):
        return name
    return merged


def config_dirs() -> list[Path]:
    """The Claude Code configuration directories whose sessions and pins
    the report covers."""
    dirs = {Path(os.environ["CLAUDE_CONFIG_DIR"])} if "CLAUDE_CONFIG_DIR" in os.environ else set()
    return sorted(dirs | {d for d in Path.home().glob(".claude*") if (d / "jobs").is_dir()})


def sessions_of(config_dir: Path) -> list[dict]:
    listing = subprocess.run(["claude", "agents", "--json", "--all"], capture_output=True, text=True,
                             check=True, env={**os.environ, "CLAUDE_CONFIG_DIR": str(config_dir)})
    return json.loads(listing.stdout)


def pins_of(config_dir: Path) -> set[str]:
    try:
        return set(json.loads((config_dir / "jobs" / "pins.json").read_text()))
    except FileNotFoundError:
        return set()


def last_report(config_dir: Path, session: dict) -> str:
    """The headline of the session's last report, empty without one."""
    try:
        return json.loads((config_dir / "jobs" / session["id"] / "state.json").read_text()).get("detail") or ""
    except (OSError, ValueError, KeyError):
        return ""


def snapshot(db_root: str, pr: str) -> dict:
    return filedb.Db(Path(db_root)).get(filedb.ITEM_STATE, "pr", pr) or {}


def watched_prs(registry: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """Per session id, per PR a watcher of the session logged: the db
    root and the last line of that PR's log."""
    history: dict[str, dict[str, tuple[str, str]]] = {}
    for log in sorted((registry / "log").glob("pr-*.log")):
        lines = log.read_text().splitlines()
        for pr, db_root, session in (match.groups() for match in map(WATCHING.search, lines) if match):
            history.setdefault(session, {})[pr] = (db_root, lines[-1][20:])
    return history


def fate(pr: str, db_root: str, last_log: str) -> str:
    """Why no watcher of ``pr`` runs: the PR's state, and the last log
    line when it is still open."""
    state = snapshot(db_root, pr).get("state") or "unknown"
    return f"#{pr} {state}" + (f", watcher gone, last log: {last_log}" if state == "open" else "")


def head_review(db: filedb.Db, number: str, head: str | None) -> dict | None:
    """The newest finished review of the PR at ``head`` among its base
    and sample tickets."""
    base_state = db.find("pr", number)
    tickets = (db.get(state, "pr", token) or {} for state, token in
               ([(base_state, number)] if base_state else []) + db.evaluations("pr", number))
    return max((ticket for ticket in tickets
                if ticket.get("llm_at") and ticket.get("expected_head_sha") == head),
               key=lambda ticket: ticket["llm_at"], default=None)


def section(title: str, columns: tuple[str, ...], rows: list[tuple[str, ...]], color: bool = False) -> str:
    """The rows as a titled block with aligned columns below a line
    naming the ``columns``, empty when there are none. With ``color``,
    a row is painted by the first word of its fourth cell, the status."""
    if not rows:
        return ""
    widths = [max(map(len, cells)) for cells in zip(columns, *rows)]
    lines = [title]
    for row in (columns, *rows):
        line = "  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        paint = STATUS_COLORS.get(row[3].split()[0]) if color else None
        lines.append(f"{paint}{line}\033[0m" if paint else line)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=Path.home() / ".fairy" / "watchers",
                    help="directory listing the running watchers")
    ap.add_argument("--config-dir", type=Path, action="append",
                    help="Claude Code configuration directory to take sessions and pins from, repeatable "
                    "(default: $CLAUDE_CONFIG_DIR and every ~/.claude* with a jobs directory)")
    args = ap.parse_args()
    dirs = args.config_dir or config_dirs()
    running = [json.loads(entry.read_text()) for entry in sorted(args.registry.glob("*~*"))]
    for watcher in running:
        watcher["code"] = "current" if watcher.get("commit") == COMMIT \
            else f"old {watcher.get('commit', '')}".rstrip()
    sessions = [(config_dir, session) for config_dir in dirs for session in sessions_of(config_dir)]
    pins = set().union(*map(pins_of, dirs))
    activity = {session["sessionId"]: "busy" if session.get("status") == "busy"
                else session.get("state") or session.get("status") or "?" for _, session in sessions}
    working = {session["sessionId"] for _, session in sessions
               if session.get("status") == "busy" or session.get("state") in ("working", "blocked")}
    reports = {session["sessionId"]: last_report(config_dir, session) for config_dir, session in sessions}
    watching, unwatched, unnamed, merged = [], [], [], []
    for watcher in running:
        if not watcher["db_root"]:
            watching.append((f"#{watcher['pr']}", watcher["session"][:8],
                             activity.get(watcher["session"], "no session"),
                             "waiting for fairy's scan", watcher["code"], watcher["branch"] or "",
                             watcher["worktree"], ""))
            continue
        pr = snapshot(watcher["db_root"], str(watcher["pr"]))
        branch = watcher["branch"]
        head = head_branch(filedb.Db(Path(watcher["db_root"])), str(watcher["pr"])) or branch
        local = subprocess.run(["git", "-C", watcher["worktree"], "rev-parse", "--verify", "--quiet",
                                "refs/heads/" + branch], capture_output=True, text=True)
        tip = local.stdout.strip()
        force = tip and subprocess.run(["git", "-C", watcher["worktree"], "merge-base", "--is-ancestor",
                                        pr.get("head_sha", "?"), tip], capture_output=True).returncode != 0
        pushed = subprocess.run(["git", "-C", watcher["worktree"], "for-each-ref", "--points-at", tip,
                                 f"refs/remotes/*/{head}"], capture_output=True, text=True).stdout
        checkout = subprocess.run(["git", "-C", watcher["worktree"], "for-each-ref", "--format=%(worktreepath)",
                                   "refs/heads/" + branch], capture_output=True, text=True).stdout.strip()
        db = filedb.Db(Path(watcher["db_root"]))
        review = head_review(db, str(watcher["pr"]), pr.get("head_sha"))
        unfinished = unfinished_review(db, str(watcher["pr"]), tickets(db, str(watcher["pr"])), pr.get("head_sha"))
        verdict = ((review or {}).get("review") or {}).get("classification")
        if pr.get("state") == "open":
            stopped = f"session stopped, {verdict} unfixed"
            status = (
                f"blocked: {branch} is checked out in {checkout}" if checkout not in ("", watcher["worktree"])
                else "local branch missing" if not tip
                else "pushed, not yet seen by fairy" if pushed and tip != pr.get("head_sha")
                else f"push {pr.get('head_sha', '?')[:12]}...{tip[:12]}" if tip != pr.get("head_sha")
                else f"ok {verdict}" if review and verdict not in ISSUE_CLASSIFICATIONS
                else f"FIX {verdict}" if review and watcher["session"] in working
                else stopped if review
                else f"review {unfinished}" if unfinished
                else "no review of this head")
            watching.append((
                f"#{watcher['pr']}", watcher["session"][:8], activity.get(watcher["session"], "no session"),
                status, watcher["code"], f"{'+' if force else ''}{branch}:{head}", watcher["worktree"],
                reports.get(watcher["session"], "") if status == stopped else ""))
    attached = {watcher["session"]: watcher["pr"] for watcher in running}
    history = watched_prs(args.registry)
    for config_dir, session in sessions:
        name, short = session.get("name") or "", session["sessionId"][:8]
        doing = activity[session["sessionId"]]
        prs = history.get(session["sessionId"], {})
        if prs and session["sessionId"] not in attached and all(
                snapshot(db_root, pr).get("state") == "merged" for pr, (db_root, _) in prs.items()):
            if not tagged(name, "merged"):
                name = tag_merged(config_dir, session)
            faults = [fault for fault, found in (("pinned", short in pins),
                                                 ("not tagged merged", not tagged(name, "merged"))) if found]
            if faults:
                merged.append((short, doing, ", ".join(f"#{pr}" for pr in prs), ", ".join(faults), name))
        if tagged(name, "watcher") and session["sessionId"] not in attached:
            unwatched.append((short, doing, "; ".join(fate(pr, *prs[pr]) for pr in prs)
                              or "no watcher log mentions this session", name))
        if not tagged(name, "watcher") and session["sessionId"] in attached:
            unnamed.append((short, doing, f"#{attached[session['sessionId']]}", name))
    print("\n".join(filter(None, (
        section("Watched PRs",
                ("PR", "session id", "session state", "PR review state", "watcher code", "push refspec",
                 "worktree", "what the stopped session asks of you"),
                watching, color=sys.stdout.isatty() and not os.environ.get("NO_COLOR")),
        section("Sessions tagged watcher without a running watcher",
                ("session id", "session state", "watched PRs", "session name"), unwatched),
        section("Sessions with a running watcher but not tagged watcher",
                ("session id", "session state", "watched PR", "session name"), unnamed),
        section("Sessions of merged PRs",
                ("session id", "session state", "merged PRs", "session fault", "session name"), merged)))), end="")


if __name__ == "__main__":
    main()
