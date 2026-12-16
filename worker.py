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

The LLM worker: claims queued filedb tickets and turns them into
verdicts. The flock held on each claim is its liveness signal (a
dead worker's claims are reaped by the agent). Parallelism composes
both ways: --parallel N
reviews N tickets concurrently in one process, and several worker
processes arbitrate through the same claim protocol. The ticket
carries the full prepared payload, so the worker never talks to the
forge; the wrapper's stage notes land in the claimed ticket via
--workset-file.

Verdict routing: actionable reviews (and skips that still carry label
changes) go to reviewed/ for the operator; plain LLM skips go to
skipped/ carrying the ticket's doubled backoff; errors go to error/.
A review the wrapper held returns to queued/ until its retry_at.

What belongs here: the claim loop, wrapper invocation glue and
verdict routing. What does NOT belong: gates and ticket creation
(agent), file atomicity (filedb), posting (the agent's send pass).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from datetime import datetime, timezone
from pathlib import Path

import db_config
import fairy
import filedb
import halt_marker
import forge_gcli
import issue_fairy
import llm_output_hacks
import workset
from common import (OVERRIDE_EPILOG, add_file_log, add_grouped_help,
                    config_option_groups, grouped_help, iso_to_dt,
                    name_process, options_argv,
                    parse_scoped_overrides, setup_logging,
                    WATCH_FALLBACK_POLL_S, watch_paths)

__all__ = ["main", "review_claim", "drain"]

logger = logging.getLogger(__name__)


def _retry_ts(ticket: dict) -> float:
    """Epoch second the queued ``ticket`` may be claimed, 0 for at once."""
    retry_at = iso_to_dt(ticket.get("retry_at"))
    return retry_at.timestamp() if retry_at else 0.0


def verdict_state(decision: fairy.Decision) -> str:
    if decision.retry_at is not None:
        return "queued"
    if decision.llm_classification == "error":
        return "error"
    if decision.llm_classification == "skip" and not decision.label_changes:
        return "skipped"
    return "reviewed"


def verdict_fields(decision: fairy.Decision, prepared,
                   ns: argparse.Namespace) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    pr = getattr(prepared, "pr", None)
    item = pr or getattr(prepared, "issue", {})
    if decision.llm_classification == "error":
        # the guard makes an operator x on the error row stick
        return {"error": decision.reason, "llm_at": now,
                "expected_updated_at": item.get("updated_at"),
                "retry_at": decision.retry_at.isoformat() if decision.retry_at else None}
    return {
        "error": None,
        "review": {
            "classification": decision.llm_classification,
            "message": decision.llm_message,
            "close": decision.close,
            "label_changes": [
                {"label": c.label, "op": c.op, "reason": c.reason, "post": c.post}
                for c in decision.label_changes
            ],
            "branches": list(decision.branches),
        },
        "discussion": prepared.discussion,
        "reviewer": prepared.reviewer_username,
        "review_requesters": list(prepared.review_requesters),
        "action": decision.action,
        "reason": decision.reason,
        "auto_merge": decision.auto_merge,
        "cancelled_ci_contexts": list(decision.cancelled_ci_contexts),
        "blocked_ci_contexts": list(decision.blocked_ci_contexts),
        "expected_updated_at": item.get("updated_at"),
        "expected_head_sha": fairy.get_pr_head_sha(pr) if pr is not None else None,
        "expected_patch_ids": (fairy.reviewed_patch_ids(ns, pr)
                               if pr is not None and ns.patch_repo is not None
                               else None),
        "last_activity_iso": (decision.last_activity.isoformat()
                              if decision.last_activity else None),
        # what the LLM run saw; the scan's backoff bypass compares
        # against it while last_activity_iso follows the item
        "reviewed_activity_iso": (decision.last_activity.isoformat()
                                  if decision.last_activity else None),
        "llm_at": now,
    }


def review_claim(claim: filedb.Claim, ns: argparse.Namespace) -> str:
    ticket = claim.read()
    if claim.kind == "pr":
        prepared = fairy.prepared_pr_from_dict(ticket["prepared"])
    else:
        prepared = issue_fairy.prepared_issue_from_dict(ticket["prepared"])
    notes = claim.db.get(filedb.NOTE_STATE, claim.kind,
                         str(filedb.forge_number(claim.number)))
    if notes:
        logger.info("%s #%s: the operator's notes join the discussion",
                    claim.kind, claim.number)
    prepared = replace(prepared,
                       discussion=fairy.with_operator_notes(prepared.discussion, notes))
    ns.workset_file_override = str(claim.path)
    ns.halt_file = halt_marker.path(claim.db.root, ns.halt_file)
    try:
        if claim.kind == "pr":
            decision = fairy.safe_apply_llm_review_to_prepared(ns, prepared)
        else:
            try:
                decision = issue_fairy.evaluate_issue(ns, prepared)
            except Exception as exc:
                decision = fairy.Decision(
                    filedb.forge_number(claim.number), ticket.get("title", ""),
                    ticket.get("author", ""),
                    "-", "error", str(exc), None, "error", "")
    finally:
        ns.workset_file_override = None
    ticket = claim.read()  # the wrapper noted stage/triage/drafts meanwhile
    for progress_field in ("stage", "stage_running", "reviewer_progress",
                           "container_hosts"):
        ticket.pop(progress_field, None)
    if halt_marker.reason(ns.halt_file) is not None:
        state = "queued"
    else:
        if ticket.pop("cancel", None):
            state = "cancelled"
        else:
            ticket.update(verdict_fields(decision, prepared, ns))
            state = verdict_state(decision)
        if state != "queued":
            ticket.pop("prepared", None)
    claim.finish(state, ticket)
    # workset.update_json's sidecar lock next to the claimed file
    claim.path.with_suffix(".lock").unlink(missing_ok=True)
    logger.info("%s #%s -> %s (llm %s)", claim.kind, claim.number, state,
                decision.llm_classification)
    return state


def _review_claimed(sides: dict[str, argparse.Namespace],
                    claim: filedb.Claim) -> bool:
    """Review one already-claimed ticket: True reviewed, False routed
    to error/."""
    kind, number = claim.kind, claim.number
    # a shallow copy per review: workset_file_override is per-ticket
    # state and the namespace is shared across drain threads
    ns = argparse.Namespace(**vars(sides[kind]))
    try:
        return review_claim(claim, ns) != "queued"
    except Exception as exc:
        # Aborting back to queued/ would re-claim the same
        # (sorted-first) ticket on every pass and starve the
        # worker; a ticket that cannot even be read belongs in
        # error/ where the agent's retry gate paces it.
        logger.exception("%s #%s: review failed; ticket -> error/",
                         kind, number)
        try:
            ticket = claim.read()
        except Exception:
            ticket = {}
        ticket.pop("prepared", None)
        ticket["error"] = f"worker: {exc}"
        ticket["llm_at"] = datetime.now(timezone.utc).isoformat()
        claim.finish("error", ticket)
        for suffix in (".lock", ".tmp"):  # the wrapper's sidecars
            claim.path.with_suffix(suffix).unlink(missing_ok=True)
        return False


def drain(db: filedb.Db, sides: dict[str, argparse.Namespace],
          parallel: int = 1, wake: Event | None = None,
          watched: bool = False) -> int:
    """Claim and review every queued ticket of the configured kinds, up
    to ``parallel`` at a time; returns the number reviewed. Purely
    event-driven: a finished review and a new queued/ file both set
    ``wake`` (the caller's event, ``watched`` when its queued/ watch is
    live, or an own watch when none is given), so slots refill the
    moment either happens and one slow review never idles the others.
    Without a live watch a WATCH_FALLBACK_POLL_S poll is the fallback.
    A ticket waits for its ``retry_at``.
    The claim protocol arbitrates, so threads and other worker
    processes compose freely; per-provider rate limits stay with
    concurrency.py inside the wrapper."""
    slots = max(1, int(parallel or 1))
    marker = halt_marker.path(db.root, next(iter(sides.values())).halt_file)
    pause_marker = db.root / "queued" / filedb.PAUSE_MARKER
    done = 0
    in_flight: set = set()
    own_watch = None
    if wake is None:
        wake = Event()
        own_watch = watch_paths([db.root / "queued"], wake.set)
        watched = own_watch is not None
    try:
        with ThreadPoolExecutor(max_workers=slots) as pool:
            while True:
                wake.clear()
                for fut in [f for f in in_flight if f.done()]:
                    in_flight.discard(fut)
                    if fut.result():
                        done += 1
                claimed = False
                queued = db.list_state("queued")
                if (halt := halt_marker.reason(marker)) is not None:
                    logger.warning("halted: %s -- %d queued tickets wait",
                                   halt, len(queued))
                    queued = []
                elif pause_marker.exists():
                    logger.info("paused: %d queued tickets wait", len(queued))
                    queued = []
                tickets = {kn: db.get("queued", *kn) or {} for kn in queued}
                for kind, number in sorted(
                        tickets, key=lambda kn: not tickets[kn].get("forced")):
                    if len(in_flight) >= slots:
                        break
                    if kind not in sides:
                        continue
                    if time.time() < _retry_ts(tickets[kind, number]):
                        continue
                    # claiming here (not in the thread) removes the item
                    # from queued/ before the next listing: no window in
                    # which it could be picked twice
                    claim = db.claim("queued", "llm", kind, number)
                    if claim is not None and pause_marker.exists():
                        # the pause began after the listing
                        claim.abort()
                        break
                    if claim is not None:
                        fut = pool.submit(_review_claimed, sides, claim)
                        fut.add_done_callback(lambda _f: wake.set())
                        in_flight.add(fut)
                        claimed = True
                if not in_flight and not claimed:
                    return done
                if in_flight:
                    wake.wait(_wait_s(db, None if watched
                                      else WATCH_FALLBACK_POLL_S))
    finally:
        if own_watch is not None:
            own_watch.stop()


def _wait_s(db: filedb.Db, wait_s: float | None) -> float | None:
    """``wait_s``, None being forever, cut to the next ``retry_at`` of
    ``db``'s queued tickets."""
    now = time.time()
    dues = [_retry_ts(db.get("queued", *kn) or {}) for kn in db.list_state("queued")]
    return min([due - now for due in dues if due > now]
               + [wait_s] * (wait_s is not None), default=None)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        add_help=False,
        description="LLM worker: claim queued filedb tickets and review them.",
        epilog=OVERRIDE_EPILOG,
    )
    add_grouped_help(p, _help)
    p.add_argument("--db-root", type=Path, required=True,
                   help="filedb root; its config.toml, written by "
                        "configurator.py, carries the side options")
    p.add_argument("--parallel", type=int, default=1, metavar="N",
                   help="review up to N tickets concurrently (default: 1; "
                        "running several worker processes composes too)")
    p.add_argument("--loop", type=float, default=0, metavar="SECONDS",
                   help="keep waiting for tickets, rechecking every N seconds; "
                        "new queued/ files wake the worker instantly via "
                        "watchdog (default: drain and exit)")
    return p


def _help() -> str:
    return grouped_help(make_parser(), config_option_groups(
        fairy.make_parser(agent=False), issue_fairy.make_parser(agent=False)))


def main() -> int:
    name_process("fairy-worker")
    args, pr_over, issue_over, sections = parse_scoped_overrides(
        sys.argv[1:], make_parser(),
        fairy.make_parser(agent=False), fairy.make_parser(),
        issue_fairy.make_parser(agent=False), issue_fairy.make_parser())
    pr_opts, issue_opts = db_config.read_side_options(args.db_root)
    sides: dict[str, argparse.Namespace] = {}
    if pr_opts is not None:
        sides["pr"] = fairy.parse_args(
            options_argv({**pr_opts, **pr_over}), agent=False)
    if issue_opts is not None:
        sides["issue"] = issue_fairy.parse_args(
            options_argv({**issue_opts, **issue_over}), agent=False)
    lead = next(iter(sides.values()))
    loggers = (fairy.logger, logger, db_config.logger, workset.logger,
               filedb.logger, forge_gcli.logger, llm_output_hacks.logger)
    setup_logging(loggers[0], max(ns.verbose for ns in sides.values()),
                  *loggers[1:], color=lead.color)
    for log_file in {ns.log_file for ns in sides.values() if ns.log_file}:
        add_file_log(log_file, *loggers)
    fairy.validate_worker_sides(sides.get("pr"), sides.get("issue"))
    db = filedb.Db(args.db_root)
    logger.info("worker for %s/%s, db %s", lead.owner, lead.repo, db.root)
    db_config.log_side_argv(
        options_argv(pr_opts) if pr_opts is not None else None,
        options_argv(issue_opts) if issue_opts is not None else None,
        options_argv(pr_over)
        if pr_opts is not None or "--prs" in sections else [],
        options_argv(issue_over)
        if issue_opts is not None or "--issues" in sections else [])
    wake = Event()
    watched = watch_paths([db.root / "queued"], wake.set) is not None
    while True:
        try:
            drain(db, sides, parallel=args.parallel, wake=wake,
                  watched=watched)
        except Exception:
            # same contract as the agent loop: a transient error must
            # not kill the daemon; one-shot mode fails loudly
            if not args.loop:
                raise
            logger.exception("drain failed; retrying in %gs", args.loop)
        if not args.loop:
            return 0
        wake.wait(_wait_s(db, args.loop if watched
                          else min(args.loop, WATCH_FALLBACK_POLL_S)))
        wake.clear()


if __name__ == "__main__":
    raise SystemExit(main())
