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

The file database: one JSON ticket per PR/issue, state = directory name.

A ticket's state is encoded ONLY by the directory it sits in (English
words, ``mv`` is a state change); the JSON content never carries the
state. Everything below assumes one filesystem for the whole root,
whose renames and unlinks are atomic, whose completed operations are
visible to every other reader at once, and whose locks are honoured
by every participant.

Guarantees:

  a ticket file  A reader sees the whole previous ticket or the whole
                 new one, never a mixture. One it cannot read at all
                 is a crash or a hand edit, and reads as absent.
  a transition   Not atomic. A reader can observe the item in both
                 the old and the new state -- and when the new state
                 is earlier in the pipeline, in neither.
  one item       Every operation on the same ticket serialises,
                 across threads and processes alike.
  across items   Nothing serialises: no listing or count is a
                 consistent snapshot of the db.
  readers        Never block, are never blocked, need no lock.

A caller needs no mutex of its own, but get() then push() is a lost
update: read-modify-write goes through claim/finish, or replace(...,
expect=<state>), which refuses when the item moved under it.

Waiting: try_move/try_pop refuse instead of waiting while a review
holds the item; push waits at most for another write, never for a
review; claim holds the item until finish/abort or the holder's death.

After a crash: a completed transition can be lost -- the ticket
reverts to its previous state -- but a ticket is never torn. An
interrupted transition leaves the item in two states, which find()
resolves by pipeline order; that is the newer file only for a forward
transition, so an interrupted backward transition reverts and its
caller decides again. ``reap(state, None)`` deletes the shadowed
file, and the agent sweeps every state with it after a scan -- except
requests/, a command channel that coexists with any state by design.

items/ holds one snapshot of the forge item itself per ticket -- its
fields and its discussion, written by the agent's scan alone. It is
an ordinary state to the API, but outside the pipeline: no
find()/reap() precedence and no pruning. A snapshot stops updating
when its item leaves the open listing; nothing deletes one.

notes/ holds the operator's notes on a forge item: discussion entries
the forge never sees, handed to the LLM with every evaluation of the
item. Outside the pipeline like items/, written by the operator alone.

A document outside every state, such as the agent's scan stamps,
lives as a JSON file in the root (read/write).

superseded/ holds the verdict a rerun request displaced, so an operator
can get it back. Outside the pipeline like items/, written by the
operator alone, pruned with the settled states.

Which operation:

    claim/finish  work that spans a whole review
    replace       a decision that is stale as soon as the item moves
    try_move      a transition that must refuse, not wait, while a
                  review holds the item; try_pop consumes the file
    request       an operator command; lock-free, so a claimed item
                  can still be sent one
    push          a plain write, the only one that blocks -- for the
                  length of the write, never a review
    update        a read-modify-write outside the pipeline (items/,
                  notes/), blocking like push: a review holding the
                  item is no reason to refuse a note

What belongs here: the per-repo directory layout, atomic push/get/update/
replace/try_move/try_pop, the worker claim protocol (lock -> rename ->
work -> finish), reaping dead workers' claims, and retention pruning.

What does NOT belong: ticket schemas and validation (workset), gates,
forge access, review logic, any policy about which state an item
should be in next (fairy), and per-key duplicated functionality --
; it never gets parallel functions of its own.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

__all__ = ["Db", "Claim", "STATES", "KINDS", "ITEM_STATE", "NOTE_STATE",
           "SUPERSEDED_STATE", "PAUSE_MARKER",
           "TicketId",
           "forge_number", "is_base", "logger"]

logger = logging.getLogger(__name__)

# Pipeline order doubles as crash-remnant precedence: an item present in
# two directories is a remnant in the earlier one.
STATES = ("requests", "queued", "llm", "reviewed", "outgoing",
          "ci-blocked", "merge-ready", "awaiting-approver",
          "posted", "skipped", "cancelled", "error")
KINDS = ("pr", "issue")
ITEM_STATE = "items"
NOTE_STATE = "notes"
SUPERSEDED_STATE = "superseded"
# a file in queued/: while it exists, workers start no reviews;
# their queued/ watch sees it come and go
PAUSE_MARKER = "paused"
_TMP = "tmp"
_LOCKS = "locks"
# Ticket identity: the forge number, optionally refined by a sample
# and/or review dimension -- "12345", "12345s2", "12345s1r2". Suffixed
# tickets are operator/tooling-created evaluations of the same forge
# item; only the base ticket takes part in scanning, gating and
# posting by default.
_TOKEN_RE = re.compile(r"(\d+)(?:s(\d+))?(?:r\d+)?")
TicketId = str


def _token(number: TicketId) -> str:
    if not _TOKEN_RE.fullmatch(number):
        raise ValueError(f"invalid ticket token {number!r}")
    return number


def forge_number(number: TicketId) -> int:
    """The forge item number behind any ticket token."""
    return int(_TOKEN_RE.fullmatch(_token(number)).group(1))


def is_base(number: TicketId) -> bool:
    """True for the plain per-item ticket (no sample/review suffix)."""
    return number.isdigit()


def sample_index(number: TicketId) -> int:
    """The sN ordinal of a sample token; 0 for the base ticket."""
    return int(_TOKEN_RE.fullmatch(_token(number)).group(2) or 0)


def _name(kind: str, number: TicketId) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    return f"{kind}-{_token(number)}.json"


class Claim:
    """A worker's exclusive hold on one ticket (see ``Db.claim``).

    The sidecar flock is held from before the claim rename until
    ``finish``/``abort``/process death; a dead worker's claim is
    recognizable by its acquirable lock and reaped back to the source
    state."""

    def __init__(self, db: "Db", fd: int, kind: str, number: TicketId,
                 src_state: str, path: Path) -> None:
        self.db = db
        self._fd = fd
        self.kind = kind
        self.number = number
        self.src_state = src_state
        self.path = path  # the claimed file, owned by this claim holder

    def read(self) -> dict:
        """The claimed ticket. Raises when it is unreadable: the holder
        owns the file, so a torn one is corruption, not a race."""
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write(self, data: dict) -> None:
        """Update the claimed file in place (atomic replace, same dir)."""
        self.db.write(self.path, data)

    def finish(self, dst_state: str, data: dict) -> Path:
        """Write ``data`` into ``dst_state``, drop the claimed file and
        release the lease, as one transition."""
        with self.db.lock(self.kind, self.number):
            dst = self.db._write_state(dst_state, self.kind, self.number, data)
            if dst != self.path:  # a same-state finish is an in-place update
                self.path.unlink(missing_ok=True)
            self._release()
        return dst

    def abort(self) -> None:
        """Return the ticket to its source state (clean shutdown); an
        in-place claim just releases -- no rename, no watcher event."""
        target = self.db.path(self.src_state, self.kind, self.number)
        with self.db.lock(self.kind, self.number):
            if target != self.path:
                os.replace(self.path, target)
            self._release()

    def _release(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


class Db:
    """File database rooted at one repository directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for d in (*STATES, ITEM_STATE, NOTE_STATE, SUPERSEDED_STATE, _TMP,
                  _LOCKS):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def path(self, state: str, kind: str, number: TicketId) -> Path:
        """Where the item's ticket lives while in ``state``; the file
        need not exist. ValueError for an unknown state, kind or
        token."""
        if state not in (*STATES, ITEM_STATE, NOTE_STATE, SUPERSEDED_STATE):
            raise ValueError(f"unknown state {state!r}")
        return self.root / state / _name(kind, number)

    def read(self, path: Path) -> dict | None:
        """The decoded JSON document at ``path``; ``path`` need not exist.

        None when the file is absent, unreadable or not valid JSON:
        none of those raise, and everything but absence is logged.
        Callers take None as no-prior-data."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.error("unreadable %s: %s", path, exc)
            return None

    def write(self, dst: Path, data: dict) -> Path:
        """Atomically write ``data`` as JSON to ``dst`` under the root."""
        fd, tmp = tempfile.mkstemp(dir=self.root / _TMP, suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
                f.write("\n")
                f.flush()
                # fsync before the rename: without it a power loss can
                # leave a truncated ticket under the final name
                os.fsync(f.fileno())
            os.replace(tmp, dst)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return dst

    def _write_state(self, state: str, kind: str, number: TicketId, data: dict) -> Path:
        dst = self.path(state, kind, number)
        stripped = {k: v for k, v in data.items() if k != "state_changed_at"}
        current = self.read(dst)
        if current is not None and stripped == {
                k: v for k, v in current.items() if k != "state_changed_at"}:
            # identical content: no write -- no fsync churn, no dir-mtime
            # bump (viewers key cheap polls on it), and state_changed_at
            # keeps meaning "when did this actually change"
            return dst
        return self.write(dst, {**stripped, "state_changed_at":
                                datetime.now(timezone.utc).isoformat()})

    @contextmanager
    def lock(self, kind: str, number: TicketId):
        """Exclusive per-item transition lock, blocking and held for
        microseconds: every state transition and every acquisition,
        release or probe of the review lease happens under it, so a
        watcher woken by a half-done transition waits it out instead of
        finding the lease taken for that moment."""
        fd = self._lock_fd(kind, number, block=True)
        try:
            yield
        finally:
            os.close(fd)

    def _lock_path(self, kind: str, number: TicketId, suffix: str = "lock") -> Path:
        return self.root / _LOCKS / f"{kind}-{_token(number)}.{suffix}"

    def _lock_fd(self, kind: str, number: TicketId, *, block: bool,
                 suffix: str = "lock") -> int:
        path = self._lock_path(kind, number, suffix)
        while True:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
            except OSError:
                os.close(fd)
                raise
            # a lock file can vanish under us (hand cleanup): a flock
            # acquired on an inode that no longer is the file at
            # ``path`` excludes nobody -- retry on the current file.
            try:
                if os.fstat(fd).st_ino == os.stat(path).st_ino:
                    return fd
            except FileNotFoundError:
                pass
            os.close(fd)

    # ---- basic operations (all atomic; readers lock-free) ----

    def push(self, state: str, kind: str, number: TicketId, data: dict) -> Path:
        """Write ``data`` as the item's ticket in ``state`` and return
        its path; a copy of the item in any other state is left where
        it is. Content equal to what is already there is not written,
        so the ticket keeps its state_changed_at and its mtime."""
        with self.lock(kind, number):
            return self._write_state(state, kind, number, data)

    def update(self, state: str, kind: str, number: TicketId,
               mutate: Callable[[dict], None]) -> dict:
        """Read-modify-write the item's ticket in ``state`` under the
        transition lock and return it; ``mutate`` gets {} when there is
        none yet. Waits like push: for another write, never a review."""
        with self.lock(kind, number):
            data = self.read(self.path(state, kind, number)) or {}
            mutate(data)
            self._write_state(state, kind, number, data)
            return data

    def get(self, state: str, kind: str, number: TicketId) -> dict | None:
        """The item's ticket in ``state``; None when it is not there or
        cannot be read."""
        return self.read(self.path(state, kind, number))

    def replace(self, state: str, kind: str, number: TicketId, data: dict,
                *, expect: str | None) -> bool:
        """Put the item into ``state`` wherever it currently is: dst is
        written FIRST, then the old file dropped, so a crash leaves a
        remnant for the precedence rule, never a lost ticket. Non-
        blocking, and refused (False) when the item is leased or no
        longer in ``expect`` -- any move under the caller's feet (a
        worker claim, an operator y/s/x) invalidates the decision."""
        with self.lock(kind, number):
            if self._leased(kind, number) or self.find(kind, number) != expect:
                return False
            self._write_state(state, kind, number, data)
            if expect is not None and expect != state:
                self.path(expect, kind, number).unlink(missing_ok=True)
            return True

    def try_pop(self, state: str, kind: str, number: TicketId) -> dict | None:
        """Non-blocking ``pop``: None when absent or leased (a worker
        holds the item's lease for its whole review; blocking callers
        would stall that long). requests/ is exempt like its writer:
        a request must be consumable WHILE the review it caused runs,
        or it re-forces the item every pass and destroys each fresh
        verdict (production: pr #23914 in an endless re-review loop)."""
        with self.lock(kind, number):
            if state != "requests" and self._leased(kind, number):
                return None
            path = self.path(state, kind, number)
            data = self.read(path)
            # a torn command file carries no recoverable intent:
            # consuming it beats wedging every pass on it
            path.unlink(missing_ok=True)
            return data

    def try_move(self, src_state: str, dst_state: str, kind: str, number: TicketId,
                 mutate=None) -> bool:
        """Non-blocking ``move`` for interactive callers: False when the
        item is absent from ``src_state`` or leased (a worker owns it --
        blocking would stall the caller for the whole review).
        ``dst_state == src_state`` updates the content in place."""
        with self.lock(kind, number):
            src = self.path(src_state, kind, number)
            data = None if self._leased(kind, number) else self.read(src)
            if data is None:
                return False
            if mutate is not None:
                mutate(data)
            if self._write_state(dst_state, kind, number, data) != src:
                src.unlink()
            return True

    def request(self, kind: str, number: TicketId, data: dict) -> Path:
        """Create an operator request. Deliberately lock-free: the
        per-item lock is held for the whole review while the item is
        claimed, and a request against a busy item must not block the
        operator (the write itself is atomic)."""
        return self._write_state("requests", kind, number, data)

    def request_sample(self, kind: str, number: TicketId) -> TicketId | None:
        """Request one more evaluation of ``number``'s forge item in its
        next free sample slot: the new token, or None when s1 to s9 are
        all taken."""
        slot = max((sample_index(token) for _, token in self.evaluations(kind, number)), default=0) + 1
        if slot > 9:
            return None
        token = f"{forge_number(number)}s{slot}"
        self.request(kind, token, {"action": "rerun"})
        return token

    def list_state(self, state: str) -> list[tuple[str, TicketId]]:
        """Every ticket in ``state`` as (kind, token), ordered by kind
        then forge number."""
        out = [(kind, num) for kind, num, _ in self.list_state_stat(state)]
        return sorted(out, key=lambda kn: (kn[0], forge_number(kn[1]), kn[1]))

    def list_state_stat(self, state: str) -> list[tuple[str, TicketId, float]]:
        """Every ticket in ``state`` as (kind, token, file mtime),
        unsorted, from one scandir pass -- per-entry stats come with
        the directory scan, so a viewer diffing a 100k-file state dir
        pays one pass, not one stat call per ticket."""
        out = []
        try:
            entries = os.scandir(self.root / state)
        except OSError:
            return out
        with entries:
            for entry in entries:
                if not entry.name.endswith(".json"):
                    continue
                kind, _, num = entry.name[:-len(".json")].partition("-")
                if kind in KINDS and _TOKEN_RE.fullmatch(num):
                    try:
                        out.append((kind, num, entry.stat().st_mtime))
                    except OSError:
                        continue  # racing an unlink/rename
        return out

    def evaluations(self, kind: str, number: TicketId) -> list[tuple[str, TicketId]]:
        """The suffixed evaluation tickets of ``number``'s forge item as
        (state, token), whatever state each is in."""
        item = forge_number(number)
        return [(state, token) for state in STATES
                for k, token in self.list_state(state)
                if k == kind and not is_base(token) and forge_number(token) == item]

    def find(self, kind: str, number: TicketId) -> str | None:
        """The item's state; with crash remnants, the latest one."""
        found = None
        for state in STATES:
            if self.path(state, kind, number).exists():
                found = state
        return found

    # ---- worker claim protocol ----

    def claim(self, src_state: str, dst_state: str, kind: str,
              number: TicketId) -> Claim | None:
        """Take the item's review lease and move it into ``dst_state``,
        under the transition lock; None when the item is not in
        ``src_state`` or a live holder has the lease. The ``.claim``
        flock held across the review is the holder's liveness signal;
        it is a namespace of its own so the micro-duration ``.lock``
        transitions (push/pop/move/prune) never block for a review's
        length."""
        src = self.path(src_state, kind, number)
        dst = self.path(dst_state, kind, number)
        with self.lock(kind, number):
            if not src.exists():
                return None
            try:
                fd = self._lock_fd(kind, number, block=False, suffix="claim")
            except OSError:
                return None
            if src != dst:
                # an in-place claim must not rename: the no-op rename still
                # fires a watcher event, and an agent watching the dir would
                # wake itself in a loop
                os.rename(src, dst)
        return Claim(self, fd, kind, number, src_state, dst)

    def _leased(self, kind: str, number: TicketId) -> bool:
        """True while a live holder has the item's review lease; call
        under the transition lock."""
        try:
            fd = self._lock_fd(kind, number, block=False, suffix="claim")
        except OSError:
            return True
        os.close(fd)
        return False

    def reap(self, state: str = "llm",
             to_state: str | None = "queued") -> list[tuple[str, TicketId]]:
        """Recover items whose claim holder died: acquirable lock + file
        still in ``state``. A remnant whose item also exists in a later
        state is deleted instead of re-queued; ``to_state=None`` only
        deletes remnants (for states like reviewed/ where a lone file
        is simply valid)."""
        recovered = []
        for kind, number in self.list_state(state):
            path = self.path(state, kind, number)
            with self.lock(kind, number):
                try:
                    fd = self._lock_fd(kind, number, block=False,
                                       suffix="claim")
                except OSError:
                    continue  # live claim
                try:
                    later = [s for s in STATES[STATES.index(state) + 1:]
                             if self.path(s, kind, number).exists()]
                    if later:
                        path.unlink(missing_ok=True)
                        logger.info("reaped crash remnant %s/%s-%s (item is in %s)",
                                    state, kind, number, later[-1])
                    elif to_state is not None and path.exists():
                        os.rename(path, self.path(to_state, kind, number))
                        recovered.append((kind, number))
                finally:
                    os.close(fd)
                # a dead worker also leaves the wrapper's sidecar lock
                # and tmp next to the claimed file
                for suffix in (".lock", ".tmp"):
                    path.with_suffix(suffix).unlink(missing_ok=True)
        return recovered

    def prune(self, state: str, before: datetime,
              keep: set[tuple[str, TicketId]] = frozenset(),
              key=None, kinds=None) -> int:
        """Delete ``state`` items whose last transition predates
        ``before``, except those whose ``key((kind, number))`` (default:
        identity) is in ``keep`` (e.g. still-open items whose archived
        verdict is backoff memory)."""
        removed = 0
        for kind, number in self.list_state(state):
            if kinds is not None and kind not in kinds:
                continue  # another agent's kind: its open-set, its call
            if (key((kind, number)) if key else (kind, number)) in keep:
                continue
            data = self.get(state, kind, number)
            if data is None:
                continue
            changed = data.get("state_changed_at")
            try:
                when = datetime.fromisoformat(changed)
            except (TypeError, ValueError):
                continue
            if when.tzinfo is None:
                # hand-edited naive timestamp: comparing it with the
                # aware cutoff would TypeError and kill the pass
                when = when.replace(tzinfo=timezone.utc)
            if when < before:
                with self.lock(kind, number):
                    self.path(state, kind, number).unlink(missing_ok=True)
                    removed += 1
                    logger.info("pruned %s/%s-%s (settled since %s)",
                                state, kind, number, changed)
        return removed
