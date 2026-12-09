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

The fallback rules: which account a review stage runs on next.

What belongs here: every rule that picks or refuses an account -- the
allowance an account may use, how long a spent one is held, the hours
it is not used in, when a failed turn is tried again and which fallback
stands in for which failure.
What does NOT belong: running a reviewer, classifying its failure and
persisting an account's log.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import IntEnum
from itertools import takewhile
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Account", "Attempt", "Choice", "Outcome", "PeakHours", "next_account",
           "usable_at"]

_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

class Outcome(IntEnum):
    ALLOWANCE_EXHAUSTED = 1
    CYBER_FLAGGED = 2
    TURN_FAILED = 3
    LOGIN_FAILED = 4


class Attempt(BaseModel):
    """One use of an account, as its log keeps it.

    time:                epoch second it ended
    remaining_allowance: share of the allowance left after it, 0.0 to
                         1.0; None when some is left but not how much
    allowance_resets_at: epoch second the allowance is whole again,
                         None when the provider named none
    error:               the provider's message, "" after a success
    """
    model_config = ConfigDict(frozen=True)

    time: float
    remaining_allowance: float | None = None
    allowance_resets_at: float | None = None
    error: str = ""


class PeakHours(BaseModel):
    """Hours of the week, in UTC, an account is not used in.

    start, end: hours of the day; an end not after the start is on the
                next day
    days:       the weekdays the hours start on, 0 for Monday
    """
    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0, lt=24)
    end: int = Field(ge=0, le=24)
    days: frozenset[int] = frozenset(range(7))

    @classmethod
    def parse(cls, hours_on_days: str) -> PeakHours:
        """``START-END[/DAY-DAY]``, e.g. ``6-10/mon-fri``; raises
        ValueError for anything else."""
        hours, on_days, days = hours_on_days.partition("/")
        start, end = map(int, hours.split("-"))
        first, last = map(_WEEKDAYS.index, (days if on_days else "mon-sun").split("-"))
        return cls(start=start, end=end, days=frozenset(
            (first + offset) % 7 for offset in range((last - first) % 7 + 1)))

    def end_at(self, now: float) -> float:
        """The epoch second the peak hours containing ``now`` end, 0
        outside them."""
        moment = datetime.fromtimestamp(now, timezone.utc)
        for days_ago in (1, 0):
            start = (moment - timedelta(days=days_ago)).replace(
                hour=self.start, minute=0, second=0, microsecond=0)
            end = start + timedelta(hours=(self.end - self.start) % 24 or 24)
            if start.weekday() in self.days and start <= moment < end:
                return end.timestamp()
        return 0


class Account(BaseModel):
    """One way to run a review stage: a reviewer on one login or key.

    fallback:        0 for the stage's own reviewer, n for its n-th
                     fallback; accounts sharing a value run the same
                     reviewer and are listed together, preferred first
    fallback_for:    the outcomes of an earlier reviewer this one
                     stands in for
    turn_attempts:   how many failed turns the reviewer may have
    allowance_limit: share of the allowance the account may use; above 1
                     it is used until the provider refuses
    peak_hours:      when the account is not used, None for never
    log:             its uses by earlier reviews, oldest first
    """
    model_config = ConfigDict(frozen=True)

    name: str
    fallback: int
    fallback_for: frozenset[Outcome] = frozenset()
    turn_attempts: int
    allowance_limit: float = 1.0
    peak_hours: PeakHours | None = None
    log: tuple[Attempt, ...] = ()


class Choice(BaseModel):
    """index: the account to run on next, None when there is none
    held:  the accounts that would have been next had their allowance
           not been held
    """
    model_config = ConfigDict(frozen=True)

    index: int | None
    held: tuple[int, ...] = ()


def usable_at(log: Sequence[Attempt], allowance_limit: float) -> float:
    """The epoch second from which the account of ``log`` may be used
    again, 0 while it is within ``allowance_limit`` and was not refused.

    An account over its limit is held 15 minutes, doubled for every use
    in a row that left it over the limit up to a week, 12 hours when no
    allowance is left, but once past 15 minutes not beyond the reset of
    its allowance: the provider may reset it earlier than it said.
    """
    over_limit = len(list(takewhile(
        lambda attempt: attempt.error or attempt.remaining_allowance is not None
        and 1 - attempt.remaining_allowance >= allowance_limit, reversed(log))))
    if not over_limit:
        return 0
    last = log[-1]
    held_until = last.time + min(15 * 60 * 2 ** (over_limit - 1),
                                 (7 * 24 if last.remaining_allowance else 12) * 3600)
    if last.allowance_resets_at is None or last.allowance_resets_at <= last.time:
        return held_until
    return min(held_until, max(last.allowance_resets_at, last.time + 15 * 60))


def next_account(accounts: Sequence[Account],
                 attempts: Sequence[tuple[int, Outcome]], now: float) -> Choice:
    """Choose the account a review stage runs on next.

    The stage starts on its own reviewer and moves forward only. A
    reviewer runs on the first of its accounts that is within its
    allowance, outside its peak hours and logged in. Once none is left,
    or its turns failed ``turn_attempts`` times, the next reviewer whose
    ``fallback_for`` names the last turn failure stands in --
    Outcome.ALLOWANCE_EXHAUSTED when no turn failed. A cyber flag does
    not wait for the other attempts when such a reviewer is configured.

    accounts: every account of the stage, its own reviewer's first
    attempts: the stage's failed attempts so far, oldest first, each the
              index of its account and its outcome
    """
    failed_turns = [(accounts[index].fallback, outcome) for index, outcome in attempts
                    if outcome not in (Outcome.ALLOWANCE_EXHAUSTED, Outcome.LOGIN_FAILED)]
    current, failure = failed_turns[-1] if failed_turns else (0, Outcome.ALLOWANCE_EXHAUSTED)
    stand_ins = {account.fallback for account in accounts
                 if account.fallback > current and failure in account.fallback_for}
    held = []
    for index, account in enumerate(accounts):
        if account.fallback == current:
            if (sum(fallback == current for fallback, _ in failed_turns) >= account.turn_attempts
                    or failure == Outcome.CYBER_FLAGGED and stand_ins):
                continue
        elif account.fallback not in stand_ins:
            continue
        if (index, Outcome.LOGIN_FAILED) in attempts:
            continue
        if ((index, Outcome.ALLOWANCE_EXHAUSTED) in attempts
                or usable_at(account.log, account.allowance_limit) > now
                or account.peak_hours and account.peak_hours.end_at(now)):
            held.append(index)
        else:
            return Choice(index=index, held=tuple(held))
    return Choice(index=None, held=tuple(held))
