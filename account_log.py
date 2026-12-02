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

The log of an account's uses, shared by every fairy process on the
machine: one file per account under ``~/.fairy/account_log/``.

What belongs here: appending a use to an account's log and reading the
log back.
What does NOT belong: what a log means for the account's next use
(``account_fallback``).
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from pydantic import ValidationError

from account_fallback import Attempt
from common import atomic_write_text, default_cache_path

__all__ = ["read", "record"]

logger = logging.getLogger(__name__)

def _log_of(account: str) -> Path:
    return default_cache_path("account_log") / (
        f"{re.sub(r'[^A-Za-z0-9._-]', '-', account)[:80]}."
        f"{hashlib.sha256(account.encode('utf-8')).hexdigest()[:12]}"
    )


def read(account: str) -> tuple[Attempt, ...]:
    """The logged uses of ``account``, oldest first. A line that is not
    an ``Attempt`` reads as absent."""
    try:
        lines = _log_of(account).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ()
    attempts = []
    for line in lines:
        try:
            attempts.append(Attempt.model_validate_json(line))
        except ValidationError as exc:
            logger.warning("%s: unreadable log line %r: %s", account, line, exc)
    return tuple(attempts)


def record(account: str, attempt: Attempt, *, forget_earlier: bool) -> None:
    """Append ``attempt`` to the log of ``account``, as its only entry
    with ``forget_earlier``."""
    log, line = _log_of(account), attempt.model_dump_json() + "\n"
    if forget_earlier:
        atomic_write_text(log, line)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(line)
    logger.debug("%s: logged in %s: %s", account, log, line.rstrip())
