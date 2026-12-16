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

The services that do not answer, one file each in the directory
``use`` names, shared by every fairy process using it. Before ``use``
nothing is logged and every attempt may begin.

    if retry_at := service_log.begin_attempt(service):
        ...  # down; the next attempt may begin at retry_at
    ...      # contact the service
    service_log.end_attempt(service, answered)

What belongs here: the outcome of the attempts on a service and when
the next one may begin.
What does NOT belong: contacting a service, and what a caller does
while one is down.
"""

from __future__ import annotations

import fcntl
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel, ValidationError

from common import UNRESPONSIVE_HOST_HOLD_S, atomic_write_text, file_name_of

__all__ = ["begin_attempt", "end_attempt", "next_attempt_at", "retry_delay_s",
           "revision", "use"]

logger = logging.getLogger(__name__)

FIRST_RETRY_S = 15
_directory: Path | None = None


def use(directory: Path) -> None:
    """Keep the log in ``directory`` from now on."""
    global _directory
    _directory = directory


def retry_delay_s(failures: int) -> float:
    """Seconds from the last of ``failures`` failed attempts in a row to
    the next attempt."""
    return min(UNRESPONSIVE_HOST_HOLD_S, FIRST_RETRY_S * 2 ** (failures - 1))


def revision() -> int:
    """A number that differs after every change of the log."""
    try:
        return _directory.stat().st_mtime_ns
    except (AttributeError, FileNotFoundError):
        return 0


class Outage(BaseModel):
    """
    failures:     attempts that failed since the last one that succeeded
    last_attempt: epoch second the last attempt began, or failed
    attempting:   whether the attempt ``begin_attempt`` allowed is out
    """

    service: str
    failures: int
    last_attempt: float
    attempting: bool = False

    def retry_at(self) -> float:
        """Epoch second the next attempt may begin."""
        return self.last_attempt + retry_delay_s(self.failures)


def _read(path: Path) -> Outage | None:
    try:
        return Outage.model_validate_json(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValidationError):
        return None


@contextmanager
def _outage_of(service: str) -> Iterator[tuple[Path, Outage | None]]:
    """The file of ``service`` and what it holds, under the log's lock."""
    _directory.mkdir(parents=True, exist_ok=True)
    with open(_directory / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = _directory / file_name_of(service)
        yield path, _read(path)


def _down(service: str) -> bool:
    return _directory is not None and (_directory / file_name_of(service)).exists()


def begin_attempt(service: str) -> float:
    """0 when the caller may contact ``service`` now; otherwise the
    epoch second the next attempt may begin. Of a service that is down
    one caller per retry time is given 0."""
    if not _down(service):
        return 0
    with _outage_of(service) as (path, outage):
        now = time.time()
        if outage is None or now >= outage.retry_at():
            if outage is not None:
                atomic_write_text(path, outage.model_copy(update={
                    "last_attempt": now, "attempting": True}).model_dump_json())
            return 0
        return outage.retry_at()


def end_attempt(service: str, answered: bool) -> None:
    """Log whether ``service`` answered an attempt."""
    if _directory is None or answered and not _down(service):
        return
    with _outage_of(service) as (path, outage):
        if answered:
            path.unlink(missing_ok=True)
        elif outage is None or outage.attempting:
            outage = Outage(service=service, last_attempt=time.time(),
                            failures=outage.failures + 1 if outage else 1)
            atomic_write_text(path, outage.model_dump_json())
        else:
            return
    logger.warning("%s: %s", service, "answers again" if answered else
                   f"did not answer {outage.failures} time(s) in a row")


def next_attempt_at() -> float | None:
    """The next epoch second at which a service that is down may be
    attempted again; None when there is none."""
    if _directory is None:
        return None
    now = time.time()
    return min((outage.retry_at() for file in _directory.glob("[!.]*")
                if file.suffix != ".tmp" and (outage := _read(file))
                and outage.retry_at() > now), default=None)
