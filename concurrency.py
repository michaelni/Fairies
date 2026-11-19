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

Cross-process concurrency limits, one counting semaphore per provider.

What belongs here: capping how many network calls every fairy process on
the machine has in flight against one provider at a time, and handing out
ids that at most one caller on the machine holds at a time.

What does NOT belong: how many worker processes an operator starts
and any provider-specific knowledge.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import logging
import random
import re
import threading
import time
import uuid
from pathlib import Path
from typing import IO, Callable, Iterable, Iterator, Sequence
from urllib.parse import quote

from common import default_cache_path

__all__ = ["PooledId", "configure", "on_first_slot", "parse_limit", "slot"]

logger = logging.getLogger(__name__)

# A slot is an flock'd file: the kernel releases it when the holder dies, so
# a killed run never leaks capacity (a POSIX named semaphore would).
_RESCAN_DELAY_S = (0.2, 0.7)
_PROVIDER_RE = re.compile(r"[A-Za-z0-9_-]+")

_limits: dict[str, int] = {}
_thread = threading.local()


def parse_limit(value: str) -> tuple[str, int]:
    """argparse ``type`` for one ``provider:count`` pair."""
    provider, sep, count = value.partition(":")
    if not sep or not count.isdigit() or int(count) < 1:
        raise argparse.ArgumentTypeError(
            f"{value!r}: expected provider:count with count >= 1, e.g. codex:2"
        )
    if not _PROVIDER_RE.fullmatch(provider):
        raise argparse.ArgumentTypeError(
            f"{value!r}: provider must match {_PROVIDER_RE.pattern}"
        )
    return provider, int(count)


def configure(limits: Iterable[tuple[str, int]]) -> None:
    _limits.clear()
    _limits.update(limits)
    logger.debug("provider concurrency limits: %s", _limits or "-")


def on_first_slot(callback: Callable[[], None]) -> None:
    """Run ``callback`` in the current thread when it next holds a slot."""
    _thread.on_slot = callback


def _slot_held() -> None:
    callback = getattr(_thread, "on_slot", None)
    if callback is not None:
        del _thread.on_slot
        callback()


def _try_lock(path: Path, mode: str = "a") -> IO[str] | None:
    """The locked ``path`` opened in ``mode``, None while another holder
    has it or when it does not exist."""
    try:
        handle = open(path, mode)
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


class PooledId:
    """Context manager holding an id of ``pool`` that no other thread or
    process holds.

    value:      the id; one that was held before is preferred over a new one
    replace():  give the id up for good and hold a new one, returns it
    """

    def __init__(self, pool: str) -> None:
        self._prefix = f"{quote(pool, safe='')}.id."

    def __enter__(self) -> PooledId:
        self._lock_dir = default_cache_path("locks")
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        self._hold(sorted(self._lock_dir.glob(f"{self._prefix}*")))
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._handle.close()

    def _hold(self, held_before: Sequence[Path]) -> None:
        while True:
            for path, mode in (*((path, "r") for path in held_before),
                               (self._lock_dir / (self._prefix + uuid.uuid4().hex), "a")):
                handle = _try_lock(path, mode)
                if handle is not None:
                    self._handle, self._path = handle, path
                    self.value = path.name.rpartition(".")[2]
                    logger.debug("holding %s", path.name)
                    return

    def replace(self) -> str:
        logger.warning("giving up %s", self._path.name)
        self._path.unlink(missing_ok=True)
        self._handle.close()
        self._hold(())
        return self.value


@contextmanager
def slot(provider: str) -> Iterator[None]:
    """Hold one of ``provider``'s slots for the duration of the block.

    Uncapped providers pass straight through. Waiting is unbounded; the
    caller's own timeout (``--llm-timeout``) bounds the whole review.
    Processes that disagree on the count open different numbers of slot
    files, so the effective cap is the largest count in play.
    """
    limit = _limits.get(provider)
    if limit is None:
        _slot_held()
        yield
        return

    lock_dir = default_cache_path("locks")
    lock_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    waited = False
    while True:
        for index in range(limit):
            handle = _try_lock(lock_dir / f"{provider}.slot.{index}")
            if handle is None:
                continue
            (logger.info if waited else logger.debug)(
                "%s slot %d/%d acquired after %.1fs",
                provider, index, limit, time.monotonic() - started,
            )
            _slot_held()
            try:
                yield
            finally:
                handle.close()
                logger.debug("%s slot %d released", provider, index)
            return
        if not waited:
            logger.info("%s: all %d slots busy, waiting", provider, limit)
        waited = True
        time.sleep(random.uniform(*_RESCAN_DELAY_S))
