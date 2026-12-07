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

Fits the strings of a JSON value into a byte budget.

What belongs here: measuring and cutting strings.
What does NOT belong: choosing the budget or the strings to cut.
"""

from __future__ import annotations

from common import JsonValue

__all__ = ["CUT_MARK", "cut_around", "fit_strings", "string_bytes"]

CUT_MARK = " [... cut to fit the prompt ...] "


def string_bytes(value: JsonValue) -> int:
    """UTF-8 bytes of the strings in ``value``, dict keys excluded."""
    match value:
        case str():
            return len(value.encode(errors="replace"))
        case dict():
            return string_bytes(list(value.values()))
        case list():
            return sum(map(string_bytes, value))
    return 0


def cut_around(text: str, middle: int, max_bytes: int) -> str:
    """``text`` cut to ``max_bytes`` UTF-8 bytes around its character
    ``middle``, with ``CUT_MARK`` where an end was cut off, or nothing
    when even the marks do not fit."""
    raw = text.encode(errors="replace")
    if len(raw) <= max_bytes:
        return text
    kept = max_bytes - 2 * len(CUT_MARK)
    if kept < 0:
        return ""
    start = len(text[:middle].encode(errors="replace")) - kept // 2
    start = max(0, min(start, len(raw) - kept))
    return (CUT_MARK * (start > 0) + raw[start:start + kept].decode(errors="ignore")
            + CUT_MARK * (start + kept < len(raw)))


def fit_strings(value: JsonValue, max_bytes: int) -> JsonValue:
    """``value`` with its strings cut to ``max_bytes`` UTF-8 bytes in total.

    The members of a list or dict share the budget equally; what a
    member does not need goes to the larger ones. A cut string keeps
    its head and tail around ``CUT_MARK``, or nothing when even the
    mark does not fit.
    """
    match value:
        case str():
            raw = value.encode(errors="replace")
            if len(raw) <= max_bytes:
                return value
            kept = max_bytes - len(CUT_MARK)
            if kept < 0:
                return ""
            return (raw[:kept - kept // 2].decode(errors="ignore") + CUT_MARK
                    + raw[len(raw) - kept // 2:].decode(errors="ignore"))
        case dict():
            return dict(zip(value, fit_strings(list(value.values()), max_bytes)))
        case list():
            fitted = list(value)
            smallest_first = sorted(range(len(value)),
                                    key=lambda i: string_bytes(value[i]))
            for members_left, i in zip(range(len(value), 0, -1), smallest_first):
                fitted[i] = fit_strings(value[i], max_bytes // members_left)
                max_bytes -= string_bytes(fitted[i])
            return fitted
    return value
