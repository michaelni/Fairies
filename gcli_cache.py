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

Unified pickle cache for forgejo / gitea / github PR + issue data.
Used by fairy.py and forgejo_export.py.

Each entry is keyed on the server's ``updated_at``. Forges bump it on
every additive change (push, comment, review, label). Edits and
deletes of existing items do NOT bump ``updated_at`` on any supported
forge, so the edit-prone fields (``issue_comments``,
``reviews``, ``review_comments`` and ``timeline``, which carries the
edited text of a review) additionally age out via ``max_age``. Reactions bump nothing either and cost one request per
comment, so they are kept by comment id and age out on their own
``reactions_max_age``. The stable-fetch loop in
:func:`get` brackets the field fetches between two ``updated_at``
reads and retries on advance, so what we store is internally
consistent with the stamped timestamp. The ``green_ci`` an entry's
user keeps on it lasts until ``updated_at`` moves.
"""
from __future__ import annotations

import argparse
import logging
import pickle
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import NamedTuple, TypedDict

from common import atomic_write_pickle, default_cache_path, iso_to_dt
import forge_gcli

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 7
MAX_REFETCH_ATTEMPTS = 3
EDIT_PRONE = frozenset({"issue_comments", "reviews", "review_comments", "timeline"})
# The comment fields and the scope ``forge_gcli.attach_reactions`` takes
# for their reactions; the item's own are the ``reactions`` field.
_COMMENT_SCOPES = {"issue_comments": "issues", "review_comments": "pulls"}


def _list_pr_files_or_empty_on_500(args, owner, repo, n):
    """Workaround for a forge API bug.

    ``GET /repos/.../pulls/{n}/files`` returns HTTP 500 (HTML error
    page, no JSON body) for PRs whose source fork was deleted -- the
    PR object then has ``head.repo=None`` and ``head.ref`` is the
    synthetic ``refs/pull/{n}/head``. The web UI still renders the
    file list for the same PRs, so the forge can compute the diff;
    only the API handler is broken. First observed on forgejo 15.0.2
    (~gitea 1.22.0); expected to persist across releases until
    upstream patches it. We lose the per-file metadata for those PRs
    (``forgejo_export`` then renders "_No file list found._") but
    keep the rest of the entry -- otherwise ``get``'s atomic-or-raise
    contract would discard timeline/commits/reviews too and re-fetch
    them every run.
    """
    try:
        return forge_gcli.list_pr_files(args, owner, repo, n)
    except RuntimeError as exc:
        if "code 500" not in str(exc):
            raise
        logger.warning(
            "gcli_cache: %s/%s pulls #%d /files returned 500; treating as "
            "empty (forge bug; see _list_pr_files_or_empty_on_500)",
            owner, repo, n,
        )
        return ()


# (kind, field_name) -> forge_gcli list function. ``kind`` is the URL
# segment, "pulls" or "issues". Membership is the valid-field check.
# ``review_comments`` is handled specially in ``_fetch_field`` because
# it consumes the freshly-fetched ``reviews`` list. ``list_issue_comments``
# is bound to its kind here -- GitLab needs distinct endpoints for
# PR vs Issue comments (forgejo/gitea/github share one), and even on
# the shared backends the kind shows up in the debug log line.
FETCH: dict[tuple[str, str], Callable] = {
    ("pulls",  "timeline"):        forge_gcli.list_issue_timeline,
    ("pulls",  "issue_comments"):  partial(forge_gcli.list_issue_comments, kind=forge_gcli.KIND_PR),
    ("pulls",  "reviews"):         forge_gcli.list_pr_reviews,
    ("pulls",  "review_comments"): forge_gcli.list_pr_review_comments,
    ("pulls",  "reactions"):       forge_gcli.list_item_reactions,
    ("pulls",  "commits"):         forge_gcli.list_pr_commits,
    ("pulls",  "files"):           _list_pr_files_or_empty_on_500,
    ("issues", "timeline"):        forge_gcli.list_issue_timeline,
    ("issues", "issue_comments"):  partial(forge_gcli.list_issue_comments, kind=forge_gcli.KIND_ISSUE),
    ("issues", "reactions"):       forge_gcli.list_item_reactions,
}
_FETCH_ORDER = ("timeline", "issue_comments", "reviews", "review_comments",
                "reactions", "commits", "files")


class EntryKey(NamedTuple):
    """Identifies one cached PR or issue.

    ``forge_type`` and ``account`` are part of the key because gcli's
    ``-t``/``-a`` decide which forge instance an ``owner/repo`` pair
    resolves on -- two forges can serve the same name, and their
    payloads must not share a cache slot. ``workset.repo_dir`` keys its
    directories on the same pair.
    """
    forge_type: str
    account: str
    kind: str         # "pulls" or "issues"
    owner: str
    repo: str
    number: int


def _forge_ident(args: argparse.Namespace) -> tuple[str, str]:
    return (args.forge_type or "").lower(), args.gcli_account or ""


def entry_key(args: argparse.Namespace, kind: str, owner: str, repo: str,
              number: int) -> EntryKey:
    return EntryKey(*_forge_ident(args), kind, owner, repo, number)


def side_cache_path(args: argparse.Namespace, kind: str) -> Path:
    """Default cache pickle for the (forge, account, owner, repo, kind)
    side ``args`` describes: the same identity fields as :class:`EntryKey`,
    so sides that must not share a cache slot get distinct files and
    concurrent sides never clobber each other's whole-file saves.

    The account is an unvalidated free string from the operator's gcli
    config; it is cleaned to filename-safe characters. Owner and repo
    are forge-validated, the surviving forge types are plain words.

    Not the forge URL: only gcli's config knows that (+46 lines to
    resolve, see branch ``url-cache-path``)."""
    forge_type, account = _forge_ident(args)
    account = re.sub(r"[^A-Za-z0-9._-]", "-", account)
    return default_cache_path(
        f"{forge_type}_{account}_{args.owner}_{args.repo}_{kind}.pkl")


class GreenCi(TypedDict):
    """The CI rows of ``head``, every context of which passed."""
    head: str
    expires: datetime
    rows: list[dict]


@dataclass
class Entry:
    updated_at: datetime
    fetched_at: datetime
    comments_fetched_at: datetime | None      # TTL anchor for EDIT_PRONE
    fields: dict[str, tuple[dict, ...]] = field(default_factory=dict)
    reactions_fetched_at: datetime | None = None   # last full reactions sweep
    green_ci: GreenCi | None = None


@dataclass
class Cache:
    version: int = SCHEMA_VERSION
    entries: dict[EntryKey, Entry] = field(default_factory=dict)


def load_cache(path: Path) -> Cache:
    try:
        obj = pickle.loads(path.read_bytes())
    except FileNotFoundError:
        return Cache()
    except Exception as exc:
        logger.warning("gcli_cache load %s: %s; empty cache", path, exc)
        return Cache()
    if isinstance(obj, Cache) and obj.version == SCHEMA_VERSION:
        logger.debug("gcli_cache load %s: %d entries, dropped %d timelines without review ids",
                     path, len(obj.entries), _drop_timelines_without_review_ids(obj))
        return obj
    logger.info("gcli_cache load %s: wrong shape/version; empty cache", path)
    return Cache()


def _drop_timelines_without_review_ids(cache: Cache) -> int:
    stale = [entry for entry in cache.entries.values()
             if any(event.get("type") == forge_gcli.REVIEW_EVENT and "review_id" not in event
                    for event in entry.fields.get("timeline", ()))]
    for entry in stale:
        del entry.fields["timeline"]
    return len(stale)


def save_cache(path: Path, cache: Cache) -> None:
    atomic_write_pickle(path, cache)
    logger.debug("gcli_cache save %s: %d entries", path, len(cache.entries))


def forget_item(args, cache: Cache, kind: str, number: int) -> None:
    """Drop the item's entry after posting to it and persist that at
    once. The forge's item and comment endpoints are eventually
    consistent: for a while the item's updated_at matches the cached
    one while the comment list still lacks the post, and the
    freshness check keys on updated_at, so the stale list would be
    served until the next unrelated change."""
    cache.entries.pop(entry_key(args, kind, args.owner, args.repo, number), None)
    try:
        save_cache(args.cache, cache)
    except Exception as exc:
        logger.warning("%s #%s: cache invalidation after posting not persisted: %s",
                       kind, number, exc)


def _fetch_item(args, kind: str, owner: str, repo: str, n: int) -> dict:
    path = forge_gcli.build_repo_path(owner, repo, f"/{kind}/{n}")
    data = forge_gcli.gcli_api(args, path)
    if isinstance(data, dict) and iso_to_dt(data.get("updated_at")) is not None:
        return data
    raise RuntimeError(f"gcli_cache: bad updated_at for {kind} #{n} ({path})")


def _fetch_field(args, kind: str, owner: str, repo: str, n: int,
                 name: str, reviews: list[dict] | None) -> tuple[dict, ...]:
    fn = FETCH[(kind, name)]
    items = (fn(args, owner, repo, n, reviews or [])
             if name == "review_comments" else fn(args, owner, repo, n))
    return tuple(items)


def get(
    cache: Cache,
    args: argparse.Namespace,
    kind: str,
    owner: str,
    repo: str,
    item: dict,
    *fields: str,
    max_age: timedelta,
    reactions_max_age: timedelta,
    now: datetime | None = None,
    refetch: Callable = _fetch_item,
) -> tuple[dict, dict[str, tuple[dict, ...]]]:
    """Return one PR or issue and its ``fields``, the item as of the
    stamp the fields were fetched at: ``item`` itself on a cache hit,
    the loop's last read of it otherwise. Raises RuntimeError when
    ``item`` has no parseable ``updated_at`` or it is still moving after
    MAX_REFETCH_ATTEMPTS fetches.

    Cache hits (matching ``updated_at`` and, for edit-prone fields,
    within ``max_age``) are served directly. Misses go through the
    stable-fetch loop; if any edit-prone field is missed the rest of
    them are fetched too so they share a stamp. When ``updated_at``
    advanced, non-refetched siblings are dropped (next request
    refetches them). Reactions, the item's and every comment's, are
    served while the last sweep is within ``reactions_max_age``, a
    comment not seen before getting its own request.
    """
    bad = [f for f in fields if (kind, f) not in FETCH]
    if bad:
        raise ValueError(f"gcli_cache: unknown {kind} fields {bad}")
    if now is None:
        now = datetime.now(timezone.utc)
    n = int(item["number"])
    live_updated_at = iso_to_dt(item.get("updated_at"))
    if live_updated_at is None:
        raise RuntimeError(f"gcli_cache: {kind} #{n} is missing or has unparseable "
                           f"updated_at; refusing to cache against an unknown "
                           f"freshness key")
    key = entry_key(args, kind, owner, repo, n)
    old = cache.entries.get(key)
    reactions_fresh = (old is not None and old.reactions_fetched_at is not None
                       and now - old.reactions_fetched_at < reactions_max_age)

    def fresh(name: str) -> bool:
        if old is None or name not in old.fields:
            return False
        if name == "reactions":
            return reactions_fresh
        if old.updated_at != live_updated_at:
            return False
        if name in EDIT_PRONE:
            return (old.comments_fetched_at is not None
                    and now - old.comments_fetched_at < max_age)
        return True

    missing = {f for f in fields if not fresh(f)}
    sweep_reactions = not reactions_fresh and bool(set(fields) & _COMMENT_SCOPES.keys())
    if not missing and not sweep_reactions:
        logger.debug("gcli_cache hit %s %s/%s #%d: %s",
                     kind, owner, repo, n, list(fields))
        return item, {f: old.fields[f] for f in fields}

    valid_here = {f for (k, f) in FETCH if k == kind}
    to_fetch = missing | (EDIT_PRONE & valid_here if missing & EDIT_PRONE else set())
    logger.info("gcli_cache miss %s %s/%s #%d: fetching %s",
                kind, owner, repo, n, sorted(to_fetch))

    t0 = live_updated_at
    got: dict[str, tuple[dict, ...]] = {}
    for attempt in range(1, MAX_REFETCH_ATTEMPTS + 1):
        got = {}
        for name in [f for f in _FETCH_ORDER if f in to_fetch]:
            reviews = list(got.get("reviews", ())) if name == "review_comments" else None
            got[name] = _fetch_field(args, kind, owner, repo, n, name, reviews)
        item = refetch(args, kind, owner, repo, n)
        t1 = iso_to_dt(item["updated_at"])
        if t1 == t0:
            break
        logger.info("gcli_cache: %s #%d updated_at %s -> %s; retry %d/%d",
                    kind, n, t0.isoformat(), t1.isoformat(),
                    attempt, MAX_REFETCH_ATTEMPTS)
        t0, to_fetch = t1, to_fetch | set(fields)
    else:
        raise RuntimeError(f"gcli_cache: {kind} #{n} updated_at still moving "
                           f"after {MAX_REFETCH_ATTEMPTS} attempts")

    keep_siblings = old is not None and old.updated_at == t0
    merged = dict(got)
    if keep_siblings:
        for name, value in old.fields.items():
            merged.setdefault(name, value)
    elif reactions_fresh and "reactions" in old.fields:
        merged.setdefault("reactions", old.fields["reactions"])
    stamp = old.comments_fetched_at if (keep_siblings and old) else None
    if to_fetch & EDIT_PRONE:
        stamp = now
    known = {} if sweep_reactions or old is None else {
        comment["id"]: comment["reactions"]
        for name in _COMMENT_SCOPES for comment in old.fields.get(name, ())
        if "reactions" in comment}
    for name, scope in _COMMENT_SCOPES.items():
        if name in merged and (name in got or sweep_reactions):
            logger.info("gcli_cache: reactions of %s #%d %s: %d known of %d",
                        kind, n, name, sum(c["id"] in known for c in merged[name]),
                        len(merged[name]))
            forge_gcli.attach_reactions(args, owner, repo, list(merged[name]), scope, known)
    reactions_stamp = now if sweep_reactions or old is None else old.reactions_fetched_at
    cache.entries[key] = Entry(t0, now, stamp, merged, reactions_stamp,
                               old.green_ci if keep_siblings else None)
    return item, {f: merged[f] for f in fields}
