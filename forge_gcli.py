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

Shared gcli/subprocess helpers for the forgejo_fairy bots.

Extracted from ``fairy.py`` so additional entry points (in
particular ``mail_fairy.py``) can reuse the same plumbing without
importing the orchestrator module. The helpers are deliberately
CLI-agnostic: they only consult ``args.gcli_account``,
``args.forge_type`` and ``args.verbose``, which every entry point
already provides. ``args.gcli_account`` is allowed to be falsy (None
or empty string), in which case ``gcli_prefix`` omits the ``-a``
flag and gcli falls through to its own configured default account.

What belongs here: everything that knows a forge exists -- building
the gcli command line, running it, parsing its JSON, and fetching
each endpoint. This is the only module that branches on
``args.forge_type`` to reach an API; ``mail_fairy`` owns the parallel
notion for notification mail (``--forge-flavor``).

What does NOT belong: review policy, LLM plumbing, rendering. A
caller that needs another field asks for it here rather than reaching
past this module to ``gcli_api``.

Returned payloads
-----------------
The keys below are what the tree relies on and what this module
undertakes to keep supplying. The Forgejo/GitHub wire spellings
behind them are private -- callers must not reach for a key that is
not listed. Consumers read them with ``.get``, so a forge that omits
one degrades that feature rather than raising.

``list_issue_comments``     id, body, user, created_at, updated_at,
                            html_url
``list_pr_reviews``         id, state, body, user, submitted_at,
                            updated_at, dismissed_at, commit_id,
                            comments_count, stale, dismissed
``list_pr_review_comments`` id, body, user, created_at, updated_at,
                            path
``list_issue_timeline``     id, type, body, user, created_at; a
                            ``pull_push`` event whose payload was
                            readable also carries commit_ids, and
                            is_force_push where the forge says
``list_pr_commits``         sha, commit.message, author.{login,id},
                            commit.author.{name,email,date},
                            commit.committer.date
``list_pr_files``           filename, status, additions, deletions,
                            changes, previous_filename
``list_commit_statuses``    context, state, description, target_url,
                            created_at, updated_at

A ``user`` sub-object carries login, id, full_name, html_url.

Logging:
This module owns its own ``logging.getLogger("forge_gcli")`` instance.
Entry points must list it in their ``setup_logging(...)`` call (the
``common.setup_logging`` accepts variadic extra loggers exactly for
this purpose) so the per-command ``+ <cmd>`` debug lines and any
warnings reach the same handlers as the rest of the bot's output.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import Thread
from itertools import count
from urllib.parse import quote, urlencode, urljoin

import github_app
from common import SERVICE_POLL_S, JsonValue, call_with_retry, iso_to_dt

__all__ = [
    "AUTO_MERGE_CANCEL_EVENT",
    "AUTO_MERGE_SCHEDULE_EVENT",
    "KIND_ISSUE",
    "KIND_PR",
    "PUSH_EVENT",
    "REVIEW_REQUEST_EVENT",
    "LABEL_EVENT",
    "MILESTONE_EVENT",
    "ASSIGNEES_EVENT",
    "TITLE_EVENT",
    "TARGET_BRANCH_EVENT",
    "DELETE_BRANCH_EVENT",
    "ISSUE_REF_EVENT",
    "DEPENDENCY_EVENTS",
    "LOCK_EVENT",
    "UNLOCK_EVENT",
    "PIN_EVENT",
    "UNPIN_EVENT",
    "DISMISS_REVIEW_EVENT",
    "REVIEW_EVENT",
    "CROSS_REFERENCE_EVENTS",
    "COMMIT_REFERENCE_EVENTS",
    "CLOSE_EVENT",
    "REOPEN_EVENT",
    "MERGE_EVENT",
    "add_forge_repo_args",
    "auto_merge_state",
    "allow_maintainer_edit",
    "apply_issue_label_changes",
    "run_item_action",
    "branch_page_url",
    "build_repo_path",
    "commit_page_url",
    "gcli_api",
    "gcli_approve",
    "gcli_create_pr",
    "gcli_prefix",
    "issues_listing_takes_type_filter",
    "item_gone",
    "list_since",
    "walk_listing",
    "newest_updated_at",
    "list_commit_statuses",
    "pr_merged",
    "list_issue_comments",
    "list_item_reactions",
    "attach_reactions",
    "item_locked",
    "list_issue_timeline",
    "list_pr_commits",
    "list_pr_files",
    "list_pr_review_comments",
    "list_pr_reviews",
    "load_json",
    "norm_user",
    "post_issue_comment",
    "project_timeline_event",
    "run_cmd",
    "run_gcli",
    "self_login",
    "source_page_url",
]


logger = logging.getLogger("forge_gcli")


def gcli_prefix(args: argparse.Namespace) -> list[str]:
    cmd = ["gcli"]
    if args.gcli_account:
        cmd += ["-a", args.gcli_account]
    if args.forge_type:
        cmd += ["-t", args.forge_type]
    return cmd


GCLI_TIMEOUT_S = 300


def run_gcli(args: argparse.Namespace, cmd: list[str], **kwargs):
    """Run a gcli command with whatever credentials ``args`` select.

    Every gcli invocation goes through here so App auth is arranged in
    one place: ``github_app.gcli_env`` answers None for static-token
    deployments, which is the inherited environment and today's
    behavior. A hung forge call would stall the caller's whole loop, so
    each is bounded by GCLI_TIMEOUT_S unless the caller passes its own.
    """
    kwargs.setdefault("timeout", GCLI_TIMEOUT_S)
    return run_cmd(cmd, verbose=getattr(args, "verbose", 0),
                   env=github_app.gcli_env(args), **kwargs)


def add_forge_repo_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard --owner/--repo/--gcli-account/--forge-type arguments.

    These four flags are required by every CLI entry point in the
    project (fairy, mail_fairy, forgejo_export). Adding
    them through a single helper keeps the operator-facing surface
    consistent: --owner and --repo are required, --gcli-account is
    optional (falls through to gcli's configured default when
    omitted, mirroring what ``gcli_prefix`` does at runtime), and
    the forge type accepts both --forge-type (preferred) and
    --gcli-type (legacy alias) under ``dest='forge_type'``.
    """
    parser.add_argument(
        "--owner",
        required=True,
        help="Repository owner / namespace.",
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Repository name.",
    )
    parser.add_argument(
        "--gcli-account",
        help=(
            "Optional gcli account override (passed as top-level -a/--account). "
            "When omitted gcli falls through to its own configured default."
        ),
    )
    parser.add_argument(
        "--self-login",
        help=(
            "Login fairy posts under. Normally read from the forge; "
            "required when the token cannot answer /user, as a GitHub "
            "App installation token cannot."
        ),
    )
    github_app.add_github_app_args(parser)
    parser.add_argument(
        "--forge-type",
        "--gcli-type",
        default="gitea",
        dest="forge_type",
        help=(
            "Forge backend type passed to gcli's -t flag (default: gitea). "
            "The deprecated alias --gcli-type is accepted for backwards "
            "compatibility with older operator scripts."
        ),
    )


_WIRE_LINE = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) ([DIWEC]) (.*)$")
_WIRE_LEVELS = {"D": logging.DEBUG, "I": logging.INFO, "W": logging.WARNING,
                "E": logging.ERROR, "C": logging.CRITICAL}


def _relay_line(prefix: str, line: str) -> str:
    """Re-log one relayed child line and return its message; a
    FAIRY_LOG_WIRE-shaped line keeps its own level (the pane colors by
    it) and its own time (the record's time IS the child's stamp, so no
    second timestamp appears)."""
    match = _WIRE_LINE.match(line)
    if match is None:
        logger.info("%s%s", prefix, line)
        return line
    stamp, letter, message = match.groups()
    record = logger.makeRecord(logger.name, _WIRE_LEVELS[letter], __file__, 0,
                               "%s%s", (prefix, message), None)
    record.created = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S").timestamp()
    record.msecs = 0.0
    logger.handle(record)
    return message


def run_cmd(
    cmd: list[str],
    *,
    verbose: int = 0,
    verbose_threshold: int = 1,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout: int | None = None,
    capture_stderr: bool = True,
    stderr_line_prefix: str | None = None,
    keepalive: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` to completion. With ``stderr_line_prefix`` the child's
    stderr is relayed line by line to the logger under that prefix and
    the result's ``stderr`` holds only its last non-blank line, and
    ``timeout`` leaves out the time in which the child touched
    ``keepalive`` every SERVICE_POLL_S."""
    if verbose >= verbose_threshold:
        logger.debug("+ %s", shlex.join(cmd))
    if stderr_line_prefix is None:
        return subprocess.run(
            cmd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=(subprocess.PIPE if capture_stderr else None),
            env=env,
            input=input_text,
            timeout=timeout,
        )

    # stderr_line_prefix mode: live-stream the child's stderr through
    # our logger with ``stderr_line_prefix`` prepended on every line so
    # that concurrent wrapper invocations (several workers, one log)
    # remain attributable -- and so the lines reach the --log-file
    # handlers the fairy-ui pane tails; a raw sys.stderr write reached
    # only the process console. A child in FAIRY_LOG_WIRE format keeps
    # its own level and time through the relay (_relay_line).
    #
    # Implementation note: we hand the child a raw pipe fd for stderr
    # (NOT ``subprocess.PIPE``). With a raw fd, ``Popen.stderr`` is
    # ``None``, so ``subprocess.run``/``communicate()`` does not spawn
    # its internal stderr-draining thread -- our single pump below is
    # therefore the only reader of the pipe and there is no race over
    # ``os.read(stderr_fd, ...)`` chunks. (When we previously used
    # ``stderr=subprocess.PIPE`` together with our own pump,
    # ``communicate()``'s drain thread silently swallowed ~45% of the
    # lines, hiding most ``responses.create start/ok`` and triage
    # decision logs from ``fairy.log``.)
    read_fd, write_fd = os.pipe()
    last_stderr_line = ""

    def _pump_stderr() -> None:
        nonlocal last_stderr_line
        try:
            with os.fdopen(read_fd, "r", encoding="utf-8", errors="replace") as src:
                for line in src:
                    message = _relay_line(stderr_line_prefix, line.rstrip("\n"))
                    if message.strip():
                        last_stderr_line = message
        except Exception:  # best-effort: never let the pump crash the review
            logger.exception("stderr pump failed for %s", shlex.join(cmd))

    pump = Thread(target=_pump_stderr, name="stderr-pump", daemon=True)
    pump.start()
    try:
        with subprocess.Popen(
            cmd,
            text=True,
            stdin=subprocess.PIPE if input_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=write_fd,
            env=env,
        ) as child:
            started, kept_alive_s = time.monotonic(), 0.0
            try:
                while True:
                    left = math.inf if timeout is None else \
                        timeout + kept_alive_s - (time.monotonic() - started)
                    if left <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    try:
                        stdout, _ = child.communicate(
                            input_text, None if timeout is None else min(left, SERVICE_POLL_S))
                        break
                    except subprocess.TimeoutExpired:
                        input_text = None
                        if keepalive is not None and \
                                time.time() - keepalive.stat().st_mtime < 2 * SERVICE_POLL_S:
                            kept_alive_s += SERVICE_POLL_S
            except BaseException:
                child.kill()
                raise
        cp = subprocess.CompletedProcess(cmd, child.returncode, stdout)
    finally:
        # Close our copy of the write end so the pump's read sees EOF
        # once the child (and any grandchildren that inherited fd 2) also
        # close their copies. ``pump.join(timeout=...)`` below provides a
        # bounded fallback if a grandchild keeps fd 2 open past timeout.
        try:
            os.close(write_fd)
        except OSError:
            pass
    pump.join(timeout=2)
    cp.stderr = last_stderr_line
    return cp


def load_json(stdout: str, *, context: str) -> JsonValue:
    text = stdout.strip()
    if not text:
        raise RuntimeError(f"{context}: gcli returned empty output")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    pos = 0
    values: list[JsonValue] = []
    n = len(text)

    while True:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        try:
            value, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            starts = [i for i in (text.find('{', pos), text.find('[', pos)) if i != -1]
            if starts:
                start = min(starts)
                if start > pos:
                    try:
                        value, end = decoder.raw_decode(text, start)
                    except json.JSONDecodeError:
                        snippet = text[:500]
                        raise RuntimeError(
                            f"{context}: expected JSON from gcli, got: {snippet!r}"
                        ) from exc
                    pos = end
                    values.append(value)
                    continue
            snippet = text[:500]
            raise RuntimeError(f"{context}: expected JSON from gcli, got: {snippet!r}") from exc
        values.append(value)
        pos = end

    if not values:
        raise RuntimeError(f"{context}: expected JSON from gcli, got: {text[:500]!r}")
    if len(values) == 1:
        return values[0]

    if all(isinstance(v, list) for v in values):
        merged: list[JsonValue] = []
        for v in values:
            merged.extend(v)
        return merged

    if all(isinstance(v, dict) for v in values):
        return values

    return values


_GATEWAY_ERROR = re.compile(r"failed with code 50[234]\b")


def item_gone(fetch_error: Exception) -> bool:
    """Whether the failed fetch of a pull request or issue says the
    forge has none of that number: 404 on Forgejo/Gitea (the instances'
    swagger), 404 or, for a deleted issue, 410 on GitHub
    (https://docs.github.com/en/rest/issues/issues#get-an-issue)."""
    return bool(re.search(r"failed with code 4(04|10)\b", str(fetch_error)))


def gcli_api(
    args: argparse.Namespace,
    path: str,
    *,
    all_pages: bool = False,
    verbose_threshold: int = 2,
) -> JsonValue:
    cmd = gcli_prefix(args) + ["api"]
    if all_pages:
        cmd.append("-a")
    cmd.append(path)

    def get() -> subprocess.CompletedProcess:
        cp = run_gcli(args, cmd, verbose_threshold=verbose_threshold)
        if cp.returncode != 0:
            raise RuntimeError(
                f"gcli api failed for {path!r} with exit code {cp.returncode}:\n{cp.stderr.strip()}"
            )
        return cp

    cp = call_with_retry(get, retryable=lambda exc: bool(_GATEWAY_ERROR.search(str(exc))),
                         what=f"gcli api {path}", attempts=5, first_delay_s=15)
    return load_json(cp.stdout, context=f"gcli api {path}")


def run_gcli_editor_submission(
    cmd: list[str],
    *,
    message: str,
    verbose: int,
    timeout: int = GCLI_TIMEOUT_S,
    base_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix="gcli-review-") as tmpdir:
        tmp = Path(tmpdir)
        body_path = tmp / "body.txt"
        editor_path = tmp / "editor.sh"
        # gcli discards every line whose first byte is '!' (gcli 2.12
        # src/cmd/editor.c:117) -- a markdown image line, say. One
        # leading space keeps the line and, below markdown's 4-space
        # code-block threshold, renders the same.
        body_path.write_text(
            "\n".join(" " + line if line.startswith("!") else line
                      for line in message.split("\n")),
            encoding="utf-8")
        editor_path.write_text(
            "#!/bin/sh\n"
            "set -eu\n"
            "dest=${1:?missing-target}\n"
            f"cat {shlex.quote(str(body_path))} > \"$dest\"\n",
            encoding="utf-8",
        )
        editor_path.chmod(0o700)

        env = dict(base_env if base_env is not None else os.environ)
        env["GIT_EDITOR"] = str(editor_path)
        env["VISUAL"] = str(editor_path)
        env["EDITOR"] = str(editor_path)

        return run_cmd(cmd, verbose=verbose, env=env, timeout=timeout)


# Canonical kinds, kept in sync with mail_fairy.KIND_PR / KIND_ISSUE.
# Duplicated here (rather than imported from mail_fairy) so forge_gcli
# stays free of cycles -- mail_fairy already imports forge_gcli.
KIND_PR = "pr"
KIND_ISSUE = "issue"


def _comments_api_path(
    forge_type: str, owner: str, repo: str, number: int, kind: str,
) -> str:
    """Build the gcli-api path for fetching comments on PR/issue.

    Backend dispatch:
    - forgejo / gitea / github: serve PR and Issue comments on the
      same ``/repos/{owner}/{repo}/issues/{n}/comments`` endpoint.
    - gitlab: comments are "notes" and live under separate top-level
      paths for MRs and Issues. The project is identified by a URL-
      encoded ``owner/repo`` pair.

    Other ``forge_type`` values raise ``NotImplementedError`` with a
    pointer to this function so a downstream operator/developer
    knows where to add their backend.
    """
    ft = (forge_type or "").lower()
    if ft in ("forgejo", "gitea", "github"):
        return (
            f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
            f"/issues/{number}/comments"
        )
    if ft == "gitlab":
        project = quote(f"{owner}/{repo}", safe="")
        if kind == KIND_PR:
            return f"/projects/{project}/merge_requests/{number}/notes"
        if kind == KIND_ISSUE:
            return f"/projects/{project}/issues/{number}/notes"
        raise NotImplementedError(
            f"gitlab comment listing requires kind in "
            f"{{{KIND_PR!r}, {KIND_ISSUE!r}}}, got {kind!r}. "
            f"Patch forge_gcli._comments_api_path to add the "
            f"missing branch."
        )
    raise NotImplementedError(
        f"forge_gcli has no comment-API path mapping for "
        f"forge-type={forge_type!r}. "
        f"Supported: forgejo, gitea, github, gitlab. "
        f"To add a new backend, extend "
        f"forge_gcli._comments_api_path with the right path shape "
        f"and please report or patch."
    )


def list_issue_comments(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    number: int,
    *,
    kind: str = KIND_PR,
) -> list[dict]:
    """Return all comments on PR/issue ``number`` in ``owner/repo``.

    The exact API path depends on the active gcli backend (see
    ``_comments_api_path``). For forgejo/gitea/github the request
    goes to ``/repos/{owner}/{repo}/issues/{n}/comments`` regardless
    of ``kind``. For gitlab the path differs for MRs vs Issues and
    is selected by ``kind`` (``KIND_PR`` / ``KIND_ISSUE``).

    Raises ``RuntimeError`` if the response is not a JSON list --
    we prefer to fail loud rather than silently return ``[]``,
    because this list is consumed by duplicate-detection code
    paths where a silent miss would cause a duplicate post.

    Raises ``NotImplementedError`` for unsupported backends with a
    message pointing the caller at where to add support.
    """
    forge_type = _forge_type(args)
    path = _comments_api_path(forge_type, owner, repo, number, kind)
    logger.debug(
        "list_issue_comments forge_type=%s kind=%s path=%s",
        forge_type, kind, path,
    )
    raw = gcli_api(args, path, all_pages=True)
    if not isinstance(raw, list):
        raise RuntimeError(
            f"unexpected gcli response for {path} "
            f"(forge_type={forge_type!r}, kind={kind!r}): "
            f"{type(raw).__name__}"
        )
    comments = [c for c in raw if isinstance(c, dict)]
    logger.debug(
        "list_issue_comments forge_type=%s path=%s -> %d comments",
        forge_type, path, len(comments),
    )
    return comments


@contextmanager
def gcli_message_template(message: str):
    """The ``-T <file>`` arguments carrying ``message`` for a gcli
    subcommand, through a temp file that lives for the ``with`` body;
    empty message, empty argument list."""
    if not message:
        yield []
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
        tf.write(message)
    try:
        yield ["-T", tf.name]
    finally:
        try:
            os.unlink(tf.name)
        except OSError:
            pass


def gcli_approve(args, pr_number: int, message: str = "") -> None:
    """Submit an approving review on the PR, with ``message`` as its body."""
    with gcli_message_template(message) as template_args:
        cmd = gcli_prefix(args) + [
            "pulls",
            "-o",
            args.owner,
            "-r",
            args.repo,
            "-i",
            str(pr_number),
            "approve",
            "-y",
            *template_args,
        ]
        cp = run_gcli(args, cmd)
    if cp.returncode != 0:
        raise RuntimeError(
            f"gcli approve failed for PR #{pr_number} with exit code {cp.returncode}:\n"
            f"{cp.stderr.strip()}"
        )


def gcli_create_pr(
    args,
    owner: str,
    repo: str,
    head_owner: str,
    head_branch: str,
    target: str,
    title: str,
    body: str,
) -> None:
    """Open a pull request in ``owner``/``repo`` from
    ``head_owner:head_branch`` into ``target``, on Forgejo and Gitea
    one that the maintainers of ``owner``/``repo`` can edit (needs a
    gcli whose ``pulls create`` takes ``-m``).

    Every supported forge refuses a duplicate open PR from the same
    head -- Forgejo/Gitea services/pull (ErrPullRequestAlreadyExists),
    GitHub 422
    (https://docs.github.com/en/rest/pulls/pulls#create-a-pull-request),
    GitLab 409
    (https://docs.gitlab.com/ee/api/merge_requests.html#create-mr) --
    so a caller may retry a create and take the refusal as
    already-open. ``pulls create`` composes its message in $EDITOR
    unconditionally (gcli 2.12 src/cmd/pulls.c create_pull; -T only
    prefills the buffer), so ``body`` rides the editor stub the way
    comments and approvals do."""
    cmd = gcli_prefix(args) + [
        "pulls", "create",
        "-o", owner,
        "-r", repo,
        "-f", f"{head_owner}:{head_branch}",
        "-t", target,
        "-y",
        *(["-m"] if _forge_type(args) in _FORGEJO_TYPES else []),
        # gcli getopt-parses a title starting with "-" as options
        # (verified on gcli 2.12.0); "--" pins it as the positional
        "--",
        title,
    ]
    logger.info("+ %s   # body bytes=%d", shlex.join(cmd), len(body))
    cp = run_gcli_editor_submission(
        cmd, message=body, verbose=getattr(args, "verbose", 0),
        base_env=github_app.gcli_env(args),
    )
    if cp.returncode != 0:
        raise RuntimeError(
            f"gcli pulls create {head_owner}:{head_branch} -> {target} "
            f"failed with exit code {cp.returncode}:\n{cp.stderr.strip()}"
        )


def allow_maintainer_edit(args, owner: str, repo: str, pr_number: int) -> None:
    """Let the maintainers of ``owner``/``repo`` edit pull request
    ``pr_number``, which the acting account opened.

    Forgejo and Gitea only, nothing is sent to other forges. Needs a
    gcli whose ``api`` takes ``-X`` and ``-d``."""
    if _forge_type(args) not in _FORGEJO_TYPES:
        return
    cmd = gcli_prefix(args) + [
        "api", "-X", "PATCH", "-d", '{"allow_maintainer_edit":true}',
        build_repo_path(owner, repo, f"/pulls/{pr_number}"),
    ]
    logger.info("+ %s", shlex.join(cmd))
    cp = run_gcli(args, cmd)
    if cp.returncode != 0:
        raise RuntimeError(
            f"gcli api PATCH failed for {owner}/{repo}#{pr_number} "
            f"(rc={cp.returncode}): {cp.stderr.strip()}"
        )


def post_issue_comment(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    number: int,
    body: str,
    *,
    kind: str = KIND_PR,
) -> None:
    """Post a comment on PR/issue ``number`` in ``owner/repo``.

    Wraps ``gcli comment -o <owner> -r <repo> -p <number> -y`` and
    feeds the body through the editor stub helper (same path as
    ``gcli pulls ... approve`` reviews). ``gcli comment`` is meant
    to be backend-abstracted by gcli itself, so the same command
    line is sent regardless of forge_type. ``kind`` is accepted for
    parity with ``list_issue_comments`` and surfaces in the failure
    message so an operator can quickly distinguish a PR-comment
    failure from an Issue-comment failure on a backend where gcli's
    abstraction may differ.

    Raises ``RuntimeError`` on non-zero gcli exit. The error
    message names the backend so failures on untested backends are
    immediately attributable.
    """
    forge_type = _forge_type(args)
    cmd = gcli_prefix(args) + [
        "comment",
        "-o", owner,
        "-r", repo,
        "-p", str(number),
        "-y",
    ]
    logger.info(
        "+ %s   # body bytes=%d  forge_type=%s kind=%s",
        shlex.join(cmd), len(body), forge_type, kind,
    )
    cp = run_gcli_editor_submission(
        cmd, message=body, verbose=getattr(args, "verbose", 0),
        base_env=github_app.gcli_env(args),
    )
    if cp.returncode != 0:
        raise RuntimeError(
            f"gcli comment failed for {owner}/{repo}#{number} "
            f"(forge_type={forge_type!r}, kind={kind!r}, "
            f"rc={cp.returncode}): {cp.stderr.strip()}"
        )


_FORGEJO_TYPES = ("forgejo", "gitea")


def _forge_type(args: argparse.Namespace) -> str:
    """The backend gcli will talk to; empty means gcli's own default."""
    return (getattr(args, "forge_type", None) or "gitea").lower()


def branch_page_url(args: argparse.Namespace, forge_url: str,
                    owner: str, repo: str, branch: str) -> str:
    """The page of ``branch`` in ``owner/repo`` on the forge serving
    ``forge_url``."""
    tree = {"github": "tree", "gitlab": "-/tree"}.get(_forge_type(args), "src/branch")
    return urljoin(forge_url, f"/{owner}/{repo}/{tree}/{branch}")


def commit_page_url(args: argparse.Namespace, forge_url: str,
                    owner: str, repo: str, sha: str) -> str:
    """The page of commit ``sha`` in ``owner/repo`` on the forge serving
    ``forge_url``."""
    commit = "-/commit" if _forge_type(args) == "gitlab" else "commit"
    return urljoin(forge_url, f"/{owner}/{repo}/{commit}/{sha}")


def source_page_url(args: argparse.Namespace, forge_url: str, owner: str,
                    repo: str, sha: str, path: str, line: int) -> str:
    """The page of ``line`` of file ``path`` at commit ``sha`` in
    ``owner/repo`` on the forge serving ``forge_url``."""
    blob = {"github": "blob", "gitlab": "-/blob"}.get(_forge_type(args), "src/commit")
    return urljoin(forge_url, f"/{owner}/{repo}/{blob}/{sha}/{path}#L{line}")


def issues_listing_takes_type_filter(args: argparse.Namespace) -> bool:
    """Whether the ``/issues`` listing filters its PR rows out
    server-side with ``type=issues``: Forgejo/Gitea do (the instances'
    swagger; gcli's own Gitea backend passes it, gcli
    src/gitea/issues.c), GitHub's listing has no such parameter and
    surfaces every PR as an issue."""
    return _forge_type(args) in _FORGEJO_TYPES


def self_login(args: argparse.Namespace) -> str | None:
    """The login fairy posts under, or None if it cannot be determined.

    A GitHub App installation token acts as the app rather than a user,
    so ``/user`` answers 403 there (observed 2026-07-28 against the
    forgejo-fairy app) and the identity is the app's ``<slug>[bot]``
    login, which that token cannot look up. ``--self-login`` supplies
    it. Returning None is not harmless -- the caller uses this to tell
    its own comments apart from everyone else's -- so the failure is
    logged rather than swallowed.
    """
    configured = getattr(args, "self_login", None)
    if configured:
        return configured
    try:
        data = gcli_api(args, "/user", all_pages=False)
    except Exception as exc:
        logger.warning(
            "cannot determine own login: /user failed (%s). Pass "
            "--self-login; without it fairy cannot recognise its own "
            "comments and may post duplicates.", exc)
        return None
    if not isinstance(data, dict):
        return None
    for key in ("login", "username"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def norm_user(user: dict | None) -> dict | None:
    """Thin a forge user object down to the keys this module hands out."""
    if not user:
        return None
    return {k: user.get(k) for k in ("login", "id", "full_name", "html_url")}


def build_repo_path(owner: str, repo: str, suffix: str) -> str:
    """Build a ``/repos/{owner}/{repo}{suffix}`` API path.

    Owner and repo are URL-quoted; the suffix is appended verbatim.
    A leading slash on ``suffix`` is optional. Used for every repo-
    scoped Forgejo / Gitea / GitHub endpoint the bot speaks to.
    """
    owner_q = quote(owner, safe="")
    repo_q = quote(repo, safe="")
    if not suffix.startswith("/"):
        suffix = "/" + suffix
    return f"/repos/{owner_q}/{repo_q}{suffix}"


def pr_merged(pr: dict) -> bool:
    """Whether a PR object says the PR is merged. GitHub's listing
    payload (pull-request-simple,
    https://docs.github.com/en/rest/pulls/pulls#list-pull-requests)
    carries only ``merged_at``; the single-PR payload and
    Forgejo/Gitea carry the ``merged`` boolean too."""
    return bool(pr.get("merged") or pr.get("merged_at"))


def _listing_params(args: argparse.Namespace, page_size: int, *,
                    oldest_first: bool = False) -> dict:
    """Query parameters listing ``pulls`` / ``issues`` most recently
    updated first, or with ``oldest_first`` in creation order,
    ``page_size`` per page. Both the sort and the page-size parameter
    are forge-switched, because each forge silently ignores the
    other's spelling: GitHub sorts with ``sort=updated&direction=desc``
    or ``sort=created&direction=asc`` and pages with ``per_page``
    (https://docs.github.com/en/rest/pulls/pulls); Forgejo/Gitea sort
    with ``sort=recentupdate`` or ``sort=oldest`` and page with
    ``limit``, capped by the server's MAX_RESPONSE_ITEMS (50 by
    default, https://forgejo.org/docs/latest/admin/config-cheat-sheet/)."""
    if _forge_type(args) == "github":
        return {"per_page": page_size, "sort": "created" if oldest_first else "updated",
                "direction": "asc" if oldest_first else "desc"}
    return {"limit": page_size, "sort": "oldest" if oldest_first else "recentupdate"}


def list_since(args: argparse.Namespace, endpoint: str, cutoff: datetime,
               *, state: str, **filters: str) -> list[dict]:
    """``pulls`` / ``issues`` entries in ``state`` ("open", "closed" or
    "all") whose ``updated_at`` is at or after ``cutoff``, most
    recently updated first; ``filters`` are further query parameters
    (``type="issues"``).

    Pages the listing and stops at the first entry past the cutoff --
    the recency sort makes that the end of the window -- so the cost
    scales with the window, not the repo's history. The served page
    length proves nothing about being on the last page (see
    ``_listing_params``): paging ends only at the cutoff or on an empty
    page. An entry without a parsable ``updated_at`` is skipped, never
    trusted to end the window."""
    out: list[dict] = []
    for item in walk_listing(args, endpoint, state=state, **filters):
        updated = iso_to_dt(item.get("updated_at"))
        if updated is None:
            continue
        if updated < cutoff:
            break
        out.append(item)
    return out


def walk_listing(args: argparse.Namespace, endpoint: str, *, state: str,
                 oldest_first: bool = False,
                 between_pages: Callable[[], None] = lambda: None,
                 **filters: str) -> Iterator[dict]:
    """``pulls`` / ``issues`` entries in ``state`` matching the query
    ``filters``, most recently updated first or, with ``oldest_first``,
    in creation order, which entries updated or created during the walk
    do not reorder. One gcli call per page, so GCLI_TIMEOUT_S bounds
    each page rather than the whole listing, and ``between_pages`` runs
    before each further page is asked for."""
    params = _listing_params(args, 100 if _forge_type(args) == "github" else 50,
                             oldest_first=oldest_first)
    for page in count(1):
        query = urlencode({"state": state, "page": page, **filters, **params})
        data = gcli_api(args, build_repo_path(
            args.owner, args.repo, f"/{endpoint}?{query}"))
        if not isinstance(data, list):
            raise RuntimeError(
                f"expected list of {state} {endpoint}, got {type(data).__name__}")
        logger.debug("%s %s page %d: %d entries", state, endpoint, page, len(data))
        if not data:
            return
        yield from (item for item in data if isinstance(item, dict))
        between_pages()


def newest_updated_at(args: argparse.Namespace, kind: str) -> str | None:
    """``updated_at`` of the repo's most recently updated PR (``kind``
    KIND_PR) or issue, open or closed, as the forge spells it; None
    when the repo has none. One single-entry listing call."""
    query = urlencode({"state": "all", **_listing_params(args, 1)})
    endpoint = "pulls" if kind == KIND_PR else "issues"
    data = gcli_api(args, build_repo_path(args.owner, args.repo,
                                          f"/{endpoint}?{query}"))
    if not isinstance(data, list):
        raise RuntimeError(
            f"expected list of {endpoint}, got {type(data).__name__}")
    return str(data[0]["updated_at"]) if data else None


def _list_repo_endpoint(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    suffix: str,
    *,
    what: str,
) -> list[dict]:
    """Fetch all pages of a repo-scoped list endpoint, raising on bad data.

    Wraps ``gcli_api(.., all_pages=True)``, validates the response is
    a JSON list, and drops non-dict items defensively (gcli should
    never emit them but the projection at the consumer is robust to
    it). ``what`` is a short human label included in the error
    message so a failure points the operator at the right endpoint.
    """
    path = build_repo_path(owner, repo, suffix)
    raw = gcli_api(args, path, all_pages=True)
    # Forgejo answers null for an issue without timeline events, see
    # ListIssueCommentsAndTimeline in
    # https://codeberg.org/forgejo/forgejo/src/branch/forgejo/routers/api/v1/repo/issue_comment.go
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise RuntimeError(
            f"unexpected gcli response for {what} ({path}): "
            f"{type(raw).__name__}"
        )
    return [item for item in raw if isinstance(item, dict)]


def list_pr_reviews(
    args: argparse.Namespace, owner: str, repo: str, pr_number: int,
) -> list[dict]:
    """Return all reviews on ``owner/repo`` PR ``pr_number``."""
    return _list_repo_endpoint(
        args, owner, repo, f"/pulls/{pr_number}/reviews",
        what=f"reviews for PR #{pr_number}",
    )


def list_pr_review_comments(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    pr_number: int,
    reviews: list[dict],
) -> list[dict]:
    """Return all inline (file/line-pinned) review comments for a PR.

    Iterates the already-fetched ``reviews`` list and pulls per-review
    inline comments. Reviews with explicit ``comments_count == 0``
    are skipped so we don't fire an API call to confirm emptiness.
    Per-review fetch errors are logged and skipped, not raised: one
    bad review id should not block the rest of the discussion.

    GitHub serves the whole PR's inline comments from one endpoint and
    omits ``comments_count`` from its review objects, so the per-review walk would cost
    one request per review with nothing to skip on -- against a budget
    of 5000/hour. There it asks once instead.
    """
    if _forge_type(args) == "github":
        return _list_repo_endpoint(
            args, owner, repo, f"/pulls/{pr_number}/comments",
            what=f"review comments for PR #{pr_number}",
        )
    out: list[dict] = []
    for review in reviews:
        review_id = review.get("id")
        if not isinstance(review_id, int) or review_id <= 0:
            continue
        comments_count = review.get("comments_count")
        if isinstance(comments_count, int) and comments_count <= 0:
            continue
        try:
            out.extend(_list_repo_endpoint(
                args, owner, repo,
                f"/pulls/{pr_number}/reviews/{review_id}/comments",
                what=f"review comments for PR #{pr_number} review {review_id}",
            ))
        except Exception as exc:
            logger.warning(
                "failed to fetch inline review comments for "
                "PR #%d review %d: %s",
                pr_number, review_id, exc,
            )
    return out


def item_locked(item: dict) -> bool:
    """Whether the discussion of a PR or issue is locked; Forgejo spells
    the flag ``is_locked``, GitHub ``locked``."""
    return bool(item.get("is_locked") or item.get("locked"))


def list_item_reactions(args: argparse.Namespace, owner: str, repo: str,
                        number: int) -> list[dict]:
    """The reactions on the description of PR/issue ``number``, each
    ``{"user": login, "content": "+1"}``."""
    return _reactions(args, build_repo_path(owner, repo, f"/issues/{number}/reactions"))


def _reactions(args: argparse.Namespace, path: str) -> list[dict]:
    raw = gcli_api(args, path, all_pages=True)
    reactions = [{"user": (r.get("user") or {}).get("login"), "content": r.get("content")}
                 for r in raw or [] if isinstance(r, dict)]
    logger.debug("reactions %s -> %d", path, len(reactions))
    return reactions


def attach_reactions(args: argparse.Namespace, owner: str, repo: str,
                     comments: list[dict], github_scope: str,
                     known: dict[int, list[dict]]) -> None:
    """Give each comment its ``reactions`` as ``list_item_reactions``
    shapes them: those in ``known`` by comment id as held, the rest at
    one request each, skipped where GitHub's rollup counts none.
    ``github_scope`` is ``pulls`` for inline review comments, which
    GitHub keeps apart from ``issues`` comments; Forgejo has one path."""
    for comment in comments:
        if comment["id"] in known:
            comment["reactions"] = known[comment["id"]]
            continue
        rollup = comment.get("reactions")
        if isinstance(rollup, dict) and rollup.get("total_count") == 0:
            comment["reactions"] = []
            continue
        scope = github_scope if _forge_type(args) == "github" else "issues"
        comment["reactions"] = _reactions(args, build_repo_path(
            owner, repo, f"/{scope}/comments/{comment['id']}/reactions"))


# Forgejo names the typed timeline comments for pushes and the
# auto-merge actions. Source:
# https://codeberg.org/forgejo/forgejo/src/branch/forgejo/models/issues/comment.go
#   * ``CommentTypePRScheduledToAutoMerge`` (= 34, ``pull_scheduled_merge``)
#   * ``CommentTypePRUnScheduledToAutoMerge`` (= 35,
#     ``pull_cancel_scheduled_merge``)
# First observed on Forgejo 15.0.x; expected to be stable across
# releases since the constants are part of the public API enum and
# Gitea uses the same names. The full set of event types is
# forge-defined and open, so these are named constants rather than an
# enum: an event this module does not name still passes through.
PUSH_EVENT = "pull_push"
AUTO_MERGE_SCHEDULE_EVENT = "pull_scheduled_merge"
AUTO_MERGE_CANCEL_EVENT = "pull_cancel_scheduled_merge"
REVIEW_REQUEST_EVENT = "review_request"
LABEL_EVENT = "label"
MILESTONE_EVENT = "milestone"
ASSIGNEES_EVENT = "assignees"
TITLE_EVENT = "change_title"
TARGET_BRANCH_EVENT = "change_target_branch"
DELETE_BRANCH_EVENT = "delete_branch"
ISSUE_REF_EVENT = "change_issue_ref"
DEPENDENCY_EVENTS = frozenset({"add_dependency", "remove_dependency"})
LOCK_EVENT = "lock"
UNLOCK_EVENT = "unlock"
PIN_EVENT = "pin"
UNPIN_EVENT = "unpin"
DISMISS_REVIEW_EVENT = "dismiss_review"
REVIEW_EVENT = "review"
_GITHUB_FIELDLESS = {"locked": LOCK_EVENT, "unlocked": UNLOCK_EVENT, "pinned": PIN_EVENT,
                     "unpinned": UNPIN_EVENT, "review_dismissed": DISMISS_REVIEW_EVENT}
# Where the mention of a cross reference sits, by event type. Forgejo
# names the mentioning item's kind and whether the mention is in its
# description or in a comment on it; GitHub's ``cross-referenced``
# names neither, so its origin is None.
_CROSS_REFERENCE_ORIGIN = {"issue_ref": "description", "pull_ref": "description",
                           "comment_ref": "comment", "cross-referenced": None}
CROSS_REFERENCE_EVENTS = frozenset(_CROSS_REFERENCE_ORIGIN)
# A mention from a commit message: Forgejo's ``commit_ref`` names the
# commit under ``ref_commit_sha`` and renders its repository and subject
# as the entry's body, GitHub's ``referenced`` names it under
# ``commit_id`` with an empty body.
COMMIT_REFERENCE_EVENTS = frozenset({"commit_ref", "referenced"})
CLOSE_EVENT = "close"
REOPEN_EVENT = "reopen"
MERGE_EVENT = "merge_pull"


_AUTO_MERGE_EVENTS = frozenset({AUTO_MERGE_SCHEDULE_EVENT, AUTO_MERGE_CANCEL_EVENT})


def auto_merge_state(args: argparse.Namespace, pr: dict,
                     timeline: list[dict]) -> str:
    """Whether ``pr`` is queued to merge itself: merge / no / ? (unknown).

    Forgejo publishes no endpoint for the schedule, so the answer is
    read off the typed timeline entries, latest wins.

    GitHub states it on the pull request as ``auto_merge``, null when
    nothing is queued (observed 2026-07-28 on michaelni/testrepo #2),
    and emits its own timeline entries which are NOT the Forgejo ones.
    Deriving it from the timeline there would answer a confident "no"
    to every GitHub PR -- and a wrong "no" is the dangerous direction:
    the caller uses it to decide that approving is only a comment,
    when on a queued PR an approval is what merges it.
    """
    if _forge_type(args) == "github":
        return "merge" if pr.get("auto_merge") else "no"
    latest_ts: str | None = None
    latest_type: str | None = None
    for entry in timeline:
        if entry.get("type") not in _AUTO_MERGE_EVENTS:
            continue
        ts = entry.get("created_at")
        if not isinstance(ts, str):
            continue
        if latest_ts is None or ts > latest_ts:
            latest_ts, latest_type = ts, entry.get("type")
    return "merge" if latest_type == AUTO_MERGE_SCHEDULE_EVENT else "no"


def _push_fields(body: str) -> dict:
    """Decode a push payload, which Forgejo ships as JSON text in ``body``.

    Returns ``{}`` for a payload this module cannot read, which is how a
    consumer tells "a push whose commits are unknown" (both keys absent)
    from "a push that touched no listed commit" (``commit_ids == []``).
    """
    try:
        decoded = json.loads(body)
    except (ValueError, TypeError):
        return {}
    if not isinstance(decoded, dict):
        return {}
    commit_ids = decoded.get("commit_ids")
    return {
        "is_force_push": bool(decoded.get("is_force_push")),
        "commit_ids": [c for c in commit_ids if isinstance(c, str) and c]
                      if isinstance(commit_ids, list) else [],
    }


def project_timeline_event(event: dict) -> dict:
    """Project one raw timeline event to the keys this module hands
    out: the common ones and, per ``_FORGEJO_TYPED_KEYS``, the kind's
    own. Forgejo/Gitea put the requester of a review request under
    ``user`` and the requestee under ``assignee`` (captured on FFmpeg
    #23197), and write the content "1" for a label added and none for
    one removed (models/issues/issue_label.go)."""
    kind = event.get("type")
    return {
        "type": kind,
        "id": event.get("id"),
        "user": norm_user(event.get("user")),
        "created_at": event.get("created_at"),
        "body": event.get("body") or "",
        **_FORGEJO_TYPED_KEYS.get(kind, lambda e: {})(event),
    }


_FORGEJO_TYPED_KEYS: dict[str, Callable[[dict], dict]] = {
    PUSH_EVENT: lambda e: _push_fields(e.get("body") or ""),
    REVIEW_EVENT: lambda e: {"review_id": e.get("review_id")},
    **dict.fromkeys((REVIEW_REQUEST_EVENT, ASSIGNEES_EVENT), lambda e: {
        "assignee": norm_user(e.get("assignee")),
        "assignee_team": (e.get("assignee_team") or {}).get("name"),
        "removed_assignee": bool(e.get("removed_assignee"))}),
    MILESTONE_EVENT: lambda e: {
        "milestone": (e.get("milestone") or {}).get("title"),
        "old_milestone": (e.get("old_milestone") or {}).get("title")},
    TITLE_EVENT: lambda e: {
        "old_title": e.get("old_title"), "new_title": e.get("new_title")},
    **dict.fromkeys((TARGET_BRANCH_EVENT, DELETE_BRANCH_EVENT, ISSUE_REF_EVENT), lambda e: {
        "old_ref": e.get("old_ref") or None, "new_ref": e.get("new_ref") or None}),
    **dict.fromkeys(DEPENDENCY_EVENTS, lambda e: {
        "dependent_issue": _item_summary(e.get("dependent_issue") or {}),
        "removed_dependency": e["type"] == "remove_dependency"}),
    LABEL_EVENT: lambda e: {
        "label": (e.get("label") or {}).get("name"),
        "removed_label": e.get("body") != "1"},
    **dict.fromkeys(CROSS_REFERENCE_EVENTS, lambda e: _cross_reference_fields(
        e["type"], e["ref_issue"], e.get("ref_action"),
        (e.get("ref_comment") or {}).get("body"))),
    **dict.fromkeys(COMMIT_REFERENCE_EVENTS, lambda e: {
        "ref_commit_sha": e.get("ref_commit_sha")}),
}


def _cross_reference_fields(kind: str, mentioning_item: dict,
                            action: str | None, comment_body: str | None) -> dict:
    """The ``ref_*`` keys of a projected cross-reference event of
    ``kind``: the forge's issue object ``mentioning_item``, Forgejo's
    ``ref_action`` (None on GitHub, whose timeline has none) and the
    mentioning comment's text (None for a mention in the description)."""
    return {
        "ref_issue": _item_summary(mentioning_item),
        "ref_origin": _CROSS_REFERENCE_ORIGIN[kind],
        "ref_action": action,
        "ref_comment": comment_body,
    }


def _item_summary(item: dict) -> dict:
    """Number, title, state, repository full name and issue/pull kind of
    a forge issue object."""
    return {
        "number": item.get("number"),
        "title": item.get("title"),
        "state": item.get("state"),
        "repository": (item.get("repository") or {}).get("full_name"),
        "is_pull": bool(item.get("pull_request")),
    }


# GitHub spells the entry kind ``event`` where Forgejo says ``type``,
# and puts the actor under ``user`` (comments, reviews), ``actor``
# (state changes) or ``author`` (a ``committed`` entry, which carries a
# git identity with no forge login and dates the entry under
# ``author.date`` instead of ``created_at``). First observed 2026-07-28
# on two public repositories; the committed fixtures show the same
# shapes on this project's own scratch repository.
_GITHUB_COMMIT_EVENT = "committed"
# GitHub marks a force-push with its own entry, listing the rewritten
# commits first and then this marker. Captured 2026-07-28 on
# michaelni/testrepo #2, where the marker's ``commit_id`` was the same
# sha as the single preceding ``committed`` entry.
_GITHUB_FORCE_PUSH_EVENT = "head_ref_force_pushed"


def _removal_pair(added: str, removed: str, key: str,
                  fields: Callable[[dict], dict]) -> dict[str, Callable[[dict], dict]]:
    """Two GitHub event kinds that differ only in ``key`` being False or True."""
    return {added: lambda e: {**fields(e), key: False},
            removed: lambda e: {**fields(e), key: True}}


# The typed keys of a GitHub timeline event, folded into the Forgejo
# names and shapes; https://docs.github.com/en/rest/issues/timeline
_GITHUB_TYPED_KEYS: dict[str, Callable[[dict], dict]] = {
    **_removal_pair("review_requested", "review_request_removed", "removed_assignee",
                    lambda e: {"type": REVIEW_REQUEST_EVENT,
                               "assignee": norm_user(e.get("requested_reviewer")),
                               "assignee_team": (e.get("requested_team") or {}).get("name")}),
    **_removal_pair("assigned", "unassigned", "removed_assignee",
                    lambda e: {"type": ASSIGNEES_EVENT,
                               "assignee": norm_user(e.get("assignee"))}),
    **_removal_pair("labeled", "unlabeled", "removed_label",
                    lambda e: {"type": LABEL_EVENT,
                               "label": (e.get("label") or {}).get("name")}),
    "milestoned": lambda e: {"type": MILESTONE_EVENT,
                             "milestone": (e.get("milestone") or {}).get("title")},
    "demilestoned": lambda e: {"type": MILESTONE_EVENT,
                               "old_milestone": (e.get("milestone") or {}).get("title")},
    "renamed": lambda e: {"type": TITLE_EVENT,
                          "old_title": (e.get("rename") or {}).get("from"),
                          "new_title": (e.get("rename") or {}).get("to")},
    "base_ref_changed": lambda e: {"type": TARGET_BRANCH_EVENT},
    "head_ref_deleted": lambda e: {"type": DELETE_BRANCH_EVENT},
    **{github: (lambda e, kind=kind: {"type": kind}) for github, kind in _GITHUB_FIELDLESS.items()},
    "locked": lambda e: {"type": _GITHUB_FIELDLESS["locked"], "body": e.get("lock_reason") or ""},
    "review_dismissed": lambda e: {
        "type": _GITHUB_FIELDLESS["review_dismissed"],
        "body": (e.get("dismissed_review") or {}).get("dismissal_message") or ""},
    "cross-referenced": lambda e: _cross_reference_fields(
        e["event"], e["source"]["issue"], None, None),
    "referenced": lambda e: {"ref_commit_sha": e.get("commit_id")},
    "closed": lambda e: {"type": CLOSE_EVENT, "commit_id": e.get("commit_id"),
                         "state_reason": e.get("state_reason")},
    "reopened": lambda e: {"type": REOPEN_EVENT},
    "merged": lambda e: {"type": MERGE_EVENT, "commit_id": e.get("commit_id")},
}


def _github_commit_author(event: dict) -> dict | None:
    author = event.get("author")
    if not isinstance(author, dict):
        return None
    return {"login": None, "id": None,
            "full_name": author.get("name"), "html_url": None}


def _git_date(event: dict, key: str) -> str | None:
    stamp = event.get(key)
    return stamp.get("date") if isinstance(stamp, dict) else None


def _project_github_event(event: dict) -> dict:
    return {
        "type": event.get("event"),
        "id": event.get("id"),
        "user": norm_user(event.get("user") or event.get("actor"))
                or _github_commit_author(event),
        # A commit entry carries two dates: when the change was written
        # and when it was last applied to the branch. The second is the
        # one near the push -- they can be days apart -- and a push is what the activity gate measures.
        "created_at": event.get("created_at") or event.get("submitted_at")
                      or _git_date(event, "committer") or _git_date(event, "author"),
        "body": event.get("body") or "",
    }


def _project_github_timeline(events: list[dict]) -> list[dict]:
    """Fold GitHub's timeline into the events this module hands out.

    GitHub lists one ``committed`` entry per commit and does not mark
    where an ordinary push ended and the next began, so a run of them
    with nothing in between is reported as a single push. That grouping
    is a reading of the order GitHub returned, not something GitHub
    states.

    A force-push it does mark, with a ``head_ref_force_pushed`` entry
    after the rewritten commits, so ``is_force_push`` is taken from
    whether that marker closes the run. A marker with no commits before
    it still yields a push, carrying the sha the marker names.

    Review requests are the events ``review_requested`` /
    ``review_request_removed``, the requester under ``actor`` and the
    requestee under ``requested_reviewer`` (``requested_team`` for a
    team, which projects to ``assignee_team``) --
    https://docs.github.com/en/rest/issues/timeline; folded into the
    Forgejo ``review_request`` shape. A mention from another issue or
    pull request is the event ``cross-referenced`` with the mentioning
    item under ``source.issue`` (same document); it keeps its name and
    gets the Forgejo cross-reference keys. A mention from a commit
    message is the event ``referenced`` with the commit under
    ``commit_id`` (https://docs.github.com/en/rest/using-the-rest-api/issue-event-types);
    it keeps its name and gets the Forgejo ``ref_commit_sha`` key.
    Label changes are the events ``labeled`` / ``unlabeled`` with the
    label under ``label`` (captured on testrepo PR #2); folded into the
    Forgejo ``label`` shape.
    """
    out: list[dict] = []
    run: list[dict] = []

    def flush(marker: dict | None = None) -> None:
        if not run and marker is None:
            return
        commit_ids = [c["sha"] for c in run if isinstance(c.get("sha"), str)]
        if marker is not None and not commit_ids:
            sha = marker.get("commit_id")
            commit_ids = [sha] if isinstance(sha, str) and sha else []
        source = marker if marker is not None else run[-1]
        out.append({**_project_github_event(source), "type": PUSH_EVENT,
                    "id": None, "body": "",
                    "is_force_push": marker is not None,
                    "commit_ids": commit_ids})
        run.clear()

    for event in events:
        kind = event.get("event")
        if kind == _GITHUB_COMMIT_EVENT:
            run.append(event)
            continue
        if kind == _GITHUB_FORCE_PUSH_EVENT:
            flush(marker=event)
            continue
        flush()
        out.append({**_project_github_event(event),
                    **_GITHUB_TYPED_KEYS.get(kind, lambda e: {})(event)})
    flush()
    return out


def list_issue_timeline(
    args: argparse.Namespace, owner: str, repo: str, number: int,
) -> list[dict]:
    """Return the timeline events for ``owner/repo`` issue/PR ``number``.

    The endpoint is ``/repos/{owner}/{repo}/issues/{n}/timeline`` for
    both issues and PRs (PRs are issues in the data model). PR
    timelines additionally carry the typed events named above, which
    the plain comments endpoint omits -- which is why auto-merge
    detection and push tracking source from this feed rather than from
    ``/issues/{n}/comments``.

    Events are projected to ``type``, ``id``, ``user``, ``created_at``
    and ``body``; ``pull_push`` events also carry ``is_force_push`` and
    ``commit_ids``. Projecting here rather than at each consumer keeps
    the decode in one place and keeps the per-event user object out of
    the cache, which stores whatever this returns.
    """
    raw = _list_repo_endpoint(
        args, owner, repo, f"/issues/{number}/timeline",
        what=f"timeline for #{number}",
    )
    if _forge_type(args) == "github":
        return _project_github_timeline(raw)
    return [project_timeline_event(e) for e in raw]


def _project_status_row(row: dict) -> dict:
    """Project one CI status row to the keys this module hands out.

    The ``name``/``status`` spellings are alternatives seen for the same
    two fields, so the choice is made here once instead of at every
    consumer.
    """
    return {
        "context": row.get("context") or row.get("name") or row.get("target_url"),
        "state": row.get("state") or row.get("status"),
        "description": row.get("description") or "",
        "target_url": row.get("target_url") or "",
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def _check_run_as_status_row(run: dict) -> dict:
    """Project a GitHub check run onto a commit-status row.

    ``conclusion`` is null until a run completes, so an unfinished run
    is reported by its ``status`` (``queued`` / ``in_progress``), which
    the state vocabulary already reads as pending.
    """
    output = run.get("output") or {}
    completed = run.get("status") == "completed"
    return {
        "context": run.get("name"),
        "state": run.get("conclusion") if completed else run.get("status"),
        "description": output.get("title") or "",
        "target_url": run.get("html_url") or "",
        "created_at": run.get("started_at"),
        "updated_at": run.get("completed_at") or run.get("started_at"),
    }


def _list_check_runs(
    args: argparse.Namespace, owner: str, repo: str, ref: str,
) -> list[dict]:
    """Fetch the check runs for ``ref``; the endpoint wraps them in an object."""
    path = build_repo_path(owner, repo, f"/commits/{quote(ref, safe='')}/check-runs")
    data = gcli_api(args, path, all_pages=True)
    pages = data if isinstance(data, list) else [data]
    return [run for page in pages if isinstance(page, dict)
            for run in (page.get("check_runs") or []) if isinstance(run, dict)]


def list_commit_statuses(
    args: argparse.Namespace, owner: str, repo: str, ref: str,
) -> list[dict]:
    """Return the CI status rows for ``owner/repo`` commit ``ref``.

    GitHub Actions reports through the Checks API and posts nothing to
    the commit-status endpoint, so on GitHub both are read and merged:
    ``/commits/{sha}/statuses`` can return 0 rows while
    ``/commits/{sha}/check-runs`` returns them all. Third-party CI still
    posts to the status endpoint, so dropping it would lose those.
    Forgejo and GitLab report everything through statuses and are left
    at the single request.

    A status never moves the PR's ``updated_at``: Forgejo's
    NewCommitStatus inserts a commit_status row and touches no issue
    column (models/git/commit_status.go, https://codeberg.org/forgejo/
    forgejo/src/branch/forgejo/models/git/commit_status.go), so no item
    field tells whether CI moved. The repo-wide signal is
    ``GET /repos/{owner}/{repo}/actions/runs`` (in the swagger of
    Forgejo 16.0.5+gitea-1.22.0; paged, filterable by status and
    head_sha, each run names its commit_sha): only heads with a run
    since the last look need their statuses refetched.

    A response that is not a list yields no rows rather than raising:
    a PR whose CI cannot be read is skipped for want of CI, and that
    beats failing the review outright.
    """
    # Forgejo searches the branches and the tags for ``ref`` before it
    # reads /commits/{ref}/statuses, also when ``ref`` is a full commit
    # id (ResolveRefOrSha, https://codeberg.org/forgejo/forgejo/src/tag/
    # v17.0.2/routers/api/v1/utils/git.go); /statuses/{sha} returns the
    # same rows without the search. GitHub has no such GET route.
    path = build_repo_path(owner, repo, (
        f"/statuses/{ref}"
        if _forge_type(args) in _FORGEJO_TYPES
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", ref)
        else f"/commits/{quote(ref, safe='')}/statuses"))
    data = gcli_api(args, path, all_pages=True)
    rows = ([_project_status_row(r) for r in data if isinstance(r, dict)]
            if isinstance(data, list) else [])
    if _forge_type(args) == "github":
        rows += [_check_run_as_status_row(r)
                 for r in _list_check_runs(args, owner, repo, ref)]
    return rows


def list_pr_commits(
    args: argparse.Namespace, owner: str, repo: str, pr_number: int,
) -> list[dict]:
    """Return the commits on ``owner/repo`` PR ``pr_number``'s head branch."""
    return _list_repo_endpoint(
        args, owner, repo, f"/pulls/{pr_number}/commits",
        what=f"commits for PR #{pr_number}",
    )


def list_assignees(args: argparse.Namespace, owner: str, repo: str) -> list[dict]:
    """The users with write access to ``owner/repo``, the forge's assignee list."""
    return _list_repo_endpoint(args, owner, repo, "/assignees", what="assignees")


def list_pr_files(
    args: argparse.Namespace, owner: str, repo: str, pr_number: int,
) -> list[dict]:
    """Return the per-file change entries for ``owner/repo`` PR ``pr_number``."""
    return _list_repo_endpoint(
        args, owner, repo, f"/pulls/{pr_number}/files",
        what=f"files for PR #{pr_number}",
    )


def apply_issue_label_changes(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    number: int,
    labels_add: list[str],
    labels_remove: list[str],
    current_label_names: set[str],
    kind: str = KIND_PR,
) -> None:
    """Add/remove labels by name via ``gcli pulls/issues ... labels``.

    ``kind`` selects the gcli subcommand: ``KIND_PR`` -> ``pulls``,
    ``KIND_ISSUE`` -> ``issues`` (both expose the same
    ``labels add/remove`` action).

    Skips ``remove`` when the label is not currently attached so gcli
    is not asked to delete something that is already absent.

    Needs the patched gcli described under "Supported forges" in the
    README; stock gcli attaches nothing and cannot remove org-level
    labels.
    """
    if not labels_add and not labels_remove:
        return

    label_args: list[str] = []
    for name in labels_add:
        label_args.extend(["add", name])
    for name in labels_remove:
        if name not in current_label_names:
            logger.warning(
                "label remove skipped: label=%r not on %s #%d",
                name, kind, number,
            )
            continue
        label_args.extend(["remove", name])
    if not label_args:
        return

    run_item_action(args, owner, repo, number, kind, "labels", *label_args)


def run_item_action(
    args: argparse.Namespace,
    owner: str,
    repo: str,
    number: int,
    kind: str,
    *action: str,
) -> None:
    """Run ``gcli pulls|issues -o <owner> -r <repo> -i <number> <action>``;
    ``kind`` (``KIND_PR`` / ``KIND_ISSUE``) selects the subcommand.
    Raises ``RuntimeError`` on non-zero gcli exit."""
    subcommand = "pulls" if kind == KIND_PR else "issues"
    cmd = gcli_prefix(args) + [
        subcommand,
        "-o", owner,
        "-r", repo,
        "-i", str(number),
        *action,
    ]
    logger.info("+ %s", shlex.join(cmd))
    cp = run_gcli(args, cmd)
    if cp.returncode != 0:
        raise RuntimeError(
            f"gcli {subcommand} {action[0]} failed for {owner}/{repo}#{number} "
            f"(rc={cp.returncode}): {cp.stderr.strip()}"
        )
