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

Small ``git`` subprocess helpers shared across the project.

Thin wrappers around ``git show`` / ``git rev-parse HEAD`` /
``git ls-tree`` used wherever we need to read from a local checkout
without bringing in a full git library.

Its only in-repo dependency is ``service_log``.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple, Sequence

import service_log

# Remote names a deployment's checkouts use for the forge, in probe
# order: fairy's own mirror setups name it fforge, plain clones origin.
FORGE_REMOTES = ("fforge", "origin")


def git_show_file_bytes(repo_root: Path, revision: str, relpath: str) -> bytes | None:
    spec = f"{revision}:{relpath}"
    cp = subprocess.run(
        ["git", "-C", str(repo_root), "show", spec],
        check=False,
        text=False,
        capture_output=True,
    )
    if cp.returncode != 0:
        return None
    return cp.stdout


def git_show_file(repo_root: Path, revision: str, relpath: str) -> str | None:
    data = git_show_file_bytes(repo_root, revision, relpath)
    if data is None:
        return None
    return data.decode("utf-8", errors="replace")


def get_repo_head_sha(repo_root: Path) -> str:
    return git_rev_parse(repo_root, "HEAD")


def git_rev_parse(repo_root: Path, ref: str) -> str:
    """Resolve ``ref`` to its full SHA in ``repo_root``."""
    return _git_stdout(repo_root, "rev-parse", "--verify", ref).decode().strip()


def git_resolve_first(repo_root: Path, refs: Sequence[str]) -> str | None:
    """The SHA of the first ref in ``refs`` that resolves in
    ``repo_root``; None when none does."""
    for ref in refs:
        try:
            return git_rev_parse(repo_root, ref)
        except RuntimeError:
            continue
    return None


def git_merge_base(repo_root: Path, sha_a: str, sha_b: str) -> str:
    return _git_stdout(repo_root, "merge-base", sha_a, sha_b).decode().strip()


def git_merge_tree(repo_root: Path, sha_a: str, sha_b: str) -> tuple[str, str]:
    """``(tree, conflicts)`` of merging ``sha_a`` and ``sha_b`` without a
    worktree (``git merge-tree --write-tree --name-only``, git 2.38+):
    the merged tree's OID, conflicted files carrying conflict markers,
    and git's list of the conflicted files and its messages, empty for a
    clean merge; RuntimeError when git cannot merge them."""
    cp = subprocess.run(
        ["git", "-C", str(repo_root), "merge-tree", "--write-tree", "--name-only", sha_a, sha_b],
        check=False, text=True, capture_output=True,
    )
    if cp.returncode not in (0, 1) or not cp.stdout.strip():
        raise RuntimeError(
            f"git merge-tree {sha_a} {sha_b} in {repo_root} failed: "
            f"{cp.stderr.strip() or f'exit status {cp.returncode}'}")
    tree, _, conflicts = cp.stdout.partition("\n")
    return tree.strip(), conflicts.strip()


def _git_stdout(repo_root: Path, *args: str, stdin: bytes = b"",
                timeout_s: float | None = None) -> bytes:
    """stdout of ``git <args>`` in ``repo_root``; RuntimeError on failure,
    TimeoutExpired past ``timeout_s``."""
    cp = subprocess.run(["git", "-C", str(repo_root), *args], input=stdin,
                        capture_output=True, check=False, timeout=timeout_s)
    if cp.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} in {repo_root} failed: "
            f"{cp.stderr.decode('utf-8', errors='replace').strip() or f'exit status {cp.returncode}'}"
        )
    return cp.stdout


def git_format_patch_series(
    repo_root: Path, base_sha: str, head_sha: str,
) -> bytes:
    """Return ``git format-patch base..head --stdout`` for ``repo_root``.

    ``--diff-algorithm=histogram --minimal`` produces a more stable
    diff than the Myers default; the output is an mbox of one
    ``From <sha>`` per commit, which matches what Forgejo's ``.patch``
    URL emits (modulo the trailing git-version stamp).
    """
    return _git_stdout(repo_root, "format-patch", "--diff-algorithm=histogram",
                       "--minimal", "--stdout", f"{base_sha}..{head_sha}")


_GITLINK_MODE = "160000"


class TreeChange(NamedTuple):
    old_mode: str
    new_mode: str
    old_sha: str
    new_sha: str
    path: str


def git_tree_changes(repo_root: Path, base_sha: str, head_sha: str) -> list[TreeChange]:
    """One entry per path ``head_sha`` changes since its merge base with
    ``base_sha``; mode ``000000`` marks the side the path is absent on."""
    fields = _git_stdout(repo_root, "diff-tree", "-r", "-z", "--merge-base",
                         base_sha, head_sha).decode("utf-8", errors="replace").split("\0")
    return [TreeChange(*raw[1:].split()[:4], path) for raw, path in zip(fields[0::2], fields[1::2])]


def git_changed_paths(repo_root: Path, base_sha: str, head_sha: str) -> list[str]:
    """Paths ``head_sha`` adds or modifies since its merge base with
    ``base_sha``; deleted files and submodules are left out."""
    return [change.path for change in git_tree_changes(repo_root, base_sha, head_sha)
            if change.new_mode not in ("000000", _GITLINK_MODE)]


def git_submodule_changes(repo_root: Path, base_sha: str,
                          head_sha: str) -> list[dict[str, str | None]]:
    """``{"path", "action": "added" | "removed" | "updated", "old_commit",
    "new_commit"}`` per submodule ``head_sha`` changes since its merge base
    with ``base_sha``; the commit of the side without the submodule is None."""
    return [{"path": change.path,
             "action": ("updated" if change.old_mode == change.new_mode
                        else "added" if change.new_mode == _GITLINK_MODE else "removed"),
             "old_commit": change.old_sha if change.old_mode == _GITLINK_MODE else None,
             "new_commit": change.new_sha if change.new_mode == _GITLINK_MODE else None}
            for change in git_tree_changes(repo_root, base_sha, head_sha)
            if _GITLINK_MODE in (change.old_mode, change.new_mode)]


def git_patch_stream(repo_root: Path, base_sha: str | None,
                     head_sha: str) -> bytes:
    """Every commit of base..head oldest first -- head's whole history
    when there is no base: a git-am-able ``format-patch`` per non-merge
    commit, and ``git log -1`` for each merge commit at its place in the
    range -- format-patch would drop it silently, and git am could not
    apply it anyway."""
    listing = _git_stdout(repo_root, "rev-list", "--reverse", "--parents",
                          f"{base_sha}..{head_sha}" if base_sha else head_sha)
    chunks = []
    for entry in listing.decode(errors="replace").splitlines():
        sha, *parents = entry.split()
        if len(parents) > 1:
            chunks.append(_git_stdout(repo_root, "log", "-1", "--patch",
                                      "--no-decorate", sha))
        else:
            chunks.append(_git_stdout(
                repo_root, "format-patch", "-1", "--stdout",
                "--diff-algorithm=histogram", "--minimal", sha))
    return b"".join(chunks)


def git_diff(repo_root: Path, base_sha: str, head_sha: str) -> bytes:
    """``git diff base head`` -- the accumulated change merging
    ``head_sha`` would introduce onto ``base_sha``, with the same
    histogram/minimal settings as git_format_patch_series."""
    return _git_stdout(repo_root, "diff", "--diff-algorithm=histogram",
                       "--minimal", base_sha, head_sha)


def git_rev_list(repo_root: Path, *args: str) -> list[str]:
    return _git_stdout(repo_root, "rev-list", *args).decode().split()


def git_log(repo_root: Path, *args: str, stdin: str = "") -> str:
    return _git_stdout(repo_root, "log", *args, stdin=stdin.encode()).decode()


def git_patch_ids(repo_root: Path, shas: Sequence[str]) -> dict[str, str]:
    """``{sha: patch-id}`` for ``shas``: ``git diff-tree --stdin`` feeds
    every commit's diff to one ``git patch-id --stable``. A commit
    without a diff, a merge for one, is absent from the result."""
    diffs = subprocess.Popen(
        ["git", "-C", str(repo_root), "diff-tree", "--stdin", "-C", "-M",
         "--root", "-p", "-r", "--no-ext-diff", "--no-color"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ids = subprocess.Popen(["git", "-C", str(repo_root), "patch-id", "--stable"],
                           stdin=diffs.stdout, stdout=subprocess.PIPE, text=True)
    diffs.stdout.close()
    # diff-tree reads its commits from stdin while its output flows on
    # through patch-id; feeding stdin from this thread would deadlock
    # once a pipe fills
    threading.Thread(target=lambda: (
        diffs.stdin.write("".join(f"{sha}\n" for sha in shas).encode()),
        diffs.stdin.close()), daemon=True).start()
    out = {sha: patch_id for patch_id, sha in (line.split() for line in ids.stdout)}
    ids.wait()
    if diffs.wait() != 0:
        raise RuntimeError(f"git diff-tree in {repo_root} failed: "
                           f"exit status {diffs.returncode}")
    return out


def git_series_patch_ids(repo_root: Path, base_sha: str, head_sha: str) -> list[str]:
    """The patch-id of every non-merge commit of ``base..head``, oldest
    first: the identity of the series, which a rebase that keeps each
    patch leaves unchanged."""
    shas = git_rev_list(repo_root, "--reverse", "--no-merges",
                        f"{base_sha}..{head_sha}")
    ids = git_patch_ids(repo_root, shas)
    return [ids[sha] for sha in shas if sha in ids]


def git_range_diff(repo_root: Path, old_sha: str, new_sha: str) -> bytes:
    """``git range-diff old...new`` -- how the commit series was rewritten
    between the two tips."""
    return _git_stdout(repo_root, "range-diff", "--no-color",
                       f"{old_sha}...{new_sha}")


def git_forge_remote(repo_root: Path) -> str:
    """The first of FORGE_REMOTES ``repo_root`` has; RuntimeError when
    it has none."""
    remotes = _git_stdout(repo_root, "remote").decode().split()
    for remote in FORGE_REMOTES:
        if remote in remotes:
            return remote
    raise RuntimeError(f"{repo_root} has none of the remotes {FORGE_REMOTES}")


def git_fetch(repo_root: Path, *args: str,
              timeout_s: float | None = None) -> None:
    """``git fetch <args>``, a remote name or ``--all``; RuntimeError on
    failure, TimeoutExpired past ``timeout_s``."""
    _git_stdout(repo_root, "fetch", "--quiet", *args, timeout_s=timeout_s)


class RemoteUnresponsive(RuntimeError):
    """A remote gave git no listing of its refs."""


def git_remote_default_branch(repo_root: Path, remote_url: str,
                              timeout_s: float = 60.0) -> str:
    """The branch ``remote_url``'s HEAD points at, per ``git ls-remote
    --symref``; RemoteUnresponsive when the remote lists nothing within
    ``timeout_s`` or ``service_log`` holds it, RuntimeError when it
    advertises no HEAD branch."""
    service = "git " + subprocess.run(
        ["git", "-C", str(repo_root), "ls-remote", "--get-url", remote_url],
        check=False, text=True, capture_output=True).stdout.strip() or remote_url
    if retry_at := service_log.begin_attempt(service):
        raise RemoteUnresponsive(
            f"{remote_url} did not answer; its next attempt is in "
            f"{retry_at - time.time():.0f}s")
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_root), "ls-remote", "--symref", remote_url, "HEAD"],
            check=False, text=True, capture_output=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        service_log.end_attempt(service, False)
        raise RemoteUnresponsive(
            f"git ls-remote {remote_url} did not answer within {timeout_s:.0f}s") from exc
    service_log.end_attempt(service, cp.returncode == 0)
    if cp.returncode != 0:
        raise RemoteUnresponsive(
            f"git ls-remote {remote_url} failed: {cp.stderr.strip()}")
    for line in cp.stdout.splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line[len("ref: refs/heads/"):-len("\tHEAD")]
    raise RuntimeError(f"{remote_url} advertises no HEAD branch")


def git_push_refspecs(
    repo_root: Path,
    remote_url: str,
    refspecs: Sequence[str],
    *,
    ssh_command: str | None = None,
    timeout_s: float = 60.0,
    force: bool = True,
    force_with_lease: str | None = None,
    prune: bool = False,
    receive_pack: str | None = None,
) -> None:
    """Push ``refspecs`` from ``repo_root`` to ``remote_url`` (a URL or
    a configured remote's name).

    git negotiates a thin pack, so only objects the remote lacks are
    sent: the first push to a fresh mirror transfers full history, every
    later push transfers just the new commits. ``ssh_command`` overrides
    the transport (e.g. ``ssh -i <key> -o BatchMode=yes``) via
    ``GIT_SSH_COMMAND``. ``force`` (the default) passes ``--force``, as
    the mirror syncs need; pass False for a push that must refuse
    non-fast-forward updates. ``force_with_lease`` (a ``ref:sha``) makes
    the push succeed only while the remote ref still is that sha.
    ``prune`` deletes remote refs the refspecs match but no local ref
    maps to. ``receive_pack`` is the command the remote runs in place of
    ``git-receive-pack``.
    """
    env = None
    if ssh_command is not None:
        env = {**os.environ, "GIT_SSH_COMMAND": ssh_command}
    cmd = ["git", "-C", str(repo_root), "push",
           *(["--force"] if force else []),
           *([f"--force-with-lease={force_with_lease}"]
             if force_with_lease else []),
           *(["--prune"] if prune else []),
           *([f"--receive-pack={receive_pack}"] if receive_pack else []),
           remote_url, *refspecs]
    cp = subprocess.run(cmd, env=env, capture_output=True, check=False, text=True, timeout=timeout_s)
    if cp.returncode != 0:
        raise RuntimeError(
            f"git push {' '.join(refspecs)} to {remote_url} from {repo_root} failed: "
            f"{cp.stderr.strip() or cp.stdout.strip()}"
        )


def list_head_tree_entries(repo_root: Path, revision: str) -> list[tuple[str, str]]:
    cp = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", revision],
        check=False,
        text=True,
        capture_output=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"failed to list files for {revision}")

    entries: list[tuple[str, str]] = []
    for line in cp.stdout.splitlines():
        if not line:
            continue
        try:
            meta, relpath = line.split("\t", 1)
        except ValueError:
            continue
        parts = meta.split()
        if len(parts) != 3:
            continue
        _mode, objtype, object_sha = parts
        if objtype != "blob":
            continue
        relpath = relpath.strip()
        object_sha = object_sha.strip()
        if relpath and object_sha:
            entries.append((relpath, object_sha))
    return entries
