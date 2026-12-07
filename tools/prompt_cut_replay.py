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

Replays the prompt cutting of a CLI reviewer on stored runs.

A --debug-response-dir dump holds the prompt a run sent and the wrapper
request it was built from. The prompt is taken apart where the request's
discussion and CI data, the patch and the source bundle stand in it, these
are cut by the code a reviewer cuts them with, and the prompt is put
together again.

Usage:
  tools/prompt_cut_replay.py [--max-prompt-bytes N] [--write-dir DIR] DUMP...

One line per dump: its name, then ``before>after`` bytes of the prompt,
the discussion, the text its mentions carry, the CI data, the patch and
the source bundle, or why the dump cannot be replayed. --write-dir gets
the replayed prompt of every dump whose prompt changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llm_prompt  # noqa: E402
from cli_backends import CLI_BACKENDS  # noqa: E402
from common import JsonObject, JsonValue  # noqa: E402
from llm_review_api import ReviewContext  # noqa: E402
from pr_review_wrapper import build_patch_bundle  # noqa: E402
from prompt_budget import fit_strings, string_bytes  # noqa: E402

PATCH_TRUNCATED = '\n  "patch_truncated_by_wrapper": {},\n'


def _serialized(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _mention_fitted(request: JsonObject) -> list[JsonObject]:
    item = request.get("pull_request") or request.get("issue") or {}
    reviewer_username = request.get("reviewer_username")
    return llm_prompt._referenced_text_fitted(
        request.get("discussion") or [], item.get("number"),
        reviewer_username if isinstance(reviewer_username, str) else "")


def _ordered_as(value: JsonValue, shown: JsonValue) -> JsonValue:
    """``value`` with the keys of its dicts in the order ``shown`` has
    them; a dump stores the request with sorted keys."""
    if isinstance(value, dict) and isinstance(shown, dict) and value.keys() == shown.keys():
        return {key: _ordered_as(value[key], shown[key]) for key in shown}
    if isinstance(value, list) and isinstance(shown, list) and len(value) == len(shown):
        return [_ordered_as(*pair) for pair in zip(value, shown)]
    return value


@dataclass
class StoredPrompt:
    """A sent prompt as the texts between its inputs, and the inputs.

    between: the 5 texts before, between and after the discussion, the CI
             data, the patch and the source bundle
    ctx:     the inputs; only what ``ReviewContext.with_inputs_cut`` reads
             and writes is meaningful
    """

    between: list[str]
    ctx: ReviewContext

    @classmethod
    def parse(cls, prompt: str, request: JsonObject) -> StoredPrompt:
        """Raises ``ValueError`` naming the input ``prompt`` does not hold
        the way the request and the wrapper's builders give it."""
        between: list[str] = []
        at = 0

        def take(text: str, name: str) -> None:
            nonlocal at
            start = prompt.find(text, at)
            if start < 0:
                raise ValueError(f"{name} not found")
            between.append(prompt[at:start])
            at = start + len(text)

        def joined(start: int) -> int:
            """Where the text after the newlines at ``start`` begins."""
            return start + len(prompt[start:start + 3]) - len(prompt[start:start + 3].lstrip("\n"))

        def take_json(value: JsonValue, start: int, name: str) -> JsonValue:
            """``value`` as the JSON at ``start`` shows it, which is taken."""
            try:
                ordered = _ordered_as(value, json.JSONDecoder().raw_decode(prompt, start)[0])
            except json.JSONDecodeError:
                raise ValueError(f"{name} not found") from None
            if not prompt.startswith(_serialized(ordered), start):
                raise ValueError(f"{name} differs from the request's")
            take(_serialized(ordered), name)
            return ordered

        heading = "discussion:\n"
        if prompt.count(heading + "[") != 1:
            raise ValueError("discussion not found once")
        start = prompt.index(heading + "[") + len(heading)
        discussion = _ordered_as(request.get("discussion") or [],
                                 json.JSONDecoder().raw_decode(prompt, start)[0])
        request = {**request, "discussion": discussion}
        shown = next((text for text in (_serialized(discussion),
                                        _serialized(_mention_fitted(request)))
                      if prompt.startswith(text, start)), None)
        if shown is None:
            raise ValueError("discussion differs from the request's")
        take(shown, "discussion")

        ci_triage = request.get("ci_triage")
        if isinstance(ci_triage, dict) and ci_triage:
            ci_triage = take_json(ci_triage, prompt.find(":\n{", at) + 2, "CI data")
        else:
            between.append("")

        patch_text = ""
        begin, end = "===== BEGIN PATCH =====\n", "===== END PATCH =====\n"
        if prompt.startswith(begin, joined(at)):
            stop = at
            while not patch_text:
                stop = prompt.find(end, stop + 1)
                if stop < 0:
                    raise ValueError("patch not found")
                shown = prompt[joined(at):stop + len(end)]
                cut_bytes = len(shown.encode(errors="replace")) - len(
                    build_patch_bundle("", -1)[0].encode())
                for patch_bytes in (sys.maxsize, cut_bytes, cut_bytes - 1, cut_bytes - 2):
                    if build_patch_bundle(str(request.get("patch") or ""), patch_bytes)[0] == shown:
                        patch_text = shown
        take(patch_text, "patch")

        source_bundle = None
        if prompt.startswith("Repository: ", joined(at)):
            info, _ = json.JSONDecoder().raw_decode(
                between[0], between[0].rindex("metadata:\n{") + len("metadata:\n"))
            notes, files = info.get("source_notes"), info.get("source_files_attached")
            last = ("===== NOTES =====\n" + "\n".join(notes) + "\n" if notes
                    else f"===== END FILE: {files[-1]} =====\n\n" if files else "\n\n")
            stop = prompt.find(last + "\n\n", joined(at))
            if stop < 0:
                raise ValueError("end of the source bundle not found")
            source_bundle = prompt[joined(at):stop + len(last)]
        take(source_bundle or "", "source bundle")
        between.append(prompt[at:])

        if between[0].count(PATCH_TRUNCATED.format("false")) + between[0].count(
                PATCH_TRUNCATED.format("true")) != (1 if "pull_request" in request else 0):
            raise ValueError("patch_truncated_by_wrapper not found once")
        return cls(between, ReviewContext(
            request={**request, "discussion": discussion, "ci_triage": ci_triage},
            patch_text=patch_text,
            patch_truncated=PATCH_TRUNCATED.format("true") in between[0],
            source_bundle=source_bundle, source_files=[], source_notes=[],
            reviewer_username="", ci_triage_mode=False, repo_roots=[], repo_mount_paths=[]))

    def inputs(self, ctx: ReviewContext) -> list[str]:
        """The discussion, CI data, patch and source bundle of ``ctx`` as
        a prompt shows them."""
        ci_triage = ctx.request.get("ci_triage")
        return [_serialized(_mention_fitted(ctx.request)),
                _serialized(ci_triage) if isinstance(ci_triage, dict) and ci_triage else "",
                ctx.patch_text, ctx.source_bundle or ""]

    def prompt(self, ctx: ReviewContext) -> str:
        """The prompt with the inputs of ``ctx`` in place of its own."""
        head = self.between[0].replace(
            PATCH_TRUNCATED.format("true" if self.ctx.patch_truncated else "false"),
            PATCH_TRUNCATED.format("true" if ctx.patch_truncated else "false"))
        return head + "".join(
            shown + text for shown, text in zip(self.inputs(ctx), self.between[1:]))

    def cut(self, max_prompt_bytes: int) -> ReviewContext:
        """The inputs as ``CliReviewer.run`` cuts them for a prompt of
        ``max_prompt_bytes``."""
        excess_bytes = string_bytes(self.prompt(self.ctx)) - max_prompt_bytes
        return self.ctx.with_inputs_cut(excess_bytes) if excess_bytes > 0 else self.ctx


def replay(prompt: str, request: JsonObject, max_prompt_bytes: int) -> tuple[str, list[str]]:
    """The prompt a reviewer limited to ``max_prompt_bytes`` sends in place
    of ``prompt``, and the ``before>after`` bytes of its inputs."""
    stored = StoredPrompt.parse(prompt, request)
    ctx = stored.cut(max_prompt_bytes)
    replayed = fit_strings(stored.prompt(ctx), max_prompt_bytes)

    def sizes(text: str, discussion: list[JsonObject], inputs: list[str]) -> list[int]:
        mentions = [entry.get("body") for entry in discussion
                    if str(entry.get("kind")).startswith("mentioned_in_")]
        return list(map(string_bytes, [text, _serialized(discussion), mentions, *inputs[1:]]))

    before = sizes(prompt, stored.ctx.request["discussion"], stored.inputs(stored.ctx))
    after = sizes(replayed, json.loads(stored.inputs(ctx)[0]), stored.inputs(ctx))
    return replayed, [f"{was}>{now}" for was, now in zip(before, after)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("*/")[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-prompt-bytes", type=int,
                        help="default: the limit of the backend that made the dump")
    parser.add_argument("--write-dir", type=Path)
    parser.add_argument("dumps", nargs="+", type=Path, metavar="DUMP")
    args = parser.parse_args()
    print("dump\tprompt\tdiscussion\tmentions\tCI data\tpatch\tsource bundle")
    for path in args.dumps:
        backend = CLI_BACKENDS.get(path.name.split("-")[0])
        try:
            dump = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            prompt, request = dump.get("request", {}).get("input"), dump.get("wrapper_request")
            if not isinstance(prompt, str) or not isinstance(request, dict) or (
                    args.max_prompt_bytes is None and backend is None):
                raise ValueError("not a dump of a CLI reviewer's prompt")
            replayed, sizes = replay(
                prompt, request,
                args.max_prompt_bytes if args.max_prompt_bytes is not None
                else backend.max_prompt_bytes)
        except ValueError as exc:
            print(f"{path.name}\t{exc}")
            continue
        print("\t".join([path.name, *sizes]))
        if args.write_dir and replayed != prompt:
            (args.write_dir / (path.name + ".prompt")).write_text(replayed, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
