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

Review pipeline wiring: build ``Reviewer``s from ``provider:model[@effort]``
specs and run the multi-model review (parallel drafts, then an optional
combiner) over one ``ReviewContext``.

What does NOT belong here: provider internals (``openai_reviewer``,
``anthropic_reviewer``), the review vocabulary and schema
(``llm_review_api``), prompt text (``llm_prompt``), and process
orchestration / CLI (the wrapper entrypoint).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
import logging
import re
from pathlib import Path
from typing import Callable, Iterable

from account_fallback import PeakHours
from cli_backends import CLI_BACKENDS
from codex_reviewer import resolve_web_search
from llm_output_hacks import hide_scope_block
from llm_review_api import (
    ANTHROPIC_ENDPOINTS,
    TURN_FAILED_COMBINER_ATTEMPTS,
    TURN_FAILED_REVIEWER_ATTEMPTS,
    TURN_FAILED_VETTER_ATTEMPTS,
    BadModelOutput,
    Review,
    ReviewContext,
    Reviewer,
    RoleSpec,
    ensure_account,
    review_with_turn_retries,
    run_parallel,
    when_served,
)
from openai_common import API_KEY_ENV as OPENAI_API_KEY_ENV
from openai_reviewer import (
    INHERIT_SERVICE_TIER,
    OpenAIResources,
    OpenAIReviewer,
)
from podman_host import ContainerInfraError

__all__ = [
    "make_reviewer",
    "openai_api_key_envs",
    "review_pr",
    "run_triage",
    "vet_review",
]

logger = logging.getLogger(__name__)

_SPEC_OPTION = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*=")


def _split_spec_options(spec: str) -> tuple[str, dict[str, str]]:
    """``provider:model[@effort][:key=value]...`` -> body and options.

    Any segment containing ``=`` starts the options; a value may itself
    contain ``:`` (e.g. a Windows path). Misspelled keys thus surface
    as unsupported options instead of dissolving into the model name."""
    segments = spec.split(":")
    head, opts = [segments[0]], []
    for seg in segments[1:]:
        if not opts and "=" not in seg:
            head.append(seg)
        elif _SPEC_OPTION.match(seg) or not opts:
            opts.append(seg)
        else:
            opts[-1] += ":" + seg
    return ":".join(head), dict(o.split("=", 1) for o in opts)


def openai_api_key_envs(on_account_specs: Iterable[str]) -> set[str]:
    """The key variables of the ``openai:`` specs among
    ``provider:model[@effort][:key=value]`` specs."""
    return {_split_spec_options(spec)[1].get("api-key-env", OPENAI_API_KEY_ENV)
            for spec in on_account_specs if spec.startswith("openai:")}


def make_reviewer(spec: str, **on_account_args: object) -> Reviewer:
    """Build a ``Reviewer`` from ``SPEC[|SPEC]...``, each
    ``provider:model[@effort][:key=value]`` (``_reviewer_on_account``):
    the first is the reviewer, the others its ``alternates``."""
    reviewer, *alternates = (_reviewer_on_account(on_account, **on_account_args)
                             for on_account in spec.split("|"))
    reviewer.alternates = tuple(alternates)
    return reviewer


def _reviewer_on_account(
    spec: str,
    *,
    args: argparse.Namespace,
    resources: OpenAIResources | None,
    role: RoleSpec,
    verbose: bool,
    default_effort: str | None = None,
    max_output_tokens: int | None = None,
    service_tier: str | None = INHERIT_SERVICE_TIER,
    verbosity: str | None = None,
) -> Reviewer:
    """Build a ``Reviewer`` from a ``provider:model[@effort][:key=value]``
    spec.

    ``allowance-limit=SHARE`` is the share of the account's allowance the
    reviewer may use, 1 when not given; above 1 the account is used until
    the provider refuses.
    ``peak-hours=START-END[/DAY-DAY]`` are the hours, in UTC, the reviewer
    does not run in (``PeakHours.parse``).
    ``mandatory=yes`` makes the review wait for the reviewer while its
    hosts do not answer, where it otherwise goes on without it.
    Other options select a credential other than the deployment default, so
    one spec can name e.g. the same codex model on a different login:
    ``codex-home=DIR`` / ``agy-home=DIR`` / ``grok-home=DIR`` /
    ``claude-home=DIR`` override the program's --<provider>-home, ``api-key-env=VAR``
    (openai/anthropic/zai/openrouter/gemini/chat-completions) overrides the
    provider's key variable; an openai reviewer on another variable has no
    vector store search. A reviewer built with an option carries a
    ``+`` name suffix so logs tell the credentials apart.

    ``openai:<m>`` -> OpenAIReviewer reusing the shared
    OpenAI resources (``resources`` must not be None for this provider).
    ``anthropic:<m>`` -> AnthropicReviewer; ``zai:<m>`` / ``openrouter:<m>``
    -> AnthropicReviewer pointed at that vendor's Anthropic-compatible
    endpoint (``ANTHROPIC_ENDPOINTS``). ``gemini:<m>`` -> GeminiReviewer
    on Google's Gemini API (``GEMINI_API_KEY``).
    ``chat-completions:<m>:base-url=URL`` -> ChatCompletionsReviewer on the
    server whose OpenAI Chat Completions API root is URL, without a key
    unless ``api-key-env`` names one, sampling at ``temperature=NUMBER``
    when given. ``codex:<m>`` ->
    CodexReviewer driving the pinned codex CLI, ``agy:<m>`` ->
    AgyReviewer driving the pinned Antigravity CLI, ``grok:<m>`` ->
    GrokReviewer driving the pinned Grok Build CLI, ``claude:<m>`` ->
    ClaudeReviewer driving the pinned Claude Code CLI. The Anthropic,
    Gemini and Chat Completions modules are imported only when actually
    requested.

    ``@effort`` sets that reviewer's effort: an OpenAI reasoning effort,
    an Anthropic/GLM thinking effort (``ANTHROPIC_EFFORTS``), a Gemini
    thinking level (``GEMINI_EFFORTS``), a chat-completions
    ``reasoning_effort`` (``CHAT_COMPLETIONS_EFFORTS``), a codex
    ``model_reasoning_effort`` (``CODEX_EFFORTS``), an agy ``--effort``
    (``AGY_EFFORTS``), a grok ``--effort`` (``GROK_EFFORTS``) or a claude
    ``--effort`` (``CLAUDE_EFFORTS``). When the
    spec has no ``@effort``, ``default_effort`` applies (``None`` keeps
    the provider default). This is the only way to set effort -- there is
    no shared main-pass effort flag; efforts live on the model specs.

    ``service_tier`` (OpenAI only) is used verbatim; ``None`` sends no
    tier. Leaving it unset inherits ``--service-tier``.

    ``verbosity`` (OpenAI and codex; Anthropic/GLM has no such
    parameter) overrides ``--verbosity`` for this reviewer; ``None``
    inherits ``--verbosity``.
    """
    spec_head, options = _split_spec_options(spec)
    if empty := [k for k, v in options.items() if not v]:
        raise SystemExit(
            f"--model {spec!r}: empty value for option(s): {', '.join(empty)}"
        )
    spec_body, sep, spec_effort = spec_head.partition("@")
    effort = spec_effort if sep else default_effort
    provider, sep, model = spec_body.partition(":")
    if not sep:
        raise SystemExit(
            f"--model {spec!r}: missing provider prefix (use openai:/anthropic:/zai:/openrouter:/gemini:/chat-completions:/codex:/agy:/grok:/claude:)"
        )
    if not model:
        raise SystemExit(f"--model {spec!r}: missing model name after {provider!r}:")
    cli_home = options.pop(f"{provider}-home", None) if provider in CLI_BACKENDS else None
    api_key_env = (options.pop("api-key-env", None)
                   if provider in (*ANTHROPIC_ENDPOINTS, "gemini", "chat-completions", "openai") else None)
    base_url = options.pop("base-url", None) if provider == "chat-completions" else None
    try:
        temperature = (float(options.pop("temperature"))
                       if provider == "chat-completions" and "temperature" in options else None)
    except ValueError as exc:
        raise SystemExit(f"--model {spec!r}: temperature: {exc}")
    if temperature is not None and not (math.isfinite(temperature) and temperature >= 0):
        raise SystemExit(f"--model {spec!r}: temperature {temperature} is not a number from 0 up")
    try:
        allowance_limit = float(options.pop("allowance-limit", 1))
    except ValueError as exc:
        raise SystemExit(f"--model {spec!r}: allowance-limit: {exc}")
    if not allowance_limit > 0:
        raise SystemExit(f"--model {spec!r}: allowance-limit {allowance_limit} "
                         f"is not a share above 0")
    try:
        peak_hours = (PeakHours.parse(options.pop("peak-hours"))
                      if "peak-hours" in options else None)
    except ValueError as exc:
        raise SystemExit(f"--model {spec!r}: peak-hours: {exc}")
    mandatory = options.pop("mandatory", "no")
    if mandatory not in ("yes", "no"):
        raise SystemExit(f"--model {spec!r}: mandatory is yes or no, not {mandatory!r}")
    if options:
        raise SystemExit(
            f"--model {spec!r}: unsupported option(s): {', '.join(sorted(options))}"
        )

    if provider == "openai":
        reviewer = OpenAIReviewer(
            args, resources, model=model, role=role, effort=effort,
            max_output_tokens=max_output_tokens, service_tier=service_tier,
            verbosity=verbosity, api_key_env=api_key_env or OPENAI_API_KEY_ENV,
        )
    elif provider in (*ANTHROPIC_ENDPOINTS, "gemini", "chat-completions"):
        if provider == "gemini":
            from gemini_reviewer import GeminiReviewer as reviewer_class
            endpoint = {}
        elif provider == "chat-completions":
            if not base_url:
                raise SystemExit(f"--model {spec!r}: chat-completions requires :base-url=URL")
            from chat_completions_reviewer import ChatCompletionsReviewer as reviewer_class
            endpoint = {"base_url": base_url, "temperature": temperature}
        else:
            from anthropic_reviewer import AnthropicReviewer as reviewer_class
            base_url, default_api_key_env = ANTHROPIC_ENDPOINTS[provider]
            endpoint = {"base_url": base_url, "api_key_env": default_api_key_env}
        if api_key_env:
            endpoint["api_key_env"] = api_key_env
        try:
            reviewer = reviewer_class(
                model,
                name=f"{provider}:{model}" + (f"+{api_key_env}" if api_key_env else ""),
                role=role,
                **endpoint,
                max_tool_rounds=args.podman_max_tool_rounds,
                exec_timeout_s=args.podman_exec_timeout,
                effort=effort,
                reasoning_summary=args.reasoning_summary,
                verbose=verbose,
                debug_dir=(
                    args.debug_response_dir
                    if resources is not None and resources.debug_dir_specified else None
                ),
            )
        except ValueError as exc:  # invalid @effort suffix
            raise SystemExit(f"--model {spec!r}: {exc}")
    elif provider in CLI_BACKENDS:
        if not getattr(args, f"{provider}_host", None):
            raise SystemExit(
                f"--model {spec!r}: {provider} requires --{provider}-host "
                f"({provider} runs only in a container on that host, never locally)"
            )
        cli_kwargs = dict(
            role=role,
            exec_timeout_s=args.podman_exec_timeout,
            effort=effort,
            verbose=verbose,
            debug_dir=(
                args.debug_response_dir
                if resources is not None and resources.debug_dir_specified else None
            ),
        )
        name = f"{provider}:{model}" + (f"+{Path(cli_home).name}" if cli_home else "")
        if provider == "codex":
            cli_kwargs.update(
                web_search=resolve_web_search(args.web_search),
                verbosity=verbosity if verbosity is not None else args.verbosity,
                reasoning_summary=args.reasoning_summary,
            )
        try:
            reviewer = CLI_BACKENDS[provider](
                model, name=name,
                cli_bin=getattr(args, f"{provider}_bin"),
                home=cli_home or getattr(args, f"{provider}_home"),
                hosts=getattr(args, f"{provider}_host"),
                image=getattr(args, f"{provider}_image"),
                run_timeout_s=getattr(args, f"{provider}_timeout_seconds"),
                **cli_kwargs,
            )
        except ValueError as exc:  # invalid @effort suffix
            raise SystemExit(f"--model {spec!r}: {exc}")
    else:
        raise SystemExit(f"--model {spec!r}: unknown provider {provider!r} (use openai/anthropic/zai/openrouter/gemini/chat-completions/codex/agy/grok/claude)")
    reviewer.allowance_limit = allowance_limit
    reviewer.peak_hours = peak_hours
    reviewer.mandatory = mandatory == "yes"
    return reviewer


def run_triage(triager: Reviewer, ctx: ReviewContext) -> dict[str, object] | None:
    """Run the triager role over ``ctx``.

    Returns the validated triage dict on success. Returns ``None`` on
    failure (API error, bad output, refusal) so the caller falls through
    to the main reviewer pass.
    """
    try:
        result = review_with_turn_retries(
            triager, ctx, 1, lambda reviewer, ctx: reviewer.run(ctx))
    except BadModelOutput as exc:
        logger.warning(
            "triage stage output did not match the requested schema (%s); "
            "falling through to main reviewer pass",
            str(exc).replace("\n", " "),
        )
        return None
    except Exception as exc:
        logger.warning(
            "triage stage failed with %s: %s; will fall through to main reviewer pass",
            type(exc).__name__,
            str(exc).replace("\n", " "),
        )
        return None

    logger.info(
        "triage decision route=%s message_chars=%d reason=%r",
        result.get("route"),
        len(str(result.get("message") or "")),
        result.get("reason", ""),
    )
    return result


def vet_review(vetter: Reviewer, ctx: ReviewContext) -> dict[str, object]:
    """Run the vetter role over ``ctx``, retrying provider-ended turns.
    A hold stands only when a second run holds too. A container
    infrastructure failure is raised; any other failure counts as a
    hold with the failure as its reason."""
    for _ in range(2):
        try:
            result = when_served(ctx.sleep, lambda: review_with_turn_retries(
                vetter, ctx, TURN_FAILED_VETTER_ATTEMPTS,
                lambda reviewer, ctx: reviewer.run(ctx)))
        except ContainerInfraError:
            raise
        except Exception as exc:
            logger.warning("vet stage failed with %s: %s", type(exc).__name__,
                           str(exc).replace("\n", " "))
            result = {"hold_for_human_inspection": True,
                      "reason": f"vet stage failed: {type(exc).__name__}: {exc}"}
        logger.info("vet decision hold_for_human_inspection=%s reason=%r",
                    result["hold_for_human_inspection"], result["reason"])
        if not result["hold_for_human_inspection"]:
            break
    return result


def review_pr(
    ctx: ReviewContext,
    model_reviewers: list[Reviewer],
    combiner: Reviewer | None,
    on_drafts: Callable[[list[Review]], None] | None = None,
    on_progress: Callable[[list[str]], None] | None = None,
) -> Review:
    """Run the model reviewers, then optionally the combiner, over ``ctx``.

    One model reviewer runs inline; several run concurrently (each opens its
    shells via ``ctx.open_shell``) and reviewers that fail are dropped by
    ``run_parallel``, which reports their states to ``on_progress``. Their
    drafts accumulate on ``ctx`` so the combiner can verify and merge them.
    ``on_drafts`` is told the surviving drafts before the combiner runs. A
    configured combiner runs even on a single (configured or surviving)
    draft: since its prompt diverged from the reviewer's, its verification
    and grading are no longer redundant.
    Without a combiner exactly one model reviewer is required.
    A provider-ended combiner turn is retried up to
    ``TURN_FAILED_COMBINER_ATTEMPTS`` attempts; still failing it
    propagates and the wrapper exits ``EXIT_TURN_FAILED``, which skips
    the outer --llm-max-attempts loop.
    """
    if combiner is not None:
        ensure_account(combiner)
    if len(model_reviewers) == 1:
        drafts = [when_served(ctx.sleep, lambda: review_with_turn_retries(
            model_reviewers[0], ctx, TURN_FAILED_REVIEWER_ATTEMPTS))]
    else:
        drafts = when_served(ctx.sleep, lambda: run_parallel(
            model_reviewers, ctx, on_progress))
    ctx.drafts.extend(drafts)
    if on_drafts is not None:
        on_drafts(drafts)

    if combiner is None:
        if len(drafts) != 1:
            raise SystemExit(
                "several model reviewers require --combine-model to merge their drafts")
        final = drafts[0]
    else:
        logger.info("combine stage: %s merging %d draft(s)", combiner.name, len(drafts))
        final = when_served(ctx.sleep, lambda: review_with_turn_retries(
            combiner, ctx, TURN_FAILED_COMBINER_ATTEMPTS))
    fixed = hide_scope_block(final.message)
    return final if fixed == final.message else replace(final, message=fixed)
