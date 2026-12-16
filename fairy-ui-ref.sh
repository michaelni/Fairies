#!/bin/bash
# Copyright (C) 2026 Michael Niedermayer
#
# This file is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation.
#
# This file is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License version 2 for more details.
#
# Additional permission:
#
# Michael Niedermayer is permitted to relicense this file, in whole or
# in part, under any version of the GNU General Public License, the GNU
# Affero General Public License, or the GNU Lesser General Public License
# published by the Free Software Foundation.
#
# This additional permission is personal to Michael Niedermayer.  It is
# not transferable and does not grant any other person permission to
# relicense this file under a different license.
#
# This additional permission may be removed from modified copies of this
# file.  Removal of this additional permission does not affect the
# licensing of the file under the GNU General Public License version 2.

set -euo pipefail

# Adjust these to your project (README "Using fairy with your project").
OWNER=example-owner
REPO=example-repo
GCLI_ACCOUNT=example-account
REPO_URL=https://forge.example.org/$OWNER/$REPO.git
REPO_CLONE=$REPO
BRANCH=main
MODEL="openai:gpt-5.6@high"

cd "$(dirname "$0")"

# Clone-if-missing with the layout --patch-repo needs: an fforge
# remote whose refspec also fetches refs/pull/*/head as fforge/pr/*.
# PR head SHAs must resolve locally for git format-patch, and a
# default clone never fetches pull refs (README "Using fairy with
# your project", step 3).
ensure_repo() {
    [ -d "$1" ] || git clone --origin fforge "$2" "$1"
    git -C "$1" remote get-url fforge >/dev/null 2>&1 || \
        git -C "$1" remote add fforge "$2"
    git -C "$1" config --get-all remote.fforge.fetch | grep -qF refs/pull || \
        git -C "$1" config --add remote.fforge.fetch \
            '+refs/pull/*/head:refs/remotes/fforge/pr/*'
    git -C "$1" config http.userAgent forgejo-fairy
    (cd "$1" && git checkout "$BRANCH" && git fetch fforge && git pull --rebase)
}

ensure_repo "$REPO_CLONE" "$REPO_URL"

# One agent + one worker per repository (both kinds of a repo share the
# process and its gcli cache), the TUI as a pure view over the same
# filedbs: one --db-root variable per repo ties the processes together
# (the names match what configurator.py would derive by default).
# Only configurator.py takes the side options -- shared ones first,
# then a --prs / --issues section per side; it records them, with the
# shared --log-file, in the db root's config.toml, where agent and
# worker read their configuration and the TUI what to tail. It runs in
# the foreground before the daemons, so they all see the same, current
# config. Every repo gets its
# own --debug-response-dir because the processes run concurrently and
# would otherwise race on the shared default; the gcli cache pickle
# needs no such flag, its default is already derived per side.
# A further repository repeats the block from DB= to the two supervise
# lines with its own values and adds its --db-root to the TUI.
# Extra arguments ($*) go to fairy_tui.py itself.
COMMON=(--gcli-account "$GCLI_ACCOUNT" --verbose 2)
DB="$HOME/.fairy/db/gitea~$GCLI_ACCOUNT~$OWNER~$REPO"
WRAP_TAIL="--use-vector-store-search --verbose --web-search live --max-tool-calls 100"

PR=(
    --patch-repo "$REPO_CLONE"
    --triage-label 'important,enhancement,fix/bug,fix/regression,small,resolution/invalid,API,API major,needs sample,needs docs,needs testing,resolution/duplicate'
    --llm-review-cmd "./pr_review_wrapper.py
        --repo-root $REPO_CLONE
        --model $MODEL
        --debug-response-dir openaidebug
        $WRAP_TAIL"
    --min-age-days 56
)
ISSUES=(
    --patch-repo "$REPO_CLONE"
    --triage-label 'repro/yes,repro/no,repro/no(env),repro/flaky,needs info,needs sample,bug,enhancement,regression,resolution/duplicate,resolution/invalid,resolution/external,resolution/fixed'
    --llm-review-cmd "./pr_review_wrapper.py
        --repo-root $REPO_CLONE
        --triage-model openai:gpt-6-luna --vet-model openai:gpt-6-luna
        --triage-service-tier flex
        --model $MODEL
        --service-tier flex
        --debug-response-dir openaidebug-issues
        $WRAP_TAIL"
)

mkdir -p logs
./configurator.py --db-root "$DB" \
    --owner "$OWNER" --repo "$REPO" "${COMMON[@]}" --log-file "logs/$REPO.log" \
    --prs "${PR[@]}" --issues "${ISSUES[@]}"
# Codex model catalogs carry the models' prompts: nothing refreshes
# them automatically. Verify each login's cache exists before anything
# starts; the operator refreshes by hand with
# tools/refresh_codex_catalog.sh (shows the diff, keeps a ~ backup).
# A codex deployment sets CODEX_HOMES to its login dirs.
case "$MODEL" in codex:*)
    for h in ${CODEX_HOMES:?set CODEX_HOMES to the codex login dirs}; do
        [ -r "$h/models_cache.json" ] || \
            { echo "no codex model catalog in $h" >&2; exit 1; }
    done
    ;;
esac

# A daemon that exits -- killed by earlyoom, say -- is started again
# after a pause; the EXIT trap below ends the supervisor, which takes
# its daemon down with it.
supervise() {  # console-file command...
    local console=$1 daemon=
    shift
    (
        trap 'kill $daemon 2>/dev/null; exit' TERM
        while :; do
            "$@" & daemon=$!
            wait $daemon && status=0 || status=$?
            echo "$(date '+%F %T') $1 exited with status $status; restarting in 10s"
            sleep 10 & wait $! || :
        done
    ) >"$console" 2>&1 &
}

# console output goes to .console files: a backgrounded process's
# stderr handlers would otherwise scribble over the blessed screen
supervise "logs/agent-$REPO.console" ./agent.py  --db-root "$DB" --loop 3000
supervise "logs/worker-$REPO.console" ./worker.py --db-root "$DB" --loop 3000
trap 'kill $(jobs -p) 2>/dev/null' EXIT

./fairy_tui.py --log-file fairy_tui.log \
    --db-root "$DB" \
    $*
