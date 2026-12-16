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
REPO_CLONE=$REPO
BRANCH=main

cd "$(dirname "$0")"

(cd "$REPO_CLONE" && git checkout "$BRANCH" && git fetch fforge && git pull --rebase)

# Issue helper: repro / bisect happens inside the podman container (add
# --podman-host 'x86_64=USER@HOST,gpu=nvidia.com/gpu=0'), duplicate search
# uses the exported-issue
# vector store. Triage runs on GPT-5.6-luna@medium, the full pass on
# GPT-5.6@high; both on the flex tier. Verdicts wait in reviewed/ by
# default; put --auto-mode in the --issues section to let the send pass
# post them. Extra arguments ($*) go to agent.py itself.
# configurator.py writes the db root's config.toml the agent then runs
# from. One db root is one config: the configurator writes the whole
# file, so this issue-only deployment has its own root, separate from
# fairy-ref.sh's PR root.
DB="$HOME/.fairy/db/gitea~$GCLI_ACCOUNT~$OWNER~$REPO-issues"
./configurator.py --db-root "$DB" \
    --owner "$OWNER" --repo "$REPO" \
    --gcli-account "$GCLI_ACCOUNT" \
    --verbose 2 \
    --issues \
    --triage-label 'repro/yes,repro/no,repro/no(env),repro/flaky,needs info,needs sample,bug,enhancement,regression,resolution/duplicate,resolution/invalid,resolution/external,resolution/fixed' \
    --llm-review-cmd "./pr_review_wrapper.py
        --repo-root $REPO_CLONE
        --triage-model openai:gpt-6-luna --vet-model openai:gpt-6-luna
        --triage-service-tier flex
        --model openai:gpt-5.6@high
        --service-tier flex
        --use-vector-store-search
        --verbose
        --debug-response-dir openaidebug
        --web-search live
        --max-tool-calls 100"
./agent.py --drain --db-root "$DB" $*
