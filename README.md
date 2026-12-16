# Fairy

LLM tools for development forges, talking to the forge through
[gcli](https://sr.ht/~herrhotzenplotz/gcli/):

* **Forgejo Fairy** (`fairy.py`) reviews and assists pull requests.
* **Mail Fairy** (`mail_fairy.py`) mirrors mailing-list replies onto forge threads.

Send a pull request if something doesn't work or looks ugly or is aisloppy.
Make sure it's readable, reviewable and tested!

## Self tests

From the repository root, run the whole suite:

    python -m unittest discover -s tests -b

or a single module:

    python -m unittest -b tests.test_mail_fairy

Many tests exercise error paths on purpose; `-b` hides the stderr
diagnostics they provoke (unittest replays them for failing tests).
The tests are offline: no forge, API keys or podman host needed.

## Forgejo Fairy

Note: Forgejo Fairy is under heavy development and this codebase has not been cleaned up yet!

The state of every PR and issue is one JSON ticket file whose state is
the *directory* it sits in (`~/.fairy/db/<forge~account~owner~repo>/`:
`requests/ queued/ llm/ reviewed/ outgoing/ posted/ skipped/ ...` --
`mv` is a state change, `ls | wc -l` is a statistic; `filedb.py` is the
thin atomic API). `configurator.py` takes the per-side configuration
directly as options -- shared ones first, then a `--prs` and/or
`--issues` section per side; `./configurator.py --help` documents them
all, and a side's `--log-file` is the shared agent+worker log the UI
tails. It validates them and records them in the db root's
`config.toml`; the three processes cooperating over the directories
all take only `--db-root` and configure themselves from that file.
One db root is one config: each configurator run replaces the whole
file, so exactly one invocation owns a root -- a deployment that
configures the sides of a repo separately uses a separate root per
side. With `pip install
watchdog` the processes react to new files within 100ms; without it,
or when a watch cannot be set up (logged), they poll every second:

- `agent.py` (one per repository, PRs and issues together, one shared
  gcli cache): lists the forge, runs the gates, creates tickets in
  `queued/` (attention outcomes get their own dirs: `ci-blocked/`,
  `merge-ready/`, `awaiting-approver/`), applies the skip backoff and
  `--limit`, posts `outgoing/` verdicts (guard-checked), reaps dead
  workers and prunes. `--loop N` to daemonize: every N seconds (give
  or take 10%, at random) one listing per side asks the forge for
  its updates since the last pass, and the pass covers those, or
  everything hourly (CI results and
  expiring waits move nothing on the forge; the CI of a skipped PR
  that all passed is asked for once a day), so N can be a few
  seconds. Default is one full pass (cron style); `--drain N` runs the worker inline for a
  self-contained one-shot, N tickets concurrently; `--dry-run` logs
  what would be posted. Side options on its command line override the
  config.toml values like the worker's do.
- `worker.py`: claims `queued/` tickets (flock + rename; the held lock
  is its liveness signal), runs the LLM wrapper, writes the verdict to
  `reviewed/` / `skipped/` / `error/`. `--parallel N` reviews N
  tickets concurrently; running several workers composes too. Side
  options on its command line override the config.toml values for
  this run (e.g. a different `--llm-review-cmd`; before a `--prs` /
  `--issues` marker they apply to both sides, after one to that side).
- A provider's exhausted balance or usage window (codex's plan limit,
  z.ai's 1113/1308/1310, grok's 402, an agy bucket, Gemini's daily
  quota) holds that account for every fairy process on the machine,
  recorded under `~/.fairy/account_log/`, for 12 hours
  but not beyond the reset the provider named; a ticket whose
  every reviewer is held waits in `queued/` until the first is due. Delete
  the account's file there to release it earlier, e.g. after buying
  credits.
- `fairy_tui.py` (optional): a pure view; every key is a file
  operation on the same db.

A human moves any reviewed verdict out whenever they choose (`y` in the
TUI, `agent.py --ask` for the classic per-verdict terminal prompt, or
plain `mv reviewed/pr-N.json outgoing/`); with `--auto-mode` in a side's
options the agent promotes actionable verdicts itself, with
`--vetted-auto-mode` only those the wrapper's vetter passed, the rest
wait for the human as without either flag. So does a verdict finished
while a sample evaluation (`R`, `2r`..`9r`) of its item was pending:
the operator who asked for several reviews picks one. A send the forge refuses
(the item moved since the review) parks the verdict in `reviewed/`
with the reason for the operator's `Y`, `r` or `s`; only under
`--auto-mode` is an agent-sent one re-queued for a fresh review
instead, and only there does the scan re-review a changed item whose
verdict stands.

`--halt-keyword WORD` in a side's options is the emergency stop for
anyone with a forge account: the moment the scan sees the word in any
item's body or discussion the agent writes `halted` into the db root
(or the file `--halt-file` names; the same path in every repository's
config halts them all), naming who posted it where, and agent and
workers do nothing further -- no review, no post, not even an
operator's `y` -- until the operator removes that file. A review
already running has its containers -- the CLI agent's too -- paused for
inspection within a second and stops; its ticket returns to
`queued/` for after the halt is lifted.

The reviewer (`pr_review_wrapper.py`) receives the PR data and returns one
structured JSON review. Inside it runs a pipeline: an optional cheap triage
pass (skip / helpful reply / engage; it can also honor the PR author's model
requests within `--allowed-model`), then one or more model reviewers (run
concurrently), then -- when there is more than one -- a combiner model that
verifies and merges the drafts, then an optional vetter model (`--vet-model`)
that judges whether the verdict and the branches it declares can be
posted without an operator looking first (nothing offensive, malicious or
advertising; authorship and licensing of the branches' commits in order) and
records `hold_for_human_inspection` plus its reason on the ticket; a
triage helpful reply is vetted the same way. A verdict that would open
more than one pull request, push more than
three branches or carry more than 512 KiB of git bundles is held
without asking the vetter. Every backend (OpenAI, Anthropic, z.ai GLM)
implements the same small `Reviewer` interface (`llm_review_api.py`):
`review(ctx) -> Review`. The stages are plain Python in `review_pr`, so
adding, removing or reordering them is an edit, not a restructuring.

models can fail to review a PR about crashes or undefined behavior with
("flagged for possible cybersecurity risk"). use `--cyber-fallback-model`
to select an alternative model for cases that are refused by your main model
you can use `--fallback-model PROVIDER:MODEL[@EFFORT]` for other failures


### Using fairy with your project

1. Configure a gcli account for your fairy user.
2. Put API keys in the environment or `.env`: `OPENAI_API_KEY`, plus
   `ANTHROPIC_API_KEY` / `ZAI_API_KEY` when those providers are used.
3. Clone your repository next to fairy and add the PR head refs
   (used for patch generation and available inside the review container).
   The user agent lets your forge admin tell fairy's fetches from crawlers:

       git config --add remote.fforge.fetch '+refs/pull/*/head:refs/remotes/fforge/pr/*'
       git config http.userAgent forgejo-fairy
       git fetch fforge

4. Write a project-facts file: what your build/test system is and the
   project-specific review rules the models must know. Commit it to your
   project's default branch as `fairy/project_facts.md`.
5. Provision a podman host (below) so the models get a shell.
6. Copy `fairy-ref.sh` to your own launcher and adjust `--owner`, `--repo`,
   `--forge-type`, `--gcli-account`, `--patch-repo`, the models, and your
   forge's labels (`--triage-label`, repeatable). To run fairies for several
   repositories concurrently, give each launcher its own `--cache` and
   `--debug-response-dir`.

### Using fairy with GitHub

Pass `--forge-type github` and pick one of two credentials:

* **A token.** A classic or fine-grained PAT in a gcli account, selected
  with `--gcli-account`. Fairy posts as that account, so it cannot approve
  pull requests the account opened itself (GitHub refuses self-approval).
* **A GitHub App.** `--github-app-id` and `--github-app-key <pem>`.
  Installation tokens are minted and renewed automatically;
  `--github-app-installation` is only needed when the app has more than one
  installation. `--self-login 'your-app[bot]'` is required -- installation
  tokens cannot read `/user`, and without its own login fairy re-posts its
  comments on every run. The app is its own identity and can approve
  anyone's pull requests. Permissions: Issues and Pull requests read+write,
  Contents read, Checks read; newly added permissions count only once the
  installation owner accepts them.

CI is read from both the Checks API (GitHub Actions reports only there) and
the commit-status endpoint (third-party CI) and merged.

### Interactive TUI

`fairy_tui.py` (requires `pip install blessed watchdog pygments`) shows the
filedb of one or more repositories in a 4-pane terminal UI: statistics
(the per-state file counts), the ticket list, a merged tail of the
agent/worker log files, and the rendered review message with its label
changes. It is a pure view -- start the agent and worker processes
separately and point the TUI at the same db roots (`configurator.py`
writes a `config.toml` into each root naming the repo and the log
files, which are tailed automatically; `--tail FILE` adds extras):

    ./fairy_tui.py --db-root '<a repo's filedb root>' \
        --db-root '<another repo's filedb root>' \
        --log-file fairy_tui.log

The list is a table over the ticket files: select any row and act on
it at any time; every action is a rename or a `requests/` file, so the
UI can quit and restart freely. The full pane, key, lens and mouse
reference lives in [README-TUI.md](README-TUI.md); see
`fairy-ui-ref.sh` for a launcher example.

![fairy_tui](https://ffmpeg.org/~michael/fairy-ui-2026-08-23.png)

The agent and the TUI also run without any reviewer, as a read-only
view of the forge: [README-NO-LLM.md](README-NO-LLM.md).

### Self-hosted Podman container

The LLM's shell tool runs in an ephemeral Podman container on an ssh host
(local, a VM, or in the cloud). Every model in a review gets a fresh
container (no reuse) with a full dev toolchain and internet access, removed
once its pass ends; `--shared-containers` gives triage, the reviewers and the
combiner one shared container instead, the vetter always gets its own. Egress
to your LAN is blockable out-of-band (see "Blocking LAN egress" below).
Repos are filled from host-local mirrors, so no multi-hundred-MB `.git`
crosses the wire per review. Containers run with `--pids-limit`,
`--security-opt=no-new-privileges`, a seccomp profile that denies the
namespace, mount and keyring syscalls (podman's default minus those,
installed by `provision_remote.py`), and `--userns=nomap`, so root inside the
container is a subordinate uid of the podman account that owns nothing of
the account itself; a device node passed to the container (`gpu=`,
`device=` in the host spec) needs an ACL granting that uid access.

Prerequisite, once, as root on the host: install `podman`. Nothing else --
no `podman.socket`, no lingering; fairy uses rootless podman purely over ssh
(`ssh DEST podman ...`).

Provision the host (build the image, install the seccomp profile, seed one
bare mirror per repo);
idempotent, safe to re-run, and best called at the top of your launcher so
the image and mirrors stay current:

    ./containers/provision_remote.py --ssh fairy@HOST \
        ~/forgejo_fairy/ffmpeg ~/forgejo_fairy/all_ffmpeg

A review run never builds the image itself: it errors if the image is missing
and otherwise reuses it as-is. A host that only runs a CLI backend's
container (`--codex-host` and the like) is provisioned with
`--no-review-image` plus that backend's `--<binary>-bin` flags. Repo commits need no re-provision; each review
syncs the checkout's current HEAD into the mirror automatically.

Then point the reviewer at the host, either directly:

    ./pr_review_wrapper.py --podman --shell-host fairy@HOST \
        --repo-root ~/forgejo_fairy/ffmpeg \
        --extra-repo-root ~/forgejo_fairy/all_ffmpeg ...

or via the pipeline, which injects `--podman --shell-host` for you:

    ./configurator.py ... --prs ... --podman-host fairy@HOST

Add `--podman-ssh-identity KEY` if the key is not offered by your ssh agent /
`~/.ssh/config`. A non-standard ssh port goes in the host spec, e.g.
`--podman-host fairy@HOST,port=17022` (same for `--shell-host`,
`--codex-host`, `--agy-host` and `--grok-host`); provision such a host
with `provision_remote.py --port`.
`--codex-host` and the like are repeatable: each pass runs on the first
host that answers.
The LLM's shell runs over a single persistent
`ssh DEST podman exec -i` pipe into an in-container agent
(`containers/fairy_agent.py`) speaking a small JSON protocol, so there is no
per-command ssh handshake and no shell-quoting of model output.

#### Blocking LAN egress (optional)

A review runs untrusted PR code, so the container should not be able to reach
your LAN (routers, other hosts, internal services) while it keeps internet
access, which is useful during review. `containers/setup_host.py` installs a
host nftables rule that drops the podman account's new connections to
RFC1918 / link-local / CGNAT and to the host's own addresses (loopback
included, so no ssh to the host's sshd) and lets everything else
through. Dry-run, then
apply as root on the podman host, naming every account that runs containers
(the review account and each CLI backend's account); one ruleset covers them
all:

    python3 containers/setup_host.py --rootless-user SANDBOX_ACCOUNT --rootless-user CLI_AGENT_ACCOUNT
    sudo python3 containers/setup_host.py --rootless-user SANDBOX_ACCOUNT --rootless-user CLI_AGENT_ACCOUNT --apply

The rule is keyed on the accounts' uids (rootless podman's slirp4netns/pasta
forwards container egress from a socket owned by that uid) and their
subordinate uids from `/etc/subuid` (what a process escaping a
`--userns=nomap` container runs as), so it is bypass-proof from inside the
container. `--apply` also installs a systemd unit that reloads it on boot.

- `SANDBOX_ACCOUNT` must be **dedicated** to running review containers: every
  LAN connection it opens is dropped, so it must not also run the fairy
  orchestrator or anything else that needs the LAN.
- Whatever drives the review reaches the container over inbound ssh to the
  host (the sshd socket is root-owned, not the sandbox uid), so it is
  unaffected; the sandbox account only receives connections and fills mirrors
  locally -- it never originates LAN egress.

### Ensemble (multiple models + verify/combine)

`--model` is the main pass; add more reviewers with
`--extra-model PROVIDER:MODEL` (repeatable) and merge with
`--combine-model PROVIDER:MODEL` (required once there is more than one
reviewer). Provider prefixes: `openai:`, `anthropic:`, `zai:`,
`openrouter:` (any OpenRouter model id, e.g.
`openrouter:stealth/space-bunny-alpha`, via `OPENROUTER_API_KEY`),
`gemini:` (Google's Gemini API via `GEMINI_API_KEY`),
`chat-completions:` (a server speaking the OpenAI Chat Completions API,
e.g. a self-hosted model: `chat-completions:MODEL:base-url=URL`, with
`:api-key-env=VAR` when it wants a key, `:temperature=NUMBER`),
`codex:`, `agy:`, `grok:`. Each reviewer gets its own isolated container shell; the
model reviewers run concurrently (`--concurrency PROVIDER:COUNT` caps how
many calls one provider gets at a time, across every fairy process on the
machine).

    ./pr_review_wrapper.py \
        --podman --shell-host fairy@HOST \
        --repo-root ~/forgejo_fairy/ffmpeg \
        --triage-model openai:gpt-5.4-mini \
        --model openai:gpt-5.4 \
        --extra-model anthropic:claude-opus-4 \
        --extra-model zai:glm-5.4 \
        --combine-model openai:gpt-5.4

### Codex backend

`codex:MODEL[@EFFORT]` (e.g. `codex:gpt-5.6-sol@high`; efforts `none`, `low`,
`medium`, `high`, `xhigh`, `max`, `ultra`) runs the pass through the codex CLI.
Codex runs in an ephemeral container on `--codex-host` (a podman host, same
spec syntax as `--shell-host`), never on the wrapper host. A `codex:` spec
without `--codex-host` is a hard error at startup; there is no local codex.
Through the pipeline, pass `--codex-host` and `--codex-home` in the
configurator's `--prs` section; they are forwarded to the wrapper
alongside `--podman-host`/`--shell-host`.

Build the thin codex image once from `containers/Containerfile.cli` (bakes a
pinned codex binary and its codex-code-mode-host; `--codex-bin` is the codex
in-container path, `--codex-image` its tag) and `codex login` once as fairy's
own account. `--codex-home DIR`
is the wrapper-side login: its `auth.json` is `podman cp`'d into the
container per run. Catalogs can be version-specific;
`tools/refresh_codex_catalog.sh` refreshes it through the pinned container binary
(diff to review, explicit confirmation, `~` backup).

The security model matches the API backends -- the model can execute only
inside the review containers, never on the wrapper host: codex runs with
as much disabled as possible in a separate container. Codex's own egress
is limited to the OpenAI API + token refresh. There is no direct connection
between the codex and review containers. Cap concurrent passes with
`--concurrency codex:N`.

### Antigravity backend

`agy:MODEL[@EFFORT]` (e.g. `agy:claude-opus-4-6-thinking@high`; efforts
`low`, `medium`, `high`, `max`; `agy models` lists the models the
subscription offers) runs the pass through Google's Antigravity CLI in
headless mode, on the subscription of the Google account it is logged in
as. Like every CLI agent it runs in an ephemeral container on `--agy-host`, never on
the wrapper host; an `agy:` spec without `--agy-host` is a hard error at
startup. Through the pipeline, pass `--agy-host` and `--agy-home` in the
configurator's `--prs` section.

Build the thin agy image once with `provision_remote.py --agy-bin` (bakes
a pinned agy binary from `containers/Containerfile.cli`; `--agy-bin` is
the in-container path, `--agy-image` its tag). Log in once with an
interactive `agy` as fairy's own account and keep the
`antigravity-oauth-token` it writes under `~/.gemini/antigravity-cli` in
`--agy-home DIR` on the wrapper host: it is `podman cp`'d into the
container per run, and a token agy rejects is set aside as
`antigravity-oauth-token.invalid` until a human logs in again.

The security model is every CLI agent's: agy's own shell, file and web tools stay
auto-denied, the MCP shell into the review containers is the only tool
granted, and agy's egress is Google's API. Cap concurrent passes with
`--concurrency agy:N`.

### Grok Build backend

`grok:MODEL[@EFFORT]` (e.g. `grok:grok-4.7@high`; efforts `low`, `medium`,
`high`, `xhigh`; `grok models` lists the models the subscription offers)
runs the pass through xAI's Grok Build CLI in headless mode, on the
subscription of the account it is logged in as. Like every CLI agent it runs in an
ephemeral container on `--grok-host`, never on the wrapper host; a `grok:`
spec without `--grok-host` is a hard error at startup. Through the
pipeline, pass `--grok-host` and `--grok-home` in the configurator's
`--prs` section.

Build the thin grok image once with `provision_remote.py --grok-bin` (bakes
a pinned grok binary from `containers/Containerfile.cli`; `--grok-bin` is
the in-container path, `--grok-image` its tag). Log in once with
`grok login` as fairy's own account and keep the `auth.json` it writes
under `~/.grok` in `--grok-home DIR` on the wrapper host: it is
`podman cp`'d into the container per run, and a login grok rejects is set
aside as `auth.json.invalid` until a human logs in again. Run nothing but
the login on the wrapper host: a grok prompt sends the instruction files
it finds there (`CLAUDE.md`, `AGENTS.md`) to xAI.

To bill the xAI API instead of the subscription, put an API key in a file
`api_key` in `--grok-home DIR`: it is used in place of `auth.json`.

Several accounts are written as one model spec, `A|B`, e.g.
`grok:M|grok:M:grok-home=DIR2:allowance-limit=0.9`: a review runs on the
first that has not used its `allowance-limit` share (default 1) of its
usage allowance. With a limit above 1 the account stays in use once the
allowance is spent, until the provider refuses.

`:peak-hours=6-10/mon-fri` skips a reviewer in those hours (UTC, days
optional).

`:mandatory=yes` on a draft reviewer makes the review wait while that
reviewer's hosts do not answer; without it the review goes on without
that reviewer. In `A|B` it is given on `A`.

`:api-key-env=VAR` takes the API key of an `openai:`, `anthropic:`, `zai:`,
`openrouter:` or `gemini:` reviewer from `VAR`. An `openai:` reviewer on
another key has no vector store search.

A run with a `grok:` reviewer gives every reviewer at most 150 KB of patch
and 150 KB of source inline.

The security model is every CLI agent's: of grok's own tools only the two that call
MCP tools remain, they are denied every file, and the MCP shell into the
review containers is the only tool they can call. Cap concurrent passes
with `--concurrency grok:N`.

### Static data and vector stores

Each set of static data given to the models is a git repository: source
repos, manually maintained ones, or generated ones (e.g. a tool dumping every
bug-tracker issue as a JSON file). With `--use-vector-store-search` each
repo's HEAD is indexed into an OpenAI vector store for `file_search`.

OpenAI allows max 2 vector stores per request, so you cannot attach one store
per repository; aggregate the rest as subtrees of one repo (that is what
`all_ffmpeg` is). Be warned that OpenAI vector stores are fragile: uploading
the wrong file can poison them. That is an OpenAI bug, not something we can
fix.

## Simulating past PRs (offline replay / A-B)

`simpast-runs/run.sh` replays historical PRs through the real reviewer under
`--simulate-past`, so prompt / model changes can be
compared without touching the live forge. It reviews a set of PRs at a fixed
cutoff against a cutoff-prepped mirror (a clone with master rewound to
`CUTOFF` and each PR's head pinned at the `--patch-pr-ref-template` ref),
runs N samples per "arm" (a git ref whose `llm_prompt.py` is swapped in), and
writes each cell's stream to `OUTROOT/<arm>_<i>/run.log` plus every OpenAI
call's JSON to `openaidebug/`.

`--simulate-past` rewinds git history but cannot time-travel the live forge:
PR open/closed state and CI status are read as they are now. Most replayed
PRs have since merged, so the harness passes `--force-review-non-open`;
without it they would skip as `not open`. Swap in currently relevant PRs
(with a matching mirror and `CUTOFF`) as old ones age out.

Config is via env (the script header lists all knobs); defaults are the
standard 4-PR FFmpeg suite:

    PRS, CUTOFF, PATCH_REPO, EXTRA_REPO   what to replay
    SAMPLES, PAR                          repeats and concurrency
    PODMAN_SSH                            the Podman host (see above)

    # 4-PR suite, 3 samples, current prompt; PAR=1 keeps a single
    # host from being swamped
    OUTROOT=simpast-runs/podman SAMPLES=3 PAR=1 PODMAN_SSH=fairy@HOST \
      bash simpast-runs/run.sh HEAD

## Mail Fairy

Scans a maildir from a mailing list and posts replies onto the matching pull
request and issue threads via gcli. It detects replies from In-Reply-To
header trees (so it needs more than one mail), checks and caches previously
posted comments to avoid duplicates, can strip or skip full quotes, strips
mailman footers, and prefixes each message with author, date and a clickable
link to the mailman3 / lore archive.

    ./mail_fairy.py \
        --maildir ~/mail/ffmpeg/dev \
        --owner FFmpeg --repo FFmpeg \
        --forge-base-url https://code.ffmpeg.org \
        --gcli-account mf \
        --max-age-days 14 \
        --manual -v

## Tools

`tools/match_prs_to_master.py` tells you which commits and/or PRs have
already landed on a base branch, using hash, patch-id, subject and dates, so
it recognizes slightly amended patches while favoring better matches. It only
needs git (and the fforge PR refs above); with `--gcli` it also asks the
forge for each PR's real open/closed/merged state (slower).

    match_prs_to_master.py \
        --base origin/master \
        --pr-glob 'refs/remotes/fforge/pr/*' \
        --release-glob 'refs/remotes/fforge/release/*' \
        --since '6 months ago' \
        --verbose

`tools/watch_pr_review.py` keeps a Claude Code session working on a PR: it
hands the session fairy's reviews with moderate or major issues, tells it about
new comments, and cleans up after the merge. `ls ~/.fairy/watchers` lists the
running watchers. Tell the session:

    Run <forgejo_fairy>/tools/watch_pr_review.py --pr 12345 from your
    worktree and follow what it tells you.

## Supported forges

* Forgejo
* GitHub
* GitLab (untested)
* Gitea (untested)

Labels on Forgejo and Gitea need gcli built with three patches on top
of 2.13.0-devel; stock gcli (<= 2.12.0) sends the label id as a JSON
string, which newer servers take for a label name and silently attach
nothing, and it only resolves the repository's own labels, so org-level
labels are unreachable:

* `gitea: send issue label ids as JSON numbers, not strings`
* `gitea: also look up org-level labels by name`
* `gitea: remove issue labels by name, not by id` -- Forgejo 16.0.6
  resolves a numeric id in the remove path only among the repository's
  labels, so removing an org-level label by id fails with 422 "label
  does not exist".

## License

GPL v2, with removable clause that allows us to change to a different version
of the *GPL in case that's where the community wants to go.
