# fairy_tui.py — the operator's table over the filedb

The TUI is a pure view. The agent scans the forge and sends verdicts,
the worker runs the LLM reviews; both write ticket files into the
filedb, and every row here is one of those files — the state IS the
directory name. The TUI never talks to the forge or the LLM: each key
is a file rename or a small `requests/` file, so it can be quit and
restarted at any time without losing anything, and it can run beside
any number of agents and workers or none at all.

    ./fairy_tui.py --db-root '<a repo's filedb root>' \
        --db-root '<another repo's filedb root>' \
        --log-file fairy_tui.log

One `--db-root` per repo; the PR and issue sides of one repo share a
filedb. `configurator.py` writes a `config.toml` into the root naming
the repo and the sides' `--log-file`s, which are tailed into the log
pane automatically;
`--tail FILE` adds extra files, and
`--save-dir DIR` sets where `e`/`E` exports land (default: cwd).
`fairy-ui-ref.sh` is a complete three-process launcher example.
Requires `pip install blessed watchdog pygments`.

## Panes

Four panes, dividers draggable with the mouse, `Tab` or a click moves
focus, arrows / `PgUp` / `PgDn` scroll the focused pane, `Home` /
`End` jump to its top / bottom (on the list: cursor to the first /
last row).

- **Σ stats** — elapsed time, how many reviewed verdicts await you,
  and per-repo counts per state. `merge-ready=N/M` folds
  `awaiting-approver` in: `M` PRs need a human to press Merge, of
  which `N` were approved by fairy (the rest, shown as `merge-ready*`
  in the list, were approved by someone else). A red `PAUSED` appears
  while `p` holds back new reviews, a red `HARD PAUSED` while `P` holds
  the daemons stopped, a red `HALTED` with the reason
  while a repo's `halted` file exists (see `--halt-keyword`, `--halt-file`);
  remove the file to resume. The last ten log lines at CRITICAL level,
  failures that need a human such as codex rejecting its login, are
  listed in red under the header until `c` clears them.
- **☰ list** — the table. Columns: `▶` marks reviewed rows, kind,
  repo (only when sides span several), `#number`, the status letters
  followed by an orange `»` for a review that persists git branches
  (red when one opens a PR), state, llm, age, age of the last activity by
  someone who has merged PRs, the author who opened the item (10
  characters), title. The title bar
  shows the active lens, the bottom bar the keys.
- **≣ logs** — merged tail of every side's agent/worker log plus the
  TUI's own, one padded source tag per line, level-colored. `d`
  switches this pane to the cursor PR's patches or merge diff — the
  same views `m` offers, so a diff and the review can sit side by
  side.
- **¶ message** — the selected ticket: the action `y` would perform,
  a `vetted, may be posted:` / `vetted, hold for human inspection:`
  line with the reason when the
  wrapper's vetter judged the verdict,
  then the discussion with the review at its end, where posting will
  put it, marked `NOT POSTED` until it is; once posted it sits in the
  thread at the time it was sent. A review that closes the PR or issue
  says so in red next to that mark, before and after posting. Below the review, each
  branch the review persists: name, push mode, the PR it would open
  with its description, and its commits, each under its own hash and
  author (`b` switches a force push to the range-diff against the
  published branch it would overwrite); a branch that shares no
  history with the forge is captioned `orphan branch` — `y`
  publishes them along with the review. The message names every
  branch it publishes; delete a branch's mention from the message
  (`o`) and `y` posts the review without publishing that branch, or
  opening its PR. The
  thread is kept current
  by the agent's scan, with your `i` notes in it at their time; a
  `── sampled for the review … ──` line marks
  the end of the thread the review was given; reviewers may read
  later entries on the forge. `m` switches a PR to its patches or its
  merge diff, syntax- and diff-colored from the side's local
  `patch-repo` mirror.

## The list

**States** are the filedb directories: `requests`, `queued`, `llm`
(the llm column names the wrapper stage: triage/review/combine),
`reviewed` (awaiting you), `outgoing` (you pressed y; the send pass
posts it), `posted`, `skipped`, `cancelled`, `ci-blocked`,
`merge-ready`, `awaiting-approver` (displayed `merge-ready*`),
`error`, plus `invalid` for an unparsable file. A cancelled row whose
PR turned out merged displays as `merged`. A `+` after `queued`/`llm`
marks a force-requested review (`r`/`R` or `--force-review`):
prepared first and claimed by the worker ahead of the scan's own
queue. A state suffixed `?` means
the last poll found the file in no directory — almost always a poll
racing a rename; the row dies only after 10 consecutive misses (both
events are logged).

**The llm column** doubles as a status column: the wrapper stage while
in `llm/`, followed by `.` while its model waits for a concurrency slot and
`o` once it works (a review stage with several model reviewers
shows one glyph per reviewer instead: `.` waiting for its provider's
concurrency slot, `o` running, `O` finished, `x` failed), `requested`
while an `r`/`R` request is pending,
`appr=<age>` on merge-ready rows (how long the merge has waited),
`err=<age>` on error rows (how old the failure is), otherwise the
verdict classification.

**The status letters** between `#number` and the state show the
item's forge status, one character per column, drawn from the agent's
`items/` snapshots — blank until a scan pass has written one. The
colors follow the letter's meaning: green good/confirmed, red
blocking/negative, yellow caution, cyan/blue informational, purple
settled, gray inert.

An open PR shows four columns:

| col | codes |
|-----|-------|
| 1 | `a` (cyan) auto-merge is scheduled |
| 2 | `0`–`9` (green, gray zero) approvals — the latest non-stale review per author |
| 3 | `0`–`9` (red, gray zero) outstanding change requests |
| 4 | a push after fairy's review: `r` (orange) rebased, every patch as reviewed · `P` (red) a patch changed, or the mirror cannot tell |

Column 4 is filled on reviewed, outgoing, posted and skipped rows.

A closed PR shows a single code instead: `M` (purple) merged with
auto-merge scheduled at last sight, `m` (purple) merged — manually,
as far as fairy can tell, `R` (red) rejected: closed, and a mirror
fetched after the close has its patches on no branch, `C` (purple)
closed, not verified against the mirror yet. Column 4 shows the PR's
`resolution/*` label with the issue codes below; on an open PR the push
mark takes precedence.

An issue shows four columns:

| col | codes |
|-----|-------|
| 1 | `O` (green) open · `C` (purple) closed |
| 2 | `B` (red) bug or regression · `E` (cyan) enhancement |
| 3 | reproduction: `Y` (green) yes · `F` (yellow) flaky · `n` (yellow) no, needs an environment the analysis lacks · `N` (red) no |
| 4 | resolution: `d` (yellow) duplicate · `e` (blue) external · `f` (green) fixed · `i` (red) invalid · `w` (gray) wontfix |

Columns 2–4 mirror the issue's `bug`/`regression`/`enhancement`,
`repro/*` and `resolution/*` labels; an unlabeled aspect stays blank.

**Lenses** (`a` cycles): `relevant` (default — everything except
settled rows you never interacted with), `review` (the y-session:
reviewed plus queued/llm/outgoing on their way in and out, and
ci-blocked rows whose CI run waits for you to release it in the
forge), `merge`, `ci`, `actionable`, `all`. A
verdict the agent posted on its own (`--auto-mode`,
`--vetted-auto-mode`) stays in `relevant` and `review` as a `posted`
row until you acknowledge it with `y` or `s`, also once new activity
has moved the item to another row. Every lens but `all` hides a
`skipped` or `cancelled` row while another evaluation of the same
item (`#123`, `#123s1`, ...) is in any other state.

**Sorts** (`t` cycles): `repo` (repo, kind, number; the default),
`status` (actionable first, then the live pipeline, attention,
settled), `number`, `title`, `arrival` (when the agent sampled the
item, latest last). Every sort breaks ties by repo, kind and number.

**The cursor is a key, not an index.** It stays on its PR/issue no
matter how the list reorders, and the highlight is only ever drawn on
that row. If the current lens hides the cursor's ticket (or it is
mid-rename for a tick), no row is highlighted, actions refuse with a
log line, and the message pane keeps showing the ticket so you can
see where it went; the first arrow press summons the cursor back at
its last screen spot. With no selection at all the first listed
ticket is adopted.

## Keys

| key | action |
|-----|--------|
| `y` | apply: hand the reviewed verdict to the agent's send pass (`reviewed/` → `outgoing/`); on a verdict the agent posted on its own, acknowledge it (`s` does the same). The send re-checks that the PR is unchanged since the review (a push that only rebased the series, leaving every patch as it was, does not count); a mismatch returns the ticket with a `send blocked:` note naming when the forge last saw a change, refreshes the thread, and, in manual mode, parks it for you — `r`, `s` or `Y` are the answers. |
| `Y` | post anyway: like `y` but waives the staleness guard once. For a verdict you have read and judged still valid. |
| `s` | skip now: one-shot; the next scan reconsiders the item afresh (earned backoff history is kept). |
| `S` | snooze: like `s` but the item waits out a doubling backoff (min 24h) before it is reconsidered; new PR activity bypasses the wait. |
| `r` | request a fresh, gate-bypassing review of the item. `2r`..`9r` request that many parallel sample evaluations (slots `s1..sN` — refilling slots clobbers earlier samples in them). A pending verdict the request replaces is kept in the filedb's `superseded/`, one file per ticket. |
| `R` | one more evaluation: takes the next FREE sample slot, never touching the base verdict or earlier samples. Each press adds one; capped at `s9`. A verdict finished while a sample is pending is never auto posted. |
| `x` | drop: ticket → `cancelled/`; sticks until new PR activity. On an `llm/` row it cancels the running review: the wrapper stops at the next shell call and the container is torn down. |
| `o` | edit the review message in `$EDITOR` (markdown round-trip; refused while a worker holds the ticket). |
| `i` | add an internal note: `$EDITOR` opens empty; what you write joins the item's discussion for the LLM only, in every later evaluation of the item, never posted. It shows in the thread at its time; `r` asks for the evaluation that sees it. Notes live in the filedb's `notes/`, one file per item; edit that file to remove one. |
| `m` | cycle the message pane: message → the PR's patches (a `git format-patch` per commit; a merge commit, which format-patch drops, appears as `git log` prints it) → its accumulated merge diff, read from the side's `patch-repo` mirror at the base/head SHAs of the item's snapshot (blank until a scan pass, like the status letters). Long lines are clipped, not wrapped. |
| `d` | cycle the logs pane the same way: logs → patches → merge diff of the cursor PR. |
| `b` | toggle the message pane's branch previews between the commits a persisted branch would publish and, for a force push, the range-diff against the published tip. |
| `p` | pause: no new reviews start in any repo, running ones finish; `r` / `R` still queue. Stays in effect after the TUI quits; `p` again resumes. |
| `P` | hard pause: SIGSTOP every agent/worker the launcher started, with their whole subprocess trees; `P` again resumes. Remote containers keep computing — only local processing freezes. Quitting while paused thaws first. |
| `f` | scan the forge now for new or changed PRs and issues, in every repo. |
| `c` | clear the alerts listed under the stats header. |
| `[` / `]` | previous / next patch of the diff on screen — its files, for a merge diff, which has no commits. Acts on the focused pane, or on a diff pane while the focus is elsewhere; `3]` skips three. |
| `{` / `}` | the same, by hunk. |
| `a` / `t` | cycle lens / sort. |
| `/text` | search number, title and state; `Enter` jumps, `Esc` cancels, `n` repeats. |
| `e` / `E` | export the focused pane as painted / in full to `--save-dir`. |
| `?` | help: this file, rendered full-screen; arrows / `PgUp` / `PgDn` / `Home` / `End` scroll, any other key returns. |
| `←`/`→` | in the message or logs pane: previous / next ticket, shown from its top. |
| `0-9` | count prefix for `r`, `[`/`]`, `{`/`}` and arrow scrolling. |
| `q` | quit. |

## Mouse

- **Click a row** to select it; click a pane to focus it.
- **The wheel scrolls the view**, never the cursor; the window snaps
  back to the cursor on the next cursor key.
- **Click-to-copy:** a URL, git hash, `#number`, or the byline's
  author / branch value copies to the primary selection (X11
  middle-click), falling back to the OSC 52 clipboard over a plain
  ssh session — in tmux turn `set-clipboard` on. `#123` copies the
  bare number.
- **⧉ on a commit header** (patches views and branch previews): a
  click anywhere on the header row outside a token copies that whole
  patch — ready for `git am` for a non-merge commit, the `git log`
  text for a merge.
- **⧉ in the message pane's title:** a click there copies the whole
  raw markdown review message (what `o` edits) — ready to paste into
  a mail or forge comment.
- **▸ on a mention** (the discussion's "mentioned this from ..."
  entries): the mentioning text stays folded until a click on the
  header row shows it; a second click folds it again.
- **Dividers** drag.

## What the TUI never does

Post, review, or fetch. `y`/`Y` only stage a ticket for the agent's
send pass, which re-validates before posting; `r`/`R` only write a
request file the agent answers with a fresh ticket; `i` only appends
to a notes file the worker reads. If the TUI dies
mid-anything, the files are exactly where they were.
