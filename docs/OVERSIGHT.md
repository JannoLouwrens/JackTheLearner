# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-04, 00:37 UTC.** HEAD `ba77dd60`.

**VERDICT: ON TRACK**

**Every PASS still holds.** `run verify` exits 0. No gate ignores its
control, no declared control has gone unrun, and every gate replays. The two
PASSes without a control, T0.01 and T0.10, are old and the gap is declared.
The loosening scan (`git log -p --since="2 days ago"` over the registries and
`experiments/tests/`) found only new asserts:
- J37's `run_lost` now turns cut, rc≠0 and episode-less runs into NOT JUDGED.
  Before, a crash at 190K would have been scored from a partial window, so
  this tightens the check (`383a0919`, a mutant that ignores rc is caught).
- J38's eye-race reader has a VOID path, a ruler path and a budget path, and
  the relocation test has a control that must drift (`5fae14ed`, `bea15118`).

No threshold moved, no seed count fell, and no gate gained an `or`.
`champions --check` and `decisions --check` show only known states: D59 is
armed for 12-16 with a default.

Yesterday's work reached Jack. Three published rows were read once and
reproduced:
- W-1 WalkerWalk with Brax PPO: 972.3 / 971.9 / 970.6 against the paper's
  965.9–972.3, with a never-trains twin at 30.0 (`c50874d4`).
- B-7c chunked memory: -175.32, inside -190.9..-154.5 (`f2ab383e`).
- Harness check #2: A_DIFFERS, p1 0.0015 (`0875f2d1`).

Beyond those, J38 built the eye race's arms and reader, and LAB declared its
sleep-pilot rule before the run (`f36ffe3b`). Machine work was S25, the
Kaggle 429 back-off and the regate sweeps. That is a small share, and each
fix was to something that actually broke.

**Free compute was used.** By the working-tree meter, Kaggle W48 stands at
27.68 of 30 h. Yesterday's finding 2 (hours expiring unused) is closed. The
oldest blocker is moving the way PLAN.md wants: T2.01 is FAIL, frees 25,
implementation unchanged for 44 d. But W-1 has now proved the MJX + Brax PPO
path, and the T2.01 re-registration is drafted on it
(`docs/research/prereg/t201_mjx.md`, `dc87af7c`, not frozen).

**The machine is alive.**
- Workers: `ladder.log` shows 57 `iteration end rc=0` on 12-03.
- Regate pushed at 22:47, field_watch at 05:45, review at 06:45.
- The Director stamp is 12-03 06:50, 18 h old.
- The tree is level with origin.
- Disk: `/` at 85%, `/data` at 91% with 14 GB free.

## Findings, ranked

**1. 4.43 Kaggle hours are charged to main's meter but not committed.**
- `git diff --stat` shows `experiments/gpu_budget.json` (+74) and
  `cpu_budget.json` (+19) dirty in main's checkout. The file's mtime is
  12-03 23:39. It was last committed at `5e75b222` (22:46).
- The W48 Kaggle sum reads **23.25 h at HEAD and 27.68 h in the tree**. The
  gap is the A2-off re-runs s30 `jack-ladder-1796333038` (2.24 h) and s31
  `-1796333218` (2.19 h), plus failed 0-h attempts.
- S24 (`9288104a`) made worktree charges *reach* main's file. Nothing makes
  them *land*: the 00:30 JACK check committed ORDERS but not the meter
  (`ba77dd60`).

Three consequences:
- A worker's stash or checkout can silently drop real spend.
- origin understates the week by 4.4 h.
- Dirt in the tree is exactly what the GPU submit guard reads (see memory on
  `offending_dirt`).

This blinds the meter that card line 6 depends on.

**2. The ladder's idle pre-check has been raising a false "UNHARVESTED"
since 22:22, and it wakes JACK slots that then do nothing.**
- `ladder.log` 22:22, 22:37, then every slot through 00:37 says
  "UNHARVESTED 1 kernel(s) COMPLETE on Kaggle, no result here:
  jack-ladder-1796330946 — harvest with JACK_REUSE_KERNEL … slot runs".
- Kaggle does report it COMPLETE (checked this audit). But it is the A2-off
  **twin30**, 0.16 h, and it *is* harvested. The waiter brought it home into
  `/data/jack-logs/brain_a/a2off/a2off_s30_twin.json`
  (`a2off_wait/wait_twin30.log`, `wt_receipts_df0fd941.jsonl`).
- The pre-check only recognises results harvested through the ladder's own
  path. The 00:30 slot it woke committed "nothing home, nothing read".

The cost is small: one woken slot per hour until W49 runs. But a standing
false alarm trains the lane to ignore the one signal that catches a truly
unharvested kernel.

**3. (Bookkeeping, one line.)** `run verify` says VENUE UNDECLARED is
266 against a baseline of 256: "GREW above baseline". New specs were
registered without a venue. `decisions --check` soft-flags D59 as
CONDUCT-MISFILED?.

No finding makes a PASS untrue, and none drifts from the card. No pretrained
model was found inside him, nothing was scripted, and no claim rests on one
seed. W-1, B-7c and check #2 each read multiple seeds against a twin or
control that had to fail.

## FOR THE DIRECTOR

1. **Land the meter.** Order whoever charges a run (watcher, waiter, or the
   JACK check) to commit `experiments/gpu_budget.json` and
   `cpu_budget.json` by explicit path in the same sitting. Today, the next
   JACK slot should commit the 4.43 h now in the tree. Use the existing
   commit path, not a new checker.
2. **Stop the false UNHARVESTED.** The ladder pre-check should accept a
   waiter receipt (`wt_receipts_*.jsonl`) as proof of harvest. Until then,
   tell JACK to ignore `1796330946` (twin30, home).
3. **Keep T2.01 moving.** W-1 reproduced, so the drafted
   `t201_mjx.md` is the next thing PLAN.md allows on the oldest blocker
   (frees 25). Freeze it, or rule what still stands in its way. W49's
   hours open Saturday 00:00Z, and only A2-off s32 (about 2.5 h) is queued
   against them.
4. Name the specs that pushed VENUE above baseline when they are next
   touched. No backfill.

## FOR THE OWNER

Nothing needs you today. D59 (whether Jack keeps sharing your usage meter)
fires its default "nothing changes" on 12-16 if unanswered.

*The honest question.* We are closer than yesterday, and it is not just
more ticks. The body's learner now matches a published walker row on our
own free compute. That was the missing step before Jack's own locomotion
test can be tried again on a trusted path.
