# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-05, 00:40 UTC.** HEAD `6975085c`.

**VERDICT: ON TRACK**

**Every PASS still holds.** `run verify` exits 0: 111 PASS entries re-judged
from the record, 109 controls probed, none ignored, none unrun, every gate
replays. T0.01 and T0.10 remain the two declared no-control PASSes. The
loosening scan (`git log -p --since="2 days ago"` over the registries and the
tests) shows only new asserts — J41's `w1_walker` refusals (the ×2 multiplier
is refused on the row's own seeds; pilot seeds need the pilot prereg frozen)
and the J38/J31 readers' VOID and budget paths. No threshold moved, no seed
count fell, no gate gained an `or`, no edge was cut. LAB's sleep bet 1 was
called DEAD by its pre-declared rule by 1.2 points rather than re-rolled, and
bet 2 was declared on fresh seeds before its run (`d2a1a660`) — the card's
line 4 working as written.

`coverage`, `decisions --check` and `champions --check` show only known
states: one armed decision with a default, no deadlock; the shelter/thermal
commitments are CLAIM-DEAD by a recorded Director parking to stage 3
(ORDERS "Parked or closed"), not by silence.

**The work reached Jack.** Of yesterday's ~100 commits, the substantive ones
were his: J18 read forge round 1-L once (B's keep = K1 by verdict), J38's
spread probe read RUNNABLE and the eye race froze and launched on all five
CPU seats, J31 built and box-priced B-mem (measured, not inferred — the
inferred ≈9 core-h became a measured ≈33), J41 armed the walking pilot, TA.03
measured its place probe, RESEARCH re-checked §4/§5 against the field. The
machine share was S27/S28 (both fixing something that broke) plus ~35
mechanical meter/regate commits. Free compute: Kaggle W48 hit its 30 h quota
(Kaggle refused the S17 kernel at push), W49 opened at 00:05 with A2-off s32
pushed on schedule.

## Findings, ranked

**1. The walking pilot waits on the wrong file, so the top blocker's GPU seat
sits idle until s32 comes home.** `/data/jack-logs/body/t201_pilot/t201_w49.sh`
line 13 polls `S32LOG=.../a2off_wait/w49_s32.log` for "successfully pushed".
But `a2off_w49.sh` (lines 18–19) writes each try to `w49_s32.try.log` and only
appends it to `w49_s32.log` *after* the `a2_off kernel 32` command returns —
and that command is the box watcher, alive now (pid 388932, up since 00:05).
`w49_s32.try.log` already says "Kernel version 1 successfully pushed"
(`jack-ladder-1796429103`, run 00:05:07); `w49_s32.log` does not exist. So the
J41 waiter (pid 3440341) will not seat the pilot until s32 finishes (≈2.5 T4-h
estimated, watcher cap 10.5 h), while Kaggle's second GPU session is free.
The J37 state line in ORDERS itself names `w49_s32.log` as the "per-try" log —
the same misreading. Cost: hours of delay to the blocker that frees the most
specs (`run blocked`: T2.01 FAIL, implementation unchanged for 45 d); the
36 h lane deadline and the S17 chain (which waits on both pids) still fit, so
nothing is lost yet. It self-heals when pid 3156066 ends. Serves card line 5
(the loop faster) — no worker check would see it, because both waiters are
"alive" and "armed".

**2. LAB's bet 2 died mid-run and nothing records it.** The lab slot ended
`rc=124` at 23:57 (ladder.log) with its write-up promised "when the run
exits". The run was the session's own child: `/data/jack-logs/lab/sleep_burst_b2.log`
stops at 23:55 after seeds 5–7 (arms even / sleep200 / ctrl), seeds 8 and 9
never ran, no `sleep_burst` process is alive, and `docs/LAB.md` holds only the
pre-run declaration. The bet was declared on five fresh seeds. The risk is
the next lab slot judging three seeds against a five-seed rule, or re-running
until it likes the answer. Partial numbers so far (sleep200 final −114.1 vs
even −134.7 on s7) are not a verdict.

**3. The ladder's mechanical commits describe themselves falsely.**
`scripts/ladder_loop.sh:209` writes "detached-run ledger row(s) [unknown] …
while the builder was pace-gated" on every idle skip. All 12 such commits on
12-04/05 staged only `cpu_budget.json` (8) or that plus `gpu_submissions.jsonl`
(4) — no ledger row — and tonight's three were `SKIPPED-IDLE` (idle_skip.py,
all five CPU seats busy), not a usage pace. An auditor grepping the log for
ledger writes or for usage stops gets twelve false hits a day. Small, but it
is the system saying something untrue about itself.

## FOR THE DIRECTOR

- **J41/J37:** have the next JACK slot check `t201_pilot/w49.log`. If the
  pilot is still unseated, the cheapest repair is to let the pilot waiter read
  the try log (or seat lane A by hand under ruling 165's terms — one GPU seat
  is free). Correct J37's state line: the per-try log is `w49_s32.try.log`.
- **LAB:** order the next lab slot to finish bet 2 by running the missing
  seeds 8–9 (or all of 5–9 again, same code at `d2a1a660`) and judging only
  the full five-seed set by the declared bars, with the run detached so a slot
  timeout cannot kill it. No three-seed read.
- **ladder_loop.sh:209:** a text fix — name the files actually staged and the
  skip's real reason. One line, no new checker.
- Bookkeeping only: `run verify` VENUE UNDECLARED reads 266 over a baseline
  of 256 ("GREW above baseline"); register-time declaration is the fix, not
  a backfill.

## The honest question

Closer, measurably. Yesterday ended with a forge round read and closed, an
eye race running on every free CPU seat, the memory arm priced by measurement,
and W49's GPU hours starting to spend on time. What stands between him and
"lives, learns and is known" is still the body (T2.01) and the parked
thermal/shelter world — the first is in flight, delayed by finding 1; the
second is a Director's recorded choice for stage 3, not drift.
