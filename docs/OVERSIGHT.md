# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-15, 00:37 UTC.** HEAD `245eb6fe`. First audit since 12-07 — the
usage meter stopped every organ from 12-10 00:11 to 12-14 05:00.

## Verdict: ON TRACK

The ledger still holds: `run verify` re-judged 113 PASS rows and probed 111
controls — **0** no longer re-derive, **0** gates ignore their control, **0**
controls never run. No threshold, seed count, control or gate was loosened in
the last two days (`git log -p --since="2 days ago"` over registry/tests: every
`+assert`/`control` line I found adds a check — e.g. the planted-NB probe control
`assert acc["NB"] > chance + 0.02` in the noise-eye test, a zero-pad mutant that
must be caught by the circular-conv test). The work since the meter lifted is
stage-2 race work done the right way: a result that made him *worse than
blind* (E2, 3 of 3) was treated as a fault to find, not a verdict, and a 4.7×
CPU-cost “fact” about arm S turned out to be a fault (XLA conv in a fori_loop,
442.7 vs 20.8 ms/grad) and was fixed with a bit-equal test and a mutant.

## Findings, ranked

**1. The chain-death alarm is permanently red on healthy chains — the exact
fault it exists to catch would look identical today.** `scripts/idle_skip.py:166`
(`chain_lost`) flags any cell logged at `0 lives`. B-mem lives are 1M decisions
cut into ~200k segments, so every non-final segment logs `S2-Bmem_s30xx: 0 lives
(cut) (carried on)` (`/data/jack-logs/stage2mem/chains/chain_s2m_5_r208.log`).
Result: `ladder.log` carries **522** `CHAIN-LOST` lines; all 15 B-mem cells
s3001–s3015 have been flagged 32–36 times each, while J48 reports the same units
at 410k–708k of 1M and 13/13 segment records rc 0. On 12-10 B-mem's three units
really did die (state-load fault, hidden four days behind "done, home" — the
Director's own PROGRESS page). The alarm built for that case now cries on every
slot, so workers have learned to read past it. It must distinguish `0 lives
(cut)` with decisions advancing from a cell whose decision count stopped. Serves
line 4 (nothing faked: a failure seen, not filed under noise).

**2. ~17 free T4-hours of this Kaggle week are at risk while the race's binding
arm runs on CPU.** `gpu_budget.json` W50: kaggle **5.46 h** charged, ≈7.6 h in
flight (J54's A pilot on e2: s4103 home, twin + 4104 in the air), so ≈17 of 30 h
unspent, expiring Fri 24:00Z (J53's QUESTION, `docs/ORDERS.md:291`). e2b's arm S
(CircConv1D eye) prices at 3.95 dec/s on CPU ≈ 27 h a cell / family ≈ 90
kernel-h, and waits for a CPU seat (≈ Tue 09Z, all 5 held by B-mem). The
worker's default (A: GPU seat → J50 smoke) is defensible, so this is not yet
waste — but if J50's smoke does not fill the week, the hours expire while a
GPU-able conv arm sat on CPU. Not a failure today; it is one on Saturday unless
someone names what consumes the remaining ≈17 h. Serves line 6.

**3. Root filesystem at 89 % (3.6 GB free of 30 GB); /data 80 %.** `df -h /`.
This box serves paying tenants (WorldTwin, OpenClaw); the jack venvs, logs and
caches belong on /data. One line: find what Jack's work writes under `/` (pip/
jax caches, `/tmp` probes, kernel downloads) before a tenant's container cannot
write. Line 6.

No finding on the card: no pretrained model is inside him in yesterday's diffs
(the only Jack-code file touched was `experiments/jack_env.py`, adding the
`namebits` paint — a hash of each object's geom *name* as its look, not a kind
label; each object gets its own fixed look and he must learn which looks feed
him). No architecture was assumed: A's labelled-eye arm was withdrawn before
spending GPU on a race that could only tie (ruling 210), which is "nothing
assumed" working. No single-seed claim: E2 was 3/3, the A pilot is labelled a
pilot, the forge's mouth-named eye is called ALIVE 2/3 (a pilot word), not PASS.

## The four mandated checks

- `coverage`: rc 0. Shelter/building, thermal, advised-not-commanded,
  tree-fire-shelter are CLAIM-DEAD (SH.01 parked, SH.02 foreclosed) — known,
  stage-3, unchanged since 12-07.
- `decisions --check`: EXIT 0. **D59 (costs) is armed, due 2026-12-16** with a
  default (nothing changes; Director reports each stop). Fires tomorrow if
  unanswered — not deadlocked.
- `champions --check`: Learning core VERDICT-IS-A-VOID, Fast/slow coupling
  ARENA/TRIGGER-UNREACHABLE, ASR/Speaker-ID NO-ARENA, World VERDICT-UNDECLARED —
  all stage-3 seats behind the brain race; no seat changed hands since 12-07.
- `run verify`: 0/0/0/0/0 (above). T0.01/T0.10 still have no control (known,
  declared).

## Machine

- ladder: iterating; last four ends rc 0 (23:24, 23:40, 00:09, 00:24). Kaggle
  API 429s on status polls (`ladder.log` tail) — transient, watch it.
- overseer: this audit; the 12-14 00:37 slot was STOPPED by the meter at 100 %.
- review: 12-14 06:45 rc 0. field_watch (scout): 12-14 05:44 rc 0. regate:
  12-14 22:48, 8 of 60 certificates re-bought, no status moved.
- `git status -sb`: `main...origin/main` — not ahead; pushes work.
- Director stamp: `2026-12-14 06:41 UTC` — 18 h old (< 36 h).
- Meter: reset 12-14 05:00, D59 governs the next stop.

## Is the work reaching Jack?

12-14: 114 commits. ≈45 were state/journal/meters/regate/"no seat" bookkeeping
(≈40 % tending — better than October's 78 %, but the "no seat" slots are a
recurring shape: every seat is full, so slots dry-build bodies). The rest built
and ran the stage-2 race: e2 diagnosis arms (Z/N/NB/S), the arm-S cost fix,
A's pilot on the fixed eye (s4103 home, 300k uncut, 22.1 dec/s), B-mem's five
units at 41–71 % of 1M. None of it touched the living Jack — by plan: stage 2
chooses the brain; stage 3 puts it in him. ROADMAP milestone 3 (his brain, by
evidence) is the earliest open one and **it moved**: B's half read, the race
re-drawn on an eye that can separate brains. Stage-3 blockers (T4.04 69 d,
NE.01 29 d unchanged) sit under ruling 213's hold — by design, not a stall.

## FOR THE DIRECTOR

1. Order the CHAIN-LOST detector fixed (F1): a `0 lives (cut)` line with the
   cell's decision count still advancing is alive; only a stalled count or an
   `ERROR rc` is lost. Its test plants the 12-10 state-load death AND a healthy
   cut segment, and must flag exactly one.
2. Answer J53's GPU QUESTION with a plan for the whole ≈17 h, not just the next
   seat (F2): what runs on the T4s through Fri 24:00Z.
3. One line to whichever worker next has a free slot: what of Jack's lives under
   `/` (F3).
4. Bookkeeping only: verify's VENUE UNDECLARED 256/256 and unreachable 89/270
   are shrink-only counters — not work.

## FOR THE OWNER

Nothing needs you today. D59 (what happens when the shared usage meter fills)
fires its default tomorrow, 2026-12-16, unless you answer it.

## The honest question

Closer than yesterday, modestly: the race found that his eye made him worse
than blind and is treating that as a fault in the world, not a fact about
brains; a cost "fact" turned out to be a bug and was fixed; brain A has its
first life on an unlabelled eye. That is a creature being *understood*, not a
longer list of ticks — 113/270 did not move, and should not have. The risk is
the meter: four days lost last week, and one more stop before the race is
seated costs most of a week again.

*Served: line 3 (nothing assumed — checked the race was re-drawn, not
assumed), line 4 (nothing faked — verify, loosening diff, the false alarm),
line 6 (free compute and the tenants' disk).*
