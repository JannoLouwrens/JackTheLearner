# r1L_late — round 1-L's second primary: does K1 still eat LATE in a long life, on seeds nobody has seen?

**STATUS: FROZEN 2026-12-03 UTC (ruling 153; ORDERS J18 step 1) — NOTHING OF TRANCHE 2 READ.**
**FROZEN TERMS (ruling 153, the sitting's; no other term moved):** OPEN 1 = **Test A** (Boschloo exact
on keepers, a run keeps eating iff `late_rate >= 0.5`); OPEN 2 = **alpha 0.025**, two-sided, pass only
with K1 higher; OPEN 3 = read ONCE in the SAME command as the frozen look 2 (`r1L_read`, tranches 1,2),
so neither is chosen on the other. Judged on seeds 1431-1440 ONLY; one look, no extension; Test B is
NOT run. OPEN 4 as ruled: B's keep is K1 in every branch (BY VERDICT if either primary differs, else
BY RECORD + J30 + J32). OPEN 5 printed, decides nothing. Reader: `experiments/forge/r1L_late_read.py`.
(Draft status, kept for history: DRAFT 2026-12-02 UTC by lane `forge` (ORDERS J18, ruling 148).)
Ruling 148: "THE SECOND PRIMARY ITSELF IS HELD FOR THE SITTING." This text exists so the
sitting can rule with a design in front of it; it may change any term. After a freeze no
term moves. Until then nothing of tranche 2 is read — no `r1L_read`, no `r1L_beside`, no
peeking at meals in a log.

## Why a second primary at all
Round 1-L's frozen primary (`rounds/r1L/spec.json` `52033df2`, lock `9d3feb7e`) is the
time until W = 2 consecutive sustained lives, K1 against E-food, by permutation log-rank.
Look 1 (12-02 13:25, `/data/jack-logs/forge/r1L/reads/look1_1202.txt`) read
**NEEDS_LOOK_2, p1 0.8376**. Measured after the read, from the same records: on 9 of 10
seeds the crossing time is IDENTICAL for K1 and the baseline (20,560–47,411 decisions),
because both cross BEFORE K1's first reset at 50,000 — until then the two runs are the
same program on the same seed. So that primary measures "learns to eat once", which the
baseline also does. It cannot see the thing the round was built for: the baseline then
FORGETS (E2c: lost 10/10). Look 2 on it is expected near-identical again.

The effect showed only beside, deciding nothing: rung M's late-half sustained rate at 1M —
**K1 0.906** (every seed 0.85–0.95), **baseline 0.000 on all 10**, K2 0.827 (one seed
0.00, s1428), never-trains twin 0.007. A primary chosen after seeing 0.906 against 0.000
may only be judged on runs that were not seen (ruling 148). Tranche 2 is those runs.

## The data — tranche 2 only
- **Judged:** K1 and E-food on seeds **1431–1440** (10 runs an arm), exactly as the frozen
  spec's tranche 2 runs them: 1,000,000 decisions, pin `495a766d`, chain C, world and
  settings of `spec.json` unchanged.
- **Named as SEEN, never judged here:** tranche 1 (seeds 1421–1430, K1, E-food, K2; twin
  1421–1422). Its numbers above are the reason for this design and may appear in its prose;
  the reader must REFUSE any record whose seed is not in 1431–1440.
- No K2 and no twin run in tranche 2 (frozen). K2 is not judged by this primary.

## Outcome (per run)
`late_rate` = `experiments/forge/metric.sustained_rate(lives, 1_000_000, late_frac=0.5)`
— the share of lives ENDING after 500,000 decisions that are sustained by the harness
mark (ruling 22: reached the life cap AND intake ≥ basal drain). The function is the
frozen one (metric hash `ff3b4635…` in `spec.json`; file `097ef7ee…` in lock `9d3feb7e`);
nothing new is written to compute it. A crashed, NaN or cut run reads 0.0 and counts
against its arm (`spec.json` `outcome.crash`); it is never replaced.

## Test — PROPOSED (the sitting chooses; A is the forge's default)

**A (default): Boschloo exact test on runs that keep eating.** A run *keeps eating* when
`late_rate ≥ 0.5` (more than half its late lives sustained). Count keepers per arm;
`experiments.harness.boschloo_p(kK1, 10, kEfood, 10)` — a function already inside the
judge lock, so the test itself adds no judge code.
- Why 0.5 and why it is not fitted to the seen data: on tranche 1 every K1 run is
  0.85–0.95 and every baseline run 0.00, so ANY cut in (0.00, 0.85] splits them the same
  way; 0.5 is the plain-language "most of his late lives". The one seen run that would
  test the cut, K2 s1428 at 0.00, is a collapse, not a borderline.
- What it needs (computed 12-02 with the locked `boschloo_p`, n = 10 an arm, two-sided):
  10/0 p < 1e-5 · 8/0 0.0002 · 6/0 0.0035 · 7/1 0.0080 · **6/1 0.0228** · 5/0 0.0128 —
  pass at α 0.025; **7/2 0.0414**, 5/1 0.0623, 6/2 0.0894 — do not pass.

**B: exact permutation on the difference in mean `late_rate`.** All C(20,10) = 184,756
splits enumerated (no random seed; smallest one-sided p 5.4e-6). Uses the whole number,
no cut. Costs ~20 lines of NEW reader code, which would need its own planted tests and a
lock before tranche 2 is read.

**Pass line (either test): A_DIFFERS_LATE** = p ≤ **α** AND K1's arm higher (keepers for
A, mean for B). Otherwise **NOT SHOWN LATE** — a row, not a door. One look, no extension:
tranche 2 is the last fresh data the round's budget buys.

## OPEN for the sitting (the forge's default in brackets)
1. **Test:** A or B. [A — no new judge code.]
2. **α:** the frozen log-rank's look 2 will be read on the same 20 runs. [0.025, the
   frozen design's per-look α, so the two primaries on tranche 2 together spend ≤ 0.05.]
3. **Order of reading:** the frozen look 2 is read as frozen, ONCE, in the same sitting
   and the same command as this primary, so neither is chosen on the other's result. [yes]
4. **What a DIFFERS_LATE buys:** the frozen keep rule fires only on the log-rank primary.
   [A DIFFERS_LATE names **K1** as brain B's keep setting BY THIS PRIMARY; K2 is not named,
   since its only data (tranche 1) is seen — a K2-vs-K1 race needs its own fresh seeds.]
5. **Sanity, stated now:** if the baseline keeps eating on ≥ 3 of 10 fresh seeds, tranche
   1's "baseline forgets 10/10" did not reproduce — written into the verdict line as such.
   [printed, decides nothing]

## Owed before a freeze (build, not judge)
- A reader `experiments/forge/r1L_late_read.py` (forge's file; the harness, the metric
  and `r1L_read.py` untouched) that: goes through `r1L_read.read`'s refusals for spec,
  pin, world and settings; refuses any seed outside 1431–1440 and any arm but K1/E-food;
  refuses unless this file is FROZEN at the pin it is given; prints both primaries' lines
  and nothing else. Planted tests: a planted winner (K1 keepers 10/0) → DIFFERS_LATE; a
  planted null (K1 = baseline copies) → NOT SHOWN; a tranche-1 seed → REFUSED; a crash
  counts 0, not dropped; K1 lower with p small → NOT SHOWN (sign).
- The reader goes into a new judge lock with this file's freeze sha.

## Compute
None beyond the frozen tranche 2 (5 kernels, ≤ 180 kernel-h, its own line in `spec.json`).
The reader is box-seconds.

## What this row cannot say
One world (E-food, the handed food direction), one body, 1M decisions, brain B only.
A DIFFERS_LATE says resets every 50k keep brain B eating late where the plain learner
forgets — it says nothing about his own eye (J30 carries K1 there) or about brain A.
