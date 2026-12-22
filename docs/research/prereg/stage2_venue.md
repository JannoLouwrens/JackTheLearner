# Pre-registration — the venue gate: which world needs a brain? (ORDERS J63, ruling 247)

**STATUS: FROZEN 2026-12-22 (JACK worker, ORDERS J63 Do (1)–(3)). None of the 100 cells had run at the
stamp. Read ONCE by `experiments.stage2_venue read`, when all 100 are home. No learner runs here.**

An instrument, not a race: hand foragers measure WORLDS. Nothing here names a brain or moves a seat.

## The question

Food in plain sight cannot show what a brain is for: B eats 1/1.62 of what a planner TOLD where food is
eats, and carrying a memory costs him 23 % (`STAGE2_PREDICTION.md` §8(b), §9). Which nearby world leaves
headroom, pays for memory, and still keeps a simple forager alive?

## Prior

PUBLISHED_PRIORS §1, §3, §9: where the task needs memory, a recurrent or world-model learner leads (POPGym, R2I;
Craftax-classic at 1M: the bigger net without memory 41.8, with a GRU 55.5, DreamerV3 47.2); where it does
not, model-free is level or ahead at ≤ 1M. No published row says how short sight must be on a body like
his: that is the untested part.

## Worlds (body, needs, motor, kind paint, `bins16`, dark spells: the race's own, `pilot_world("S2-B")`)

- **V0** today's. **The control: it must FAIL.** · **V1** `sight_range` 2.5 m (new `jack_env` option: a farther
  hit reads as a miss; default is today, proven byte-identical; every other sense and the state unchanged).
- **V2** V1 at difficulty 0.85 (fewer foods, smaller meal, slower regrowth). · **V3** V1 +
  `relocate_after_meal` as built and proven for J38: after each meal the foods are re-laid and the body moved.
  Memory is useless there by construction: read for (a) and (c) only, never the venue alone.

## Foragers (adults of his world; scored, ineligible)

**P** told planner, unstuck (E1b). **R** `BinsForager`: walks to food in sight, else wanders. **M** = R + a table of
places where he saw food or ate, and when: walks past food his table says is eaten, returns to the
nearest remembered place when nothing worth it is in sight. He is told where HE is, never where food is.
**M-x** = M, same entries at the same times, each acted on at a random place. **W** = R that never looks.

## Size

5 paired seeds 4401–4405 × 40,000 decisions × 4 worlds × 5 foragers = 100 cells. Box smoke: 8.7–12 ms a
decision → ≈ 11 CPU-h → one Kaggle CPU kernel, ≈ 3 h on 4 cores; each cell prints its timing.

## The gate (ORDERS J63, bars unmoved)

Ruler: floor meals (obj0 + obj1, the count of every row since J20) per 1,000 decisions, all decisions counted,
so an unfinished life is not lost. Per world, each clause on **≥ 4 of 5 seeds**:

- **(a) headroom:** P ≥ 3 × R. · **(b) memory pays:** M ≥ 1.5 × R, **and** M-x < 1.2 × R. · **(c) alive:** R ≥ 2 × W.
- A world passes iff (a), (b) and (c). A numerator of zero never passes.
- Refused, not read, if a cell is missing, short or errored, or if P or W (which never look) differ between
  V0 and V1.

## Branches

V1 or V2 passes → INBOX first line; draft, not launch, the learner check on the easiest passing world. ·
V0 passes → the gate is broken. · None → print which clause failed where, propose at most two next worlds,
stop. · M beats R nowhere → suspect the hand memory; **its one repair is already spent (below)**, so stop.

## What the smoke showed (seeds 4498, 4499 on V1, 6,000–8,000 decisions; no gate seed)

The first M lost to its own control. Cause: foods are loose objects and he shoves them; 3 foods left a trail of
61 remembered places in 5,000 decisions. Repaired once: a place now follows its food, and one found bare is
forgotten. After it (floor meals per 1k, 4498 / 4499): M 3.83 / 2.50, M-x 2.33 / 2.17,
R 1.88 / 3.00, W 0.50 / 1.00; P 5.67 on 4498 (3,000 decisions). Too short to call. They warn that (a)
may fail on V1 (P ≈ 2–3 × R), and that a world where food can be shoved is kinder to looking than to
remembering. No bar was moved for it.

## RESULT

**Read ONCE 2026-12-22 13:39Z by the submitter, from kernel `jack-cpu-1797928067` (5.2 h, pin `2f690b79`, 100 cells whole).
NO WORLD PASSES. The control V0 fails, as it must.** Records: `stage2_venue_result/`.

| floor meals per 1k, mean of 5 | P | R | M | M-x | W | (a) P ≥ 3R | (b) M ≥ 1.5R | M-x < 1.2R | (c) R ≥ 2W |
|---|---|---|---|---|---|---|---|---|---|
| V0 today | 5.42 | 3.18 | 3.00 | 2.95 | 0.87 | 0/5 | 0/5 | 4/5 | 5/5 |
| V1 sight 2.5 m | 5.42 | 2.40 | 2.71 | 2.30 | 0.87 | 0/5 | 0/5 | 4/5 | 5/5 |
| V2 V1, scarcer | 5.47 | 2.51 | 3.10 | 2.33 | 0.88 | 0/5 | 1/5 | 5/5 | 5/5 |
| V3 V1, food moves | 3.07 | 1.53 | 1.95 | 1.81 | 0.67 | 0/5 | (0/5) | (3/5) | 5/5 |

**Which clause failed where:** (a) and (b) in every world; (c) held in every world.

**Described after the read; decides nothing.**
- **(a) was nearly out of reach by arithmetic, and nobody checked before the freeze.** The ruler counts two foods, and each regrows
  d × 66.9 s after a meal, so no forager can pass 8.0 floor meals per 1k (V0, V1) or 7.0 (V2). Three times R's mean is 9.5 in V0,
  7.2 in V1 and 7.5 in V2: impossible in V0 and V2, 90 % of all food grown in V1. P takes 68–78 % of the cap. At
  P's 5.4, (a) needs R ≤ 1.8.
- **Shorter sight costs the reactive forager only a quarter** (3.18 → 2.40).
- **True places beat scrambled ones a little, and more where food is scarcer:** M over M-x, ratio of means, 1.02 (V0), 1.18 (V1), 1.33 (V2).
  By seed it is a coin (above 1 on 3 of 5 in V1, 4 of 5 in V2). In V3, where memory is useless by construction, M is still 1.28 × R and M-x
  1.18 × R: part of M's gain is walking somewhere with purpose, not remembering.

**At most two next worlds, proposed for the sitting, not run:**
- **V4:** V2 + food that cannot be shoved (a remembered place stays true) + `sight_range` 1.5 m (R must fall to ≤ 1.8 for (a)).
- **V5:** V4 with the foods laid farther apart, so that wandering finds them less often.
- Both need a build (a fixed-food option; a spacing option). Before a freeze, print the food cap beside 3 × R from a smoke run: a world
  where 3 × R is above what P can reach is not worth its cells.

**Sizing the next world, 12-22 14:44Z (after the read; decides nothing; `python -m experiments.stage2_venue_sizing`).
V4 as proposed is a knife edge: shorter sight cannot make a venue by itself.**
- (a) P ≥ 3R and (c) R ≥ 2W together ask for P ≥ 6W, with R between 2W and P/3. Neither P (told) nor W (never looks) depends on
  sight. In V2 that window is at most 0.38 meals per 1k wide, and it is EMPTY on 2 of the 5 seeds (V0, V1: 1 of 5; V3: 5 of 5). The
  best single value of R lies inside it on 3 of 5. Each clause may miss a seed of its own, so a pass is not strictly impossible, only luck.
- R measured on V2 at shorter sight, fresh smoke seeds 4498 / 4499, 20,000 decisions each: **1.5 m 1.80 / 2.55** (mean 2.18: too
  good for (a), which needs ≤ 1.82 at V2's mean P); **1.0 m 1.35 / 1.30** (mean 1.33: too poor for (c), which needs ≥ 1.76 at V2's mean W).
  Two seeds, no P or W flown beside them: a pilot.
- Fixing food in place was not tried here (it needs the build); it may move P and W as well as R.
- So the dial that matters is the one that lowers W: foods a blind wanderer seldom walks into. That is V5's spacing, not V4's
  sight. A next world should print P / W ≥ 8 or so from a smoke run BEFORE its cells are bought.
