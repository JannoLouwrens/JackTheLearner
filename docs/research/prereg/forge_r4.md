# Forge round 4 DRAFT — a base with room above it (ORDERS J64, ruling 243)

**STATUS: FROZEN 2026-12-23 (JACK; ruling 264 orders the freeze once the owed items pass). No seed of 1471–1500 has lived. Rule file:
`experiments/forge/rounds/r4/spec.json`; reader `experiments/forge/r4_read.py`; judge lock beside the spec.**
What ruling 264 changed in the draft below: the entropy boost (EB) is out; a climb buys only a rerun on 20 fresh seeds; budget line 170 → 300.

## As frozen (this section wins over the draft text under it)
- **Rung S:** B+K1, P6 (temperature fixed at 0.1), K1-R (100k recent + 200k reservoir), C5 (plain variation), B+K1's lr-0 twin × seeds 1471–1480 ×
  500,000 decisions = 50 cells, 17 units, Kaggle CPU. B+K1 < 0.225 → NOT JUDGED. `climb()` unchanged, read once.
- With three entrants the top third is ONE arm, so at most one arm climbs. If C5 is that arm, nothing is bought and the round is closed.
- **A climb names nothing.** It buys the climber + B+K1 × 1481–1500 (40 cells), judged on those seeds alone: one-sided permutation test on the means,
  p ≤ 0.05 / climbers. Only that names an arm. B+K1 < 0.225 there → NOT JUDGED.
- **What it can show** (`r4_power --sims 2000`, three entrants): when all arms are equal, `climb()` alone names a no-better arm 53 % of the time, the
  whole rule 2 %. A true gain of 0.06 / 0.12 / 0.18 / 0.24 is named 26 / 83 / 99 / 100 % of the time (noise half as wide again: 0.12 → 46 %, 0.18 → 83 %).
  So a "no climb" does not show that an arm is no better by less than ≈ 0.12.
- **Price, corrected:** the draft's 120 kernel-h came from r3's units alone. K1-R has been timed since 12-15: 20.5 decisions a second beside the
  whole-life arm's 19.7, and its three 1M units took 14.5–19.4 kernel-h against r3's 12.4–16.3. So 17 half-length units ≈ 105–165 kernel-h, a rerun 87–136
  more. On slow hosts all through that is 301, one over the line of 300; the reader prints it.
- **Shown before the stamp:** each arm's one change is the raced one (`tests/test_pilot_r4_arms.py`); K1-R cut twice and carried on equals the unbroken run,
  and three broken carries are caught (`tests/test_r4_chain.py`); the reader on planted rounds, two mutants (`tests/test_forge_r4_read.py`).
- Not built: the launcher's rerun variant. It is needed only if an arm climbs.

## Which base (1)
`python -m experiments.forge.r4_base`, from records on file. A 1M run of B+K1 cut at T is the run of length T: K1's marks are
absolute and the replay never evicts. The script prints the seat holder and its floor only; no entrant was looked at to choose.

| base | length | seeds | B+K1 late sustained rate (sd) | floor twin |
|---|---|---|---|---|
| bins16, d 0.75 | 300k (r2 / r3) | 5 / 10 | 0.239 (0.14) / 0.287 (0.18) | 0.020 / 0.010 |
| bins16, d 0.75 | 400k | 10 | 0.348 (0.13) | 0.005 |
| **bins16, d 0.75** | **500k** | 10 | **0.449 (0.14)** | **0.004** |
| bins16, d 0.75 | 600k / 1M | 10 | 0.563 (0.12) / 0.809 (0.07) | 0.006 / 0.009 |
| bins16 + dark eye (stage 2) | 500k | 21 | 0.562 (0.22) | 0.094, one seed at 0.32 |
| eye H, d 0.75 | 300k | 3 | 0.157 (0.14) | 0.010 |

**Chosen: today's world at 500,000 decisions.** It is the middle of 0.2–0.6 with a floor near 0. 300k has room but 5 wipes and the
widest spread. The dark eye's blind floor already sustains lives on some seeds. H is under the band at 300k; its 1M cells (J65) are flying,
and it is the base to prefer for a later round if they put it in the band, because H is the eye he names himself. No record of scarcer food
with this learner was looked for beyond these four families.

What this base measures is **how fast he comes to eat reliably**, not how well he ends up: at 1M they all end near 0.8.

## Entrants (authors' settings beside ours are in the spec, per entrant)
| arm | change to B+K1 | the record | ready |
|---|---|---|---|
| P6 | temperature fixed at 0.1 | no off-world support (§5); ours: climbed r3 by +0.024 at the ceiling | yes |
| K1-R | 100k recent + 200k reservoir, not the whole life | CLEAR; ours held 2 of 3 at 1M; expected at or below the base | arm exists at 1M |
| EB | entropy boost on stall: constant temperature 0.02 while the last 100 decisions paid no better than the 100 before | Farrahi & Mahmood 2025 (2512.06252): recovers SAC without resets | **not built** |
| C5 | plain variation (yardstick) | none, by design | yes |
| B+K1 / lr-0 twin | the seat / the floor | r3 | yes |

EB's settings were read from the paper itself: period 100 (50 and 500 were comparable), 0.02 with LayerNorm good on all their main tasks,
the actor's value term scaled by its 5–95 % range, entropy by 1/|A|. Its failure case is a robot stuck where it stopped; ours is reborn at
death and already wiped every 50k, so the record gives no size for a gain. In the paper wipes alone did not fully recover the loss (Fig. 15).

## Rule, size, what it can show
- 10 fresh seeds 1471–1480 × 6 arms × 500k; late half = decisions 250k–500k. `climb()` unchanged; NOT JUDGED if B+K1 < 0.225.
- **What 10 seeds can tell apart:** with sd 0.137 two means differ by noise of 0.061 (1 SE, unpaired), so a true gap under ≈ 0.12
  is not told from none. `climb()` asks only for "strictly above", so an arm no better than the base can climb by luck. The paired
  gap with its 95 % interval is printed beside. **For the sitting:** whether a climb whose interval holds 0 buys anything.
- C5 can itself be listed as a climber by `climb()` (it was in the planted check); it is the yardstick, never a winner.

## Price (3)
| shape | cells | kernel-h (CPU, 0 GPU) |
|---|---|---|
| **all six arms, fresh seeds (as ordered)** | 60 = 20 units | **≈ 144 (124–163)**, line 170 |
| without EB | 50 | ≈ 120 |
| only K1-R and EB, on r3's seeds 1461–1470, the other four cut from r3's records at 500k | 20 | ≈ 48 |

From r3's sixteen 3-cell 1M units (12.4–16.3 kernel-h, mean 14.4), halved. K1-R's and EB's own speed is not timed. The third shape cannot
judge P6 fairly: P6 climbed on those very seeds. It also needs `climb()` fed rows from two rounds.

## Owed before a freeze
1. EB: the sbx subclass, then its known-answer row (their continuing Reacher, 1M, 10 runs: plain fails in most, the toggle recovers). If it
   does not reproduce, EB leaves the round.
2. `PILOT_R4_ARMS`, the launcher variant and carry checks for K1-R and EB; a timing cell for each; `r4_read` with planted test; the judge lock.

## What a climb would mean (FORGE 12-22, for the sitting; the rule above is unchanged)
`python -m experiments.forge.r4_power --sims 3000`: the real `climb()` played on made-up rounds whose truth is known. Noise is the seat
holder's own ten scores at 500k; no entrant's record at 500k was opened. "Test" = one-sided permutation on the means against B+K1, p ≤ 0.05
split over the arms tested (three beside the round, the climbers in a rerun). "Rerun" = the climbers and B+K1 on fresh seeds, judged on those alone.

| rule | names a no-better arm when all are equal | names an arm better by 0.06 / 0.12 / 0.18 / 0.24 | kernel-h, all equal (gap 0.18) |
|---|---|---|---|
| **`climb()` alone, 10 seeds (the draft)** | **60 %** | 0.74 / 0.95 / 1.00 / 1.00 | 144 |
| `climb()` + test, 10 seeds | 4 % | 0.12 / 0.38 / 0.71 / 0.93 | 144 |
| `climb()` + test, 20 seeds | 4 % | 0.21 / 0.70 / 0.98 / 1.00 | 288 |
| `climb()` on 10, rerun on 10 fresh | 3 % | 0.13 / 0.51 / 0.83 / 0.97 | 180 (204) |
| **`climb()` on 10, rerun on 20 fresh** | **3 %** | 0.23 / 0.77 / 0.99 / 1.00 | 215 (264), at most 288 |

- The 60 % is plain counting, not a feature of these numbers: of five equal arms (three entrants, C5, B+K1) the best is an entrant three
  times in five. More seeds do not lower it. Without EB it is one in two.
- If the noise is half as wide again (ten seeds do not pin it), the last row finds a 0.12 gap 41 % of the time and 0.18 78 %; false names stay at 3 %.
- Pairing by seed is no help: at r3's rung M the arms' same-seed correlation with B+K1 was +0.11 (P6), +0.36 (P2), −0.64 (C5).
- r3's P6 climb (+0.024) came from a rule of this kind, so it is not evidence that P6 is better.

**The forge proposes the last row:** a climb buys only the rerun; "better than the seat" needs the rerun's test. It is never dearer than 20 seeds
for every arm and finds slightly more. It needs 20 more fresh seeds named and the budget line raised from 170 to ≈ 300 before the freeze. No rule of
this size sees a gain of 0.06.

## RESULT, rung S (read ONCE by its waiter, 2026-12-25 05:30Z; 50 whole cells, 121.5 kernel-h): WORTH A RERUN, nothing named: P6

| arm | late sustained rate, mean of 10 | gap to B+K1, 95 % |
|---|---|---|
| P6, fixed temperature | 0.664 | +0.025 (−0.144 … +0.194) |
| B+K1, the seat | 0.639 (ruler 0.225: judged) | |
| C5, plain variation | 0.579 | −0.060 (−0.242 … +0.123) |
| K1-R, bounded memory | 0.374 | **−0.265 (−0.373 … −0.157)** |
| never-trains twin | 0.010 | −0.628 |

- P6 leads by a hair. When all arms are equal `climb()` names some no-better arm about half the time, so this is no evidence that P6 is better. It buys the rerun, as frozen.
- If the true gain is the 0.025 seen here, the rerun names it about one time in seven at best (20 seeds an arm, sd ≥ 0.14, normal arithmetic). Expect "not shown".
- **K1-R loses clearly**: with only 300k decisions kept his score is 59 % of what it is with his whole life kept. Beside the rule, but the interval is far from 0.
- The rerun: P6 and B+K1 on 1481–1500, 14 units, variant `r4r`, `scripts/r4_wait.sh rerun`. Only its test may name P6.

## RESULT, the rerun (read ONCE by its waiter 2026-12-30 00:18Z; 14 units, seeds 1481-1500; the round 212.3 kernel-h of 300): NOTHING NAMED, B + K1 keeps its place against P6
- Late sustained rate: P6 .595, B + K1 .538; paired gap +.056 (-.030 to +.142), p = .153 against .05.
- By lives (`stay_alive read r4r`, 01-01 20:12Z): P6's starvations .85 × the seat's, lower on 12 of 20 seeds, p = .12, and the rule asks .67 ×: not shown.
- A fixed temperature is not shown better. It is not shown worse either: a gain this small is missed more often than found.

## Beside it: why K1-R lost, forgetting or the batch mix? (JACK 12-26, records on file, no life flown, names no arm)
The line above credits his lost memories, but K1-R changes two things: it drops part of his life, and half of every batch comes from the last 100k.
The two start at different times: the mix at decision 100,000, the dropping at 200,000 (until then the reservoir holds everything).
Rule and five planted cases committed first (`710285eb`, `experiments/forge/r4_mix_or_loss.py`). Meals per 1k decisions, ten paired seeds:

| decisions | what differs | seat | K1-R | ratio (95 %) | p, two-sided | seeds below the seat |
|---|---|---|---|---|---|---|
| 0-100k | nothing (check) | 1.45 | 1.54 | 1.06 (0.89-1.26) | 0.52 | 5 of 10 |
| 100-200k | the mix only | 1.72 | 2.01 | 1.17 (0.89-1.57) | 0.32 | 4 of 10 |
| 200-500k | mix and dropped memories | 2.97 | 2.16 | **0.73 (0.64-0.81)** | 0.002 | **10 of 10** |

- **Verdict by the rule: LOSS.** The harm waits for the forgetting. By 50k: seat 1.38 1.52 1.64 1.79 2.22 2.60 2.85 3.14 3.45 3.54, K1-R 1.42 1.66 1.91 2.11
  **1.91 2.06 2.23 2.36 2.11 2.25**: he stops improving where the dropping starts. He does not collapse; he stays at about 2.
- **A hole in my rule, seen after the read:** the mix is not a constant. The last 100k is 1.25 x over-drawn at 150k, 1.6 x at 225k and 3 x at 500k, so a harm that grows with
  over-drawing would look the same. The stop at 200-250k speaks for forgetting; it does not prove it. The clean test is one arm: his whole life kept, batches still half recent.
- The older 1M lives (`k1b`, dark eye, 3 seeds) agree: K1-R over whole life 1.53 / 1.16 / 0.84 in 0-200k, 0.89 / 0.83 / 0.60 from 400k on. Its "HOLDS, 2 of 3" was the
  share of lives sustained; in meals it is behind on 3 of 3.
