# Pre-registration — which part of a small memory costs him? Fresh nets on five versions of one past (the swap test)

**STATUS: DRAFT 2026-12-26 (JACK).** No judged cell exists; only a timing cell on a life that never learned may fly. The freeze is a sitting's (rulings 114, 135).

**18:20Z, after W50 read line 3 BOTH, before any cell:** HALF is not flown (W50 answered MIX), so four stores × two nets × ten replays = 80 cells. Changed, and only so that nothing
gets easier: Holm's divisors stay those of three questions; an answer whose starvations point the other way is "not shown" (ruling 273). **Read "Odds after W50" before stamping.**

Plan: part His brain, stage 2, step 4. Serves M7 and CHAMPIONS' END-FIT row 2 (what he takes along to a person's machine).

## Why
K1-R keeps 300k of his decisions and eats 0.64 × the seat by 450–500k. W50 (`r4w_forget_or_mix.md`, queued) tells dropping from mixing. It cannot tell
*fewer rows* from *rows kept without the one that follows*. If whole stretches cure it, 300k decisions may do for the hand-over; if not, he needs far more.

## Prior
PUBLISHED_PRIORS §39. Half the rows, evenly thinned: 0.95–0.98 × on Atari, 0.28–0.57 × on tasks hungry for coverage. A reservoir of single rows did poorly and
chained 10-step rows matched the full store at 1:10 (DQN type, 2607.25123). Half recent under resets: +26 to +43 % at 10 updates a step, little at 1. **Predicted:**
EVEN 0.9, RUNS ≥ EVEN, K1R 0.8, HALF 1.05 of ALL. Not in the record: SAC, stretches, resets every 50k. Nothing home-made but the thinning.

## What is on file (counted 12-26 04:26Z)
All ten round-3 seeds 1461–1470 kept a whole B+K1 replay on Kaggle, cut at 460k (four), 520k, 540k (two), 560k, 600k or 680k. So the first 450,000 rows exist ten
times and **no life has to be flown to make them.** Five would not do: with five pairs the exact test can never reach 5 % (its smallest p is 0.0625).
These same lives ate **3.39 per 1k in their real 450–500k cycle**: a known answer.

## Cell
Fresh nets and optimisers, as K1's reset at 450k makes them; a store made from rows 0–450,000 of that seed's life; a fresh body in that seed's world; 50,000 decisions; the seat's
settings otherwise. Number: meals per 1k decisions lived in those 50,000, the unfinished life counted.
| store | old rows | batch |
|---|---|---|
| ALL | all 450k | even |
| EVEN | 300k single rows, even thinning | even |
| RUNS | 300k as 300 stretches of 1,000 | even |
| K1R | last 100k + even 200k (K1-R's own buffer) | half and half |
| HALF | last 100k + all 450k (W50's own buffer) | half and half |

In ALL, EVEN and RUNS a row lived during the cycle is drawn as often as in ALL, so they differ only in the old rows.

## Rule (`experiments/forge/keep_swap.py`, read once; written before any cell)
Ten replays, paired, a replay's nets averaged, exact two-sided sign-flip. Two gates, then three questions with Holm's correction at 5 %.
- **Gate 1, known answer:** ALL is not below what the life itself ate in that cycle. Else NOT READ: the harness is broken.
- **Gate 2, the loss comes back:** K1R is below ALL. Else NOT READ: one cycle on a swapped store cannot explain K1-R's loss.
- **ROWS** EVEN against ALL · **CHAINS** RUNS against EVEN · **MIX** HALF against ALL. Each: costs him / helps him / not shown.

It names no arm and moves no seat. "Not shown" never means "no cost".

## Odds (`keep_swap odds`, 1,000 draws; chance each is shown)
Noise of a paired gap 0.63 (neighbouring cycles of these lives; K1-R against the seat in its last cycle gives the same), 0.45 with two nets a replay.
| truth | nets a replay | ROWS | CHAINS | MIX |
|---|---|---|---|---|
| few rows cost 20 % | 1 / 2 | 0.70 / 0.93 | 0.02 / 0.03 | 0.03 / 0.02 |
| broken chains cost 20 % | 1 / 2 | 0.73 / 0.96 | 0.74 / 0.95 | 0.04 / 0.05 |
| the mix costs 20 % | 1 / 2 | 0.03 / 0.03 | 0.02 / 0.03 | 0.68 / 0.95 |
| **as the record predicts** (10 %, 5 %, +5 %) | 1 / 2 | **0.20 / 0.35** | 0.06 / 0.10 | 0.05 / 0.10 |

**The weak place is the last row.** If each cause is as small as the record says, this test will most likely name none. It finds one big cause, not several small ones.

**Odds after W50 (`keep_swap_job odds`, four stores, two nets, 2,000 draws).** W50 put the cost of dropping rows at 8 %, under the mix.
| truth | ROWS shown | CHAINS shown | EVEN above K1R (beside, decides nothing) |
|---|---|---|---|
| few rows cost 20 % | 0.94 | 0.02 | 0.93 |
| broken chains cost 20 % | 0.96 | 0.96 | 0.93 |
| as the record predicts | 0.36 | 0.11 | 1.00 |
| **8 %, by few rows** | **0.21** | 0.02 | 0.99 |
| **8 %, by broken chains** | **0.24** | **0.23** | 0.98 |

**So if W50 is right, this test names nothing three times in four.** What it would settle almost surely is another question: does a 300k store drawn EVENLY beat K1-R's? That is
the cure W50 points at, and the reader prints it, but it is no question of this page. **For the sitting:** freeze as it is, or put EVEN against K1R (does it cure) and EVEN
against ALL with a stated largest loss (is it enough) in place of ROWS and CHAINS. My choice is the second; it needs no new cell, only a rule written before the first.

## Price and my advice
(Superseded by the timing cell under Built: ≈ 17 kernel-h.) ≈ 0.7 kernel-h a cell (20 decisions a second, not timed): 50 cells ≈ 35, with two nets a replay ≈ 70, Kaggle CPU, 0 GPU. **Advice: read W50 first.** Line 1 or 3 there → fly this
with two nets a replay and without HALF (W50 will have answered MIX): 80 cells ≈ 56. Line 2 there → ROWS and CHAINS matter less; do not fly it. One net a replay is not worth flying.

## Built
The five stores, the judge and its odds, `tests/test_keep_swap.py` (contents, ages, chains, draw shares, no row after 450k, a short replay refused, each verdict, both gates).
The cell (`run_cell`) runs on a tiny real life (`tests/test_keep_swap_cell.py`): the same cell twice gives the same nets and lives; another store or net number, other nets in the
**same world**; training starts at once on the old rows; input scales and temperature are the life's (K1's reset keeps both), nets, optimisers and body are new; another seed's life is refused.
**Known, the same for every arm:** those scales come from the cut (460k–680k decisions), not from 450k, and he starts the cycle in a new body.
**The Kaggle job** (`experiments/forge/keep_swap_job.py`, `tests/test_keep_swap_job.py`): one replay a kernel, its round-3 kernel mounted and checked against its receipt, eight cells, four at a time;
a judged replay is refused on a draft; `read` runs once, on ten whole files. `scripts/swap_wait.sh PIN UNIT...` takes the seats and reads (`scripts/test_swap_wait.sh`).
**Timing cell, home 18:33Z** (`jack-cpu-1798309199`, pin `b2e9bc6f`; four stores at full size at once, 10,000 decisions, on R3-BK1-lr0 s1466, a life that never learned): 4 of 4 whole, 17.4 decisions a
second each, 78 s to load, at most 2.9 GB a cell. **So a replay's eight cells take ≈ 1.7 h and the whole test ≈ 17 kernel-h, not 56** (inferred: 50,016 decisions at that speed, two rounds of four).
A cycle ends on the next multiple of 32 decisions (50,016); the reader now expects that, and accepts this real file. Meals there mean nothing. **Nothing else is owed before a freeze.**
The first timing kernel (18:14Z) died in all four cells: round 3's saved bodies cannot be read by today's code (they are found by line number). The cell never uses that body, so it now
loads only the rows, scales and temperature, shown equal to the old loader's. World code since round 3: new options, all default off.
**After the stamp:** push, a clean worktree at the pin, then two waiters, `swap_wait.sh PIN 1461 1462 1463 1464 1465` and `swap_wait.sh PIN 1466 1467 1468 1469 1470`.

## Branches
ROWS costs, CHAINS not → he needs more rows: size it by PRIORS §10 (e). · CHAINS helps → a store of whole stretches enters a later round, on fresh seeds. · MIX costs → a small store drawn evenly. ·
nothing shown → said so; no seeds added. · a gate fails → NOT READ, INBOX. · a cell errors → ruling 197's one relaunch.

## RESULT
(empty)
