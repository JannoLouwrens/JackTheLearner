# Pre-registration — which part of a small memory costs him? Fresh nets on five versions of one past (the swap test)

**STATUS: FROZEN 2026-12-27 (JACK, by ruling 285: the Director's sitting ordered the two questions and the 15 %; the worker wrote rule, odds and tests, and this stamp).** No judged cell existed when the rule was written.

Four stores (HALF is not flown: W50 answered MIX) × two nets × ten replays = 80 cells. **The rule in force is "Rule" below.** The first draft's questions ROWS, CHAINS and MIX, with their odds, are in git (`5055555b`); ROWS and CHAINS are now printed and decide nothing.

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

## Rule (`experiments/forge/keep_swap_job.py`, `judge`; read once; written 12-27 before any judged cell)
Ten replays, paired, a replay's two nets averaged, exact two-sided sign-flip. Two gates, unmoved, then two questions with Holm's correction at 5 % over the two.
- **Gate 1, known answer:** ALL is not below what the life itself ate in that cycle. Else NOT READ: the harness is broken.
- **Gate 2, the loss comes back:** K1R is below ALL. Else NOT READ: one cycle on a swapped store cannot explain K1-R's loss.
- **CURE:** EVEN eats more than K1R. Does drawing 300k rows evenly mend what K1-R's store costs him?
- **ENOUGH:** EVEN's loss against ALL is under 15 %: the upper end of the loss's 95 % interval lies under it (the same exact test on EVEN − 0.85 × ALL). 15 % is ruling 285's.
- **Starvations (ruling 273) can only take an answer away:** CURE, if EVEN starves more than K1R in sum; ENOUGH, if EVEN starves more than ALL ÷ 0.85 in sum. The second line is
  the worker's reading of 273 for a "not much worse" claim: a loss of the same 15 % by the other count.

It names no arm and moves no seat. "Not shown" never means "no loss" and never means "too much". ENOUGH is asked for one 50k cycle on nets of 450k's age, not for a life.

## Odds (`keep_swap_job odds`, 2,000 draws; chance each is said)
Noise taken from the file: meals 0.45 on a paired gap with two nets; starvations 3.1 per 100k on a store's cycle, tied to meals at −0.75 (rounds 3 and 4, 350–500k; inferred for a swapped cell).
| truth (EVEN, K1R as shares of ALL) | CURE | ENOUGH | ENOUGH without the starvation line |
|---|---|---|---|
| 0.73, 0.73 (even drawing does nothing) | 0.02 | 0.00 | 0.00 |
| 0.85, 0.73 (on the line) | 0.60 | **0.02** | 0.02 |
| 0.90, 0.73 | 0.89 | 0.18 | 0.21 |
| **0.92, 0.73 (what W50 measured)** | **0.95** | **0.31** | 0.38 |
| 0.95, 0.73 | 0.98 | 0.50 | 0.64 |
| 1.00, 0.73 | 1.00 | 0.73 | 0.95 |

**So CURE will almost surely be settled, and ENOUGH most likely not:** if he loses 8 %, two times in three the page will say "CURE only". That is then a loss too small to rule out, not a loss found.

## Price and my advice
(Superseded by the timing cell under Built: ≈ 17 kernel-h.) ≈ 0.7 kernel-h a cell (20 decisions a second, not timed): 50 cells ≈ 35, with two nets a replay ≈ 70, Kaggle CPU, 0 GPU. **Advice: read W50 first.** Line 1 or 3 there → fly this
with two nets a replay and without HALF (W50 will have answered MIX): 80 cells ≈ 56. Line 2 there → ROWS and CHAINS matter less; do not fly it. One net a replay is not worth flying.

## Built
The five stores, the judge and its odds, `tests/test_keep_swap.py` (contents, ages, chains, draw shares, no row after 450k, a short replay refused, each verdict, both gates).
The cell (`run_cell`) runs on a tiny real life (`tests/test_keep_swap_cell.py`): the same cell twice gives the same nets and lives; another store or net number, other nets in the
**same world**; training starts at once on the old rows; input scales and temperature are the life's (K1's reset keeps both), nets, optimisers and body are new; another seed's life is refused.
**Known, the same for every arm:** those scales come from the cut (460k–680k decisions), not from 450k, and he starts the cycle in a new body.
**Kept (12-27):** each cell leaves its brain and input scales in its kernel's output (`kept/STORE_SEED_NET/`), not fetched; a failed save is written down and costs the cell nothing.
**The Kaggle job** (`experiments/forge/keep_swap_job.py`, `tests/test_keep_swap_job.py`): one replay a kernel, its round-3 kernel mounted and checked against its receipt, eight cells, four at a time;
a judged replay is refused on a draft; `read` runs once, on ten whole files. `scripts/swap_wait.sh PIN UNIT...` takes the seats and reads (`scripts/test_swap_wait.sh`).
**Timing cell, home 18:33Z** (`jack-cpu-1798309199`, pin `b2e9bc6f`; four stores at full size at once, 10,000 decisions, on R3-BK1-lr0 s1466, a life that never learned): 4 of 4 whole, 17.4 decisions a
second each, 78 s to load, at most 2.9 GB a cell. **So a replay's eight cells take ≈ 1.7 h and the whole test ≈ 17 kernel-h, not 56** (inferred: 50,016 decisions at that speed, two rounds of four).
A cycle ends on the next multiple of 32 decisions (50,016); the reader now expects that, and accepts this real file. Meals there mean nothing. **Nothing else is owed before a freeze.**
The first timing kernel (18:14Z) died in all four cells: round 3's saved bodies cannot be read by today's code (they are found by line number). The cell never uses that body, so it now
loads only the rows, scales and temperature, shown equal to the old loader's. World code since round 3: new options, all default off.
**After the stamp:** push, a clean worktree at the pin, then two waiters, `swap_wait.sh PIN 1461 1462 1463 1464 1465` and `swap_wait.sh PIN 1466 1467 1468 1469 1470`.

## Branches
CURE and ENOUGH → a 300k store drawn evenly is what he carries to a person's machine (END-FIT row 2), INBOX. · CURE only → it helps, enough is not shown; print the loss and its interval. ·
ENOUGH only → INBOX, the sitting's. · neither → nothing shows less than his whole life will do; say so. · a gate fails → NOT READ, INBOX. · a cell errors → ruling 197's one relaunch. No seeds added.

## RESULT
**Read once, 2026-12-28 03:19Z (pin `2a564750`): CURE only. "Even drawing helps, but a loss under 15 % is not shown."** 80 of 80 cells rc 0, 50,016 decisions each.
| store | meals per 1k | of ALL | starvations per 100k |
|---|---|---|---|
| ALL | 3.07 | 1 | 5.7 |
| EVEN | 2.44 | 0.79 | 9.3 |
| RUNS | 2.52 | 0.82 | 8.0 |
| K1R | 1.79 | 0.58 | 14.1 |

- **Gates:** 1 passes: ALL 3.07 against 3.39 in the lives themselves, not shown below (p .21), though lower on 8 of 10. 2 passes: K1R below ALL by 1.28.
- **CURE: yes.** EVEN over K1R by 0.65 (p .004, 9 of 10 replays), and he starves less.
- **ENOUGH: not shown** (p .18). EVEN loses **20.6 %** (12.6 to 29.8 %). The starvation line would have refused it too (9.3, at most 6.7 allowed).
- **Beside, deciding nothing:** ROWS −0.63 (p .002, EVEN below ALL on 10 of 10); CHAINS +0.08 (p .47): keeping whole stretches is not shown to help.

**In words.** Drawing evenly wins back about half of what K1-R's store costs him in this cycle. The other half goes with the third of his old rows that was dropped. A loss is shown here, not merely "not ruled out";
only its being above 15 % is unsettled. So nothing yet says less than his whole life will do.
**Computed after the read, deciding nothing.** The odds table expected a loss near 8 %, from W50. That figure averages 200–500k, a stretch that starts with nothing dropped. W50 minus K1-R by age: 0.10 at 200–300k,
0.10 at 300–400k, 0.36 at 400–500k (p .54, .36, .06). It fits a cost that grows as more is dropped; it does not show one, and the two tests drew their batches differently.
**Limits.** One 50k cycle, fresh nets, 450k rows cut to 300k; not a life lived on such a store. Not known: what a larger store costs, or a longer life.
**On the record:** single-life lengths by arm were printed before the read for replay 1466 and part of 1468 (12-27). Rule, seeds and reader were frozen before that and the read was automatic; nothing moved.
