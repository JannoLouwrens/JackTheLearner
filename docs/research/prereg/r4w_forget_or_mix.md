# Pre-registration — did the bounded memory lose by forgetting, or by how its batches are drawn? (one arm beside forge round 4)

**STATUS: FROZEN 2026-12-26 (JACK; ruling 271 is the freeze).** Nothing flown at the stamp. Before it, wording only: lines 1 and 2 name the larger
cost seen, never the only one, and the reader prints that sentence with both gaps and their intervals. No threshold, window, seed or arm moved.

Plan: part His brain, stage 2, step 4. Serves M7 and CHAMPIONS' END-FIT row 2 (what he takes along to a person's machine).

## Why
K1-R (last 100k decisions + a 200k uniform sample of his life, batches half and half) eats 0.73 x the seat from 200k on, 10 of 10 seeds
(`forge_r4.md`, "Beside it"). It starts there, where it first drops memories. But the same batches also over-draw recent life more and more as he
ages (1.6 x at 225k, 3 x at 500k), so the mix could do the same harm. If forgetting is the cause, his hand-over must carry far more than
300k decisions; if the mix is, a small memory drawn evenly may do.

## Prior
(Fuller, and later: §39. Against the seat it expects +5 % (−7 … +20), too small for ten seeds; line 1 at ≈ 80 %.) PUBLISHED_PRIORS §10: CLEAR (1811.11682) on three tasks in turn: batches half new, half old score 31.40 / 8.00 / 18.13, all-old batches
31.09 / 7.48 / 13.39, none 17.99 / 5.01 / 10.87. So the mix did not hurt there and helped the newest task; drawing recent rows more often also raised
SAC on Ant (2775 → 4327 at 1.5M). A 1k store forgets, a reservoir does not (Isele & Cosgun 2018). **So the record expects line 1**, and W50 level with
the seat or above it. Not in the record: SAC whose nets are redrawn every 50k and who relearns from the store each time. Nothing home-made: SB3's buffer twice.

## Arm
| arm | recent store | life store | batch | dropped | flown |
|---|---|---|---|---|---|
| seat, B+K1 | — | all | even over his life | nothing | round 4 |
| K1-R | 100k | 200k sample | half and half | from 200k on | round 4 |
| **W50** | 100k | **500k = all** | half and half | **nothing** | 10 cells |

One number differs from K1-R (`reservoir_size` 200,000 → 500,000). Seeds 1471–1480, 500k decisions, round 4's world and venue (Kaggle CPU).
**Up to decision 200,000 W50 is K1-R draw for draw** (shown on the buffer, `tests/test_r4w.py`), so the first 200k check that the new pin and the
machine are the same program. If the chips agree, whole lives will match; the reader prints on how many seeds.

## Rule (`experiments/forge/r4w_read.py`, read once)
Meals per 1k decisions lived, paired by seed, exact two-sided sign-flip over ten seeds, 5 %.
| line | when | what it means |
|---|---|---|
| 0 NOT READ | W50 and K1-R differ in 0–200k | not the same program; nothing is read |
| 1 FORGETTING | in 200–500k above K1-R, not below the seat | what he forgot is the larger cost seen; a cost of the mix is not excluded |
| 2 MIX | below the seat, not above K1-R | over-drawing recent life is the larger cost seen; a cost of forgetting is not excluded |
| 3 BOTH | above K1-R, below the seat | each costs |
| 4 NOT TOLD APART | neither | say so |

**What "forgot" means here (PRIORS §39).** K1-R's old half is an even thinning, so no period of his life is missing. It has fewer different rows,
draws them more often, and holds many without the row that follows; line 1 does not say which of these cost him, nor how much of his life is enough.
**If his lives match K1-R's up to 200k on 0 of 10 seeds,** the headline also says that sameness rests on the meal rates alone.

**It names no arm and moves no seat.** These seeds chose the question, so W50 above the seat would be a reason to enter it in a round on fresh seeds.
The control is K1-R itself: the same program with memories dropped, already shown to lose.

## Odds (`r4w_read odds`; W50's ten late rates drawn from the seat's, from K1-R's, or half way between)
| truth | 1 FORGETTING | 2 MIX | 3 BOTH | 4 |
|---|---|---|---|---|
| forgetting only | **0.99** | 0.00 | 0.00 | 0.01 |
| mix only | 0.00 | **0.99** | 0.00 | 0.00 |
| half each | 0.32 | 0.28 | 0.06 | 0.34 |

Drawn from the same twenty cells that raised the question, so flattering. **The weak place is the last row:** a cause split evenly is called one or the
other six times in ten. So line 1 or 2 names the larger cause, never the only one; the two gaps with their intervals are printed for that.

## Price
10 cells, 4 units, ≈ 24 kernel-h of Kaggle CPU (round 4: 121.5 for 50 cells), 0 GPU. Timing is not owed: K1-R's own cells ran at the seat's speed
(20.2 decisions a second); the replay is 1.2 x the seat's rows. Behind J66 and P6's rerun.

## Built
Arm `R4-W50`, variant `r4w`, reader, `tests/test_r4w.py`; cut-and-carried equals unbroken for this arm (`tests/test_r4_chain.py W50`).
**After the freeze:** clean worktrees at the pushed pin, four rows LAST in `seat_queue.txt`; `scripts/r4_wait.sh w50` reads once when four units are home and whole.

## Branches
1 or 3 → END-FIT row 2 needs the whole life, or a store that loses less: size it by PRIORS §10 (e), INBOX. · 2 → a small store drawn evenly is the
next candidate, INBOX. · 4 → said so; no more seeds on this page. · a cell errors → ruling 197's one relaunch.

## RESULT
**Read once, 2026-12-26 17:54Z (pin `f6d05886`): line 3, BOTH. "Forgetting and over-drawing recent life each cost him."** 10 of 10 cells whole, rc 0.
W50 and K1-R lived the same lives up to 200k on 10 of 10 seeds, so the new pin and the machines are the same program.
| 200–500k, meals per 1k | other | W50 | gap (95 %) | p | ratio | seeds below |
|---|---|---|---|---|---|---|
| against K1-R (what forgetting costs) | 2.16 | 2.34 | +0.19 (+0.05 to +0.35) | 0.045 | 1.09 | 3/10 |
| against the seat (what the mix costs) | 2.97 | 2.34 | −0.62 (−0.91 to −0.36) | 0.002 | 0.79 | 10/10 |

**How sure each half is.** The mix is clear: 10 of 10 seeds. Forgetting only just passes (p .045, 7 of 10 seeds). Of the 0.81 meals K1-R loses to the seat, about three
quarters goes with the mix, one quarter with what was dropped. The record had pointed at line 1, and at a mix that costs nothing: here it was the larger cost.
**Beside it, deciding nothing** (computed after the read): starvations per 100k in 200–500k, mean of ten seeds: seat 6.1, W50 10.1, K1-R 11.3, the same order.
**Not shown:** that a small store drawn evenly is as good as the seat. No arm did that; W50 kept everything.
