# Forge round 7: with turned memories, can his nets be left alone? (`experiments/forge/r7_nowipe.py`; plan part: Learning to eat; seat: Learning core)

**STATUS: FROZEN 2027-01-02 13:35Z (JACK, in FORGE's place, under order J78 and ruling 320), 44 cells, before its price is known and before any learner is judged.**
It flies only if its timing kernel comes home whole and prices it at ≤ 125 kernel-h and ≤ 11.5 h a kernel; `r7_nowipe submit` itself refuses a unit otherwise. Unpriced or dearer → nothing flies, and a worker writes it in INBOX.
Why stamped first, as page `sign` was: rule, arms, seeds and size do not depend on the price, and `scripts/go_when_timed.sh` can then launch it the minute it is priced, with nobody awake. Drafted by FORGE; nothing of the rule has moved since.
**TIMING GRANTED by ruling 316**: one kernel, N and V, 60,000 decisions, at most 3 kernel-h. Each flies twice (seeds 1898 and 1899, which no page judges), so the machine is as full as a page's
unit makes it; that costs no more kernel-hours. N must report 0 redraws and V 1. Hours only; never compared with T.

**Why now.** The working learner redraws his actor and critics from nothing every 50,000 decisions (K1). Round 5's own cells
(`python -m experiments.forge.turned_base`, 20 seeds, late half) show what that costs him now that his memories are turned:

| late starvations by tenth of the cycle since the last redraw | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
|---|---|---|---|---|---|---|---|---|---|---|
| B + K1 (350) | 67 | 10 | 15 | 26 | 26 | 29 | 28 | 39 | 52 | 58 |
| **B + K1 + turned memories (128)** | **49** | 13 | 5 | 5 | 8 | 7 | 9 | 10 | 10 | 12 |

- Spread evenly, the first tenth would hold 13 of the 128. It holds 49 (38 %). Without the surplus he would starve about .7 × as often.
- Before turning, he also got worse as a cycle aged (10 → 58), which is what the redraw rescued him from. With turning that rise is small (5 → 12).
- This is a look at cells already read. It does not show that he would hold without redraws.
- END-FIT: a Jack in people's hands cannot be wiped every 50,000 decisions.

**Prior.** Ma 2024, ICLR (2310.07418, DrQ-v2, pixels): "Reset can significantly enhance performance in the absence of DA"; with augmentation "the introduction of Reset
leads to only slight improvements, or occasionally, a decrease". Its figures' values were not read. Nikishin 2022 (2205.07802 Tab. 6): at our one update a step, resets did
not help SAC at all (401 with, 500 without). AGAINST: ours is a collapse, not the record's overfitting. Without redraws and without turning he kept eating on 0 of 20 seeds at 1M
(old base, fixed temperature), and weight decay in place of redraws failed (P7, .005). Nobody has tested it with needs. **Forecast: any yes, one in three.**

**Cells.** Round 4's room and learner, 500,000 decisions, old births (the base's cells have them).
| arm | change to the base | seeds |
|---|---|---|
| T, the base | none: round 5's own cells, already read, not flown again | 1481–1500 |
| **N** | his nets are never redrawn | 1481–1500 |
| V, plain variation (source `control`) | C5's settings (lr 4.27e-4, tau 3.67e-3, warm-up 2,500), redraws kept | 1481–1500 |
| D | no redraws and no turning | 1481–1484 |

44 cells, 11 kernels of four. Round 5's cells took 7.7–10.6 h, so about 8–10.6 h a kernel, **≈ 105 kernel-h, at most 125**. Each cell keeps its nets and the scales of his senses.
T's numbers are known and T won on these seeds, so they may flatter it, which makes EATS MORE harder. **But the idea came from T's own starvations on these same seeds** (the table above): if the 49 in
the first tenth were partly luck, T's starvations are too high and LIVES LONGER comes easier. Written before any flight (ruling 316): **a yes by LIVES LONGER alone moves no seat until N and T
have both flown on fresh seeds**, and by J78 no yes of any kind moves a seat before 20 fresh seeds of both.

**Early stop, after kernels 1–3 (≈ 30 kernel-h).** N's late meals on 1481–1484 at most half of T's → COLLAPSED; the other eight do not fly. It can only end the round, never say yes.

**Rule** (late half, 250–500k, N against T, paired by seed, exact one-sided sign-flip, p ≤ .025 each; read once, all 44 cells whole, each cell's own learner says turned or not and how often redrawn).
- **EATS MORE** iff meals p ≤ .025 and N's starvations, summed, ≤ T's. **LIVES LONGER** iff starvations p ≤ .025, N's sum ≤ 0.67 × T's, meals not below.
- **WORSE** iff fewer meals or more starvations, p ≤ .025.
- **AS GOOD, UNTOUCHED** iff N's meals beat 0.9 × T's with p ≤ .025 and N's starvations, summed, ≤ T's.
- **NOT SHOWN** otherwise.
- Beside, no verdict: N above V on both numbers (does the source pay?); D at most half of N on 4 of 4 (is it the turning that holds him?).

**Odds** (`r7_nowipe odds`, 250 draws a row; N redrawn from T's seeds, not paired)

| N's truth: meals / starvations | any yes (EATS MORE, LIVES LONGER, AS GOOD) | WORSE | not shown | stopped early |
|---|---|---|---|---|
| 0.5 × / 4 × | 0.00 | 0.83 | 0.00 | 0.17 |
| 0.8 × / 1.5 × | 0.00 | 1.00 | 0.00 | 0.00 |
| 0.9 × / 1.25 × | 0.00 | 1.00 | 0.00 | 0.00 |
| 1 × / 1 × | 0.52 | 0.01 | 0.47 | 0.00 |
| 1 × / 0.69 × | 1.00 | 0.00 | 0.00 | 0.00 |
| 1.05 × / 0.69 × | 1.00 | 0.00 | 0.00 | 0.00 |
| 1.1 × / 0.5 × | 1.00 | 0.00 | 0.00 | 0.00 |

If N is truly the same on both numbers, the rule says so only half the time (its summed starvations must not be above T's).

**Branches.** EATS MORE, LIVES LONGER or AS GOOD → INBOX: the sitting rules whether N takes the learning-rule seat; then a longer life, because a slow decay past 500k is not tested here.
· WORSE or COLLAPSED → the redraw stays and its hole is the target: pool line P3 (the fresh nets study his memories before they act). · NOT SHOWN → no seat moves; P3 next.
· A cell not whole → its kernel once more, once.

**Flying it** (page `nowipe`, records in `/data/jack-logs/j71/nowipe/`). `scripts/plate_wait.sh nowipe PIN UNIT` from a clean worktree at a pushed pin; cap 11.5 h a kernel. It stops at the first
dead cell. Units 4–11 ask for no seat before 1–3 are home, and the door refuses them if N has collapsed. No unit flies unpriced, or above 11.5 h a kernel or 125 kernel-h the round.
