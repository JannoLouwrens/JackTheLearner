# Pre-registration — does living teach him? The successor to `LF.04`, on the working brain (ORDERS J66, ruling 253)

**STATUS: FROZEN 2026-12-23 (JACK, by ruling 263): built, its tests pass, no cell has run.** This line opens the pilot only.
**STATUS-CLAIM: FROZEN 2026-12-25 (JACK, by ruling 263):** the pilot is read once, M = 453.5 s stands below; no claim cell has run. Nothing else changed.
B with resets is a tool (ruling 248): a PASS says "this brain, living in this world, learns to live longer". It moves no seat and says nothing
about brain A. `LF.04` stays FAIL.

## The question
`LF.04` FAILED on the home-made learner (`LF_04_FAIL.md`): he never foraged, and a frozen twin that keeps still
lives as long. Its own condition for a re-run was a learner that eats ≥ 5 floor meals a life. B+K1 does: 5.6–12.6 a
life in his first 100k decisions, 30–38 late (K1B-W, 3 seeds). Does he outlive BOTH of his frozen twins, and his own youth?

## Prior
- Ours, already on file: 11 seeds of B+K1 beside twin B at 1M (`python -m experiments.lf04b_sizing`; forge r3 1461–1470,
  K1B 3301). **So learner-over-B is close to known before a seed flies.** What is new here: twin A at 1M (never run), the
  noise twin, the shuffled learner, fresh seeds, and a ledger row that could fail.
- Published: SAC + full resets with the whole life kept, IQM 501 → 656 (Nikishin 2022 Tab. 2; PUBLISHED_PRIORS §10), paying
  from replay ratio 9; at ratio 1, ours, 500 → 401 (Tab. 6; §5). So resets are not a free gain on the record. No published row is
  known to us that compares a living learner with its own frozen twin across deaths.
- Prediction: PASS, 3 of 3. The likeliest failure is "late − early" (reason under "Life length").

## World and learner
Forge r3's rung-L cell unchanged: `R3-BK1` (bins16 on the kind paint, body frames, d 0.75, floor food only, `terminal_obs`
"dying", K1 resets 50k…950k, whole life in replay), 1,000,000 decisions, deaths real, one world a seed. No dark eye.

## Arms (5, paired on every seed)
| arm | what it is | role |
|---|---|---|
| learner | `R3-BK1` | the claim |
| **A** | lr 0, no resets: one untrained net for life | gate |
| **B** | lr 0, the learner's own resets | gate, and must-fail through the gate against A |
| noise twin | A with another exploration stream (the policy's noise key moved after birth; same net) | must fail |
| shuffled | the learner, resets kept, outcomes permuted (below) | must fail |

Twins run their updates at lr 0; they do not skip them. `tests/test_frozen_twins.py` (new, passes): B holds the learner's exact
actor weights at birth and just after each reset, A's never move, and a twin that skips updates gets other nets (caught). The
observation normaliser runs in every arm on that arm's own life, so the same weights may still see slightly different numbers.

**Shuffled, on a replay learner.** `LF.04` permuted rewards inside a rollout segment. Copied here (32 decisions = 6.4 s) that
would leave most of the credit in place (on a toy world the pay is still readable from the look, correlation > 0.5; dealt over the draw, < 0.05). So: permute (reward, death flag) TOGETHER across the whole 8,192-row draw of each
training round. Permuting reward alone would leave "this look was followed by death" readable, and that is an outcome.

## Gate (one function, all arms)
early = mean life of the first third of an arm's lives, late = of its last third, at 1M decisions; the unfinished life is not a life.
Read by `experiments/lf04b_read.py`, once. `fires(X, T)` ⇔ late(X) − late(T) ≥ M and late(X) − early(X) ≥ M.
- **PASS** ⇔ on every seed `fires(learner, A)` and `fires(learner, B)`; and on no seed `fires(B, A)`, `fires(noise, A)`, `fires(shuffled, A)`.
- **FAIL** otherwise. **VOID** ⇔ an arm is not home whole after its one relaunch (ruling 197), or the nets are not what the arms are said to be:
  all five born one net; B and shuffled handed the learner's at each of the 19 resets; A, B and noise never moving otherwise; learner and shuffled
  moving. Compared by four projections of the weights, tolerance 1e-4 of their size, because two kinds of host may round a draw differently.
- **M** = max(20 s, 2·sd·√(2/5)), sd = the larger of A's kind and B's kind, single lives, pilot seed only. On file sd is 261 (A's
  stand-in: lives before the first reset) and 266 (B), so **M ≈ 336 s** (LF.04's was 273). The √(2/5) stays although a third is
  now 43+ lives; the matching √(2/43) would give 115 s. Kept because it is the stricter one.

## Life length: why not 15 lives
| form | seeds of 11 that clear M ≈ 336 s | min gap over A's stand-in / B / own first third |
|---|---|---|
| LF.04's: 15 lives, first 5 vs last 5 | **0** | twins reach 53k decisions: one reset, so A ≈ B |
| 45 lives, first 5 vs last 5 | 4 | |
| 300k, thirds | 1 | 123 / 138 / −174 |
| 500k, thirds | 6 | 287 / 171 / 86 |
| 700k, thirds | 11 | 582 / 502 / 364 |
| **1M, thirds (proposed)** | **11** | 759 / 820 / 371 |

Twin B fires on 0 of 11 at every length. 15 lives would FAIL a brain that does learn. 1M is chosen on these records, so the claim
seeds must be fresh. 11 of 11 bounds a seed's pass chance only at ≥ 0.76 (95 %), so 3 of 3 at ≥ 0.44.
**The tight clause is late − early.** Lives are cut at 9,000 decisions (1,800 s), so a learner whose first third averages above
≈ 1,464 s cannot pass however good he gets; the highest on file is 1,339. That error can only cost a PASS, never buy one.

## What differs from LF.04 (for the sitting)
1. **N:** equal decisions (1M; ≈ 130–180 learner lives, ≈ 270–290 twin) instead of 15 lives; thirds stay thirds. Reason: the table.
2. **A capped life.** LF.04 stopped the arm at the cap and VOIDed on any capped twin. Here 28 of 3,042 twin lives reached it, on 9 of
   11 seeds, so that rule would VOID almost every run. Instead he gets a new body and lives on, as in every run of this world. A
   capped learner life counts at its cut length (against the claim); a capped A or B life, as the twin compared to, counts
   DOUBLE, because its true length is unknown and cutting it would help the claim. The table already does this for B.
   **Added before the freeze, stricter:** a control (B, noise, shuffled) fires if it fires under ANY of the four counts, its own capped lives and
   A's each once or double. A control cut short would otherwise be spared. On the 11 held seeds B's best is +108 s over its youth, so 336 is far.
3. Cap 9,000 decisions, not 12,000: what this world's records used.
4. Shuffling, as above. 5. Two frozen twins, both gating (ruling 253). Items 4 and 5 are stricter; 1–3 are changes of form.

## Seeds, pilot, price
- Claim seeds **4601–4603**; pilot seed **4600** (ruling 263; 4501–4505 went to J63's foragers).
- Pilot: A, B and the noise twin on 4600, one kernel; no learner in it. It sets M, once, before any claim cell runs.
- 15 claim cells + 3 pilot = 6 Kaggle CPU kernels of 3 cells. The 16 r3 kernels of this shape took 12.4–16.3 kernel-h (mean 14.4),
  2–3 sessions each → **≈ 86 kernel-h (75–98), 0 GPU-h**. lr-0 cells cost the same as learning ones.
- Cheaper: 700k also cleared 11 of 11 (≈ 60 kernel-h), but its thinnest gap is 364 against 336. Not proposed.

## Built (12-23)
- Arms: `pilot_b2.PILOT_LF4_ARMS`; marks, deal and noise move: `experiments/lf04b.py`; variants `lf4p` (pilot, 1 unit) and `lf4` (claim, 5 units:
  a seed's learner / B / shuffled share a kernel, A and noise fill the other two) in `experiments/j24_launch.py`.
- The noise twin shares A's 5,000 warm-up decisions (uniform acts from the world's own stream); its exploration differs from there on.
- `tests/test_lf04b.py`: the noise twin has A's net and other acts; a real reward signal does not survive the deal, the 32-decision deal is caught
  leaving it; a toy learner learns and a dealt one does not; every clause and every control turns the reader alone; a capped twin counted once is
  caught. `… chain`: the learner cut twice IS forge r3's `R3-BK1` unbroken; the deal crosses a cut; a carry that forgets it is caught.

## Margin
**M = 453.5 s** (read once 2026-12-25 20:09Z; pilot seed 4600, 3 cells whole, pin `871d6651`). sd of single lives: never-reset twin A 358.5
(249 lives), twin B 270.3 (276). The page expected ≈ 336 from A's stand-in; the real A is more variable (12 of 249 lives reached the cap).
Neither control fires on the pilot seed. A lives 822 s late, B 671.
**What this does to the prediction, written before any claim cell:** at 453.5 the 11 held seeds clear 9 of 11, not 11 of 11; both misses (415,
371 s) are on "late − early", where the cap bites. By that rate 3 of 3 is about 0.55, no longer likely. The bar and the seeds stand. A FAIL
on that clause alone was named in advance as the cap's doing (ORDERS J66), and will be said so; it will not be re-read.

## RESULT
**FAIL** (read once 2026-12-26 11:32Z; 15 cells whole, pin `11c4fd2f`, no net out of place, no control fired; ledger row `LF.04b`).
Mean life in seconds, first third → last third of his lives:

| seed | learner | A | B | noise | shuffled | over A / over B (need 453.5) | over his own youth (need 453.5) |
|---|---|---|---|---|---|---|---|
| 4601 | 1262 → 1665 | 655 → 667 | 731 → 710 | 673 → 696 | 596 → 570 | 999 / 955 | **403: misses** |
| 4602 | 991 → 1669 | 664 → 654 | 713 → 689 | 655 → 635 | 604 → 629 | 1015 / 981 | 678 |
| 4603 | 1031 → 1624 | 584 → 581 | 655 → 684 | 597 → 569 | 623 → 609 | 1042 / 922 | 592 |

It fails on "late − early" alone, on one seed of three: the case named in advance (≈ 0.55 for 3 of 3). The cap is the suspect, not proved:
86 of seed 4601's 132 lives reached it (83 of 140, 78 of 143 on the others), 18 of 44 already in his first third and 37 of 44 in his last.
A cut life counts 1,800 s, so 4601 had to average 1,715 s late to pass. The row stands; it is not re-read.

**Beside it, deciding nothing (looked at after the verdict).** Starvations per 100k decisions lived, by thirds of the million, mean of three seeds:
learner **11.2 → 3.0 → 2.4**; A 31.5 → 32.4 → 31.7; B 28.1 → 28.2 → 28.7; noise 31.1 → 32.2 → 31.9; shuffled 32.7 → 32.8 → 33.3.
Meals per 1k: learner 2.19 → 3.58 → 4.21; every other arm 0.18–0.37 throughout. This count has no cap in it. It falls from the first third to the
last on all three seeds (8.1 → 2.1, 12.9 → 1.5, 12.6 → 3.6), but only from the first to the second on seed 4603 (3.0, then 3.6).
**Not shown:** that he learns to live longer, as registered; anything about brain A; that he still improves after the first third.
