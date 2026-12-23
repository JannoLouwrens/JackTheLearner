# A-EYE — does brain A eat better because he sees? (paired seeing and blind lives on H)

**STATUS: DRAFT 2026-12-23 (JACK, J62; ruling 258 point 3 allows this price in text). Nothing has flown; a sitting freezes, changes or drops it.**
Written before the one blind life (`a_pilot_hz.md`) was read. That life can withdraw "through H"; it cannot show it. This is what showing it costs.

## Terms

| term | value |
|---|---|
| arms | A on H (`e2h`) and A on H with the 256 eye numbers zeroed (`e2hz`), as `a_pilot_h2.md` / `a_pilot_hz.md` froze them: same nets, body numbers, needs, rewards; 300,000 decisions |
| seeds | **4111–4118**, both arms on each (searched for: used nowhere). 4103–4106 are not reused: their seeing rates are known |
| venue | the laptop, all 16 lives there, a seed's two lives back to back (`scripts/laptop_run.sh ORDER/RUN world HOURS PAGE FILE 'python -u -m experiments.brain_a.laptop life --world W --seed S --out $RUN'`) |
| number | late meals per 1,000 decisions in 150k–300k, every life prorated (`a_pilot_read.late_rate`, unchanged) |

Prior: published — two searches (12-23, result summaries only, papers not opened) found no blind twin of a world-model learner in a foraging world. Near it:
blind agents with egomotion alone learn point-goal navigation ([2301.13261](https://arxiv.org/abs/2301.13261)), and a question-only "blindfold" model matched
the best on embodied question answering ([1811.05013](https://arxiv.org/abs/1811.05013)): a blind arm often does well, so it must be flown. Ours — seeing A 0.388, 0.505,
0.558, 0.470 (sd 0.07); blind B 0.689, 0.349, 0.447 (sd 0.17), as much as seeing A.

**Correction 12-23 (JACK, J69):** the A rates here are 4 × too small (`a_pilot_hz.md`, last block). Seeing A is 1.55 / 2.02 / 2.23 / 1.88, so blind B does **not** eat as much. The size
table below mixed the units: its blind scatter 0.17 is B's, which in A's old unit is 0.04, so its pessimistic column has no source. One blind A (0.86) now exists. Redo the table before
any freeze, and read with `a_v7`'s counting, not `late_rate`.

## Rule, read once, when all 16 are home

Exact one-sided sign-flip test on the 8 paired differences (seeing − blind).
- **p ≤ 0.05 and the seeing mean ≥ 1.25 × the blind mean → "A eats better for seeing, on H at 300k".**
- p ≤ 0.05, under 1.25 × → "seeing helps a little"; no claim about finding food by eye.
- p > 0.05 → "not shown". It does not mean he ignores the eye.

The rule must fail when the eye is worth nothing: simulated with no difference between the arms it passes 4–5 % of the time.
The 1.25 is my choice, not a published bar: the sitting's to move before the freeze, nobody's after.

## Why 8 pairs (simulated, 4,000 draws; seeing 0.48, sd 0.07; chance of p ≤ 0.05)

| blind lives eat | 5 pairs, blind sd 0.07 / 0.17 | 8 pairs | 10 pairs |
|---|---|---|---|
| 0.40 | 0.31 / 0.13 | 0.64 / 0.28 | 0.76 / 0.37 |
| 0.35 | 0.60 / 0.26 | 0.95 / 0.55 | 0.98 / 0.65 |
| 0.24 (half) | 0.96 / 0.61 | 1.00 / 0.94 | 1.00 / 0.99 |

Five pairs would miss even a halving 4 times in 10 if blind A scatters as blind B does. A gap of a sixth (0.40) is missed a third of the time or more, even with eight. The table counts p alone, not the 1.25.

## Price

Laptop: ≈ 39 decisions a second on the `bins16` world (36.0 / 40.6 / 39.6; corrected 12-23 from 45.8–49.2, `LAPTOP_KIT.md` "wall clock leaps"; H not
timed there). A life ≈ 2.2 h awake, 16 lives ≈ **34 h awake**; at the freezes seen on 12-22 (× 2.7–4.5, part of it our clock's fault) at most ≈ 95–155 h of
clock. 0 Kaggle hours. The same 16 lives on Kaggle: 3.55 × 16 ≈ 57 T4-h, two whole weeks.

## Before a freeze
0. The two papers above opened and read, not their summaries.
1. A reader for 16 records with a planted test (it does not exist).
2. Memory: the 5,000-decision smoke ran, but 300,000 decisions of replay on H add about 0.36 GB to a learner that already holds 1.9 GB, the whole of Jack's share there.
3. The sitting's answer to a cheaper question first: is this worth flying in today's world at all, when J63 is choosing another? My view: **no, unless
   the race is run on H.** Each race arm carries a blind twin per seed already, and answers this in the world that counts.

## What it cannot show
Anything about another eye, 1M decisions, or A against B; or *how* he uses the eye.
