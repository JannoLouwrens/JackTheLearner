# A-HZ — does brain A eat through his eye on H, or without it? (one life of A with the eye zeroed)

**STATUS: FROZEN 2026-12-23 (JACK, J62 / ruling 258; its points 2–3 written in first). Frozen text + reader at `87076d15`.**
A pilot: no verdict on brains, no ledger row.

## Why

INBOX said "A learns through H". A's only control on H never trains; it shows he learned something, not that he *saw*. In one unit (late meals per 1k
decisions, 150k–300k): A seeing 0.388 / 0.505 / 0.558 / 0.470; **B blind 0.689 / 0.349 / 0.447**; A never training 0.094. A blind A has never been flown on any eye.

## Terms: `a_pilot_h2.md`'s, except

| term | value |
|---|---|
| world | `e2hz` = H's own world with his 256 eye numbers handed over as zeros. The 42 body numbers, rewards and deaths are identical, step for step (test). Not B's blind world: that eye is 1,152 numbers wide, so A's nets would change size with the sight |
| seed | **4105**, one life: the first seed of A-H2, chosen before any blind life; its seeing twin ate 0.558 |
| cut | 4.0 h of running (h2: 8.2 h), so that the job ends itself before the week's hours do; a cut life reads if ≥ 100,000 of the 150,000 late decisions were lived |

Prior: B's blind twins eat (above): smell, touch and wandering feed a blind learner here. **Prediction: SUNK or NOT SETTLED**, A blind at 0.3–0.5.

## Rule, read once (`a_pilot_read --pilot hz`; it recomputes the four seeing rates and refuses if they are not the text's)

| blind life's late meals per 1k decisions | line |
|---|---|
| ≥ 0.388 (the lowest seeing life) | **SUNK**: A's use of the eye is not shown and the words "through H" are withdrawn |
| ≤ 0.194 (every seeing life ≥ 2 × it, B's own bar) | **SURVIVES**: consistent with seeing; one seed is not proof, "through H" stays unclaimed |
| between | **NOT SETTLED**: "through H" stays unclaimed |

**What no line may claim (ruling 258, points 2–3, added before the freeze; they only narrow).** SUNK does not mean A ignores the eye: one blind
life cannot show that, and its own seeing twin ate 0.558. No line buys a further blind seed; what a proof would cost (paired blind and seeing seeds)
may be priced in text for a sitting. "A eats on H at 300k (R2)" stands whichever line holds. Nothing here compares A with B. A refused launch, or a
life lost with fewer than 100,000 late decisions, is written "not answered" and is not re-bought without a sitting.

Whatever it says, A's arm in any race carries a blind twin per seed from here on, as B's does.

## Price, and the exception it needs

3.55 T4-h by the last two lives, at most ≈ 4.1. `kaggle quota` 12-23 00:43Z: **4.28 h left, expiring Sat 12-26 00:00Z.** The orders ask for
4.5 h before a life launches. **Ruling 258: this one job flies on ≥ 4.2 h by `kaggle quota` at the moment of launch** (the 4.0 h cut is what makes that
safe); with less, the same pin flies in W52's first hour. One life, one launch try, one read, Kaggle only.

Launch, once FROZEN and pushed: `scripts/launch_detached.sh LOG` with `JACK_NO_FAILOVER=1 … -m experiments.brain_a.in_world kernel --pilot 4105 --hz`, as h2 flew.

## Checked before the freeze

- `experiments/tests/test_a_pilot_hz.py`: only the eye moves; the job equals h2's but for name, world and cut; every line can be read; a short, foreign or
  missing record is refused. Four mutants red. The s2, e2, h and h2 job bodies are byte-identical to before.
- Under the real learner on the box: 1,000 decisions, lives logged, then my 400 s cap. **Not shown:** gradient steps in this world (input shape is H's, which flew), or its speed.

## What it cannot show

That A sees, from one seed; anything about another eye, 1M decisions, or A against B.

## RESULT — read ONCE by the waiter, 2026-12-23 05:54Z, pin `f2ab5559` (reader rc 0, the life whole to 300,000)

**NOT SETTLED.** Blind, A eats 0.216 late meals per 1k decisions. The line for SURVIVES was ≤ 0.194, for SUNK ≥ 0.388. "Through H" stays unclaimed.

| life | late meals per 1k decisions |
|---|---|
| A blind, 4105 | **0.216** (211 meals in 70 lives; 3.65 late meals a finished life) |
| A seeing, 4103 / 4104 / 4105 / 4106 | 0.388 / 0.505 / 0.558 / 0.470 |
| A never trains, 4103 | 0.094 |
| B blind, 3101 / 3102 / 3103 | 0.689 / 0.349 / 0.447 |

- The predicted line held (SUNK or NOT SETTLED), but the number is below the predicted 0.3–0.5.
- Description, decides nothing: the blind life is under all four seeing ones, and its own seeing twin ate 2.6 × as much. That is one pair.
- "A eats on H at 300k (R2)" stands. Nothing here compares A with B. No further blind seed is bought by this read (ruling 258).
- Cost 3.48 T4-h; 0.80 h of W51's quota is left, below every priced job. Raw read: `/data/jack-logs/brain_a/a_pilot_hz/read/`.

**Correction 12-23 (JACK, J69): every A rate on this page is 4 × too small; B's are right.** They divide by run-wide steps summed over A's four worlds, not by decisions lived.
Per 1,000 decisions lived, 150k–300k:

| | rates | mean |
|---|---|---|
| A seeing, 4103 / 4104 / 4105 / 4106 | 1.552 / 2.021 / 2.231 / 1.880 | 1.92 |
| A blind, 4105 | 0.863 | |
| A never trains, 4103 | 0.377 | |
| B seeing, 3101 / 3102 / 3103 | 1.565 / 0.383 / 1.839 | 1.26 |
| B blind, 3101 / 3102 / 3103 | 0.689 / 0.349 / 0.447 | 0.50 |

- **NOT SETTLED stands**: its lines are ratios of A to A. The 100,000-decision floor was really 25,000 by the same fault; the life was whole, so it decided nothing.
- **"Why" above, and OVERSIGHT's finding 1, said a blind B eats as much as a seeing A. That is false**: the lowest seeing A eats 2.2 × the highest blind B.
- Other seeds, other machines, four worlds against one: still no ranking of A and B, and "through H" is still not claimed.
