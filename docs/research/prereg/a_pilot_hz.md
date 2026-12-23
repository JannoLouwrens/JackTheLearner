# A-HZ — does brain A eat through his eye on H, or without it? (one life of A with the eye zeroed)

**STATUS: DRAFT 2026-12-23 (JACK worker, on OVERSIGHT 12-23 finding 1). Nothing has flown. A sitting (or its answering poll) freezes it.**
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
| ≥ 0.388 (the lowest seeing life) | **SUNK**: "through H" is withdrawn; A's use of any eye is unshown |
| ≤ 0.194 (every seeing life ≥ 2 × it, B's own bar) | **SURVIVES**: consistent with seeing; one seed is not proof |
| between | **NOT SETTLED** |

Whatever it says, A's arm in any race carries a blind twin per seed from here on, as B's does.

## Price, and the exception it needs

3.55 T4-h by the last two lives, at most ≈ 4.1. `kaggle quota` 12-23 00:43Z: **4.28 h left, expiring Sat 12-26 00:00Z.** The orders ask for
4.5 h before a life launches, so a worker may not fly it this week. **Two choices for the sitting:** fly now on 4.28 h (the 4.0 h cut is what makes
that safe), or in W52's first hour.

Launch, once FROZEN and pushed: `scripts/launch_detached.sh LOG` with `JACK_NO_FAILOVER=1 … -m experiments.brain_a.in_world kernel --pilot 4105 --hz`, as h2 flew.

## Checked before the freeze

- `experiments/tests/test_a_pilot_hz.py`: only the eye moves; the job equals h2's but for name, world and cut; every line can be read; a short, foreign or
  missing record is refused. Four mutants red. The s2, e2, h and h2 job bodies are byte-identical to before.
- Under the real learner on the box: 1,000 decisions, lives logged, then my 400 s cap. **Not shown:** gradient steps in this world (input shape is H's, which flew), or its speed.

## What it cannot show

That A sees, from one seed; anything about another eye, 1M decisions, or A against B.
