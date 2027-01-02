# A-EYE: does brain A do better because he sees? (paired seeing and blind lives on H; ORDERS J69)

**STATUS: FROZEN 2027-01-02 (ORDERS J69 of 12-28 is the freeze; stamped as written by a JACK worker before any life flew; drafted 12-26).** No verdict on brains, no ledger row, no seat moves.

Plan: part His brain (A), stage 2, step 4. Serves M3; philosophy 3 and 4.
Redone 12-26, before any life flew: the unit, the seeds, the venue, the rule (both counts, ruling 273), the odds, the reader. The old text is in git (`7de0cb20`).

## Prior

- Published, both papers opened 12-26. Blind agents told the goal and their own movement reach it as often as one with a depth camera (95.1 against 94.0 %), by worse
  paths (SPL 62.9 against 83.0), after about 2 billion steps (Wijmans 2023, [2301.13261](https://arxiv.org/abs/2301.13261), Table 1, App. A.1; the sighted agent is another paper's, trained on other
  data). Question-only models beat the navigating ones on embodied question answering except when spawned nearest the object (50.3 against 53.6 there, 50.3 against 46.2 and 44.3 further off;
  Anand 2018, [1811.05013](https://arxiv.org/abs/1811.05013), Table 1). So a blind arm can do well and must be flown. In both the blind one is **told** something about the goal; our blind A is told nothing about food.
- Corrected 12-28, before any life flew (this page said no such twin was published). **One blind world-model learner that forages is published:** EVAAA (NeurIPS 2025, DreamerV3-S; our account in
  PUBLISHED_PRIORS §1, read off its figures by eye). Blind, it learned the easiest level (last life ≈ 22k steps, seeing ≈ 43k) and stayed flat on the next three. It could still smell food, and
  ours cannot; its seeds are not stated; its own text says the blind one "fails to learn", which its figure does not show for the easiest level. Without a curriculum the seeing one failed the later levels too.
- A blind learner can also lead early: on PointGoal it ran above the one with colour vision at first and then stopped gaining (.62 against .64 at 75M steps, depth .89;
  [1904.01201](https://arxiv.org/abs/1904.01201), by way of §1). So at 300,000 decisions a blind twin may still be level with a seeing one that would pass it later.
- Ours, on H, 150k–300k, per decisions **lived** (all read before this page was redone):

| life | meals per 1k | starvations per 100k |
|---|---|---|
| A seeing, 4103 / 4104 / 4105 / 4106 | 1.55 / 2.02 / 2.23 / 1.88 | 16.0 / 10.0 / 9.3 / 18.7 |
| A blind, 4105 | 0.86 | 20.0 |
| A that never trains, 4103 | 0.38 | 26.0 |

  Those seeds share rooms (ruling 268), so they are not independent. The means are 2.2 × the meals and 0.68 × the starvations of the one blind life.
- **Prediction: "he eats more", and staying alive not sure.**

## Terms

| term | value |
|---|---|
| learner | brain A as every pilot flew it (`a2off`, 300,000 decisions, four worlds at once) |
| arms | `eh` = A on H (`e2h`, the `h2` life); `ehz` = the same with the 256 eye numbers zeroed (`e2hz`, the `hz` life): same nets, body numbers, needs, pay |
| seeds | **4111, 4115, 4119, 4123, 4127, 4131, 4135, 4139**, both arms on each. A lives in rooms s to s+3 at once, so the old 4111–4118 shared rooms. No A life has lived in these |
| venue | Kaggle T4 only, one life a session, cut at 3.9 h, one pin for all 16; four pairs in W53 (opens Sat 01-02 00:00Z), four in W54. Who flies first alternates |
| numbers | meals per 1,000 and starvations per 100,000 decisions lived, 150k–300k, all four rooms, every life prorated (`a_v7.py`'s counting) |

## Rule, read once, when all 16 are home (`experiments.brain_a.a_eye read`)

Exact one-sided sign-flip test over the pairs, on each count:
- **"he eats more"** ⇔ p ≤ .05 on seeing − blind meals AND seeing's sum ≥ 1.25 × blind's.
- **"he starves less"** ⇔ p ≤ .05 on blind − seeing starvations AND seeing's sum ≤ 0.67 × blind's (`stay_alive.md`'s line).
- **"SEEING HELPS A ON H"** ⇔ one of the two holds AND the other count's sum does not point the other way (ruling 273). The headline says which. Otherwise "not shown", which does not
  mean he ignores the eye.

A life counts if it lived ≥ 100,000 of its 150,000 late decisions. A pair with a life that does not count is dropped, and no life is flown twice; under 6 whole pairs the read says
"not answered". The first four pairs are not opened before the last four are home. The 1.25 is a worker's choice, not a published bar: the sitting's to move before the freeze, nobody's after.

## Odds (`a_eye odds`, 4,000 draws a cell)

Seeing A as his four lives (scatter .15 in meals, more than chance in starvations, eating and starving tied at −.7). Blind A's scatter is a guess, since there is one life: .15 or .35 (B's).

| truth, seeing over blind: meals / starvations | 8 pairs, scatter .15 / .35 | 6 pairs | of the 8-pair yes, "starves less" holds |
|---|---|---|---|
| 1 / 1 (the eye is worth nothing) | **.01 / .04** | .02 / .04 | .01 |
| 1.25 / 0.85 | .47 / .40 | .44 / .33 | .07–.08 |
| 1.5 / 0.75 | .95 / .87 | .92 / .74 | .24 |
| 2.2 / 0.68 (as the one pair we have) | **.99 / .99** | .98 / .98 | .44–.45 |
| 1 / 0.5 (he only lives longer) | .50 / .52 | .48 / .48 | .50–.52 |
| 1.5 / 1.2 (eats more, starves more) | .15 / .13 | .18 / .18 | 0 |

So a yes can be trusted, a gain of half or more is found, a gain of a quarter is missed more often than not, and "starves less" alone is a coin even when he starves half as often. The last
row is the price of ruling 273's "sum not pointing the other way": it leaves about one draw in seven, because sums of small counts wander.

## Price

The five H lives took 3.45–3.54 h. 16 × 3.54 ≈ **56.6 T4-h: 28.3 of W53's 30 and 28.3 of W54's 30.** Each life needs 4.5 h left by `kaggle quota` when it launches; the eighth of
a week meets 5.2. No spare life fits, and in both weeks nothing else flies. No timing cell: both lives have flown on this venue at this length.

    git worktree add --detach /data/wt/jack-a-eye PIN
    JACK_REPO=/data/wt/jack-a-eye JACK_WATCHER=gpu scripts/launch_detached.sh /data/jack-logs/brain_a/a_eye_1.log \
        /data/venvs/jackthelearner/bin/python -m experiments.brain_a.a_eye fly 4

`fly 4` stops when four pairs are home and opens nothing. `fly 8`, from the SAME worktree in W54, flies the rest and reads once. A life that is not whole stops it. It refuses while
`a_pilot_v7.md` is FROZEN and unread, since both want the same hours.

## Branches (nothing launches by itself)

- **Helps** → A uses his eye on H at 300k; "through H" may be claimed for A. · **Not shown** → "through H" stays unclaimed; a gain under a half is not ruled out, and **it does not close A's eye**: 300,000 decisions may be too early. · **Opposite ways** → both
  counts to the sitting.

## What it cannot show

Anything about another eye or room, 1M decisions, or A against B; *how* he uses the eye; that he learned more than a twin that never trains (one such life exists, 0.38).

## Checked

`tests/test_a_eye.py`, `tests/test_a_v7.py` (jack-std): the jobs equal the flown `h2` and `hz` jobs but for name, seed and cut; the command line names the right life; no room is shared; every line
is reached; lost and misfiled lives do not count; half time is not opened; it reads once; it fails when the eye is worth nothing. Eleven planted faults all go red.
Added at the stamp, 01-02, before any life flew; no rule, seed or arm moved:
- The box (CPU, compile off, 800 decisions, nothing learned yet): both lives run to the end of the job at this code and write their life logs.
- 1,500 random pushes in each world, at the code the last A life flew on (`f2ab5559`) and at today's: the same inputs and pay to the last bit. The blind one differs in exactly
  256 inputs, all of them 0. (Ten of the 298 inputs were 0 in both worlds throughout; I did not look up which.)
- These jobs keep no brain (`checkpoint.save_last=False`, as every A pilot): after the read only the lives can be asked.

Not shown: a life at full length at the frozen pin; the first one home shows it, and a life that is not whole stops the rest.

## RESULT

(not read)
