# Forge round 5, arm T: do turned memories still pay at 500,000 decisions? (`experiments/forge/r5_turned.py`; seat: Learning core)

**STATUS: FROZEN 2026-12-27 by the Director's sitting (ruling 282), rule, seeds, twin and odds unmoved from the draft.**
**At the freeze: No seed of 1481–1500 has lived with turned memories; the seat's runs on them are part-home and unopened.**

**Prior.** Published: turned memories are the floor every SAC baseline stands on in Wang, Walters, Platt (2203.04439); nets that carry the turn beat them. None
in a needs world or with wiped nets. Ours: `lab_turned.md`, ALIVE: 3.17 meals per 1k against the seat's 1.58 over the first 200,000 decisions, 10 of 10 seeds,
starvations 0.39 ×, the wrong-turn twin at 0.47. That says he learns **faster**. The seat itself reaches 2.97 at 200–500k, so whether T ends **higher** is open, and this page asks it.

**Cells.** Round 4's B + K1, world and venue, 500,000 decisions. Seat S: the rerun's own B+K1 runs, 1481–1500, nothing new flown.
| arm | seeds |
|---|---|
| **T**, every drawn memory turned by a random number of eye bins: sight, motion, push | 1481–1500 |
| X, twin that must fail: sight and motion turned, the push not | 1481–1484 |

24 cells, six Kaggle CPU kernels of four, cap 11 h. **≈ 6–7.5 h each, ≈ 40 kernel-h** (inferred: T ran 23 decisions a second four to a kernel, the seat 20). Each cell leaves its
grown brain (12 MB, no memories) in the kernel's output, for the critic-or-actor question (PRIORS §21, E1).

**Rule** (late half, 250–500k, paired by seed, exact one-sided sign-flip; each of two numbers gets half of .05; read once).
- **EATS MORE** iff meals p ≤ .025 and T's starvations, summed, ≤ S's.
- **LIVES LONGER** iff starvations p ≤ .025, T's sum ≤ 0.67 × S's and T's meals ≥ S's. (Both may hold; the headline names which, ruling 273.)
- **EATS LESS** iff meals the other way, p ≤ .025. **NOT SHOWN** otherwise.
- **NOT READ** unless the twin fails: X under T on 4 of 4 seeds and X's meals, summed, not above S's.

**Odds** (`r5_turned odds`, 600 draws; seat and T redrawn from the seat's twenty late halves on file, seeds not paired, so slightly careful).
| T's truth: meals / starvations | any yes | "lives longer" among them | not shown |
|---|---|---|---|
| the same / the same | .03 | .00 | .95 |
| 1.1 × / 0.9 × | .34 | .04 | .67 |
| 1.2 × / 0.8 × | .81 | .12 | .20 |
| 1.3 × / 0.67 × | .98 | .47 | .03 |
| 1.5 × / 0.5 × | 1.00 | .96 | 0 |

So NOT SHOWN would not mean "no better": a gain of a tenth is missed two times in three.

**What a yes says.** "On the seat's learner, turned memories make him eat more (live longer) at 500k." It then stands as the forge's one named arm and the sitting rules the seat.
**END-FIT, left open:** the turn holds for "which way to go" with a ring eye, not for legs; on a humanoid only left–right mirroring is exact. So the seat would hold it as an option of this body.

**Branches.** yes → INBOX, the sitting rules the seat. · NOT SHOWN → he only learns faster; keep it as a cheaper way to a grown eater in stage 3's rooms, no seat. · EATS LESS →
closed at this length. · a cell not whole → its unit once more, once. · the seat's rerun is broken → T waits for its relaunch.

**One date matters: freeze before P6's rerun is read** (its seat runs are this page's ruler). Seven of its fourteen units are not yet flown.

**Launch, after the stamp is pushed** (two waiters, one seat each; the later one reads by itself once the seat's runs are home):
```
git worktree add --detach /data/wt/r5-turned PIN
for u in r5a r5b; do JACK_REPO=/data/wt/r5-turned JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/forge/r5/turned/wait_$u.log scripts/turned_wait.sh PIN $u; done
```

## RESULT (read ONCE by its waiter 2026-12-29 21:25Z; pin `37b3be81`, 24 of 24 cells whole, seat = the rerun's B+K1): EATS MORE AND LIVES LONGER

| late half, 250-500k, mean of 20 seeds | meals per 1k | starvations per 100k |
|---|---|---|
| S, the seat B + K1 | 2.83 | 7.0 |
| **T, turned memories** | **3.86 (1.36 ×)** | **2.56 (.37 ×)** |
| X, the push not turned (4 seeds; must fail) | .58 | 23.9 |

- T eats more on 20 of 20 seeds and starves less on 19, one tie. Both p print as 0.0 (rounded). The twin fails on 4 of 4.
- So he does not only learn faster: he ends higher at 500k. Not shown: 1M, legs, or any other room.
- **Branch, written blind (ruling 303 a): the learning-rule seat moves to B + K1 + turned memories** (`docs/CHAMPIONS.md`). Pages frozen before this keep their brain; pages after use the new one.

## Beside, after the read (1): his twenty turned brains in the 24 dry lives (`experiments/turned_dry.py`, rule at `c9fe4df2`, read ONCE 2027-01-02 06:13Z): LESS

Lives fed of 24, a brain: turned 7.1 (sd 3.2, 20 brains) · five older B on fitted scales 16.8 (2.6) · the same five on their own scales 17.0. p .00002 for "less". Fitting the scales did nothing to older B (84 against 85 of 120).

**It does not say that turned brains are worse at getting loose. The comparison was unfair, and this was seen only after the read:**
- The rule took the five older brains "that did not live these lives". Those are the five that NEVER went dry in their own 14 hungry births (70 of 70 fed); the four left out fed 34 of 56. So the older arm was picked for being good, the turned arm was not.
- The turned nets were saved 50,000 decisions after a wipe, the end of a cycle, where plain B starves most (`since_reset.txt`); the older five were saved elsewhere in theirs.
- Fitted scales could only be checked on plain B. The rule already said that LESS carries that doubt.
No second look at these lives. The fair one is on fresh births, below.

## Beside, after the read (2): the fair look on fresh hungry births (`experiments/turned_fair.py`, rule at `4ba88368`, read ONCE 2027-01-02 07:30Z): NOT READ

Twenty turned brains and twenty plain B, both saved 50,000 decisions after a wipe, dressed alike; the same 24 hungry births each.
| | births fed of 480 | ran dry | of those, fed after all | meals in ordinary life, over what its own record promised |
|---|---|---|---|---|
| T, turned memories | **366** (18.3 of 24) | 136 | 22 | **.89** |
| Z, plain B | 147 (7.4) | 371 | 38 | **.54** |
| s, nine filed plain brains on their own scales (beside) | 170 of 216 (18.9 of 24) | 51 | 5 | |

- The difference is there (p prints as 0.0 for "more"), but plain B on borrowed scales ate only .54 of what its own record promised, and the rule asked for .67. So the low arm may be a badly dressed net and not a worse brain: **the look decides nothing**, as its rule says.
- What can be seen all the same, as description only: the turned brains wear the borrowed scales well (.89), and the nine plain brains on their own scales were fed about as often as they were (18.9 and 18.3; other ages, other points of the cycle).
- It lends no support to the first look's LESS. Once dry, few got loose in any arm (22 of 136, 38 of 371, 5 of 51).
- No extension and no second look, by its rule. From page `again` on, nets are kept with the scales of his senses, so a later look needs no borrowing.
