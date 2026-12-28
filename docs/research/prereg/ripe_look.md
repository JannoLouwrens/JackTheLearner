# Raise him where an eaten food looks eaten (`experiments/ripe_look.py`, `ripe_page.py`; J71; plan part: His world + Learning to eat)

**STATUS: DRAFT, NOT TAKEN 2026-12-28 (ruling 298): its true sign flies as arm S of `own_mark.md`. (Was: prepared under 296, not flown.) No cell is lived, nothing is stamped. World-rule races are stopped (order page); whether this is an exception, and whether it goes before hard starts, is the sitting's.**

**Question.** A food he has just eaten keeps the look of food and feeds nobody for about 50 s (≈ 251 decisions). Nothing tells him. Raised with a look that tells, does he eat more or starve less?

**Prior** (PRIORS §40). Published worlds show it (Crafter: an unripe plant has its own picture) or remove it (Yoshida's ant: an eaten food is gone, a new one lies elsewhere). A learner with no
memory can do arbitrarily worse when two states look alike (Singh, Jaakkola, Jordan 1994). No test of the same world with and without the sign was found. Ours, against: J68's told place of ready food gave 1.18 ×.

**The two numbers, repeated** (looks, no verdict; worlds and lengths said before playing).
| look | OUTSIDER | repeat |
|---|---|---|
| nearest food seen is ready, four saved brains | 19 % (8–28) of 26,164 | **21 %** (5, 11, 20, 52) of 29,760 looks |
| hand rule's meals, true sign against today | 1.74 ×, 4 of 4 worlds | **1.72 ×** (150 against 87), 4 of 4 worlds |
| hand rule, false-sign twin against today | not asked | 1.07 × (93) |

Read the 21 % with care: 63 % of all foods were ready. The nearest is mostly empty because he stays beside the one he just ate. The hand rule cannot learn, so 1.72 × is what the sign is worth to a rule that trusts its eyes, not a forecast for him.
In `hand_over.py`'s 24 dry lives nothing had been eaten yet: the empty plate is not in those lives, only (perhaps) in what his life taught him.

**The look.** `JackEnv(ripe_look=...)`, default today. While a floor food regrows, rays that hit it say "obstacle", not "food". Distances, reward, needs, places, timers and world draws are untouched.
Merged: today's world is the same byte for byte over 1,200 decisions (old file against new), and `run stale` and `run status` name no new stale certificate. He gets a sight, not a memory: food behind him is still unknown.

**Arms** (all new; `born_free=True`; 300,000 decisions; the working brain of the stamp day; seeds 1721–1740 in each arm).
| arm | an eaten food | 
|---|---|
| **S**, the true sign | looks eaten until it feeds again |
| **D**, today | looks like food |
| **X**, the false sign | at each meal one food drawn from ALL is marked for as long; as much food-time is marked as in S |

**A leak in the twin that no draw can close.** To a creature that ignores the marks they say nothing: marked foods are ready .560 of the time, unmarked .544, and .387 of food-time is marked, as in truth.
But one who avoids marked foods leaves them uneaten, so they stay ready: .79 against .43 for the hand rule. X can then teach "go to the marked one", a weak true hint. This makes X stronger, so a yes over X is harder, not easier.
The check does catch the OUTSIDER's twin (a wrong food marked) as leaking (planted test).

**Rule** (late half, 150–300k, paired by seed, exact one-sided sign-flip, .025 for each of two numbers, read once).
- "Eats more" = meals p ≤ .025 and starvations, summed, not above. "Lives longer" = starvations p ≤ .025, summed ≤ 0.67 ×, meals not below.
- **EATS MORE / LIVES LONGER** iff S is so over BOTH D and X, on the same number.
- **HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN** iff over D only. · **THE SIGN COSTS HIM** iff D is so over S. · else **NOT SHOWN**.
- Beside, deciding nothing: X against D; share of looks where the nearest food-coloured thing is ready.

**Odds of a yes** (`ripe_page odds`, 600 draws from the seat's twenty runs on file over 150–300k: 2.00 meals per 1k, 12.7 starvations per 100k; seeds not paired, so slightly careful).
| truth: S meals / starvations; X is as today unless said | 10 seeds | 16 | **20** |
|---|---|---|---|
| nothing helps | .00 | .00 | .01 |
| 1.1 / 0.9 | .02 | .05 | **.05** |
| 1.2 / 0.8 | .10 | .22 | **.29** |
| 1.3 / 0.67 | .33 | .48 | **.63** |
| 1.4 / 0.67 | .48 | .74 | **.86** |
| 1.5 / 0.5 | .78 | .97 | **.98** |
| 1.3 / 0.67, X 1.1 / 0.9 | .14 | .30 | **.36** |
| both 1.3 / 0.67 | .03 | .03 | .02 |
| kernel-hours | ≈ 32–36 | ≈ 48–54 | **≈ 60–68** |

So NOT SHOWN would not strike the idea off: a true gain of a fifth is missed seven times in ten at 20 seeds, and nine in ten at the OUTSIDER's 10.
**My forecast, before any cell: 1.1–1.3 ×, a yes about one time in four.** (1.18 × is all that a told, true place gave him.)

**Price.** Four cells a kernel; round 4's took 6.6–7.6 h for 500k, so ≈ 4.0–4.5 h for 300k: 15 kernels at 20 seeds, one seed's three arms never split.
The sign costs no time: the box plays 110 decisions a CPU-second with it, 97 without (hand rule, no learning; the gap is noise and place).

**Choices for the sitting (mine first).**
1. **Fly it at 20 seeds, before hard starts.** Same order of price (≈ 64 against ≈ 96 kernel-h), better odds, and it asks about the room every other race is run in.
2. S and D only, 20 seeds, ≈ 43 kernel-h: cheaper, but a yes could be "any change of look helps".
3. Not now: it would change the room under J61 and J64 while they fly, and world-rule races are stopped.

**Branches.** a yes → INBOX: the sitting rules whether the sign becomes the room's standard, and which results are checked again in it. · over D only → not adopted; ask whether marks of any kind help. · NOT SHOWN → a gain ≥ 1.4 × is unlikely; J71 goes on. · the sign costs him → closed. · a cell not whole → its kernel once more, once.
**END-FIT:** open. A real eaten plate looks eaten; the sign is in the world, not a part of him.

**Built 12-28 (JACK), nothing flown:** `experiments/forge/plate_job.py`, page `three`: arms, job, timing cell, read-once reader; waiter `scripts/plate_wait.sh`.
**The price above is wrong for this page:** 15 kernels of four cells would split a seed's arms, which the same line forbids. Unsplit it is 20 kernels at 3.4–4.7 h, ≈ 75–90 kernel-h, so the four-arm page of `own_mark.md` costs about the same seats.
**Still open before a stamp:** the timing cell; it needs the sitting's word (a line here that starts `**TIMING GRANTED`), or the page frozen.
Tests: `tests/test_plate_job.py`, `tests/test_ripe_look.py` (the sign goes on at the meal and off when the food feeds again; the twin; its leak; only food and obstacle readings differ; the rule).

## RESULT
(empty)
