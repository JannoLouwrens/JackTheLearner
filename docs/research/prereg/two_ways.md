# Brain B with a second way to move, which he taught himself, and that way alone (`experiments/two_ways.py`, page `ways` of `experiments/forge/plate_job.py`; J75; seats: Fast/slow coupling, Learning core)

**STATUS: FROZEN 2026-12-29 12:22Z (JACK, by order J75 step (5), ruling 312), 20 seeds, before its price is known and before any learner is judged.**
It flies only if its timing kernel comes home whole and prices it at ≤ 9 h a kernel and ≤ 150 kernel-h, the order's limits; `plate_job submit` itself refuses a unit otherwise. Unpriced or dearer → nothing flies, and a worker does the order's branch.
Why stamped first: the usage stop may come before the price, and page `predicts` would then take the seats for three days. Rule, arms, seeds and size do not depend on the price. The LAB's draft of 12-28 (arm O with our rule for the target, turns of 32) is in git at `0878c78f`.
**TIMING GRANTED by ruling 312: one kernel, one 20,000-decision cell of each arm (seed 1810, judged by no page).**

**Question.** Brain B learns the way to food only from meals, and starves in sight of it. A second learner teaches itself from everything he ever did, in hindsight and without reward: how to get to a thing, and which thing is worth it.
If it takes the wheel for a quarter of his turns, and B remembers those turns too, does he eat more or starve less? And what does that second learner do with no B at all?

**Prior** (PUBLISHED_PRIORS §41). A goal-reacher driving .2 of the stretches beside a paid learner matched a full hierarchy on 3 of 4 ant tasks (1909.10618). Two levels learned at once often lose (2110.10809). A learner fed only another's data collapses, half of its own cures it (2110.14020); here 75 % is B's.
Ours, rules frozen first (`docs/LAB.md` 12-28, 12-29): from birth alone 189 meals, our count rule 170, a random target 120, shuffled twin 86; 24 dry lives 15 fed, twin 9, B 3; by a coin in turns of 128, 9.5 fed. Lives of 8,000 decisions, not 300,000; no learner beside it.
**Forecast** (LAB's, for the old arm): a yes on starvations two times in three, on meals one in three. **The worker's, after the odds below: a yes one time in four,** because the twin moves well too.

**Known answer: HOLDS, 12-29** (`experiments/lab_way_known.py`, rule committed at `d573f4a8` before the run). `Way.learn` itself, called once (250 updates), on PointReach with 2,000 random lives of 50 steps:
**46.2 ± .1 of 50, five seeds; published 30.8 ± 1.7 (2202.04478, Table 1); the same net with shuffled lessons 3.5 (13.3 at most);** straight at the goal 46.5. Above the published number for reasons we know: a horizon of 3–25 instead of the whole life, and pushes always of full length.
It shows the learner learns to reach. It says nothing of the choice of target (no published number was found for it), nor of a body with speed of its own and held pushes.

**Arms** (all new, `born_free=True`, round 4's room, 300,000 decisions, seeds 1761–1780, one seed's four arms in one kernel).
| arm | |
|---|---|
| **S** | the seat: B + K1 |
| **O** | every 128 decisions a coin (.25) gives the next 128 to the second learner; B keeps the pushes that were really made |
| **F**, must not help | the same coin, the same learner of the way; in what it learns to CHOOSE, each meal is dealt to another thing he stood at |
| **A** | that second learner drives always, from birth; no brain B |

**What is still ours, in O, F and A:** the five kinds of thing his eye names; that he shakes himself loose with a random push when stuck for 2 s; one goal in ten drawn at random; the coin, its .25 and its 128; that he babbles for his first 1,500 decisions; that a goal is a thing in sight. No hand rule steers him (284).
**Settings that differ from the pilot's:** he takes lessons every 1,000 decisions (pilot 250), from his last 50,000 (pilot: all), in O, F and A alike. A drops a goal only when he arrives, is stuck, loses it from sight or dies; O and F drop it also when the wheel changes hands.

**Rule.** `ripe_page.judge` unchanged (O for its sign, S for its today, F for its twin): late half, paired by seed, exact sign-flip, .025 for each of meals and starvations; a yes only over BOTH S and F on the SAME number (273); none if F is shown above S on either. Read once, no extension.
**Beside, decides nothing here:** A over S and S over A by the same test (`P.over`, each .025) · meals per 1,000 of his late decisions by who drove. B's own turns may look good only because he was handed over near food: whether B LEARNED from it is asked after the read, each saved B ALONE through the 24 dry lives (box, rule first).

**The look after the read, rule committed 01-01 with the page unread and none of its actors fetched** (`experiments/ways_dry.py`, its head is the rule; `tests/test_ways_dry.py`). S's, O's and F's saved B, 60 in all, each ALONE through the 24 dry lives; the unit is the training seed, its number the lives fed.
B LEARNED FROM IT iff O feeds more than S (exact sign-flip, .025); FROM THE CHOICE iff more than F too; POORER iff S feeds more than O; CANNOT TELL iff neither and S does not beat a newborn; else NOT SHOWN. It seats nothing. Arm A has no B, so it is not in it.
Odds (a brain's own scatter, .10, is a guess): no effect .02–.03; 2 lives of 24 more .39–.46; 3 more .71–.76; 5 more .99. So a gain of two lives is missed more often than not.

**Odds of a yes** (`plate_job odds ways`, 2,000 draws from the seat's twenty runs on file, not paired). F's effect is a guess: the pilot's twin fed 9 of 24 dry lives where B fed 3.
| truth: O's meals / starvations | F 1 / 1, 20 seeds | F 1 / 1, 16 | F 1 / 1, 13 | F 1 / .5, 20 | F .9 / .5, 20 |
|---|---|---|---|---|---|
| 1 / 1 (false yes) | .00 | .00 | .00 | .00 | .00 |
| 1.14 / .67 | .32 | .32 | .30 | .01 | .01 |
| **1.3 / .67** | **.62** | .47 | .38 | **.01** | **.01** |
| 1.3 / .5 | .95 | .93 | .87 | .27 | .41 |
| 1.3 / .25 | .97 | .96 | .95 | .51 | .86 |
| 1.5 / .5 | .96 | .93 | .88 | .32 | .49 |

**The weak spot, seen before any flight.** If F, which walks well to the wrong things, halves his starvations by walking alone, then F is itself shown above S in about half the draws, and the page says THE CONTROL DID NOT FAIL whatever O does (F 1 / .5: .49–.51).
Without that one clause the same columns give .01, .44, .98, .49. **Asked and answered before any flight (ruling 314, 12-29): the clause stays,** since dropping it would loosen a control. Fewer than 20 seeds are not worth flying: 16 give .47 at 1.3 / .67.

**Branches** (J75). **O yes** → INBOX: Fast/slow coupling is contested by it, the sitting rules; the next page lets him learn who drives · **O not shown** → closed at this share · **THE SECOND WAY COSTS HIM** → closed ·
**ABOVE TODAY BUT NOT ABOVE THE TWIN** → no yes; INBOX: the choice is not shown to add; the sitting rules · **THE CONTROL DID NOT FAIL** → no yes; read as the next paragraph says ·
**A over S on one number, the other not against it** → INBOX: A enters the brain race as a candidate and needs its own 1M page; no seat from here · **A under S** → it is a helper, not a brain · a cell not whole → its kernel once more (197).
**How F above S is read (ruling 314, written before any flight).** File the three comparisons as printed: O over S (`over_today`), O over F (`over_twin`), F over S (`twin_over_today`).
With O over F also shown on the same number → walking helps, and the choice may add to it. With O over F not shown → walking may be the cure, and the choice is "not shown to add", never "not needed".
Both go to INBOX for a sitting. Neither closes the share, neither seats anything, and neither is turned into a yes afterwards: a claim for the choice then needs a new page with fresh seeds.
**END-FIT.** Serves "human-like body" (a fast path under a slow one, both his) and "still learning". On legs "push there" becomes "step there": the lessons are the same, the harder body is untested.

**Price, added after the stamp (12-29 13:30Z, kernel `jack-cpu-1798550004`, 4 of 4 cells whole):** S 4.64, O 4.87, F 4.84, A 1.95 h a cell; 4.87 h a kernel, 97.5 kernel-h the page. Not timed at the stamp. Limits by the order: ≤ 150 kernel-h, ≤ 9 h a kernel (`plate_job may ways`; planted prices in `tests/test_ways_go.py`). The number, when it is home, stands in `/data/jack-logs/j71/ways/go.log`.
**Kept in each kernel** (`JACK_OUT`): B whole, his actor with the scales of his senses (as `hand_over.py` plays it), the second learner's nets.
**Tests** (`tests/test_ways_page.py`, `tests/test_plate_job.py`, `experiments/tests/test_two_ways.py`): with the coin off, today's learner number for number, memory and nets (5,600 decisions) · B's memory holds exactly the pushes the world was given · A has no brain B and drives every decision · a record of another arm, turn or length is refused ·
planted reads: a yes; F above S refuses it, even with O above F; A above S moves no verdict.

**Launch, no model needed:** `scripts/ways_go.sh PIN` flies the timing kernel, asks the gate, ends page `predicts`' two waiters while they still wait, and puts two waiters behind J73's, this page first. By hand: `scripts/plate_wait.sh ways PIN UNIT`, one unit a call, from a clean worktree at the pin; results in `/data/jack-logs/j71/ways/`.

## RESULT (read ONCE by its waiter 2027-01-02 08:45Z; pin `63cfce8f`, 20 kernels, 80 of 80 cells whole): THE CONTROL DID NOT FAIL: NO YES

Late half, 150–300k, mean of 20 seeds:
| | meals per 1k | starvations per 100k |
|---|---|---|
| S, brain B + K1 (the OLD seat, memories not turned) | 1.90 | 14.1 |
| O, B + his own mover a quarter of the turns | 2.74 | 2.67 |
| F, the same mover, its choice taught wrongly | 2.27 | 4.30 |
| **A, that mover alone, no brain B** | **2.94** | **.37** |

**The three comparisons as printed (ruling 314):** O over S: meals 1.44 ×, starvations .19 ×, both shown. O over F: 1.21 ×, .62 ×, both shown. F over S: 1.19 ×, .31 ×, both shown.
So, by 314: a second way to walk helps even when it walks to the wrong things, and the choice may add to it. That is no yes, and a claim for the choice needs a new page with fresh seeds. Nothing is seated, nothing closed.
**A over S: meals 1.55 ×, starvations .026 ×, both shown.** By the branch: A is a candidate brain and needs its own page on the new seat.

**Counted after the read, by nobody's rule (exploratory; decides nothing):**
- **A does not get better with age.** Meals per 1k in each 50,000 decisions: A 3.14, 3.10, 2.98, 3.02, 2.92, 2.88; S 1.21, 1.35, 1.35, 1.55, 1.81, 2.34; O 2.20, 2.33, 2.23, 2.46, 2.75, 3.01. What A has, he has within his first 50,000, and then he sags a little while both others climb. Why is not measured; he keeps only his last 50,000 decisions.
- A over O: meals 1.07 ×, starvations .14 × (both p ≤ .025). In O the mover's turns gave 4.28 meals per 1k and B's 2.21; in F 2.46 and 2.20. B's own turns are no better for the good choice than for the wrong one. Whether B learned anything from them is the dry-lives look.
- **Against the new seat** (B + K1 + turned memories, its twenty runs of r5_turned over the same 150–300k; other seeds, other births, another page, so a hint only): the seat eats more (3.68 against 2.94) and starves more (2.93 against .37). Neither is simply better.

**What this does not say.** A has no false twin that also drives alone, so how much of A is his choice and how much is steady walking is open. Parts of A are ours, not learned: the five kinds of thing his eye names, the shake when stuck, one goal in ten at random, the 1,500 decisions of babble, that a goal is a thing in sight. One room, 300,000 decisions, a body that slides.

## Beside, after the read: each saved B ALONE through the 24 dry lives (`experiments/ways_dry.py`, rule committed 01-01 before any actor was fetched; read ONCE 2027-01-02 11:47Z): B LEARNED FROM IT, the choice is not shown to add

Lives fed of 24 where an older B went dry with food in sight; 20 training seeds, paired; every life on file repeated, none missing.
| who was B's company while he learned | lives fed of 480 | a brain |
|---|---|---|
| S, nobody | 40 | 2.0 of 24 |
| F, the mover with the wrongly taught choice | 102 | 5.1 |
| **O, his mover** | **123** | **6.2** |
| a newborn net (one) | | 1 |

O over S p < .00001 (shown) · O over F p .12 (not shown) · F over S p .0003 (beside, decides nothing).
**In words:** nobody helps him here, and the B that shared the wheel gets loose three times as often as the B that did not. So part of page `ways`' gain sits in B himself, and is not only food he was carried to.
Company that walks well to the wrong things taught him most of it, as the page's own comparisons said (F over S). "Not shown to add" is not "the choice teaches nothing": O's sum is the higher one, and a gain of two lives is missed more often than not.

**What it does not say.** He still fails in 18 of 24, so he has not learned to do without the mover (alone it fed 15 of these lives, in the LAB). Every B here was saved 50,000 decisions after a wipe, his weakest stretch: on other lives of his cycle the numbers would be others.
The seat's turned brains fed 7.1 of these same 24 (`r5_turned.md`; 500,000 decisions, other seeds, fitted scales): a hint that turning memories already teaches some of this, and a reason to ask it again on the seat and not to carry the 3 × over. Nothing is seated, and the page's "no yes" stands.
