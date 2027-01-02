# The world shows the empty plate (`plate_job` page `sign`; J76, ruling 318; plan part: His world + Learning to eat)

**STATUS: FROZEN 2027-01-02 08:20Z (JACK, by order J76, ruling 318: "this order is the freeze"), 12 seeds, before its price is known and before any learner is judged.**
It flies only if its timing kernel comes home whole and prices it at ≤ 9 h a kernel and ≤ 90 kernel-h, the order's two conditions; `plate_job submit` itself refuses a unit otherwise. Unpriced or dearer → nothing flies, and a worker does the order's branch. The full-memory test is whole (Tests, below).
Why stamped first, as page `ways` was: rule, arms, seeds and size do not depend on the price, and `scripts/go_when_timed.sh` can then launch it the minute it is priced, with nobody awake.
**TIMING GRANTED by ruling 318: one kernel, one 20,000-decision cell of each arm (seed 1893, judged by no page).**

**Question.** A food he has eaten keeps the look of food and feeds nobody for about 250 decisions. In a room where it looks eaten until it feeds again, does the learner that holds the seat (B + K1 + turned memories) eat more, or starve less?
And is it the TRUTH of the sign that feeds him, or any change of look?

**Prior.** Published (PUBLISHED_PRIORS §40): Crafter draws an unripe plant differently, Yoshida's ant takes eaten food away. No published test of one world with and without the sign was found.
Ours, on the old learner (`own_mark.md`, read 12-30): with the sign 5.50 meals per 1k against 2.05 (2.7 ×) and 2.1 starvations per 100k against 12.8 (.16 ×), 20 of 20 seeds on both. **That page had no false sign beside it, so it is no claim.** This page asks it properly.
Turned memories have since raised today's room to 3.68 meals and 2.9 starvations, so part of the 2.7 × may be gone already.
**Forecast (ruling 318, before any cell): yes nine times in ten, 1.5–2.5 × meals.**

**Arms**, all on B + K1 + turned memories, 300,000 decisions lived, `born_free=True`, 12 new seeds 1881–1892, one seed's three arms in one Kaggle CPU kernel:
| arm | a food he has eaten |
|---|---|
| D | looks like food (today) |
| **S**, the true sign | rays that hit it say "obstacle" until it feeds again |
| X, the false sign, **must not help** | at each meal one food drawn from all is marked for as long |

Only the look differs: distances, pay, needs, places, timers and the world's draws are the same. It is a sight, not a memory: food behind him stays unknown. No adult moves him; the sign is in the world.

**Rule:** `ripe_page.judge(S, D, X)`, unchanged: late half (150–300k), paired by seed, exact sign-flip, .025 for each of meals and starvations, read once.
- "Eats more" = meals p ≤ .025 and starvations, summed, not above. "Lives longer" = starvations p ≤ .025, summed ≤ .67 ×, meals not below.
- **Yes** iff S is so over BOTH D and X on the SAME number. Over D only: "helps, but not shown to be the truth of the sign". D so over S: "the sign costs him". Else "not shown".
- Beside, deciding nothing: X against D; for each arm the share of food-time marked, and how often a marked and an unmarked food was really regrowing.

**Odds** (`plate_job odds sign`, 2,000 draws, 12 seeds; the seat's own twenty runs on file over 150–300k; seeds not paired).
| S's truth: meals / starvations | X's truth | any yes | "lives longer" among all | not shown |
|---|---|---|---|---|
| the same | as today | .004 | .00 | .96 |
| 1.1 × / .9 × | as today | .49 | .01 | .37 |
| 1.2 × / .8 × | as today | .83 | .05 | .10 |
| 1.35 × / .66 × | as today | .98 | .30 | .01 |
| 1.5 × / .5 × | as today | 1.00 | .83 | 0 |
| 1.5 × / .5 × | 1.1 × / .9 × | 1.00 | .74 | 0 |
| 2 × / .3 × | as today | 1.00 | 1.00 | 0 |
| 2 × / .3 × | 1.35 × / .66 × | 1.00 | .97 | 0 |
| 1.5 × / .5 × | just as good | .02 (false yes) | .01 | .00 (.98: over D only) |
| .8 × / 1.25 × | as today | 0 | 0 | .11 (.89: costs him) |

So "not shown" here means a gain under about a fifth. "Lives longer" needs about a halving to be seen.

**The false sign's known leak** (`ripe_look.md`). To a creature that ignores marks they say nothing. One that avoids marked food leaves it uneaten, so marked food is more often READY: the mark can then point the wrong way for "avoid", and a learner could use it as "go there". That makes X stronger, so a yes over X is harder, never easier.

**Price:** a guess of ≈ 5.2 h a kernel, ≈ 62 kernel-h (three of page `again`'s four cells). `plate_job may sign` refuses above 9 h a kernel or 90 kernel-h. Dearer → 10 seeds, 1881–1890, before any cell; still dearer → INBOX.
**Price, measured after the stamp (01-02 08:50Z, kernel `jack-cpu-1798878866`, 3 of 3 cells whole):** D 4.80, S 4.74, X 4.78 h a cell; 4.8 h a kernel, 57.6 kernel-h the page. `plate_job may sign`: MAY FLY. Unit 1 went out 08:59Z, unit 7 waits for the next seat. 12 seeds stand.

**Tests** (`tests/test_plate_job.py`): planted reads, and a cell with another arm's sign, or not learned on turned memories with five redraws, is no cell · D is today's world number for number · the true sign is the truth at every food and decision · the false sign marks as much food-time within a tenth and never says "ready" truly above chance (.03) ·
a turned memory turns the sign with his eye, bin for bin · the waiter reads at unit 12, not before · every arm on an exactly full memory, and X on one that had forgotten a third and redrew. 
All ran and passed on the box 01-02 07:14–07:30Z. In the room (hand rule, 12,000 decisions an arm): true sign, .795 of food-time marked and .795 regrowing, every mark true; false sign, .537 marked and .540 regrowing in its own life, but a marked food was regrowing .43 of the time and an unmarked one .66: as foretold, for one who avoids marks they point the wrong way, never the right one.
Full memory, learning on, 5,600 decisions: D, S, X and the forgotten-and-redrawn X all whole. Not covered: 300,000 decisions, their hours and their memory on the kernel.

**Branches, written blind.** **Yes** → the sign is the standing setting of the ENTRY room for pages frozen after it (318); the hidden plate stays as the next rung, the one that asks for memory; INBOX · **S over D, not over X** → any look that changes helps; no setting moves; INBOX ·
**not shown** → the 2.7 × belonged to the old learner; the room stays · **the sign costs him** → the room stays; INBOX · **a cell not whole** → the page stops by itself, its kernel once more (197).
**END-FIT:** closes no row. A real eaten plate looks eaten; nothing is put inside him.
**Not asked:** longer than 300,000 decisions; whether a Jack raised with the sign does better or worse when it is taken away; whether he could learn to remember what he emptied (320).

## RESULT
(empty)
