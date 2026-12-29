# Brain B with a second way to move, which he taught himself (`experiments/two_ways.py`, `lab_own_way.py`; seats: Fast/slow coupling, Learning core)

**STATUS: DRAFT 2026-12-28 (LAB). Built, tested, smoked (7,008 decisions on the box). Not in a launcher. No learner has been judged.**
**TO BE REWRITTEN by order J75 (ruling 312, 12-29) before any flight:** arms S, O (learned choice, turns of 128, share .25), F (its shuffled twin), A (that net drives always); known answer first. The arms and turn length below are the old draft's.

**Since the draft (12-29, `docs/LAB.md`; nothing below is moved, the sitting rules).** What to go to can be learned too (`mode="choice"`: 189 meals, our rule 170; dry lives 15 of 24), so ruling 308's limit
"a yes seats nothing" need not bind an arm built on it. Turns of 32 rescue 8.25 of 24 and of 128 9.5, not shown apart. `switch="hunger"` is built. Still missing: a published known answer for `Way.learn`, and an arm where that net drives always.

**Question.** Brain B learns the way to food only from meals, and starves in sight of it. A second net learns to get to PLACES from everything he ever did
(hindsight, no reward). If it takes the wheel for a quarter of his turns, and B remembers those turns too, does he eat more or starve less?

**Prior.** Own past relabelled teaches reaching with no expert (GCSL 1912.06088; HER 1707.01495). A second policy that proposes pushes beside an off-policy learner:
IBRL 2311.02198, JSRL 2204.02372, both from an outside teacher; here the other is himself. Hazard on record: a learner fed only another's data collapses, 10–20 % own data cures it
(Tandem 2110.14020); here 75 % is B's own. Ours, the pilot
(`lab_own_way.py`, rule frozen first): alone from birth his net eats 161 meals in 52,000 decisions, shuffled twin 70, babble 73, hand rule 221 (THIN: .73 of the hand, .80 asked); handed the wheel in brain B's 24 dry lives it
feeds 15, B alone 3, twin 4, hand 18 (p .003, .006). **Forecast: a yes on starvations two times in three, on meals one time in three.**

**What is his and what is ours.** His: the net that pushes, and the count of what each kind of thing has paid. Ours, built in: that he goes to the NEAREST thing of the best-paying kind,
the shake-off after 2 s stuck, and the coin. No hand rule moves him (ruling 284): untaught, or taught wrongly, this net goes nowhere useful. Whether that is enough under 284 is the sitting's to say.

**Arms** (all new, `born_free=True`, B + K1, round 4's room, 300,000 decisions, one seed's arms in one kernel; seeds 1761–1780, used by nothing).
| arm | |
|---|---|
| **S** | the seat |
| **O** | every 32 decisions a coin (.25) gives the next 32 to his own Way net; B remembers the pushes that were made |
| **F**, must not help | the same coin, the same net taught with shuffled lessons |

**Rule.** `ripe_page.judge` unchanged (O for its sign, S for its today, F for its twin): late half, paired by seed, exact sign-flip, .025 for each of meals and starvations, a yes only over BOTH on the SAME number,
none if F is shown above S. Read once, no extension. Its odds are `hold.md`'s table (same judge, seeds and length): a true 1.3 × / 0.67 is found about seven times in ten.
**Beside, decides nothing:** meals in B's own turns against meals in the second way's (`fed`, `turns`). If B's own turns feed no more a decision than the seat's, O carries him and teaches him nothing: the headline must say so.

**Branches.** O yes, B's own turns better too → race the coin (learned: B's critic picks who drives) and one shared trunk for both nets · O yes, only the second way eats → he has a working fast path; the seat in
question is Fast/slow coupling, not the learning rule · NOT SHOWN → the pilot's gain does not survive beside a learner; closed at this share · O below S → closed.
**END-FIT.** Serves "human-like body" (a fast path under a slow one, both his) and "still learning". On legs "push there" becomes "step there": the lessons are the same, the harder body is untested.
**Price.** The seat's plus lessons once per 1,000 decisions: a guess of 75–100 kernel-h for 60 cells. Timing cell first, as J73.

## RESULT
(empty)
