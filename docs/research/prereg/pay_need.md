# Pre-registration — what should he be paid for a meal? (OUTSIDER 12-23 E2; the PAY sitting)

**STATUS: DRAFT 2026-12-26 (JACK). Nothing flown, nothing queued.** The three pays are built and tested; launcher variant and reader are not, on purpose:
the sum below says the pay that was proposed (E2) should change nothing, so a sitting should choose first.

Plan: part Learning to eat, stage 2, step 4. Serves M3; philosophy 1 (real needs) and 3 (raced, not assumed).

## The question
Today a meal pays 100 flat, full or hungry, plus 100 × the change in need. Two readers asked whether that makes a glutton who starves. The proposal on file
(E2, ≈ 50–100 h) pays only for food his body took up. Before buying it: what does each pay ask of an eater who learns perfectly?

## Prior
PUBLISHED_PRIORS §38. One published comparison (Yoshida 2024: PPO, 150M steps, 5 seeds): pay for the change in need lived longest, pay per food shortest,
**in a world where over-eating kills**. Ours clips energy at 1, so a meal too many costs nothing. No published world pays for food taken up.

## The sum done first (`experiments/pay_eater.py`, 8 s, no life flown)
One need, his own numbers (a decision burns 1/3000, a meal holds 0.31), food always D decisions away. The best plan is found exactly, then lived.
Checked in `tests/test_pay_eater.py`: the plan's value equals what living by it earns, no "set out below x" rule earns more, and it gives
the known answers (a flat pay eats past the set point, Keramati & Gutkin 2014; need pay looking far ahead waits for hunger).

Discount 0.995, food 300 decisions away (he eats every ≈ 330). Meals per 1k decisions, and how full he is when he sets out:
| walking costs him, pay a decision | flat 100 (today) | taken up (E2) | need alone | flat 34 |
|---|---|---|---|---|
| 0 | 3.33, full | 3.33, full | 3.33, full | 3.33, full |
| 0.001 | 3.33, full | 3.33, full | 3.15, 0.99 | 3.33, full |
| 0.01 | 3.33, full | 3.33, full | 1.19, 0.82 | 3.33, full |
| 0.02 | 3.33, full | 3.33, full | 1.07, 0.72 | 3.33, full |

What walking costs him today: no energy at all at his rung (`dial_move_cost(0.75)` = 0), only bumps. In late lives that reached the cap the whole need part of
his pay comes to −0.0003 a decision (median; worst life −0.011). That is a net figure: a bump hurts at once and is paid back when it heals, so he may feel more.

**What it says**
1. **Paid for food taken up, a perfect eater does exactly what he does today: walks to the next meal, full or not.** A meal in reach is worth having now; the
   hungrier meal it spoils is 900 decisions off, which he weighs at 0.01. So E2 should not cut his waste. This corrects §38's guess ("waste falls by half or more").
2. **Need alone is the only pay here that makes hunger matter,** and only as far as walking costs something. At 0.01 it then eats a third as often and lives as long.
3. **No pay cures his starving.** At his costs and distances no plan in the table starves, whatever the pay. He starves stuck at a wall (§38), which is not a matter of
   what he wants. (Far food and dear walking do starve him: 600 off at 0.05 a decision, all four pays lie down and die at this discount.)
4. Eating when full is not a fault of the pay. It is right in a world where fullness is harmless and walking is free. If he should eat when hungry,
   his world must charge for one of the two: movement burns energy above rung 0.75, and too much food kills in Yoshida's world.

What it cannot say: how a LEARNER fares. A smaller, sparser signal can teach worse or steadier, and that is all a race of these pays would measure.

## Arms, if a sitting wants the race (`pilot_b2.PILOT_PAY_ARMS`; round 4's seat, one setting changed)
| arm | a meal pays | why |
|---|---|---|
| home seat B+K1 | 100 flat + change in need | round 4, seeds 1471–1480, 500k, on file |
| **PAY-N** | change in need alone (≈ 1 at 0.9 full, 10 at 0.69, 52 empty) | the record's winner; the one pay that asks for something else |
| PAY-A | 100 × share taken up + change in need | E2. By the sum, only a learning effect is possible |
| PAY-S | 34 flat + change in need | control for A: A's average pay a meal (818.8 burned over 7,702 late meals) without its tie to hunger |

`tests/test_pay_need.py`: with the same pushes all four live the same life byte for byte and only the pay differs; a hungry meal pays today's 100 exactly, a full
one 0; a body that dies in the act took up nothing; a misspelt pay is refused.

## Rule (not frozen)
Two numbers, late half (250–500k), paired by seed: starvations per 100k decisions (`stay_alive.md`'s rule: p ≤ .05 over all sign flips and ≤ 0.67 ×) and meals.
- **Keeps him alive better** ⇔ that rule, arm over the seat. **Costs him his life** ⇔ the same rule, the seat over the arm.
- Meals decide nothing: PAY-N is meant to eat less. Printed beside: how full he was at each meal (needs a new line in the life record), waste, bumps.
- A better than the seat but not than S → "a smaller pay teaches better", never "hunger does".

Odds with ten seeds (redrawn from round 4's seat, whose ten counts are 5–24; the home row held fixed):
| true starving | no effect | 0.8 × | 0.67 × | 0.5 × | 0.33 × |
|---|---|---|---|---|---|
| seen | 0.6 % | 10 % | 39 % | 93 % | 100 % |

**Said before any flight:** PAY-A not told apart from the seat. PAY-N fewer meals, starving no better, maybe worse: his typical meal would pay about 1, not 100.

## Price
≈ 24 kernel-h of Kaggle CPU an arm (round 4: 121.5 for 50 cells), behind everything queued. Owed: launcher variant, reader, how-full record, a cut-and-carry
check, and the seat at both pins in one kernel (the home row was flown at an older pin).

## My advice to the sitting
1. **Do not fly E2 (PAY-A).** It would spend 24–100 h on a pay that asks for the same behaviour.
2. Keep today's pay for the open races and judge them by staying alive as well (`stay_alive.md`).
3. If he should feel hunger, PAY-N is the arm, together with a world that charges for fullness or walking. That is a change to his world, so a sitting's to order.

## RESULT
(not flown)
