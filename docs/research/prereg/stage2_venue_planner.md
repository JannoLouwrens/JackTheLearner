# What does PLANNING pay in the room, over walking to the nearest food that is up? (ORDERS J63, after the V6 read)

**Written 2026-12-22 21:27Z (JACK worker), before L had been run on any seed.** An added row on a gate that has been read. It cannot pass a
venue, re-read the gate or move a bar. No learner, no new world, no brain named.

**Why.** The venue is for a race between a brain that imagines ahead (A) and one that does not (B). The gate's told forager P walks to
the nearest food that is up and plans nothing, so a room can pass every clause and still offer A's imagination nothing. `stage2_venue_v6.md`: "No gate
has measured what planning pays." The record: 1.84 × in Forager where one food is worth 30 × the other (2605.01131); for 2–3 equal regrowing foods only a
toy of ours, 1.00–1.25 × (PRIORS §36).

**L** (`experiments/stage2_venue_planner.py`): P, action for action, but for the choice of target. L is also told when each food grows back. He tries every
order of his next 5 meals (walking 0.07 m a decision, measured on P, sizing seeds 4497/4498; a later meal discounted by 0.995 a decision, B's
own) and walks the best; he may wait beside a food that is not up. Given P's choice, L must be P, life for life (test).

**Cells.** L in V0 (today's world) and V6 on the gate's seeds 4501–4505, 40,000 decisions, on the gate's machine (the laptop); P is the held cells.
P and L never look, so V6's row is V6s's and V7's too. 10 cells, ≈ 30–60 min with two workers, 0 GPU.

**Reading, once, when all ten are whole.** Ruler: ALL meals per 1k decisions (three floor foods at d = 0.75; the gate's two-food ruler would punish
a planner for using the third). Per world:

| L against P | line |
|---|---|
| L ≥ 1.2 P on ≥ 4 of 5 seeds | **PLANNING PAYS** |
| else, summed L < 1.2 × summed P | **LITTLE**: this room asks for finding and remembering; an A-over-B win there could not be put down to planning |
| else | **NOT SETTLED** |

1.2 × is the gate's own "no better than" line. It can be reached: three foods up every 251 decisions cap meals at 12.0 per 1k and P eats 8.3 in V6 (1.44 ×).

**Prediction:** LITTLE in both, L ≈ 1.05–1.15 × P in V6.

**Not shown either way:** that a better planner than this could not do more (L assumes a steady walk; the body rolls and sticks); anything about a learner; what
planning is worth to a forager who must also find the food; A's other possible gain, learning from fewer decisions.

## RESULT

**Read ONCE 2026-12-23 00:07Z (`stage2_venue_planner_result/`). LITTLE in both worlds, as predicted.** All meals per 1k, five seeds, L against P:
V6 9.14 / 8.29 = **1.10 ×** (1.2 × on 1 of 5 seeds); V0 8.25 / 7.69 = **1.07 ×** (0 of 5). L eats more than P on all ten pairs, so the gain is
real and small. Same machine: the held P cell came out the same. By the line written first: this room asks for finding and remembering; an A-over-B win in it could not be put
down to planning.

## After the read: would another room of this kind pay for planning? (arithmetic, no physics; `experiments/venue_planning_toy.py`)

A point that walks at P's speed among foods it is told of. 40 rooms: 3 or 5 foods, 12, 18 or 27 m, one food worth 1–12 × the others and growing back 1–10 ×
slower (PRIORS §36, candidate 2). 20 layouts each. The planner against nearest-first, and against the **best simple rule** (such as "worth per decision
of waiting", picked in hindsight per room), because a learner that cannot imagine can still learn a rule.

| room | planner / nearest | planner / best rule |
|---|---|---|
| 3 equal foods, 12–18 m (V0, V6, V7) | 1.24–1.26 | **1.00–1.01** |
| 5 equal foods, 18 m | 1.17 | 1.10 |
| 3 foods, one rich, 18–27 m (18 rooms) | 1.14–1.95 | 1.00–1.15 |
| 5 foods, one rich, 18–27 m (18 rooms) | 1.17–2.25 | 1.08–**1.24** |

- **The published 1.84 × is mostly a poor yardstick.** Most of what a planner wins over nearest-first, one line of arithmetic wins too.
- Looking 5 to 8 meals ahead ties with looking 2 ahead (in the one 5-food room tried), and with 1 ahead when the foods are equal: depth was not the limit where it was tried (5 rooms, 6 layouts).
- The instrument can show a gain: on single layouts the planner beats every rule by up to 1.33 × (planted test).
- **The toy is rough:** for V6 it says 1.25 × over nearest where the real room gave 1.10 (its nearest-first stands still when nothing is up; P wanders). It covers food
  alone: no danger, no second need, no satiety, no learner.

## Added row: was L's gain planning, or knowing WHEN? (written 2026-12-23 before any cell ran; describes, decides nothing)

**L1** = L looking ONE meal ahead: he goes to the food he can eat soonest. Same 10 cells, same machine. Summed all meals, per world:
L ≥ 1.05 × L1 → LOOKING FURTHER ADDS; else L1 ≥ 1.05 × P → **TIMING**; else NEITHER. The noise of such a ratio is about 3–4 %, so 5 % is a coarse line.
**Prediction** (from the toy): TIMING in both. If looking further adds, the toy is wrong about this room and its table above is withdrawn as a guide.

**Read ONCE 2026-12-23 00:40Z (laptop, same machine, pin `1817421c`): TIMING in both, as predicted.**

| all meals per 1k, mean of 5 | P nearest that is up | L1 one meal ahead | L five meals ahead | L1 / P | L / L1 |
|---|---|---|---|---|---|
| V6 | 8.29 | 9.35 | 9.14 | 1.13 | 0.98 |
| V0 | 7.69 | 8.55 | 8.25 | 1.11 | 0.97 |

L1 beats P on 10 of 10 pairs. So the 7–10 % was knowing when food is ripe again. **Looking past the next meal earned nothing here (0.97–0.98 ×).** This is
about foragers told everything; whether a brain that imagines learns *faster* is a different question, and this room can still ask it.
