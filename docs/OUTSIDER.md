# OUTSIDER — 2026-12-06 (cold read, 40 minutes)

## 1. The one thing most likely wrong

**The stage-2 race picks his brain on a task that is already solved, through an
eye that already did the perceiving. So it cannot tell the two brains apart on
anything the finished Jack needs.**

- The race eye is `bins16` on `paint="kind"` (`jack_env.py:286-293`,
  `fast_sim.py:258-266`). It is 5 hand-labelled channels (food, water, obstacle,
  wall, panel) × 16 bearing bins, each holding "how close is the nearest thing of
  this kind". That is a handed object detector, not vision. The record shows the
  labels carry the skill: the shuffled-bins twin starves at 1.0 meals a life,
  while the plain rule forager on the same eye gets 29.4 (prereg l.104).
- The task is at its ceiling. B with resets eats **3.40** late meals per 1,000
  decisions (PROGRESS, eye race). The hand-written forager on that same eye eats
  **3.27** (prereg l.104). 20 of 20 runs clear the bar at 1.8× (33.20 against
  18.17; prereg l.392). A can at best tie. The prereg says so itself (l.12): "the
  record predicts B ≥ A on visible food at 1M".
- It is priced as the largest spend in the project. A's arm costs **383–426
  T4-hours, 12.8–14.2 weeks of the whole free GPU quota** (prereg l.321-323). It
  competes with the walking body (M4) for the same GPU. The tie-break is the
  battery, and INBOX 12-06 07:35 prices it at 3,080–3,430 T4-hours for A, so it
  cannot be afforded either. The likely result is NOT_DISTINGUISHED with no way
  to break the tie, a quarter of a year from now.
- The record says where world models earn their seat: raw high-dimensional input
  (Atari pixels), memory, and long credit. On low-dimensional, pre-digested state
  inputs, MR.Q (Fujimoto et al., ICLR 2025, arXiv 2501.16142) and BRO/SimBa match
  or beat DreamerV3 with far less compute. The race world removes exactly the
  conditions in which A could win. It also removes three things END-FIT needs:
  learned perception, a sense added later, and words grounded in what he sees.

## 2. Is the first job the right job?

Partly. Stage 1 (reproduce, then judge) is what a strong group does. But a strong
group would not spend a quarter-year of GPU confirming a prediction its own
prereg already writes down. They would let B's 21 CPU lives finish: they are
cheap and set a floor. They would hold A's 1M arm. With the GPU saved they would
answer two questions first:

1. Does anything eat when the eye is not handed the answer? Use `row128` with
   `paint="geom"`, or the kind channels kept away from the policy.
2. Does the dark-eye memory condition separate the brains at all?

A brain choice made on a pre-segmented 80-float input has to be made again the
day his eye becomes real.

## 3. Three experiments I would run next

**E1 — Find the real ceiling (about 3 CPU-hours).** Write a privileged planner
that knows the true food positions and walks the shortest path, using the same
body and motor. Run 3 seeds × 100k decisions. *Prediction:* ≤ 4.5 meals per 1k.
B's 3.40 would then be within about 25% of the ceiling.
*If so:* the race's primary measure is saturated. Write that down and drop A's
1M arm, or rescope it.
*If the ceiling is ≥ 2× B:* the task has headroom and the race can stand as
priced.

**E2 — B without handed labels (3 seeds × 1M = 3M decisions, about 30 CPU-hours,
3 kernels in parallel).** Run S2-B with `eye="row128"` and `paint="geom"`, which
gives raw distance plus texture per ray. Keep the F-blind floor. *Prediction:* B
falls toward blind (≤ 2× the 9.09 floor) on at least 2 of 3 seeds.
*If it falls:* perception is the open problem. A's 300k pilot on the same eye
(5.6–6.2 T4-h a life, already priced) becomes the race that can show a
difference.
*If B still eats:* the kind labels were not needed, so the race result
generalises further than I think, and finding 1 is weaker.

**E3 — Teacher-only labels (3 seeds × 1M, about 30 CPU-hours).** Asymmetric
actor-critic: the critic gets the `bins16` kind channels and the actor gets only
`row128`/geom. *Prediction:* it eats between E2 and S2-B. This keeps rule 2: the
labels stand around him as a teacher and are never inside him.
*If it works:* the handed eye can leave his body without losing the meals, and
the world becomes the teacher the philosophy asks for.

## 4. What the field already knows that this code ignores

- **Asymmetric actor-critic / privileged teacher** (Pinto et al. 2017, arXiv
  1710.06542; "Learning by Cheating", Chen et al. 2019). Privileged state trains
  the critic or a teacher, and the deployed policy sees only raw senses. This is
  rule 2 in algorithm form. Today the privileged labels sit inside his eye
  instead.
- **Self-supervised auxiliary losses for learned perception in model-free RL**:
  SPR (Schwarzer et al. 2021), CURL (Laskin et al. 2020), and MR.Q's
  model-based representation with a model-free head (2501.16142). This is a
  third arm between A and B, priced like B. On the record it is the strongest
  general continuous-control method.
- **Craftax / Crafter** (Matthews et al. 2024; Hafner 2021) are the field's
  standard needs-and-survival worlds with long chains: food, water, sleep,
  crafting. Published A and B numbers exist there, on a CPU-runnable JAX
  simulator. A brain choice read across those achievements would cover the
  "chains with a late payoff" END-FIT row, which the eating race does not touch.
- The living stack still discounts at `survival.py:63` GAMMA 0.95 (about 20
  decisions). The tree → fire chain needs hundreds. This is noted for stage 3,
  so the old LF.04 numbers are not carried forward as evidence about him.

## 5. What they are doing right

Controls that must fail (blind twin, shuffled bins, never-trains twin), rules
frozen before the data, and reproducing published numbers before trusting a
learner. This is rarer and more valuable than any architecture choice, and it
is why the numbers above can be trusted enough to argue from.
