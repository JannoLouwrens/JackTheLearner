# T2.01 step-count pilot — HumanoidWalk past the published 88.47M (J41, ruling 165)

**STATUS: FROZEN 2026-12-04 (JACK, ORDERS J41 — "this order is the freeze; no 3-hour wait").**
A **pilot**: it decides no verdict and writes no ledger row. It sets the ONE open term of
`t201_mjx.md` (the step count), on seeds T2.01's row never judges (row seeds 0, 1, 2).

## Why

Ruling 165 put `T2.01` (LOCOMOTION beats random by ≥ 5 σ, all seeds above random, lr-0 twin must
fail) on **Playground HumanoidWalk**, Brax PPO, our Row-W-1 path (REPRODUCES). The published
record stops at 88.47M true steps (≈ 470, seed lines 100–720, 3-seed std ≈ 250 → 5 σ > the
1,000 ceiling: the gate cannot fire at the published count; §29, §30). Nobody published a point
past 88.47M, or a spread there. This pilot buys it: does the 3-seed spread shrink (or the mean
rise) enough by 176.9M that the 5 σ gate can fire?

## Sessions (Kaggle 2 × T4, W49, one session each, `--venue kaggle`)

| Env | Seeds | Steps | Command |
|---|---|---|---|
| HumanoidWalk | 10, 11, 12 | ×2: 176,947,200 true (eval every 9,830,400; 88,473,600 is eval 9) | `python -m experiments.body.w1_walker kernel --env HumanoidWalk --seed S --steps-mult 2 --venue kaggle` |
| HumanoidStand | 10, 11 | ×1: 88,473,600 (beside — the spread §4 asked for) | `python -m experiments.body.w1_walker kernel --env HumanoidStand --seed S --venue kaggle` |

Config: `playground==0.2.0` `dm_control_suite_params.brax_ppo_config(env)` unchanged except, on
×2 only, the two declared keys `num_timesteps` 60M → 120M and `num_evals` 10 → 19 (same eval
epoch). Pins, trainer call, `impl="jax"` and the VOID clauses are Row W-1's (`w1_walker.py`).
**Random baseline** (T2.01's own σ term): every pilot session, after training, runs 128 episodes
of uniform random actions in [-1, 1] × 1,000 steps in the same env and prints `RANDOM
{n, mean, std}` (guarded; a fault prints `RANDOM_ERR` and leaves the curve intact).

## The read — once, when all are home (each file through `w1_walker check` first)

For each eval point E ≥ 88,473,600 on HumanoidWalk:
`z(E) = (3-seed mean(E) − random mean) / max(seed std(E), ddof 1; random std)`,
random mean/std = the pooled `RANDOM` lines of the three Walk sessions (384 episodes).

- **some E has z ≥ 7.5** (1.5 × the 5 σ bar, so a fresh 3-seed draw has room) → `T2.01`'s steps
  = the smallest such E; fill `t201_mjx.md` (task HumanoidWalk, seeds 0, 1, 2 + lr-0 twin, that
  E); FREEZE INTENT in INBOX under ruling 135; launch on what W49 has left.
- **no E reaches 7.5** → written: "PPO-HumanoidWalk is NOT JUDGEABLE at free-compute size"; no
  launch; INBOX first line with the three curves; the next sitting weighs §4's one-world learners.
- **a session lost** (VOID, rc ≠ 0, cut) → not re-bought; read on what is home and say so. With
  < 3 Walk seeds home there is no 3-seed std: the read is written as INCOMPLETE, no launch.
- **a ×2 session's meter cost > 7 h in its first hour** → let it finish; write the rate.
- HumanoidStand 10, 11 are printed beside (final, per-eval curve, vs published 625.8–851.1 and
  our s0 531.3) and decide nothing.

**READ 12-05 14:25 UTC (once; `--stand-pending`, ruling 180): JUDGEABLE_AT_E — E = 127,795,200 (K 4),
z 9.02** (5.43 one eval earlier; 16.3 one later; 64.7 at 176.9M). Walk at 88.47M: 731 / 744 / 92 (z 1.39 —
the published step count could not judge, as §29's spread said). Stand s10 733.0; s11 pending. Table and
the freeze intent in `t201_mjx.md`; raw `/data/jack-logs/body/t201_pilot/read.json`.

## Differs from the published recipe

Steps (×2, the point of the pilot), eval count (kept per-epoch), hardware (2 × T4, not A100),
seeds (10–12 are ours), the added random-action rollout (after training; touches nothing the
trainer sees). Nothing else.

## Not claimed

No capability. A pilot's z on seeds 10–12 is not T2.01's verdict; the row runs fresh on 0, 1, 2.
