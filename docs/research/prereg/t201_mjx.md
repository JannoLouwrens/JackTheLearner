# T2.01 re-registration on the MJX + Brax PPO path — DRAFT (text only, no run)

**STATUS: FROZEN 2026-12-05 17:30 UTC (JACK, J41; ruling 135 — FREEZE INTENT posted 14:25Z stood 3 h unanswered; ruling 181). Frozen as committed in 96066ca2 with E = 127,795,200 true steps (K 4); this STATUS line is the only change. The DRAFT wording below is history.**
**READ 2026-12-06 13:40 UTC (JACK, J41) — PASS, ONCE, by the frozen rule via `run T2.01` (ledger, commit `75c8cd52`, clean stamp).** Seeds 0/1/2 at E 127,795,200: 746.4 / 769.7 / 750.3; random 3.37 ± 1.80 (n 384); z 60.42 ≥ 5; all seeds > random; twin s0 lr 0 = 3.41, z 0.02, does not clear. Each file `w1_walker check --venue kaggle` void [] before the read. (A first run at ~13:3x landed ERROR RowNotHome — the spec read the record folder, not `w1_walker.OUT`; path fixed in `75c8cd52`, bar untouched.)
Not frozen; a sitting freezes or returns it. Nothing is built or launched on it. `T2.01` stays
parked behind this text (ORDERS "Parked or closed").

## Filled for the freeze per ruling 165 — everything but E (12-05 09:55 UTC, JACK, ORDERS Next-up 1)

Ruling 165 closed OPEN 1, 4 and 5 and moved OPEN 2/3 to J41's pilot (`t201_pilot.md`, FROZEN
`ed8b76e3`). The row below is complete except **E**, the one number the pilot's read sets; the
freeze is then "write E, stamp FROZEN" and nothing else. Where this section and the older text
below disagree, this section is the registration.

| Term | Value |
|---|---|
| Task (OPEN 1, ruled 165) | **Playground `HumanoidWalk`** (playground 0.2.0 base config, no per-env override), not Stand, not Gym Humanoid, not his body. A pass reads "a standard humanoid walks", never "his body". |
| Trainer / backend | `brax.training.agents.ppo.train` on MJX, pinned triple `52d4a1a7` — the path Row W-1 REPRODUCES on; Kaggle 2 × T4, one session a seed. |
| Seeds | **0, 1, 2** (never the pilot's 10–12). |
| Control (OPEN 4) | **lr-0 twin on seed 0** (`--lr 0`), same steps; must NOT clear the bar, else VOID. Its final eval printed beside (W-1's finding). |
| Steps (OPEN 2) | **E = 88,473,600 + K × 9,830,400 true steps, K ∈ 0..9 — K set by J41's read** (smallest pilot eval point with z ≥ 7.5); not chosen here. |
| Random baseline | the guarded RANDOM rollout `w1_walker` already runs after training: 128 episodes of uniform actions in [-1, 1], same env and episode length. **Random mean / std = the three row seeds' RANDOM lines pooled (n 384, std ddof 1)**; the twin's RANDOM line is printed, not pooled. A seed whose RANDOM line is missing or `RANDOM_ERR` → pooled over the rest; all three missing → VOID (no baseline). |
| Trained score a seed | the deterministic eval at E (the last eval point of the run). |
| Bar (unchanged) | σ = max(std ddof 1 of the 3 seeds' scores, random std); **PASS iff mean − random mean ≥ 5 σ AND every seed > random mean**. The pilot's 7.5 is the pilot's margin for choosing E, not this row's bar. |
| Dependencies (OPEN 5, ruled 165) | `T2.00`, `T1.14`, `T0.09` (old torch pipeline) **replaced by "Row W-1 REPRODUCES"** (`KNOWN_ANSWERS.md`). |
| Command | `w1_walker --t201-epochs K --venue kaggle` (+ `--lr 0` for the twin); files `t201_HumanoidWalk_s{S}[_lr0]_e{K}.json`; refused while this file is not FROZEN; `w1_walker check` each before the read. |
| Price (inferred from the pilot's metered rate) | a ×2 pilot session (176.9M) cost 2.06–2.08 T4-h → ≈ 1.17 T4-h per 100M true steps → **4 sessions ≈ 4.1 T4-h at K 0 … 8.3 T4-h at K 9.** |

Branches unchanged from the end of this file, plus: J41 reads NOT JUDGEABLE (no E reaches 7.5) →
this file is not frozen; "PPO-HumanoidWalk is NOT JUDGEABLE at free-compute size" is written here
and the next sitting weighs §4's one-world learners.

## E set by J41's read (12-05 14:25 UTC, JACK; `t201_pilot_read --stand-pending`, ruling 180)

Pilot read **JUDGEABLE_AT_E**: smallest eval point with z ≥ 7.5 is **E = 127,795,200 true steps → K = 4**
(`w1_walker --t201-epochs 4`). Raw: `/data/jack-logs/body/t201_pilot/read.json`. RANDOM pooled n 384
mean 3.17, std 1.53 (Walk s10–12). Walk seeds 10 / 11 / 12 (×2), z per E:

| E (M) | s10 | s11 | s12 | mean | seed sd | z |
|---|---|---|---|---|---|---|
| 88.47 | 731.4 | 743.7 | 92.3 | 522.5 | 372.6 | 1.39 |
| 98.30 | 765.3 | 772.0 | 153.9 | 563.7 | 355.0 | 1.58 |
| 108.13 | 749.7 | 768.4 | 279.1 | 599.1 | 277.3 | 2.15 |
| 117.96 | 713.1 | 737.6 | 518.0 | 656.3 | 120.3 | 5.43 |
| **127.80** | 790.3 | 714.5 | 633.0 | 712.6 | 78.7 | **9.02** |
| 137.63 | 755.4 | 685.2 | 677.1 | 705.9 | 43.1 | 16.32 |
| 176.95 | 719.9 | 705.3 | 698.5 | 707.9 | 10.9 | 64.65 |

HumanoidStand beside (decides nothing): s10 733.0 at 88.47M (inside published 625.8–851.1); s11
**882.4** at 88.47M (home 12-05 21:08Z, `check --venue kaggle` void [] ; 31 above the published top
seed 851.1). Ours s10/s11 mean 807.7 vs published 795.5 — written beside per ruling 180; reopens nothing.
**Risk written, not acted on (the rule is frozen, ruling 114):** at K 4 the late seed (s12, 92 at the
published step count) is still climbing (633 → 677 one eval later); a row seed that jumps later still
would push σ up. z at K 4 has 1.2× the 7.5 margin over 5σ; K 5 would have 2.2×. The pilot's rule says the
smallest E, so K = 4. Price at K 4 (pilot rate 1.17 T4-h / 100M): 4 sessions × 127.8M ≈ **6.0 T4-h**;
W49 metered 10.15 h used.

**FREEZE INTENT (ruling 135):** this file, with E = 127,795,200 (K 4) and nothing else changed, is
stamped FROZEN by the JACK lane at or after 2026-12-05 17:30 UTC unless an INBOX answer says otherwise.

## Why

`T2.01` ("Locomotion beats a random policy") is a settled FAIL twice (11.16 GPU-h, 2 verdicts;
best 2.67 σ against a bar of 5) on a home-made torch PPO at ~128 env-steps/s, ~850K steps a seed.
PLAN step 3 now holds for one GPU learner: our MJX + Brax PPO build reproduced Playground
WalkerWalk (Row W-1, 972.3 / 971.9 / 970.6, twin 30.0; `KNOWN_ANSWERS.md`). The old trainer
reproduced nothing. Re-registering T2.01 on the reproduced path replaces a home-made learner
with a published one (PLAN: "do not write a new home-made learner"). This is a new registration,
**not** a re-run of the old one: the trainer, the backend and the steps all change; **the claim,
the bar, the σ rule, the all-seeds rule and the control do not.**

## Found while drafting: the old T2.01 never ran on his body

`experiments/tests/t2_01_locomotion_vs_random.py` → `TrainingPipeline.make_env` →
`gym.make("Humanoid-v5")` (`TrainingPipeline.py:920`): Gymnasium's stock 17-actuator humanoid on
CPU MuJoCo, not `assets/humanoid_full.xml` (his body: 59 `<motor>` lines, RK4 + PGS, 50
iterations). Both old verdicts carry Humanoid-v5's world (LESSONS_CORE 4). Its `COVERS: human-like
body` was always "a standard humanoid", never "his body".

## Unchanged from the registered spec (registry.py `T2.01`)

- **Claim:** trained policy return exceeds random-action return by ≥ 5 σ.
- **σ** = max(std of the trained seeds' means, std of random-policy episode returns).
- **PASS** iff (trained mean − random mean) ≥ 5 σ **AND** every seed beats the random mean.
- **Control (must fail):** the untrained network, same architecture — here the lr-0 twin, as
  W-1 used — must NOT clear the same bar; if it does, the row is VOID.
- **Seeds:** 3 (0, 1, 2). Evaluation deterministic (mean action), as before.

## What changes (ours beside theirs)

| Setting | Old T2.01 | Proposed | Why |
|---|---|---|---|
| Trainer | home-made torch PPO (`collect_rollout_vec`) | `brax.training.agents.ppo.train`, the call W-1 reproduced on | PLAN step 3: only a reproduced learner |
| Backend | CPU MuJoCo, gymnasium | MJX `impl="jax"`, pinned triple `52d4a1a7` (jax 0.9.2, brax 0.14.2, playground 0.2.0) | the path W-1 proved |
| Venue | Kaggle GPU, wall-clock bounded | Kaggle 2 × T4, one session a seed, step-bounded | W-1: ~25–28 min a seed after install |
| Steps a seed | ~850K | **OPEN 2** | |
| Body / task | gymnasium `Humanoid-v5` | **OPEN 1** (default: Brax's MJX `humanoid`, the same Gym-Humanoid task) | |
| Random baseline | `env.action_space.sample()`, same env | uniform random actions in the same MJX env, ≥ 100 episodes | unchanged in kind |

## OPEN lines (the sitting rules; no number is invented here)

1. **Which body.** (A, default) Brax's MJX `humanoid` — the Gym Humanoid task T2.01 was
   registered and run on, now on the reproduced backend; a pass reads "a standard humanoid", as
   the old row always did. (B) his body, `humanoid_full.xml`, ported to MJX: PGS does not exist in
   MJX, RK4 costs several ×, every-geom-pair contacts run a T4 out of memory (§29, mujoco #2236) —
   a port is a NEW world (ruling 76) and its own build; no published number exists for it. (B) is
   what END-FIT row 1 needs, and is stage 3 work; (A) is what PLAN step 3/4 permits now.
2. **Steps and the published row for (A).** §29: the MJX tutorial humanoid, 20M steps, 3,072
   copies, ~6 A100-min; 13–18 min on a Colab T4 over 5 runs (mujoco PR #1465, via a summariser).
   **No final return with a seed spread was extracted** — a research line must read it from the
   tutorial/Brax before the freeze. Brax's own paper (2106.13281): PPO did not solve its (old)
   humanoid in 500M — a caution, different physics.
   **Research line, read 12-04 01:10 (JACK) — the record has NO seed spread for (A).**
   (i) MJX tutorial (`mujoco/mjx/tutorial.ipynb`, main): its own `Humanoid` class, `ppo.train`
   20M, 3,072 envs, `seed=0` only, `num_evals=5`; the notebook ships with outputs stripped — no
   number at all. (ii) Brax `notebooks/training.ipynb`: `humanoid` preset = PPO 50M, 2,048 envs,
   reward_scaling 0.1, unroll 10, `seed=1`; its saved output is the default `ant` run — no humanoid
   number. (iii) Brax paper 2106.13281 App. "Hyperparameter Sweeps", Fig. `ppo_reward_sweep_long`
   (read from `e-print` → `brax_ppo_long_reward.png`): the **top 20 configs of a sweep, not seeds**,
   old physics; humanoid starts ~270 (untrained eval), ends mostly 300–500, best ~780; caption:
   "All policies but humanoid are solvable" at 500M. A sweep's top-20 spread is not a seed spread
   and is selected upward, so it cannot stand in for one. **Consequence under OPEN 3's own rule:
   (A) cannot show 5σ < (published mean − random) from the record → NOT JUDGEABLE on (A) unless a
   source with ≥ 3 seeds is found, or the sitting re-registers the gate on a task whose spread is
   published (HumanoidStand: 795.5, std ~90 — passable on paper; ours 531.3 on 1 seed beside W-1).**
   Even on the 2021 sweep, untrained ~270 vs typical finals 300–500 leaves mean − random far below
   any 5σ the sweep's spread (~130) would set.
3. **Can the 5 σ gate fire at all on the chosen task? (learnability, computed here.)** The bar
   is in raw return units, so the published seed spread decides it. On Playground HumanoidWalk
   PPO (§29: ~470, seeds 100–720) the 3-seed std is ~250 → 5 σ ≈ 1,250 > the task's 1,000 ceiling:
   **unpassable by the record itself, whatever our build does**, so that task must not be chosen.
   HumanoidStand PPO per the paper (795.5, seeds 625.8–851.1, std ~90): 5 σ ≈ 450 < ~790 —
   passable on paper, but #171 gets ~50 on the public script (§30). For (A) the freezer must
   write the published spread and show 5 σ < (published mean − random) before freezing; if it
   cannot, the row is NOT JUDGEABLE on that task and the sitting picks another.
   **HumanoidStand on OUR path, read 12-04 02:50 (JACK) from `w1_HumanoidStand_s0.json` (Kaggle,
   1 seed, beside W-1; nothing new run):** untrained first eval (step 0) **9.63**, eval-episode std
   **0.58** — the floor the bar is measured from is ~10, and the random-episode std term of σ is
   negligible, so σ = the trained seeds' std. Evals: 37.1 @9.8M · 53.7 @29.5M · 70.8 @59.0M ·
   97.5 @68.8M · 202.5 @78.6M · **531.3 @88.47M** (eval-episode std 270 there; still climbing).
   Arithmetic: PASS needs seed std ≤ (mean − 10)/5 → at our one seed's 531, std ≤ **~104**; at the
   paper's 795.5, ≤ ~157 (paper's own spread ~90 fits). **The risk this file shows:** at 88.47M our
   seed is mid-jump (×2.6 in the last 9.8M), so a seed whose jump starts ~10M later would end near
   ~100–200 and push the 3-seed std far above 104 — the 5σ gate would then fail on jump TIMING, not
   on whether he learns. If HumanoidStand is chosen, OPEN 2's step count should be set so every
   published seed has plateaued (inferred: well past 88M; not in the record — the paper's curves
   stop at ~88M), or the bar read on the task as published (88.47M) with this risk written. One
   seed, so no spread of ours exists; this is a pilot reading, not a number to freeze on.
   **3-seed draws from the PUBLISHED seed lines, read 12-04 03:30 (JACK; nothing run).** Seven
   PPO seed lines of Fig. 9 (vertices from `figures/dm_control_reward.pdf`, §30's parse, y-fit
   residual 0), every 3-of-7 triple put through THIS row's rule (σ = max(sample std ddof 1 — as
   `t2_01_locomotion_vs_random._stats` — , random std 0.58), random mean 9.63 = ours; script
   `/data/jack-research/scratch_t201_draws/draws.py`): **@88.47M 35/35 triples PASS (worst z 6.0)**;
   @78.64M 10/35; @68.81M 1/35. So the record itself clears the gate at its own step count and
   not one eval earlier — OPEN 2 must not be set below 88.47M true steps. **Our s0 beside them:** it
   tracks the paper's two slowest seeds (97.5 vs 90.8/129.1 @68.8M; 202.5 vs 186.6/274.3 @78.6M)
   but ends below all seven (531.3 vs 625.8–851.1); **ours + any 2 published finals: 0/21 PASS.**
   Reading: if our three seeds jump as late as s0, the row FAILS at 88.47M on timing; whether to buy
   more steps (no published point past 88.47M exists) is the sitting's, with this risk written.
4. **The twin's bar.** Old text: the untrained net must not clear 5 σ. Keep, and add W-1's
   finding as a beside print only (twin's final eval).
5. **Gate on the old spec's dependencies** (`T2.00`, `T1.14`, `T0.09`): they certify the old
   torch pipeline. Whether the new registration keeps, drops or replaces them is the sitting's;
   default: replace by "Row W-1 REPRODUCES" (the build this row runs on).

## Price (inferred)

3 seeds + twin on (A) at W-1's rate: 4 sessions × ~0.5–0.75 T4-h ≈ **2–3 T4-h**, if (A)'s step
count is within 2× of W-1's 88.5M (OPEN 2). (B) is unpriced until a port exists.

## Branches (proposed)

- PASS → T2.01 PASS on "a standard humanoid, MJX + Brax PPO"; frees what the ledger says; the
  body-port (B) becomes stage 3's next row. · FAIL with twin failing → a real verdict at that
  step count; diff config against the published row; no re-run without a sitting. · twin passes
  → VOID. · OPEN 3 fails → do not launch; NOT JUDGEABLE written.
