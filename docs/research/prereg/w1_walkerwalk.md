# Row W-1 (FROZEN 12-03): the body's known-answer row, banded on Playground `WalkerWalk` Brax PPO (ruling 133)

**STATUS: FROZEN 2026-12-03 06:50 UTC by the Director's sitting (ruling 152; ruling 133 reserved this freeze to a sitting).** Frozen as drafted, with opens 1–3 as answered 12-03 01:30 below: seeds 0, 1, 2; REPRODUCES iff every seed ≥ 900; never-trains twin (seed 0, lr 0) must end **< 300** (paper's untrained first eval 29.1–33.1) else VOID; the one extension as written; HumanoidStand seed 0 beside, deciding nothing; true steps 88,473,600; pinned triple `52d4a1a7`; kernel `7725699c`. No seed had run when this line was written. No term moves after it. (Drafted 2026-11-27 15:45 by JACK; the "proposed / open until the freeze" wording below is the draft's and is closed by this line.)

## Why this row exists

PLAN, Body and movement, stage 3 (REPRODUCE): before any of his own body's walking is trusted, our GPU
build (MJX + Brax PPO on a free Kaggle GPU) must hit a published number on a small standard task.
§29 proposed HumanoidStand (paper 795.5); §30 found nobody outside the authors reproduces it on the
public script (issue #171: ~50 at 105M) — a miss there cannot tell a broken build from a hard task.
§30 / ruling 133: two independent programs agree on **WalkerWalk** PPO, so the band sits there.

## The published record (§30, sources)

- **Playground paper** ([2502.08844](https://arxiv.org/abs/2502.08844) v1, Fig. 9, vector vertices,
  rough pass `/data/jack-research/scratch_sec30_extra/panels_final.txt` l. 21 — axis frame not
  cleaned): WalkerWalk Brax PPO **mean 968.5, seed lines end 965.9 / 967.2 / 967.6 / 969.4 / 972.3**
  (5 seeds); SAC 974.0. Config: Table XII p. 37 — 60M nominal, 2,048 envs, batch 1024, unroll 30,
  32 minibatches, 16 updates/batch, γ 0.995, lr 1e-3, entropy 1e-2, reward_scaling 10, num_evals 10.
- **SLM-Lab** `docs/BENCHMARKS.md` (run 2026-03-14, `scratch_sec30B/notes.md`): a different PPO
  (1 unroll/update, clip 0.2, other nets) scores WalkerWalk **945.31** at 100M frames, training-rollout
  returns, mean of 4 sessions. Same code: HumanoidStand 114.86 — so the walker is the robust one.
- The freezer re-reads the five WalkerWalk vertices from the PDF stream with the axis fit cleaned
  (§30 did this only for HumanoidStand) and writes them here before freezing.

## THE RULE (proposed — every number open until the freeze)

- **Package:** `playground==0.2.0` (imports as `mujoco_playground`; `mujoco_playground` itself is a
  PyPI 404; 1.1.0 is Warp+torch with no Brax configs). Env `registry.load("WalkerWalk",
  config_overrides={"impl": "jax"})`; the kernel prints package VERSIONS and the IMPL used (as
  `mjx_timing.py` does). Any other impl printed → the seed is VOID.
- **Trainer:** `dm_control_suite_params.brax_ppo_config("WalkerWalk")` **unchanged**, through
  `brax.training.agents.ppo.train` + `wrapper.wrap_for_brax_training` (the public script's path,
  `learning/train_jax_ppo.py`). **True step count logged** (§30: from v0.1.0 the config carries
  `num_resets_per_eval=10`, which makes Brax round "60M" up to ~88.5M on HumanoidStand; whether
  WalkerWalk's 0.2.0 entry has it is NOT checked — the kernel prints it). The
  kernel prints the composed config; any key differing from 0.2.0's file other than those listed
  under "Differs" → VOID.
- **Seeds:** 0, 1, 2. **One extension, decided now:** if exactly one seed lands below 900 and the
  other two at or above it, seeds 3 and 4 run and the row reads on all five (still "every seed").
  No other extension; nothing runs after that whatever it reads.
- **Score:** the trainer's own final eval reward (Brax `eval/episode_reward`, deterministic policy,
  the config's eval episodes) at the end of training — the quantity the paper's Fig. 9 plots.
  Printed beside, not read: every eval point with its true step count, wall-seconds, GPU kind.
- **Band:** **REPRODUCES iff every seed ≥ 900** (§30 proposal; paper's lowest seed 965.9, SLM-Lab's
  mean 945.3; 900 leaves ~65 under the paper's spread for a T4/P100 and a different trainer path).
  Anything else **MISSES**, with each seed's number. A seed that crashes or is cut by a Kaggle limit is
  LOST, entered as such, never re-bought; a row with a LOST seed is NOT JUDGED.
- **Control (must fail):** the never-trains twin — same config, seed 0, `learning_rate = 0`. MUST end
  **< 300** (an untrained walker in the DMC walk task scores tens-to-low-hundreds — the freezer checks
  this against the paper's first eval point and sets the number from it before freezing), else the
  row is VOID (the score would not need learning).
- **Beside, unbanded, deciding nothing:** HumanoidStand, same package/impl/trainer, config unchanged,
  seed 0, true step count logged. §30's prediction written now: **< 100 at the end** (#171's path). A
  ~800 would be news for §30, not a pass of anything.
- **Venue:** Kaggle GPU (T4 asked; the GPU given is printed), one session a seed. Cost **(inf)**:
  ≈ 30–45 T4-min a seed at 60–88M steps (A100 ~92k sps on the humanoid ÷ ~2.5). J28's cell 1 replaces
  this guess with a measured steps/s before freezing; if a seed would exceed one session's limit, the
  freezer adds a carry or cuts nothing — the band is never read at a shorter run.

## Differs from the published recipe (every one listed)

| Setting | Published (paper) | This row | Why |
|---|---|---|---|
| Trainer script | `brax/training/learner.py` (maintainer, #171) | `ppo.train` + Playground wrapper (`train_jax_ppo.py`'s path) | the public path; `learner.py` not read (§30 "not verified") |
| Hardware | A100 | Kaggle T4/P100 | free compute only |
| Seeds | 5 | 3 (+2 on the one extension) | budget; band is "every seed", so fewer seeds is a weaker, not looser, claim |
| Package | paper-era repo | `playground==0.2.0`, `impl=jax` | last JAX/Brax release |
| Score source | Fig. 9 eval curve | same quantity, our run's own final eval | — |

## What a result means

- REPRODUCES → our MJX+PPO GPU path is trusted for stage 3's body work at this scale; the humanoid
  beside it says whether the public path learns HumanoidStand at all.
- MISSES with the twin < 300 → our build or venue is wrong (WalkerWalk is the task two programs hit);
  find why before any body run is trusted. It is a FAIL to fix, not to file.
- VOID → the apparatus is wrong; fix and re-run under a re-registration that says why.

## Opens 1–3 answered (JACK, 2026-12-03 01:30 UTC — box/text only, nothing run, no number above moved)

1. **Cost: measured.** J33 (2) ran the cell on Kaggle at the pinned triple (`jack-ladder-1796243409`,
   jax 0.9.2 / brax 0.14.2 / playground 0.2.0, preamble pinned `52d4a1a7`): HumanoidStand at 2,048
   copies **25,531 env steps/s on Kaggle's 2 × T4** (jax sees both; Brax pmaps over them), compile
   872 s, peak 1,013 MB (§29 "ours"). **True steps for this row: 88,473,600** — read from the 0.2.0
   wheel: `brax_ppo_config("WalkerWalk")` = the base config unchanged (60M nominal, `num_resets_per_eval=10`,
   no per-env override; only AcrobotSwingup/Swimmer/WalkerRun/BallInCup/FingerSpin/PendulumSwingUp
   have one), and brax 0.14.2 `ppo/train.py` l. 367–380 rounds to ceil(60M / (9 × 983,040 × 10)) = 1
   step an epoch → 9 × 9,830,400. At the humanoid's rate: 3,465 s + 872 s compile ≈ **73 T4-min a
   session** (an upper bound by inference only: the walker has fewer bodies; its own rate is unmeasured,
   and the kernel prints it). Whole row = 3 seeds + lr-0 twin + HumanoidStand beside = 5 sessions ≈
   **6.1 T4-h**; with the one extension (2 seeds) ≈ 8.5 T4-h. One session is far under Kaggle's 12 h
   limit, so no carry is needed. W48's spare reads ≈ 10.2 Kaggle-h, gone Sat 12-05 00:00.
2. **Vertices re-read with the axis fit (and the first eval point).** The §30 parser's own grid-line ×
   tick-label linear fit (`/data/jack-research/scratch_sec30_extra/allpanels.py` on
   `scratch_sec30A/parsed.json`, steps panel), now reading each path's FIRST and LAST vertex (script
   `/data/jack-research/scratch_sec30_extra/firstlast.py`): y ticks 0…1000 on 6 grid lines; PPO, 10 points a seed
   (= `num_evals` 10): **final 965.9 / 967.2 / 967.6 / 969.4 / 972.3, mean line 968.5** — identical to
   the rough pass; **first eval (step 0, untrained policy) 29.1 / 30.1 / 30.7 / 31.7 / 33.1, mean 30.9.**
   (The 2-vertex paths at 0/1000 are the frame, not seeds.) So the untrained walker scores ~31; the
   proposed twin line **< 300** sits ~9.7× above it, and the band's 900 sits 66 under the lowest seed.
   Setting the twin's number is the freezer's; this is the reading it asked for.
3. **Wrapper keys: none missing.** brax 0.14.2 `_maybe_wrap_env` (l. 79–114) calls `wrap_env_fn(env,
   episode_length=, action_repeat=, randomization_fn=)` only; 0.2.0's `wrap_for_brax_training(env,
   episode_length=1000, action_repeat=1, randomization_fn=None, full_reset=False)` accepts exactly
   those (full_reset stays at its default on the public path). WalkerWalk's config carries
   `episode_length` (1000, from `walker.default_config`) and `action_repeat` 1; no `network_factory`, so
   Brax's default networks apply (`mjx_timing.py`'s unpacking handles both). **0.2.0's walker defaults
   to `impl="warp"`** (`walker.py` l. 45) — the rule's `config_overrides={"impl": "jax"}` is load-bearing
   and the IMPL print must read jax, exactly as the rule says.

Nothing else is open for a freeze; the sitting's choices are the twin's number and whether W48's spare
seats this row before Saturday.

## Open before freezing (the sitting) — as written 11-27; all three answered above

1. J28 cell 1's measured steps/s and GPU kind (sizes the seed cost; is JAX on that GPU at all).
2. Clean re-read of the five WalkerWalk vertices and the first eval point (sets the twin's line).
3. Whether `wrap_for_brax_training` on WalkerWalk needs any key the config lacks (check on 0.2.0).
