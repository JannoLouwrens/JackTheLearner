"""D1.0 — Control-path bakeoff: who does motor control (D1's four permitted arms).

PROVENANCE. D1 ("does the 57M trunk stay in the control path?") sat OPEN for
twenty days blocking 35+ specs, was armed 2026-08-24 under SYSTEM.md rule 3 as
amended, and its default FIRED 2026-09-01: the PLASTIC-ONLY decree stands
verbatim, option A (freeze the trunk) is STRUCK as unconstitutional, and the
four permitted arms go to this registered bakeoff (DECISIONS_RESOLVED.md D1).
The registry entry is the authority. docs/research/D1_CONTROL_ARCHITECTURE.md
designed a six-arm bakeoff BEFORE the strike — its A0 (SB3 reference), A4
(frozen pretrained trunk) and A5 (frozen trunk + flow expert) are NOT arms
here; what survives of it is the repairs table (R1–R6), the controller shapes
(2006.05990), and the harness-vs-architecture reading recorded below.

THE FOUR ARMS, mapped to code. Every arm trains under the ONE PPO loop this
repo owns (`TrainingPipeline.collect_rollout_vec` + `rl_update` — T0.14/T0.16
guard its mode discipline), with identical N_ENVS, rollout length, minibatch,
epochs, learning rate and log_std init. Matched env-steps AND matched
optimiser-steps therefore hold BY CONSTRUCTION (T2.02's Rank-2 scar: matched
env-steps alone hid a 16x optimiser-step gap), and both counts are recorded
per arm (repair R5). Injection surface: `tp.model` is swapped and
`tp.project_obs` overridden to identity, so each arm owns its FULL input path
from the normalised raw 348-d observation; no arm shares parameters with
another.

  C  (`c_e2e`)   — end-to-end: stock TrainingPipeline, the 57M trunk trained
                   by PPO exactly as T2.01 v5 ran it, at MORE steps than v5's
                   704,512/seed. Reclassified UNTESTED, not refuted (the v5
                   plateau was measured pre-T0.25 on a broken estimator's
                   history; v5 itself reached 2.67 sigma post-fix).
  B  (`b_split`) — split value/policy: policy = own 348->256 projection stem +
                   UnifiedBrain trunk + action head (PPO pg gradient); value =
                   a SEPARATE MLP critic 348->256->256->1 reading the raw
                   normalised observation. Zero shared parameters, so value
                   gradient cannot touch the policy trunk (T2.00 measured the
                   vf/pg interference this isolates).
  A' (`aprime`)  — a small dedicated control head that LEARNS: policy MLP
                   512->128->128->17 and value MLP 512->256->256->1 read the
                   trunk's `cls_features` through a STOP-GRADIENT (detach), so
                   PPO trains only the head + log_std; the trunk (own stem +
                   UnifiedBrain) stays PLASTIC under its other objective — a
                   next-observation prediction head trained on the same
                   rollouts by a separate optimiser, 1 epoch per PPO
                   iteration. The doc's A4 pretrained this trunk on mocap;
                   that lane is FORECLOSED here (the mocap loader's URLs 404
                   and it fabricates sinusoids — GOAL.md context, 2026-08-09),
                   so the trunk's "other objective" is the cheapest one that
                   exists in-kernel: predict o_{t+1} from o_t on lived data.
  D  (`d_mlp`)   — transformer out of the control path: SeparateActorCritic,
                   policy 348->128->128->17 (tanh, last layer init 100x
                   small), value 348->256->256->1 (tanh), per Andrychowicz
                   2006.05990. No trunk anywhere in the motor path.

THE ADOPTED GATE (Review FULL 2026-09-06; queue rows `d10-learning-gate-uses-
two-different-denominators` and `d10-learning-gate-sits-at-the-untrained-twin-
level`, both DISPOSITIONED that day; executed by the builder the same day,
BEFORE any attempt-2 dispatch). Attempt 1's recorded VOID stands untouched —
this governs future runs only (T2.02 precedent). Three conjuncts, all
required, strictly harder than the gate that produced the VOID:

  G1 — LEARNING vs the arm's OWN untrained twin, PAIRED by seed:
       d_i = trained_i - untrained_i over the shared seeds, gated on
       mean(d)/(sd(d)/sqrt(n)) >= MIN_LEARN_SIGMA (3.0, unmoved). Attempt 1's
       twins read 2.94-2.96 sigma against random — the old vs-random
       statistic credited every arm with its architecture's bias, and a
       paired statistic has ONE denominator by construction, which dissolves
       the denominators row. `sigma_vs_random` stays recorded for continuity
       but no longer gates.
  G2 — CONSISTENCY as its own named conjunct: sd(seed means)/|mean| <=
       CONSISTENCY_MAX (0.50). An arm failing it reads INCONSISTENT, never
       "did not learn". Can only ever shrink the pass set (attempt 1's c_e2e
       read 0.29 and would have held).
  G3 — EXTERNAL REFERENCE: T2.02's verbatim SB3 PPO MLP recipe (measured
       530.7 on this venue) trains to STEP_TARGET in its OWN kernel, FIRST.
       Below SB3_REFERENCE_FLOOR (450) the run is VOID as a HARNESS fault, no
       learning verdict on any arm, and the three arm kernels are never
       submitted (D1_CONTROL_ARCHITECTURE.md section 7's sequencing — a
       harness that cannot produce learning under standard practice does not
       get to spend 15 h judging arms).

The Review's own sentence, carried so it cannot be re-litigated after the
run: G1 makes the gate hardest for `c_e2e`, the arm the project would most
like to see pass; if attempt 2 returns FAIL where the old gate would have
given PASS, that is the gate working.

THE SUCCESSOR GATE — step (2) of the two-step stamp owed on
`d10-successor-rerun-under-adopted-gate` (DISPOSITIONED 2026-09-08, DUE
2026-09-14). Step (1), the twin-spread probe, landed 2026-09-12 and selected
the pre-registered SPREAD_IS_ZERO branch. Committed here in a commit that is
NOT a dispatch commit, per the row's condition 4. Both recorded VOIDs stand
(T2.02 precedent); the sigma bar does not move; the random policy stays in the
run as a reported floor and is no longer a denominator anywhere.

  WHAT ATTEMPT 2 ACTUALLY DIED ON, from its own ledger row. G1 — the adopted
  paired gate — CLEARED ALL FOUR ARMS: paired-t 20.41 (aprime), 6.00
  (b_split), 9.25 (c_e2e), 16.96 (d_mlp) against the 3.0 bar. The VOID came
  from the CONTROL, which still scored untrained twins against the RANDOM
  policy: aprime 3.95 and d_mlp 3.91 sigma, where the identical twin means
  had read 2.94-2.96 in attempt 1 because random's spread moved 30.27 ->
  22.12. So the last random denominator in the gate was in the control, and
  that is the surface repaired here.

  G0 (NEW, RIG) — the run's own 3-seed untrained means must agree with the
       frozen TWIN_PRIOR table within TWIN_DRIFT_SIGMA standard errors, or no
       arm is scored. This guard exists because this gate newly depends on
       constants measured by a different file on a different day: a silent
       drift between the probe's code and this one would mis-score every arm
       with nothing to announce it.
  G1b (NEW, CLAIM) — the RAW paired gain mean(trained_i - untrained_i) must
       clear LEARN_MARGIN, in return units. This is the disposition's
       pre-registered raw-margin fallback, and the CHANGE OF UNITS is the
       thing it asked be written down rather than buried: the operative
       comparison for G1b is return points, not sigma.
  CONTROL (CHANGED) — an untrained twin must miss the margin a trained arm has
       to clear, measured as excess over its own frozen prior. The old
       statistic (`untrained_*_sigma`, vs random) is still computed and
       recorded and gates nothing.

  HOW LEARN_MARGIN WAS DERIVED, and the one thing it may not be derived from.
  The row forbids deriving it from attempt 2's trained means — fitting a bar
  to the numbers it will judge. It is instead a closed formula over one
  pre-registered constant (MIN_LEARN_SIGMA 3.0), the registered seed count
  (3), and the probe's measured twin spreads:
      LEARN_MARGIN = MIN_LEARN_SIGMA x max_arm( twin_std x sqrt(2/n) ) = 175.74
  The null it excludes is "training moved the weights and learnt nothing
  useful", under which the trained score is a fresh draw from the
  architecture's own untrained prior, so mean(d) has sd = std sqrt(2/n). The
  max over arms is FORCED by the probe's own finding — the twin spreads are
  heterogeneous by 35.5x (2.02 for d_mlp to 71.75 for c_e2e), so a per-arm
  denominator is not a common ruler, and a single raw bar has to dominate the
  null noise of the noisiest architecture or it admits init luck for that arm.
  The constant is COMPUTED from the table in code, not typed, so it cannot be
  hand-tuned without visibly editing measured numbers.

  WHY A CONJUNCTION AND NOT A REPLACEMENT — and this is where the execution
  DEPARTS FROM THE DISPOSITION'S WORDING, with the reason, as SYSTEM.md
  requires. The disposition's two branches were written about the formula
  `(arm - twin_mean)/twin_std`, and the row's step-(2) note concluded that
  MIN_LEARN_SIGMA is therefore "no longer the operative comparison for G1".
  The ledger refutes that premise: the gate actually implemented on 2026-09-06
  is PAIRED — d_i = trained_i - untrained_i at the SAME init seed, over
  sd(d)/sqrt(n) — which is not the disposition's formula and is strictly
  better than it, because pairing cancels the architectural prior per seed
  instead of subtracting its across-seed mean. Deleting a paired statistic in
  favour of an unpaired one would be a weakening, which law 4 forbids in that
  direction. So the raw margin is ADDED as a conjunct: the disposition's
  branch is executed literally, and the better statistic survives. The two
  have DISJOINT failure modes, which is the substantive reason to keep both —
  paired-t is immune to a heavy-tailed prior (the same init seed appears on
  both sides) but can be inflated by a coincidentally tiny sd(d) at n=3;
  the raw margin is immune to that collapse but blind to per-seed pairing.
  An arm now has to clear both. The refutation of the disposition's premise is
  routed as its own queue row, not settled here.

  ORDERING IS LOAD-BEARING AND IT IS ARITHMETIC. The control runs BEFORE G0.
  Both read the same quantity at different bars, and G0's per-arm tolerance
  1.732*std_a is ALWAYS tighter than LEARN_MARGIN = 2.449*max_std, so ordered
  the other way round the control is unreachable FOR EVERY ARM — a gate that
  can never fire, which is what law 2 forbids. It was written that way first
  and the fixtures caught it; the inequality is recorded here so nobody
  re-orders these two branches for tidiness.

  WHAT IT WOULD HAVE DONE TO ATTEMPT 2, replayed through `_check` against the
  recorded row and disclosed in full, because the bar was derived with those
  numbers already in hand and the only honest protection is a formula with no
  free parameter plus disclosure of everything it touches.
    - G0 holds on every arm (largest |drift| 1.31 against a 7.86 tolerance),
      so the probe's K=32 priors do describe this code.
    - The control correctly fails to clear: excesses +1.31, -0.13, -28.79,
      -22.58 against the 175.74 bar.
    - Both learning conjuncts hold for all four arms. Raw paired gains
      aprime 308.00, d_mlp 217.47, b_split 201.33, c_e2e 193.17 — all clear
      175.74, the closest by 10%; paired-t 20.41 / 16.96 / 6.00 / 9.25.
    - AND THE RUN THEN LANDS ON `VOID (SPLIT-PENDING)`. aprime leads d_mlp by
      3.37 sigma on eval mean (506.4 vs 415.0), but d_mlp's final-third
      TRAINING reward is HIGHER (5.411 vs 5.303, gap -0.108) with a positive
      slope, so the owner's convergence check fires: no winner while the
      runner-up is still closing. This is a pre-registered rule about the
      EXPERIMENT — the budget is too short to separate these two arms — and
      not about a denominator. Read it as the first attempt-2 verdict that is
      about the arms at all, and as the load-bearing input to whether attempt
      3 is worth ~17 GPU-hours AT THE SAME STEP_TARGET: on this evidence a
      re-run at 750,000 steps is more likely to return SPLIT-PENDING than a
      winner. That is a dispatch question for the Review and it is written
      onto the row; it is NOT a licence to move STEP_TARGET, and nothing here
      moves it. Attempt 2's recorded VOID is undisturbed by any of this.

  KNOWN LIMITATION, recorded rather than smoothed. A 200k-sample bootstrap of
  the null directly from the probe's 32 observed returns puts c_e2e's 99.865th
  percentile of mean(d) at 185.80, ~6% ABOVE the parametric 175.74 — c_e2e's
  prior is genuinely heavy-tailed (one draw at 411.3 against a mean of 179.4),
  so for that one arm the gate's false-positive rate is slightly above
  nominal. The bar is left parametric deliberately: an empirical 99.865th
  percentile from 32 draws is set by a single extreme observation and is not
  reproducible, while the formula is. The exposure is bounded by the
  conjunction — c_e2e's paired-t reads 9.25, and the pairing that statistic
  uses is exactly what the heavy tail cannot reach.

PRE-REGISTERED DECISION RULE (the registry's, spelled out; verdicts name
their branch WITH the comparison — the BA.03 lesson):
  VOID   — the frozen TWIN_PRIOR table does not describe this code (G0, a rig
           fault: re-measure the priors, do not widen the tolerance); OR any
           arm's step count < MIN_STEP_MATCH x STEP_TARGET (comparison not at
           matched experience; raise the cap, do not compare); OR any arm
           misses EITHER learning conjunct against its own untrained twin —
           paired-t < MIN_LEARN_SIGMA (G1) or raw paired gain < LEARN_MARGIN
           (G1b) — two non-learners cannot arbitrate (T2.02's precedent; the
           verdict records WHICH arms learned and on WHICH conjunct, per
           falsified_by); OR any UNTRAINED twin clears LEARN_MARGIN over its
           own frozen prior (the gate would be measuring architecture bias,
           not learning — T2.02's untrained MLP hit 2.74 sigma, hence twins
           per arm, not just random). Updated 2026-09-12 by the successor
           gate: the two vs-random comparisons this rule used to name are
           gone, recorded-only.
  FAIL   — no arm beats the runner-up by >= WIN_MARGIN_SIGMA x pooled seed
           spread: a TIE, resolved to the cheapest arm by PPO-trainable
           parameters. A real result: the control-path choice does not matter
           at this scale.
  VOID (SPLIT-PENDING) — a margin exists but the runner-up's final-third
           curve slope is positive AND its extrapolated crossover with the
           winner's final-third mean lands inside CROSSOVER_MULT x
           STEP_TARGET. The owner's convergence check: no winner while the
           runner-up is still closing.
  PASS   — one arm wins by the margin and survives the convergence check.
           If that arm is D, the verdict RECORDS the pre-registered cost (a D
           win forecloses DP.02 — private control representations, the "two
           brains wearing one wrapper" signature) and the adoption routes
           through the Review, per the registry's kills field.

KNOWN RISK, pre-registered rather than discovered: UB.10 measured RECIPE
SENSITIVITY — no single uniform recipe trained all six of its matched arms.
This bakeoff deliberately runs all four arms under the trunk-tuned recipe
(that IS the matched condition), so an MLP-arm gate miss is possible. Context
for reading it: T2.02's SB3 MLP scored 530 / 7.11 sigma under SB3's own
recipe, so a D gate-miss here is evidence about the shared recipe, not about
MLPs — the VOID verdict must say so and the repair is a recipe question for
the Review, not a silent re-roll.

GATES FROZEN 2026-09-01 — PILOT RECORD (kernel jack-ladder-1788225926,
Kaggle P100, wall 27.1 min, 0.50 h charged to 2026-W35, artifact
/data/d10_pilot.json, dispatched at eda570d). The per-condition rule of
2026-08-31 is satisfied: all four arms appear in the record, no arm assumed
covered by a sibling.

  arm       steps/s   h/seed@750k  wiring (asserted live on the P100)
  aprime     176.55      1.18      trunk UNCHANGED by PPO, CHANGED by aux;
                                   head updated (ppo 281,763 / aux 57.5M)
  b_split    105.09      1.98      trunk AND critic updated (ppo 57.8M)
  c_e2e      104.94      1.99      trunk updated (ppo 57.4M)
  d_mlp     1390.37      0.15      pol AND val updated (ppo 530,339)
  All losses finite on every arm.

STEP_TARGET stays 750,000 (legal floor 704,513). MINUTES_CAP frozen at
1.26x-1.67x measured raw: aprime 90, b_split 150, c_e2e 150, d_mlp 15
minutes per arm-seed.

THE PRE-REGISTERED ESCALATION BRANCH FIRED — no <=2-submission split fits
at ANY legal STEP_TARGET. The arithmetic, from measured throughput: total
compute 15.9 h across 4 arms x 3 seeds; the best possible 2-way split by
max side is {aprime,b_split}/{c_e2e,d_mlp} = 9.49 h / 6.41 h at 750k, and
8.91 h even at the 704,513 floor — both ABOVE the 8.89 h child timeout
(timeout_s=32000), with zero margin, before caps or kernel overhead. Per
the clause this section pre-registered, the registry's "one Kaggle
submission per arm-pair at most" line MOVES LOUDLY, here and in the
registry note: `_KERNEL_SPLIT` is THREE kernels — ("aprime","d_mlp") at
5.25 h, ("b_split",) at 7.5 h, ("c_e2e",) at 7.5 h by caps — every kernel
>= 1.39 h under the child timeout, worst-case charge 20.25 h against ~28 h
free in the live GPU week. This widens a logistics budget in the open; no
gate moved: STEP_TARGET, both sigma bars, MIN_STEP_MATCH and every control
are exactly as registered.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from ..gpu import build_job, submit
from ..protocol import Ledger, Status, run_spec
from ..registry import BY_ID

IMPL_DEPS = ["TrainingPipeline.py", "UnifiedBrain.py", "experiments/dispatch_guard.py",
             "experiments/protocol.py"]

# ---------------------------------------------------------------- constants --
SEEDS = [0, 1, 2]
ARMS = ["aprime", "b_split", "c_e2e", "d_mlp"]     # canonical order everywhere

N_ENVS = 32                 # T2.01 v4/v5's measured-throughput configuration
ROLLOUT_STEPS = 128         # -> 4096-sample PPO batches, minibatch 512, 5 epochs
EVAL_EPISODES = 5
RANDOM_EPISODES = 10
EVAL_SEED_BASE = 9000       # repair R6: identical eval env seeds across arms,
                            # twins and the random null — paired evaluation.

MIN_LEARN_SIGMA = 3.0       # learning gate bar — UNMOVED by the 2026-09-06
                            # adopted gate; what changed is the statistic it
                            # gates (G1: paired vs the arm's OWN untrained
                            # twin, no longer vs random).
WIN_MARGIN_SIGMA = 1.5      # winner over runner-up, pooled seed spread
MIN_STEP_MATCH = 0.9        # any arm below this fraction of STEP_TARGET -> VOID
CROSSOVER_MULT = 3.0        # convergence check horizon, x STEP_TARGET

# THE ADOPTED GATE (Review FULL 2026-09-06, `d10-learning-gate-sits-at-the-
# untrained-twin-level` + `d10-learning-gate-uses-two-different-denominators`,
# executed by the builder 2026-09-06). Three conjuncts, all required; the
# recorded attempt-1 VOID stands untouched (T2.02 precedent).
CONSISTENCY_MAX = 0.50      # G2: sd(arm seed means)/|mean| above this reads
                            # INCONSISTENT, a distinct verdict from "did not
                            # learn". Can only ever shrink the pass set.
SB3_REFERENCE_FLOOR = 450.0  # G3: the verbatim external reference (T2.02's
                            # SB3 PPO MLP, measured 530.2 +- 59.0 on this
                            # venue; 450 is ~1.4 sigma below) must clear this
                            # or the run is VOID as a HARNESS fault and no
                            # learning verdict is recorded on any arm.
SB3_REF_MINUTES_CAP = 45    # per seed, T2.02's own cap (probe needed ~27 min
                            # per seed for 704k steps on the kernel CPU).

# ---- THE SUCCESSOR GATE: step (2) of the stamp owed on the queue row
# ---- `d10-successor-rerun-under-adopted-gate` (DUE 2026-09-14). See the
# ---- docstring section of the same name for the derivation and for the one
# ---- place this execution DEPARTS from the disposition's wording.
#
# Frozen untrained-twin priors, measured by experiments/tests/
# d10_twin_spread_probe.py (artifact /data/d10_twin_spread.json, 2026-09-12,
# K=32 distinct init seeds per architecture, EVAL_EPISODES=5 at
# EVAL_SEED_BASE=9000 — the same deterministic eval this spec uses, forward
# passes only, nothing trained, 1838 s CPU). The probe's branch criterion was
# committed BLIND in 8624fa0 and selected SPREAD_IS_ZERO (min cv 0.0102 vs
# CV_MIN 0.05), so the denominator may not be a per-arm twin sigma and the
# gate takes the pre-registered RAW-MARGIN form in return units.
TWIN_PRIOR = {                    # arm: (mean, std) of the untrained prior
    "aprime":  (197.09,  4.5354),
    "b_split": (171.49, 42.2260),
    "c_e2e":   (179.41, 71.7471),
    "d_mlp":   (197.70,  2.0235),
}
TWIN_PRIOR_K = 32           # init seeds behind each row above
TWIN_DRIFT_SIGMA = 3.0      # RIG gate: the run's OWN 3-seed untrained means
                            # must agree with the table above to this many
                            # standard errors, or the frozen priors do not
                            # describe this code and NO arm is scored.


def _null_se(std: float, n: int = len(SEEDS)) -> float:
    """Standard error of mean(d) under the NO-LEARNING null.

    The null is not "training moved no weights" (which gives d == 0 exactly,
    since a twin shares its arm's init seed and eval seeds): it is "training
    moved the weights and learnt nothing useful", under which the trained
    score is a fresh draw from the architecture's own untrained prior. Then
    d_i = X_i - Y_i with X, Y independent draws from that prior, so
    var(d_i) = 2 std^2 and sd(mean over n seeds) = std sqrt(2/n).
    """
    return std * (2.0 / n) ** 0.5


# DERIVED, NOT CHOSEN — every term is pre-registered or measured, and the
# constant is computed here rather than typed so it cannot be hand-tuned
# without visibly editing a measured table:
#   MIN_LEARN_SIGMA   3.0, unmoved since the gate was first written (law 4)
#   len(SEEDS)        3, the registered seed count
#   max over arms     forced: the probe found the twin spreads HETEROGENEOUS
#                     by 35.5x, so a per-arm denominator is not a common
#                     ruler and four arms scored in four units is not a
#                     bakeoff. A single raw bar must dominate the null noise
#                     of the NOISIEST architecture in the field or it admits
#                     init luck for that arm.
#   TWIN_PRIOR stds   the probe's, from K=32 untrained evaluations per arm
# NOTHING from attempt 2's trained means enters this number — the row's own
# prohibition, because fitting a bar to the numbers it will judge is the move
# every rule here forbids.
LEARN_MARGIN = round(MIN_LEARN_SIGMA
                     * max(_null_se(s) for _, s in TWIN_PRIOR.values()), 2)

# FROZEN 2026-09-01 from the PILOT RECORD in the docstring (kernel
# jack-ladder-1788225926, measured per-arm steps/s on the real P100).
# STEP_TARGET must stay strictly above T2.01 v5's 704,512 env-steps/seed
# (arm C's "more steps" clause).
STEP_TARGET = 750_000
MINUTES_CAP = {"aprime": 195, "b_split": 325, "c_e2e": 325, "d_mlp": 15}
                            # RE-DERIVED 2026-11-15 from attempt 9's T4 units
                            # (was 90/150/150/15, frozen from the 2026-09-01
                            # P100 pilot). Kaggle now assigns Tesla T4 (all 9
                            # Kaggle units of att 9 record it); at the P100
                            # caps the three trunk arms stopped at 60/60/61%
                            # of STEP_TARGET and _check VOIDed the run, saying
                            # "Raise that arm's MINUTES_CAP". Slowest measured
                            # T4 seed: aprime 450,560 steps / 90 min -> 150
                            # min to 750k; b_split 450,560 / 150 -> 250;
                            # c_e2e 458,752 / 150 -> 245. Caps = that x 1.3
                            # (the pilot froze 1.26-1.67x). d_mlp reached
                            # 753,664 in <= 11.5 min on T4: 15 holds (1.3x).
                            # _train_arm stops at STEP_TARGET, so a cap only
                            # bounds a slow GPU; it moves no gate.
                            # STEP_TARGET, MIN_STEP_MATCH, both sigma bars and
                            # every control are unchanged.
_KERNEL_SPLIT = (("aprime", "d_mlp"), ("b_split",), ("c_e2e",))
                            # HISTORICAL since 2026-11-12: attempt 2's
                            # grouping. Submission is now one job per
                            # (arm, seed) — see _job_units(). Kept because
                            # _submit_full still refuses if it is None.
                            # THREE kernels — the pre-registered escalation
                            # branch fired (no <=2-submission split fits at
                            # any legal STEP_TARGET; arithmetic in the
                            # docstring). Caps per kernel: 5.25/7.5/7.5 h,
                            # all >=1.39 h under timeout_s=32000.

PILOT_MINUTES_PER_ARM = 6   # timed throughput window, after the wiring checks

_GATES_FROZEN = True        # frozen 2026-09-01; PILOT RECORD in docstring
_PILOT_OWED = (
    "The pilot freezes STEP_TARGET, MINUTES_CAP and _KERNEL_SPLIT from "
    "measured per-arm env-steps/s on the real Kaggle GPU, and asserts each "
    "arm's gradient-isolation wiring (A' trunk untouched by PPO, changed by "
    "its aux objective; B critic/trunk both live; C trunk live; D both MLPs "
    "live). It can succeed because every arm composes components already "
    "measured to train on this hardware: the identical trunk+loop ran T2.01 "
    "v4/v5 at ~106-128 env-steps/s on the P100, and the MLP shapes are "
    "2006.05990's, trained by the same loop."
)
_PILOT_ARTIFACT = "/data/d10_pilot.json"


# =============================================================================
# KERNEL SIDE — everything below `_lazy_torch` runs on the GPU VM (build_job
# clones this repo, so the kernel is 3 lines invoking this module) and also
# locally for the smoke lane. Heavy imports stay inside functions so that
# registry scans importing this module never pay for torch.
# =============================================================================

def _lazy_torch():
    import numpy as np
    import torch
    import torch.nn as nn
    return np, torch, nn


def _identity_project(obs):
    """Replaces `tp.project_obs` for arms that own their input path: the model
    receives the normalised RAW 348-d observation in rollout, update and
    deterministic evaluation alike (all three call sites route through
    `project_obs`, which is the whole reason this injection point is safe)."""
    return obs


def _mlp(sizes, act, small_last=False):
    _, torch, nn = _lazy_torch()
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        if small_last and i == len(sizes) - 2:
            # Last policy layer init 100x small (2006.05990): the policy starts
            # near zero-mean so early exploration is log_std's job, not the
            # initialisation lottery's.
            with torch.no_grad():
                lin.weight.mul_(0.01)
                lin.bias.mul_(0.0)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def _build_arm_modules(name, action_dim=17, mujoco_dim=348, d_model=512):
    """The per-arm nn.Module that becomes `tp.model`. Returns (module, aux)
    where aux is the A' auxiliary-objective closure or None.

    Every module's forward takes the normalised raw observation (B, 348) and
    returns the dict contract `collect_rollout_vec`/`rl_update`/`policy_mean`
    consume: 'actions' (B, 1, action_dim) and 'value' (B, 1).
    """
    np, torch, nn = _lazy_torch()
    from UnifiedBrain import UnifiedBrain, UnifiedBrainConfig

    def make_trunk():
        return UnifiedBrain(UnifiedBrainConfig(
            d_model=d_model, n_layers=8, obs_dim=256, action_dim=action_dim,
            enable_world_model=False, llm_enabled=False,
            vision_enabled=False, audio_enabled=False))

    def make_stem():
        # Mirrors TrainingPipeline.obs_proj (348 -> 256) so B and A' feed the
        # trunk exactly what arm C's trunk receives — arms differ ONLY in
        # control-path placement, never in the trunk's input contract.
        return nn.Sequential(
            nn.Linear(mujoco_dim, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 256), nn.LayerNorm(256))

    if name == "d_mlp":
        class SeparateActorCritic(nn.Module):
            def __init__(self):
                super().__init__()
                self.pol = _mlp([mujoco_dim, 128, 128, action_dim], nn.Tanh,
                                small_last=True)
                self.val = _mlp([mujoco_dim, 256, 256, 1], nn.Tanh)

            def forward(self, x):
                return {"actions": self.pol(x).unsqueeze(1),
                        "value": self.val(x)}
        return SeparateActorCritic(), None

    if name == "b_split":
        class SplitTrunk(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = make_stem()
                self.trunk = make_trunk()
                self.critic = _mlp([mujoco_dim, 256, 256, 1], nn.Tanh)

            def forward(self, x):
                out = self.trunk(self.stem(x))
                # Policy path: stem+trunk+action head. Value path: the MLP
                # critic on the raw observation. ZERO shared parameters, so
                # the vf gradient structurally cannot reach the policy trunk.
                return {"actions": out["actions"], "value": self.critic(x)}
        return SplitTrunk(), None

    if name == "aprime":
        class PlasticTrunkHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = make_stem()
                self.trunk = make_trunk()
                self.pred = nn.Linear(d_model, mujoco_dim)   # o_{t+1} head
                self.pol = _mlp([d_model, 128, 128, action_dim], nn.Tanh,
                                small_last=True)
                self.val = _mlp([d_model, 256, 256, 1], nn.Tanh)

            def features(self, x):
                return self.trunk(self.stem(x))["cls_features"]

            def forward(self, x):
                z = self.features(x).detach()   # STOP-GRADIENT: PPO ends here
                return {"actions": self.pol(z).unsqueeze(1),
                        "value": self.val(z)}

            def control_params(self):
                return list(self.pol.parameters()) + list(self.val.parameters())

            def trunk_params(self):
                return (list(self.stem.parameters())
                        + list(self.trunk.parameters())
                        + list(self.pred.parameters()))
        return PlasticTrunkHead(), "aux"

    raise ValueError(name)


def _make_arm(name, config_cls=None):
    """A TrainingPipeline configured as one arm. Returns (tp, aux_step, meta).

    aux_step(rollout) is a no-op for C/B/D; for A' it runs one epoch of the
    trunk's next-observation objective on the rollout just consumed by PPO.
    """
    np, torch, nn = _lazy_torch()
    from TrainingPipeline import TrainingPipeline, PipelineConfig, EWC

    tp = TrainingPipeline(PipelineConfig())
    lr = tp.config.learning_rate
    aux_opt = None
    aux_steps = [0]

    if name == "c_e2e":
        tp.make_optimizer(phase=3)
    else:
        module, aux = _build_arm_modules(name)
        del tp.model                     # the stock 57M trunk is not this arm
        tp.model = module.to(tp.device)
        tp.ewc = EWC(tp.model, tp.config.ewc_lambda)   # penalty stays 0; the
        tp.project_obs = _identity_project             # ref must not dangle
        if name == "aprime":
            # PPO optimiser covers ONLY the control head + log_std. The trunk
            # is excluded on purpose — detach already stops the gradient, and
            # excluding it makes the pilot's wiring assertion mean something.
            tp.optimizer = torch.optim.AdamW(
                [{"params": tp.model.control_params(), "lr": lr},
                 {"params": [tp.log_std], "lr": lr}],
                weight_decay=1e-4, eps=1e-5)
            aux_opt = torch.optim.AdamW(tp.model.trunk_params(), lr=lr,
                                        weight_decay=1e-4, eps=1e-5)
        else:
            tp.make_optimizer(phase=3)

    def aux_step(rollout):
        if aux_opt is None:
            return 0.0
        # One epoch of next-obs prediction over the rollout: (T-1, N) pairs,
        # done-transitions masked (predicting across a reset would train the
        # trunk on a discontinuity the world never produced).
        tp.model.train()
        states = rollout["states"]            # (T, N, 348) raw normalised
        dones = rollout["dones"]
        s_t = states[:-1].reshape(-1, states.shape[-1])
        s_t1 = states[1:].reshape(-1, states.shape[-1])
        keep = (dones[:-1].reshape(-1) < 0.5)
        s_t, s_t1 = s_t[keep], s_t1[keep]
        mb = 512
        total, nb = 0.0, 0
        perm = torch.randperm(s_t.shape[0], device=s_t.device)
        for start in range(0, s_t.shape[0], mb):
            idx = perm[start:start + mb]
            if len(idx) < 4:
                continue
            pred = tp.model.pred(tp.model.features(s_t[idx]))
            loss = torch.nn.functional.mse_loss(pred, s_t1[idx])
            aux_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(tp.model.trunk_params(),
                                     tp.config.max_grad_norm)
            aux_opt.step()
            total += float(loss.item())
            nb += 1
            aux_steps[0] += 1
        return total / max(nb, 1)

    ppo_trainable = sum(p.numel() for g in tp.optimizer.param_groups
                        for p in g["params"])
    aux_trainable = (sum(p.numel() for g in aux_opt.param_groups
                         for p in g["params"]) if aux_opt else 0)
    meta = {"ppo_trainable_params": int(ppo_trainable),
            "aux_trainable_params": int(aux_trainable),
            "aux_steps": aux_steps}
    return tp, aux_step, meta


def _eval_policy(tp, episodes, random_actions=False):
    """Deterministic paired evaluation (repair R6): every arm, every twin and
    the random null face the SAME eval env seeds, so seed-to-seed initial-state
    luck cancels out of every pairwise comparison."""
    np, _, _ = _lazy_torch()
    env = tp.make_env()
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        done, total = False, 0.0
        while not done:
            if random_actions:
                act = env.action_space.sample()
            else:
                act = tp.act_deterministic(obs)   # THE one eval path (T0.16)
            act = np.clip(act, env.action_space.low, env.action_space.high)
            obs, r, term, trunc, _ = env.step(act)
            total += float(r)
            done = term or trunc
        returns.append(total)
    env.close()
    return returns


def _param_sig(params):
    """Cheap change-detector for the wiring assertions: sum of |p| per tensor.
    A single optimiser step moves every updated tensor's signature; an
    untouched tensor's signature is bit-identical."""
    return [float(p.detach().abs().sum().item()) for p in params]


def _train_arm(name, seed, step_target, minutes_cap, curve_max=200):
    np, torch, nn = _lazy_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    tp, aux_step, meta = _make_arm(name)

    untrained = _eval_policy(tp, EVAL_EPISODES)

    envs = tp.make_vec_envs(N_ENVS)
    deadline = time.time() + minutes_cap * 60
    t_start = time.time()
    iters = steps = opt_steps = 0
    mb = min(tp.config.ppo_minibatch, ROLLOUT_STEPS * N_ENVS)
    opt_per_iter = tp.config.n_epochs_ppo * (
        (ROLLOUT_STEPS * N_ENVS + mb - 1) // mb)
    curve = []
    while steps < step_target and time.time() < deadline:
        buf = tp.collect_rollout_vec(envs, n_steps=ROLLOUT_STEPS)
        tp.rl_update(buf)
        aux_loss = aux_step(buf)
        iters += 1
        steps += ROLLOUT_STEPS * N_ENVS
        opt_steps += opt_per_iter
        curve.append({"iter": iters, "steps": steps,
                      "mean_reward": float(buf["rewards"].mean()),
                      "action_std": float(tp.log_std.exp().mean()),
                      "value_mean": float(buf["values"].mean()),
                      "aux_loss": round(float(aux_loss), 6)})
    envs.close()

    trained = _eval_policy(tp, EVAL_EPISODES)
    # Decimate the FULL curve to <= curve_max points spanning all iterations
    # (repair R5 — the [:8] truncation hid T2.01 v4's plateau from its readers).
    if len(curve) > curve_max:
        idx = [round(i * (len(curve) - 1) / (curve_max - 1))
               for i in range(curve_max)]
        curve = [curve[i] for i in sorted(set(idx))]
    wall_s = time.time() - t_start
    return {
        "arm": name, "seed": seed,
        "env_steps": steps, "optimiser_steps": opt_steps,
        "aux_optimiser_steps": int(meta["aux_steps"][0]),
        "updates_per_env_step": round(opt_steps / max(steps, 1), 6),
        "steps_per_s": round(steps / max(wall_s, 1e-9), 2),
        "ppo_trainable_params": meta["ppo_trainable_params"],
        "aux_trainable_params": meta["aux_trainable_params"],
        "wall_minutes": round(wall_s / 60, 1),
        "curve": curve,
        "untrained_returns": untrained,
        "untrained_mean": float(np.mean(untrained)),
        "trained_returns": trained,
        "trained_mean": float(np.mean(trained)),
    }


def _pilot_one(name):
    """Wiring assertions + a timed throughput window for ONE arm (the
    per-condition rule: no arm's envelope is certified by a sibling's)."""
    np, torch, nn = _lazy_torch()
    torch.manual_seed(0)
    np.random.seed(0)
    rec = {"arm": name}
    tp, aux_step, meta = _make_arm(name)
    rec.update({k: meta[k] for k in
                ("ppo_trainable_params", "aux_trainable_params")})

    # Snapshot the groups whose (non-)movement the arm's definition asserts.
    if name == "aprime":
        groups = {"trunk": tp.model.trunk_params(),
                  "head": tp.model.control_params()}
    elif name == "b_split":
        groups = {"trunk": (list(tp.model.stem.parameters())
                            + list(tp.model.trunk.parameters())),
                  "critic": list(tp.model.critic.parameters())}
    elif name == "d_mlp":
        groups = {"pol": list(tp.model.pol.parameters()),
                  "val": list(tp.model.val.parameters())}
    else:
        groups = {"trunk": list(tp.model.parameters())}
    before = {g: _param_sig(ps) for g, ps in groups.items()}

    envs = tp.make_vec_envs(N_ENVS)
    buf = tp.collect_rollout_vec(envs, n_steps=ROLLOUT_STEPS)
    stats = tp.rl_update(buf)
    rec["losses_finite"] = all(
        np.isfinite(v) for v in stats.values() if isinstance(v, float))
    after_ppo = {g: _param_sig(ps) for g, ps in groups.items()}
    changed_ppo = {g: any(a != b for a, b in zip(after_ppo[g], before[g]))
                   for g in groups}

    wiring_ok = True
    if name == "aprime":
        # THE arm-defining invariant: PPO must not move the trunk; the aux
        # objective must. Asserted live, not assumed from the detach call.
        wiring_ok &= (not changed_ppo["trunk"]) and changed_ppo["head"]
        aux_step(buf)
        after_aux = _param_sig(groups["trunk"])
        changed_aux = any(a != b for a, b in zip(after_aux, after_ppo["trunk"]))
        rec["trunk_changed_by_aux"] = bool(changed_aux)
        wiring_ok &= changed_aux
    elif name == "b_split":
        wiring_ok &= changed_ppo["trunk"] and changed_ppo["critic"]
    elif name == "d_mlp":
        wiring_ok &= changed_ppo["pol"] and changed_ppo["val"]
    else:
        wiring_ok &= changed_ppo["trunk"]
    rec["ppo_changed"] = {g: bool(v) for g, v in changed_ppo.items()}
    rec["wiring_ok"] = bool(wiring_ok)

    # Timed throughput window, measured AFTER the first update so one-time
    # costs (cudnn autotune, allocator warmup) do not flatter the estimate.
    t0 = time.time()
    steps = 0
    while time.time() - t0 < PILOT_MINUTES_PER_ARM * 60:
        buf = tp.collect_rollout_vec(envs, n_steps=ROLLOUT_STEPS)
        tp.rl_update(buf)
        aux_step(buf)
        steps += ROLLOUT_STEPS * N_ENVS
    elapsed = time.time() - t0
    envs.close()
    rec["timed_env_steps"] = steps
    rec["timed_seconds"] = round(elapsed, 1)
    rec["steps_per_s"] = round(steps / max(elapsed, 1e-9), 2)
    rec["projected_hours_per_seed_at_750k"] = round(
        750_000 / max(rec["steps_per_s"], 1e-9) / 3600, 2)

    del tp
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def remote_run(mode, arms=None, seeds=None):
    """Kernel entry point. mode='pilot' (all four arms, seed 0, throughput +
    wiring) or mode='full' (train the given arms x seeds to STEP_TARGET)."""
    np, torch, _ = _lazy_torch()
    from TrainingPipeline import TrainingPipeline, PipelineConfig
    arms = arms or ARMS
    seeds = seeds or SEEDS
    t0 = time.time()
    out = {"mode": mode,
           "gpu": (torch.cuda.get_device_name(0)
                   if torch.cuda.is_available() else "cpu"),
           "config": {"n_envs": N_ENVS, "rollout_steps": ROLLOUT_STEPS,
                      "step_target": STEP_TARGET,
                      "eval_seed_base": EVAL_SEED_BASE}}

    tp0 = TrainingPipeline(PipelineConfig())
    out["random_returns"] = _eval_policy(tp0, RANDOM_EPISODES,
                                         random_actions=True)
    del tp0

    def _dump():
        out["wall_minutes"] = round((time.time() - t0) / 60, 1)
        p = os.environ.get("JACK_OUT")
        if p:
            fn = "d10_pilot.json" if mode == "pilot" else "d10_full.json"
            json.dump(out, open(os.path.join(p, fn), "w"), indent=1)

    if mode == "pilot":
        out["arms"] = []
        for a in arms:
            rec = _pilot_one(a)
            out["arms"].append(rec)
            _dump()   # partial dump per arm: a timeout costs the last arm only
            print("PILOT", a, rec["steps_per_s"], "steps/s wiring_ok",
                  rec["wiring_ok"], flush=True)
    else:
        out["runs"] = []
        for a in arms:
            for s in seeds:
                r = _train_arm(a, s, STEP_TARGET, MINUTES_CAP[a])
                out["runs"].append(r)
                _dump()
                print("RUN", a, "seed", s, round(r["trained_mean"], 1), "@",
                      r["env_steps"], "steps", flush=True)
    _dump()
    return out


def remote_reference(seeds=None, step_target=None):
    """G3's kernel entry point: the verbatim external reference. T2.02's SB3
    PPO MlpPolicy recipe, copied to the hyperparameter (that run measured
    530.7 mean return on this exact venue and VM class), trained to the same
    STEP_TARGET the arms get. It runs FIRST, alone, so a harness that cannot
    produce learning under standard practice VOIDs the run before the three
    arm kernels spend their ~15 h (D1_CONTROL_ARCHITECTURE.md section 7: 'If
    A0 misses 450, the GPU stage never runs')."""
    np, torch, _ = _lazy_torch()
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from TrainingPipeline import TrainingPipeline, PipelineConfig

    seeds = seeds or SEEDS
    step_target = step_target or STEP_TARGET
    t0 = time.time()

    class RawRewardWrapper(gym.Wrapper):
        """VecNormalize rescales rewards for training; eval must not see it."""
        def step(self, a):
            o, r, te, tr, i = self.env.step(a)
            i["raw_reward"] = float(r)
            return o, r, te, tr, i

    class TimeCap(BaseCallback):
        def __init__(self, deadline):
            super().__init__()
            self.deadline = deadline
        def _on_step(self):
            return time.time() < self.deadline

    def eval_mlp(model, vec, episodes):
        was_training, was_norm = vec.training, vec.norm_reward
        vec.training = False; vec.norm_reward = False
        returns = []
        for _ in range(episodes):
            obs = vec.reset()
            done, total = False, 0.0
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = vec.step(act)
                total += float(infos[0].get("raw_reward", 0.0))
                done = bool(dones[0])
            returns.append(total)
        vec.training = was_training; vec.norm_reward = was_norm
        return returns

    # The random null is measured in this kernel too, so a reference-fails
    # run still carries the numbers its VOID row needs.
    tp0 = TrainingPipeline(PipelineConfig())
    out = {"mode": "reference",
           "gpu": (torch.cuda.get_device_name(0)
                   if torch.cuda.is_available() else "cpu"),
           "random_returns": _eval_policy(tp0, RANDOM_EPISODES,
                                          random_actions=True),
           "reference_runs": []}
    del tp0

    def _dump():
        out["wall_minutes"] = round((time.time() - t0) / 60, 1)
        p = os.environ.get("JACK_OUT")
        if p:
            json.dump(out, open(os.path.join(p, "d10_ref.json"), "w"),
                      indent=1)

    for s in seeds:
        vec = VecNormalize(
            DummyVecEnv([lambda: RawRewardWrapper(gym.make("Humanoid-v5"))]),
            norm_obs=True, norm_reward=True)
        model = PPO("MlpPolicy", vec, seed=s, verbose=0, device="cpu",
                    policy_kwargs={"net_arch": [128, 128]},
                    n_steps=2048, batch_size=64, n_epochs=10,
                    learning_rate=3e-4, gamma=0.95, gae_lambda=0.9,
                    clip_range=0.3, ent_coef=0.002)
        n_params = sum(p.numel() for p in model.policy.parameters())
        untrained = eval_mlp(model, vec, EVAL_EPISODES)
        model.learn(total_timesteps=int(step_target),
                    callback=TimeCap(time.time() + SB3_REF_MINUTES_CAP * 60),
                    progress_bar=False)
        trained = eval_mlp(model, vec, EVAL_EPISODES)
        rec = {"seed": s, "params": int(n_params),
               "env_steps": int(model.num_timesteps),
               "untrained_returns": untrained,
               "untrained_mean": float(np.mean(untrained)),
               "trained_returns": trained,
               "trained_mean": float(np.mean(trained))}
        vec.close()
        out["reference_runs"].append(rec)
        _dump()   # partial dump per seed
        print("REF seed", s, round(rec["trained_mean"], 1), "@",
              rec["env_steps"], "steps", flush=True)
    out["ref_mean"] = float(np.mean(
        [r["trained_mean"] for r in out["reference_runs"]]))
    _dump()
    return out


# =============================================================================
# HOST SIDE — submission, experiment, check.
# =============================================================================

_PILOT_JOB = r'''
import subprocess as _sp, sys as _sys, os as _os
_sp.run([_sys.executable, "-m", "pip", "install", "-q", "gymnasium[mujoco]"],
        check=True)
from experiments.tests.d1_0_control_path_bakeoff import remote_run
remote_run("pilot")
'''

_FULL_JOB = r'''
import subprocess as _sp, sys as _sys, os as _os
_sp.run([_sys.executable, "-m", "pip", "install", "-q", "gymnasium[mujoco]"],
        check=True)
from experiments.tests.d1_0_control_path_bakeoff import remote_run
remote_run("full", arms=__ARMS__, seeds=__SEEDS__)
'''

_REF_JOB = r'''
import subprocess as _sp, sys as _sys, os as _os
_sp.run([_sys.executable, "-m", "pip", "install", "-q",
         "gymnasium[mujoco]", "stable-baselines3>=2.3"], check=True)
from experiments.tests.d1_0_control_path_bakeoff import remote_reference
remote_reference()
'''


def pilot(out_path=_PILOT_ARTIFACT):
    """Dispatch the throughput/wiring pilot to Kaggle and write its artifact.
    ~40 min GPU: 4 arms x (construct + 1 update + 6 timed minutes)."""
    # A pilot runs outside run_spec, so JACK_SPEC_ID is unset and its receipt
    # would read spec:"" (58th audit B4; SM.02's pattern). Name the spend.
    os.environ["JACK_SPEC_ID"] = "D1.0"
    os.environ["JACK_SPEC_PHASE"] = "pilot"
    job = build_job(_PILOT_JOB)
    res = submit(job, prefer="kaggle", est_hours=1.2, timeout_s=7000,
                 fetch=["d10_pilot.json"])
    if not res.ok:
        raise RuntimeError(f"pilot failed on {res.backend}: {res.message}")
    path = res.artifacts.get("d10_pilot.json")
    if not path:
        raise RuntimeError(f"no pilot artifact. message={res.message!r} "
                           f"stdout_tail={res.stdout[-400:]!r}")
    d = json.loads(Path(path).read_text())
    d["backend"] = res.backend
    Path(out_path).write_text(json.dumps(d, indent=1))
    print("PILOT ARTIFACT", out_path)
    for a in d.get("arms", []):
        print(f"  {a['arm']:8s} {a['steps_per_s']:8.1f} steps/s  "
              f"wiring_ok={a['wiring_ok']}  "
              f"~{a['projected_hours_per_seed_at_750k']}h/seed@750k")
    return d


_CACHE: dict = {}


_UNIT_CACHE_ROOT = Path("/data/d10_units")
_UNIT_OVERHEAD_H = 0.15     # pip install + env build + random/untrained evals


def _job_units() -> list:
    """(arm, seed, prefer, est_hours) for every registered unit, in ARMS x
    SEEDS order. est = frozen cap x 1.15 + overhead; Colab first iff that
    worst case fits dispatch_guard.COLAB_MAX_HOURS."""
    from ..dispatch_guard import COLAB_MAX_HOURS
    units = []
    for a in ARMS:
        est = round(MINUTES_CAP[a] / 60.0 * 1.15 + _UNIT_OVERHEAD_H, 2)
        prefer = "colab" if est <= COLAB_MAX_HOURS else "kaggle"
        units.extend((a, s, prefer, est) for s in SEEDS)
    return units


def _only_units():
    """JACK_D10_ONLY="aprime:0,aprime:1,..." limits which UNCACHED arm units
    this dispatch buys, so a run larger than one Kaggle quota week (att 10:
    ~40 h expected vs 30 h/week) is bought across weeks with a projection that
    is true for each (dispatch_guard R1: "state a smaller projection AND make
    it true"). The SB3 reference is always bought first (G3). Any unit left
    out makes the run end PARTIAL (ERROR, no verdict). Unset = every unit."""
    raw = os.environ.get("JACK_D10_ONLY", "").strip()
    if not raw:
        return None
    units = {u.strip() for u in raw.split(",") if u.strip()}
    known = {f"{a}:{s}" for a, s, _, _ in _job_units()}
    bad = units - known
    if bad:
        raise RuntimeError(f"JACK_D10_ONLY names unknown units {sorted(bad)}"
                           f"; known: {sorted(known)}")
    return units


def _unit_cache_path(arm: str, seed: int):
    """Where a finished unit's artifact is kept, keyed by this test's
    impl_sha (file + IMPL_DEPS), so a unit is only ever reused by the exact
    code that produced it. None when the sha cannot be read — unknown is not
    a match (LESSONS_CORE 11), so nothing is reused."""
    try:
        from ..protocol import impl_sha_of
        sha = impl_sha_of(Path(__file__))
    except Exception:
        sha = None
    if not sha:
        return None
    return _UNIT_CACHE_ROOT / sha[:16] / f"{arm}_seed{seed}.json"


def _submit_full() -> dict:
    if _KERNEL_SPLIT is None:
        raise RuntimeError(
            "D1.0 _KERNEL_SPLIT is not frozen — run the pilot, freeze the "
            "split from its measured steps/s, then submit. Submitting on an "
            "estimate is how a 9h kernel dies at hour 8 with two arms done.")
    merged = {"runs": [], "kernels": []}
    # G3 FIRST (adopted gate 2026-09-06): the verbatim SB3 reference runs in
    # its own kernel before any arm trains. If it misses its floor, the run
    # is VOID as a HARNESS fault and the three arm kernels (~15 h) are never
    # submitted — D1_CONTROL_ARCHITECTURE.md section 7's sequencing.
    # The reference is a unit too (ORDERS J2): kept by impl_sha so a
    # re-dispatch after an arm-unit failure does not re-buy its 1.8 h.
    ref_cache = _unit_cache_path("sb3_reference", 0)
    if ref_cache is not None and ref_cache.exists():
        ref = json.loads(ref_cache.read_text())
        ref_reused = str(ref_cache)
        print(f"D1.0 reference: REUSED {ref_cache}", flush=True)
    else:
        ref_reused = None
        ref_job = build_job(_REF_JOB)
        ref_res = submit(ref_job, prefer="kaggle", est_hours=1.8,
                         timeout_s=10800, fetch=["d10_ref.json"])
        if not ref_res.ok:
            raise RuntimeError(f"reference kernel failed on {ref_res.backend}"
                               f": {ref_res.message}")
        ref_path = ref_res.artifacts.get("d10_ref.json")
        if not ref_path:
            raise RuntimeError(f"no artifact from reference kernel: "
                               f"{ref_res.message!r}")
        ref = json.loads(Path(ref_path).read_text())
        ref["_unit"] = {"backend": ref_res.backend, "head": ref_res.head}
        # Only a reference that CLEARED its floor is kept: a failed G3 must
        # be re-measured, never replayed into a second VOID.
        if (ref_cache is not None and ref.get("ref_mean") is not None
                and ref["ref_mean"] >= SB3_REFERENCE_FLOOR):
            ref_cache.parent.mkdir(parents=True, exist_ok=True)
            ref_cache.write_text(json.dumps(ref, indent=1))
    merged["sb3_reference"] = {
        "ref_mean": ref.get("ref_mean"),
        "reference_runs": ref["reference_runs"],
        "gpu": ref["gpu"], "wall_minutes": ref["wall_minutes"],
        "backend": ref["_unit"]["backend"], "head": ref["_unit"]["head"],
        "reused_from": ref_reused}
    merged["random_returns"] = ref["random_returns"]
    ref_mean = ref.get("ref_mean")
    if ref_mean is None or ref_mean < SB3_REFERENCE_FLOOR:
        # No learning verdict may be recorded on any arm; _check turns this
        # into the G3 VOID. Returning here is what saves the 15 arm-hours.
        merged["reference_failed"] = True
        return merged
    # ARM x SEED UNITS (ORDERS J2, 2026-11-12). Attempt 2 ran the three
    # _KERNEL_SPLIT kernels in series, 4-6 h each, every one Kaggle-only; one
    # failed kernel threw away up to three finished arm-seeds, and on
    # 2026-11-11/12 two Kaggle pushes in a row produced NO session at all
    # (ORDERS S2: `kernels status` 404, polled blind to timeout). So each
    # (arm, seed) is now its own job, routed by its frozen cap: a unit whose
    # worst case fits COLAB_MAX_HOURS goes to Colab first (aprime, d_mlp),
    # the two 57M-trunk arms (cap 150 min/seed = 2.9 h worst case) need the
    # session length and go to Kaggle first. Each finished unit's artifact is
    # kept under /data keyed by impl_sha, so a re-dispatch after a backend
    # failure re-buys only the units that did not finish. Nothing an arm is
    # scored on moved: same seeds, same STEP_TARGET, same MINUTES_CAP, same
    # gates; `remote_run` already took arms= and seeds=.
    only = _only_units()
    deferred = []
    for a, s, prefer, est in _job_units():
        cached = _unit_cache_path(a, s)
        if (only is not None and f"{a}:{s}" not in only
                and not (cached is not None and cached.exists())):
            deferred.append(f"{a}:{s}")
            continue
        if cached is not None and cached.exists():
            d = json.loads(cached.read_text())
            print(f"D1.0 unit {a}/seed{s}: REUSED {cached} "
                  f"(backend {d['_unit']['backend']}, head "
                  f"{d['_unit']['head']})", flush=True)
            res_backend, res_head = d["_unit"]["backend"], d["_unit"]["head"]
            reused = str(cached)
        else:
            body = (_FULL_JOB.replace("__ARMS__", repr([a]))
                    .replace("__SEEDS__", repr([s])))
            job = build_job(body)
            res = submit(job, prefer=prefer, est_hours=est,
                         timeout_s=int(est * 3600 * 1.25) + 1800,
                         fetch=["d10_full.json"])
            if not res.ok:
                raise RuntimeError(f"unit {a}/seed{s} failed on {res.backend}:"
                                   f" {res.message} — finished units are kept"
                                   f" under {_UNIT_CACHE_ROOT}; re-dispatch "
                                   f"re-buys only the rest")
            path = res.artifacts.get("d10_full.json")
            if not path:
                raise RuntimeError(f"no artifact from unit {a}/seed{s}: "
                                   f"{res.message!r}")
            d = json.loads(Path(path).read_text())
            d["_unit"] = {"backend": res.backend, "head": res.head}
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(d, indent=1))
            res_backend, res_head, reused = res.backend, res.head, None
        merged["runs"].extend(d["runs"])
        # `head` per unit (59th audit B7): the HEAD `submit` recorded at
        # DISPATCH, never harvest-time HEAD (80th audit).
        merged["kernels"].append({"arms": [a], "seeds": [s], "gpu": d["gpu"],
                                  "wall_minutes": d["wall_minutes"],
                                  "backend": res_backend, "head": res_head,
                                  "reused_from": reused})
        if "random_returns" not in merged:
            merged["random_returns"] = d["random_returns"]
    if deferred:
        # No verdict on a partial set: every bought unit is cached above, so
        # the next dispatch (next quota week) re-buys only these.
        raise RuntimeError(
            f"PARTIAL BY DECLARATION (JACK_D10_ONLY): {len(merged['kernels'])}"
            f" of {len(_job_units())} arm units in hand, deferred "
            f"{','.join(deferred)} — no verdict; finished units are kept "
            f"under {_UNIT_CACHE_ROOT}, re-dispatch buys only the deferred")
    return merged


def _stats(vals):
    n = len(vals)
    m = sum(vals) / n
    return m, (sum((v - m) ** 2 for v in vals) / max(n - 1, 1)) ** 0.5


def _slope(points):
    """Least-squares slope of mean_reward vs env-steps over the given curve
    points — the convergence check's instrument, pre-registered here."""
    if len(points) < 2:
        return 0.0
    xs = [p["steps"] for p in points]
    ys = [p["mean_reward"] for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(denom, 1e-9)


def _experiment(seed: int) -> dict:
    if not _CACHE:
        _CACHE.update(_submit_full())
    rnd_mean, rnd_std = _stats(_CACHE["random_returns"])
    m = {"kernels": _CACHE["kernels"],
         "random_mean": round(rnd_mean, 1), "random_std": round(rnd_std, 2),
         "sb3_reference": _CACHE.get("sb3_reference"),
         "arms": {}}
    if _CACHE.get("reference_failed"):
        # G3 fired at dispatch time: no arm kernels ran, no learning verdict
        # exists to compute. _check reads reference_failed and VOIDs.
        m["reference_failed"] = True
        return m
    for a in ARMS:
        runs = [r for r in _CACHE["runs"] if r["arm"] == a]
        means = [r["trained_mean"] for r in runs]
        am, astd = _stats(means)
        # G1 (adopted gate 2026-09-06): paired per-seed statistic against the
        # arm's OWN untrained twin — d_i = trained_i - untrained_i on shared
        # seeds, gated on mean(d)/(sd(d)/sqrt(n)). One denominator by
        # construction; architecture bias subtracts out per seed.
        u_means = [r["untrained_mean"] for r in runs]
        d = [t - u for t, u in zip(means, u_means)]
        d_mean, d_sd = _stats(d)
        paired_t = d_mean / max(d_sd / max(len(d), 1) ** 0.5, 1e-6)
        m["arms"][a] = {
            "trained_means": [round(x, 1) for x in means],
            "untrained_means": [round(x, 1) for x in u_means],
            "mean": round(am, 1), "std": round(astd, 2),
            "paired_t": round(paired_t, 2),
            # G1b (successor gate, step (2) 2026-09-12): the RAW paired gain
            # in return units, against LEARN_MARGIN. Disjoint failure mode
            # from paired_t — see the docstring's WHY A CONJUNCTION.
            "learn_margin": round(d_mean, 2),
            # G2: seed-to-seed consistency, its own named quantity so an
            # inconsistent arm is never reported as "did not learn".
            "consistency": round(astd / max(abs(am), 1e-6), 3),
            # recorded for continuity with attempt 1's row; NOT a gate since
            # the adopted gate replaced it with paired_t.
            "sigma_vs_random": round((am - rnd_mean)
                                     / max(astd, rnd_std, 1e-6), 2),
            "env_steps": [r["env_steps"] for r in runs],
            "optimiser_steps": [r["optimiser_steps"] for r in runs],
            "aux_optimiser_steps": [r["aux_optimiser_steps"] for r in runs],
            "updates_per_env_step": runs[0]["updates_per_env_step"],
            "ppo_trainable_params": runs[0]["ppo_trainable_params"],
            "step_match": round(min(r["env_steps"] for r in runs)
                                / STEP_TARGET, 3),
            "final_third_slope": round(_slope(
                [p for r in runs for p in
                 r["curve"][2 * len(r["curve"]) // 3:]]), 9),
            "final_third_reward": round(sum(
                p["mean_reward"] for r in runs
                for p in r["curve"][2 * len(r["curve"]) // 3:]) / max(sum(
                    len(r["curve"]) - 2 * len(r["curve"]) // 3
                    for r in runs), 1), 3),
        }
    ranked = sorted(ARMS, key=lambda a: m["arms"][a]["mean"], reverse=True)
    w, r_up = ranked[0], ranked[1]
    pooled = max((m["arms"][w]["std"] ** 2 / 2
                  + m["arms"][r_up]["std"] ** 2 / 2) ** 0.5, 1e-6)
    m["winner"], m["runner_up"] = w, r_up
    m["margin_sigma"] = round(
        (m["arms"][w]["mean"] - m["arms"][r_up]["mean"]) / pooled, 2)
    return m


def _control(seed: int) -> dict:
    """Untrained twins of ALL FOUR arms must miss the learning gate.

    SUCCESSOR GATE, step (2) 2026-09-12: the statistic changed and the
    sentence above did not. The twins are now scored on the SAME ruler the
    claim is scored on — excess over the frozen untrained prior, in return
    units, against LEARN_MARGIN — and no longer against the random policy.
    `untrained_*_sigma` is still COMPUTED AND RECORDED (the disposition's
    condition 2: we keep the number and lose the dependence on it) but it
    gates nothing: it is the quantity whose sampling noise decided attempt
    2's verdict.
    """
    rnd_mean, rnd_std = _stats(_CACHE["random_returns"])
    if _CACHE.get("reference_failed"):
        return {"reference_failed": 1.0}
    c = {}
    for a in ARMS:
        runs = [r for r in _CACHE["runs"] if r["arm"] == a]
        um, ustd = _stats([r["untrained_mean"] for r in runs])
        prior_mean, prior_std = TWIN_PRIOR[a]
        c[f"untrained_{a}_mean"] = round(um, 1)
        # RECORDED ONLY — the attempt-2 denominator, kept for continuity.
        c[f"untrained_{a}_sigma"] = round(
            (um - rnd_mean) / max(ustd, rnd_std, 1e-6), 2)
        # GATING: same ruler as the claim. An untrained network must NOT clear
        # the margin a trained one has to clear.
        c[f"untrained_{a}_excess"] = round(um - prior_mean, 2)
        # RIG: does the frozen prior table still describe this code?
        c[f"untrained_{a}_drift_tol"] = round(
            TWIN_DRIFT_SIGMA * prior_std / len(SEEDS) ** 0.5, 2)
    return c


def _check(m: dict, c: dict):
    # Every verdict names its branch WITH the comparison (the BA.03 lesson: a
    # one-bit verdict over a conjunction gets read as its most familiar
    # branch, and the readout must carry the comparison, not the operand).
    #
    # G3 FIRST (adopted gate 2026-09-06): the external reference gates the
    # HARNESS before any arm is judged. It can only ever turn a recorded
    # verdict into a VOID, never a FAIL into a PASS.
    ref = m.get("sb3_reference") or {}
    ref_mean = ref.get("ref_mean")
    if m.get("reference_failed") or ref_mean is None \
            or ref_mean < SB3_REFERENCE_FLOOR:
        m["verdict"] = (
            "VOID — HARNESS fault (G3): the verbatim SB3 reference read "
            f"{ref_mean} mean return vs its {SB3_REFERENCE_FLOOR} floor "
            "(T2.02 measured 530.2 +- 59.0 on this venue). A harness that "
            "cannot produce learning under standard practice records NO "
            "learning verdict on any arm; fix the harness, not the arms.")
        return Status.VOID
    low = {a: m["arms"][a]["step_match"] for a in ARMS
           if m["arms"][a]["step_match"] < MIN_STEP_MATCH}
    if low:
        m["verdict"] = (
            "VOID — not at matched experience: "
            + ", ".join(f"{a} reached {v:.0%} of STEP_TARGET {STEP_TARGET}"
                        f" (floor {MIN_STEP_MATCH:.0%})"
                        for a, v in low.items())
            + ". Raise that arm's MINUTES_CAP; do not compare.")
        return Status.VOID
    # THE CONTROL, on the successor gate's own ruler (step (2) 2026-09-12) —
    # and it runs BEFORE G0 for a reason that is arithmetic, not taste. Both
    # branches read the same quantity (the run's untrained twins against the
    # frozen prior) at different bars, and G0's per-arm tolerance
    # 3*std_a/sqrt(3) = 1.732*std_a is ALWAYS tighter than
    # LEARN_MARGIN = 2.449*max_std >= 2.449*std_a. Ordered the other way round
    # this branch is unreachable for every arm — a control that cannot fire,
    # which is the precise thing law 2 forbids. Ordered this way, each
    # excursion is reported by the branch that describes it: a twin scoring
    # what a TRAINED arm must score is a claim-level indictment, a smaller
    # disagreement is rig drift.
    hot_twins = {a: c[f"untrained_{a}_excess"] for a in ARMS
                 if c[f"untrained_{a}_excess"] >= LEARN_MARGIN}
    if hot_twins:
        m["verdict"] = (
            "VOID — untrained twin(s) cleared the learning margin on the "
            "claim's own ruler: "
            + ", ".join(f"{a} at excess {v} over its frozen prior "
                        f"(bar {LEARN_MARGIN})" for a, v in hot_twins.items())
            + ". A network that has received no gradient scored what a trained "
              "one has to score, so the gate is measuring something other "
              "than learning and no arm verdict is recorded.")
        return Status.VOID
    # G0 (successor gate, step (2) 2026-09-12): RIG BEFORE CLAIM — the frozen
    # TWIN_PRIOR table is the reference BOTH G1b and the control are measured
    # against, so its validity is indicted before any arm is scored (the
    # LG.03 ordering lesson: indict the teacher before the twin). A trip here
    # is not an arm result and not a venue result: it means the priors were
    # measured on different code, and the repair is to re-run
    # d10_twin_spread_probe.py and re-freeze the table.
    drifted = {a: (c[f"untrained_{a}_mean"], TWIN_PRIOR[a][0],
                   c[f"untrained_{a}_drift_tol"]) for a in ARMS
               if abs(c[f"untrained_{a}_mean"] - TWIN_PRIOR[a][0])
               > c[f"untrained_{a}_drift_tol"]}
    if drifted:
        m["verdict"] = (
            "VOID — RIG (G0): the run's own untrained twins disagree with the "
            f"frozen TWIN_PRIOR table (K={TWIN_PRIOR_K}, probe 2026-09-12) by "
            f"more than {TWIN_DRIFT_SIGMA} standard errors: "
            + ", ".join(f"{a} read {got} vs prior {want} (tol +-{tol})"
                        for a, (got, want, tol) in drifted.items())
            + ". The frozen priors do not describe this code, so the gate's "
              "reference is invalid and NO arm is scored. Re-run "
              "d10_twin_spread_probe.py and re-freeze TWIN_PRIOR; do not "
              "widen the tolerance.")
        return Status.VOID
    # G1 (adopted gate 2026-09-06) + G1b (successor gate, step (2)
    # 2026-09-12): learning is scored against the arm's OWN untrained twin,
    # paired by seed, on TWO statistics that must BOTH clear — a dimensionless
    # paired t against MIN_LEARN_SIGMA (3.0, unmoved) and the raw paired gain
    # against LEARN_MARGIN (derived from the probe's twin spreads, never from
    # a trained mean). Conjunction, so strictly harder than either alone.
    missed = {a: m["arms"][a]["paired_t"] for a in ARMS
              if m["arms"][a]["paired_t"] < MIN_LEARN_SIGMA}
    thin = {a: m["arms"][a]["learn_margin"] for a in ARMS
            if m["arms"][a]["learn_margin"] < LEARN_MARGIN}
    if thin and not missed:
        held = {a: m["arms"][a]["learn_margin"] for a in ARMS
                if a not in thin}
        m["verdict"] = (
            "VOID — learning gate (G1b, RAW paired margin vs own untrained "
            "twin): "
            + ", ".join(f"{a} gained {v} return (bar {LEARN_MARGIN})"
                        for a, v in thin.items())
            + f"; arms that cleared it: {held or 'none'}. These arms cleared "
              "the paired-t conjunct, so this is NOT 'no signal' — it is a "
              "gain too small to separate from what the noisiest "
              "architecture in the field gets by init luck alone "
              f"({LEARN_MARGIN} = {MIN_LEARN_SIGMA} x max_arm "
              f"std*sqrt(2/{len(SEEDS)}), probe K={TWIN_PRIOR_K}). "
              f"{len(thin)} arm(s) ({sorted(thin)}) void the arbitration "
              "(T2.02's precedent).")
        return Status.VOID
    if missed:
        learned = {a: m["arms"][a]["paired_t"] for a in ARMS
                   if a not in missed}
        m["verdict"] = (
            "VOID — learning gate (G1, paired vs own untrained twin): "
            + ", ".join(f"{a} at paired-t {v} (bar {MIN_LEARN_SIGMA})"
                        for a, v in missed.items())
            + (f"; also under the raw margin: {thin}" if thin else "")
            + f"; arms that DID learn: {learned or 'none'}. "
            + f"{len(missed)} non-learner(s) ({sorted(missed)}) void the "
              "arbitration (T2.02's precedent: an arm that has not "
              "demonstrably learned cannot arbitrate an architecture).")
        if "d_mlp" in missed:
            m["verdict"] += (
                " d_mlp is among the missed while the G3 reference cleared "
                f"its floor ({ref_mean} vs {SB3_REFERENCE_FLOOR}) — this is "
                "the shared trunk-tuned recipe failing the MLP, a recipe "
                "question for the Review (UB.10's finding), not an "
                "architecture verdict and not a re-roll.")
        return Status.VOID
    # G2 (adopted gate 2026-09-06): consistency is its own named conjunct so
    # "noisy" and "did not learn" never share a verdict again. It can only
    # ever remove an arm from the pass set (attempt 1's c_e2e read 0.29 and
    # would have held).
    wobbly = {a: m["arms"][a]["consistency"] for a in ARMS
              if m["arms"][a]["consistency"] > CONSISTENCY_MAX}
    if wobbly:
        m["verdict"] = (
            "VOID (INCONSISTENT) — G2: "
            + ", ".join(f"{a} at sd/|mean| {v} (cap {CONSISTENCY_MAX})"
                        for a, v in wobbly.items())
            + ". These arms learned (G1 held) but their seed-to-seed spread "
              "disqualifies them from arbitrating; this is INCONSISTENT, "
              "not 'did not learn'.")
        return Status.VOID
    w, r_up = m["winner"], m["runner_up"]
    if m["margin_sigma"] < WIN_MARGIN_SIGMA:
        cheapest = min(ARMS, key=lambda a: m["arms"][a]["ppo_trainable_params"])
        m["verdict"] = (
            f"FAIL (TIE) — {w} leads {r_up} by {m['margin_sigma']} sigma, "
            f"under the {WIN_MARGIN_SIGMA}-sigma margin. Resolved to the "
            f"cheapest arm by PPO-trainable parameters: {cheapest} "
            f"({m['arms'][cheapest]['ppo_trainable_params']:,}). A real "
            "result: the control-path choice does not matter at this scale.")
        return False
    slope = m["arms"][r_up]["final_third_slope"]
    if slope > 0:
        gap = (m["arms"][w]["final_third_reward"]
               - m["arms"][r_up]["final_third_reward"])
        crossover = (STEP_TARGET + gap / slope if gap > 0 else STEP_TARGET)
        m["crossover_steps"] = round(crossover)
        if crossover <= CROSSOVER_MULT * STEP_TARGET:
            m["verdict"] = (
                f"VOID (SPLIT-PENDING) — {w} wins by {m['margin_sigma']} "
                f"sigma but runner-up {r_up} is still climbing (final-third "
                f"slope {slope:.2e}/step) with extrapolated crossover at "
                f"{m['crossover_steps']:,} steps, inside {CROSSOVER_MULT}x "
                f"STEP_TARGET ({int(CROSSOVER_MULT * STEP_TARGET):,}). The "
                "owner's convergence check: no winner while the runner-up is "
                "closing.")
            return Status.VOID
    m["verdict"] = (
        f"PASS — {w} beats {r_up} by {m['margin_sigma']} sigma "
        f"(bar {WIN_MARGIN_SIGMA}) at matched env-steps and optimiser-steps; "
        f"runner-up final-third slope {slope:.2e} "
        + ("<= 0 (converged)" if slope <= 0
           else f"with crossover beyond {CROSSOVER_MULT}x budget")
        + ". "
        + ("RECORDED COST (pre-registered): a d_mlp win forecloses DP.02 — "
           "private control representations, the two-brains-in-one-wrapper "
           "signature. Adoption routes through the Review, not this row."
           if w == "d_mlp" else
           f"{w} takes the Control-architecture seat's verdict subject to "
           "CHAMPIONS.md process."))
    return True


def run(ledger: Ledger | None = None):
    if not _GATES_FROZEN:
        raise RuntimeError(
            "D1.0 gates are provisional — the pilot has not frozen "
            "STEP_TARGET / MINUTES_CAP / _KERNEL_SPLIT from measured per-arm "
            "throughput. Run the pilot (python -m experiments.tests."
            "d1_0_control_path_bakeoff pilot), freeze the envelope in this "
            "file with the pilot record, then run (SM.02's _GATES_FROZEN "
            "idiom).")
    return run_spec(BY_ID["D1.0"], _experiment, _check, control_fn=_control,
                    ledger=ledger)


if __name__ == "__main__":
    # `pilot`  — dispatch the GPU pilot from this box (pushes required first;
    #            gpu.assert_ref_is_current refuses an unpushed HEAD).
    # `smoke`  — local CPU sanity: tiny envelope, every arm constructs, takes
    #            one PPO step, and its wiring assertions hold. Minutes, not
    #            hours; run before ever paying GPU quota.
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "pilot":
        pilot()
    elif cmd == "smoke":
        # globals(), NOT a re-import: under `python -m` this module is
        # `__main__`, and importing it by name would build a SECOND module
        # object whose constants remote_run never reads.
        g = globals()
        g["N_ENVS"] = 2
        g["ROLLOUT_STEPS"] = 16
        g["PILOT_MINUTES_PER_ARM"] = 0.0
        g["EVAL_EPISODES"] = 1
        g["RANDOM_EPISODES"] = 1
        out = remote_run("pilot")
        ok = all(a["wiring_ok"] and a["losses_finite"] for a in out["arms"])
        print(json.dumps({a["arm"]: {"wiring_ok": a["wiring_ok"],
                                     "losses_finite": a["losses_finite"],
                                     "ppo_changed": a["ppo_changed"]}
                          for a in out["arms"]}, indent=1))
        print("SMOKE", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    else:
        raise SystemExit(f"unknown command {cmd!r} (pilot|smoke)")
