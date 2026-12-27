"""UB.10 — Fusion bakeoff: six arms, matched params, matched steps.

THE QUESTION. Does shared computation over tokens buy anything over
"concatenate and pray" at this scale? Six architectures, one certified
battery, matched everything that is not architecture. The survivor is the
trunk Jack ships; the rest are deleted (registry `kills`). A0 tying the best
arm everywhere is a REPORTABLE FAIL, not a reason to re-roll: it would mean
'one brain' buys nothing over bolt-on encoders at this scale and GOAL.md's
architecture claim must be restated (registry `falsified_by`).

THE BATTERY — inside UB.9's certificate, never outside it. All data comes
from `ub_9_heard_not_seen._data_for` (byte-for-byte: PG.7's audio features,
PG.6's eye discipline, the by-quad structure). Three readouts per episode,
trained jointly (equal-weight CE) and each doing a different job:

    slot        which slot fell.      I(audio;Y)=I(vision;Y)=0, joint = 1 bit
                (PG.7 certificate) — the PURE-SYNERGY task; the ranking task.
    large_slot  which slot holds the large sphere — decodable from VISION
                alone (UB.9's `vision_carries_bit` >= 0.90 gate).
    large_fell  whether the large sphere fell — decodable from AUDIO alone
                (UB.9's `audio_carries_bit` >= 0.90 gate).

The two marginal tasks are the LEARNING GATE (T2.02's principle): every arm
must reach MARGINAL_FLOOR on both, else the run is VOID — an arm that cannot
learn a unimodally-decodable bit under this optimiser/budget has not been
trained, and non-learners cannot arbitrate an architecture. They are also the
collapse detector: an arm that solves slot while failing a marginal has eaten
a sense.

MATCHED, CONCRETELY (registry: params +-5%, tokens, steps, data order):
  tokens     every arm consumes the IDENTICAL layout: 36 vision tokens (48x48
             pooled frame -> 6x6 grid of 8x8 patches, dim 64) + 14 audio
             tokens (one per PG.7 feature, dim 1). No arm sees more or fewer.
  params     A1 at D_BASE is the anchor; every other arm's width is scanned
             (d in 48..256 step 8, nhead=4 divides all) to the closest param
             count. Any arm outside +-PARAM_TOL of the anchor -> VOID.
  steps      EPOCHS x ceil(N_train/BATCH) optimisation steps for every arm.
             A3/A4 pay their aux-objective forward on top of the same step
             count — the spec matches optimisation steps, not FLOPs, and the
             aux pass is the objective's own cost, reported via n_params/d.
  data order one permutation sequence per seed, precomputed as numpy arrays
             and handed to every arm. Paired by construction; per-arm
             randomness (init, dropout draws) comes from (seed, arm) streams.

THE ARMS (registry notes, made runnable):
  A0  late concat: per-modality encoders (depth-1 transformer each, own CLS)
      -> one pooled vector per modality -> concat -> shared MLP head. The
      null. Its head is an MLP on purpose: UB.9 proved concat+MLP solves the
      XOR, so this null CAN win — a null that cannot win is a straw man.
  A1  shared token trunk: one depth-2 transformer over all 50 tokens +
      readout CLS, modality-ID + positional embeddings.
  A2  A1 + modality dropout: p=P_DROP per modality per sample (never both),
      dropped block replaced by a learned [MISSING-m] token broadcast.
  A3  A2 + cross-modal masked prediction (cross-signal, not joint): separate
      aux forward per step with ONE modality fully masked by [MASK-m];
      linear aux heads reconstruct the masked tokens' raw content (MSE).
      Reconstruction at a masked position can only route through the OTHER
      modality. loss += LAMBDA_AUX * mse.
  A4  A2 + contrastive alignment, state-proximity positives: pooled vision-
      token and audio-token outputs, projected to 64-d, InfoNCE at T_NCE
      where positives are SAME-QUAD pairs present in the batch (same nuisance
      draw = proximal state) — NOT episode identity, per the registry's
      false-negative warning. Samples with no in-batch positive contribute
      nothing that step. loss += LAMBDA_AUX * nce.
  A5  per-modality experts + learned router: A0's two experts, but a router
      (linear on the mean stem token) softmax-mixes the two expert vectors
      into ONE d-vector before the head. The credible non-trunk alternative;
      if it wins, 'one brain' is the wrong shape and we say so.

THE ENSEMBLE NULL, PER ARM (registry null_baseline). For every arm, two
unimodal variants of the SAME architecture are trained with the other
modality's raw input clamped to its train mean (uninformative but on-shape),
and their softmax outputs averaged. The ensemble remains the null the winner
must beat (PASS clause below) — but it is NOT a leak detector, and the
original VOID gate on it rested on a false theorem. AMENDED 2026-08-20,
before any registered seed ran; the original text said the ensemble "is
structurally incapable of synergy, so on slot it MUST sit at chance", and
gated VOID on ens_slot > NULL_GATE. That premise is mathematically wrong:
the averaged-softmax decision is sign(s(vision) + t(audio)), and an additive
composition of two unimodal scorers reaches up to 0.75 on a balanced XOR
(3 of 4 cells; dually 0.25) through miscalibrated confidences ALONE, with
each scorer's own argmax accuracy pinned at exactly 0.5. The seed-90 pilot
measured precisely this: ens_slot {A0 0.525, A1 0.653, A2 0.513, A3 0.484,
A4 0.250, A5 0.747} — the 0.75 ceiling and a below-chance 0.25 in one rig —
while EVERY unimodal variant of every arm read exactly 0.5000. (CORRECTED
per the 23rd audit, B2: twelve 0.5000 readings do NOT prove the fixture
clean — a constant predictor also reads exactly 0.5000 on a balanced test
set, and four of those twelve came from A2/A3, whose full arms provably
never trained. The fixture's cleanliness becomes established only when a
unimodal variant demonstrably learns its own sense's marginal task AND
still reads 0.5 on slot — the liveness observables below buy exactly
that.) The gate as written fired VOID on what the false theorem cannot
distinguish from a clean fixture, and it is also WEAKER than the correct
detector against an argmax-visible leak (a leaky channel averaged with a
chance channel dilutes below 0.60).
THE CORRECT LEAK DETECTOR, gating VOID from now on: the unimodal variants'
own slot accuracy. Any function of one modality must sit at chance on a
clean XOR (that one IS a theorem), so any (arm, seed, sense) unimodal slot
acc deviating from 0.5 by more than NULL_GATE - 0.5 (same 0.10 = ~3.5 sigma
at n_test = 320, now two-sided) -> VOID, investigate, do not celebrate.
This replacement is strictly stronger against any leak visible in a
unimodal argmax and removes the provably-false firing mode; it is BLIND to
a calibration-only leak (one that shifts confidences without moving any
argmax), which the old ensemble gate could see — the
winner-beats-own-ensemble PASS clause carries that residual exposure.
ens_slot stays recorded per arm. A dead unimodal variant would blind this
detector too, so each variant's own-sense marginal acc and loss curve are
recorded and gated (uni_marginal_ok / uni_learn_ok, added 2026-08-20 per
the 23rd audit B1, before any registered seed ran). (LESSONS.md: a null's
value under H0 is a theorem to prove, not a property to assert.)

CONTROL (registry, must fail): cross-episode SWAP per sense at eval — the
test set's audio (resp. vision) rows rolled by SWAP_ROLL so every episode
reads another quad's stream, everything else intact. For every arm, at least
one sense's swap must cost >= SWAP_HURT on at least one task. An arm
invariant to swapping EVERY sense has learned a marginal, not a
correspondence; its battery score is uninterpretable and the run is VOID.

PRE-REGISTERED VERDICT RULE (all gates exogenous — UB.9's 0.75 and 0.60 are
inherited, the rest are stated here before the first run):
  VOID if any: eye canary moved; any arm's params outside +-5% of anchor;
      any arm below MARGINAL_FLOOR on a marginal task on any seed; any arm's
      loss did not decrease (first-quarter mean -> last-quarter mean) on any
      seed; any unimodal variant's slot acc off chance by > NULL_GATE - 0.5
      (two-sided; the leak detector — amended 2026-08-20, see the ensemble
      section); any unimodal variant below MARGINAL_FLOOR on its own sense's
      marginal task, or whose loss did not decrease (leak-detector liveness
      — added 2026-08-20 per the 23rd audit B1, before any registered seed
      ran; strengthen-only); any arm swap-invariant on all senses on any
      seed; dropped-quads fraction > DROP_MAX.
  Then, winner = argmax over A1..A5 of median-across-seeds slot accuracy.
  PASS iff ALL of:
      winner slot acc > A0 slot acc on EVERY seed (paired, same data order);
      by-(seed,quad) cluster bootstrap 2.5th pct of the pooled per-episode
        paired difference (winner - A0, slot correctness) > 0;
      the argmax arm is the SAME arm on every seed (ranking stability, the
        hypothesis's own clause);
      winner median slot acc >= WINNER_GATE (0.75, UB.9's bar) AND winner
        beats its own unimodal ensemble on slot on every seed.
  Else FAIL. (A0 tying, an unstable ranking, and a sub-0.75 winner are all
  FAILs — different sentences, same verdict; the metrics distinguish them.)

STATS. 3 seeds resolve nothing unpaired (arXiv:2108.13264) — everything
comparative here is paired per-episode on identical data; the bootstrap
clusters by (seed, quad) because episodes within a quad share their nuisance
draw; medians are reported instead of means (IQM at n=3 is the median).

GPU. One submission for the whole spec (module cache, T2.01 pattern). Kaggle
first: the W33 hours are the perishable resource this spec spends. The job
renders on the VM under MUJOCO_GL=egl exactly as T3.01 did; ensure_gl
respects a preset EGL backend, so importing the UB.9 rig remotely is safe.
Science lives in THIS module; the JOB string only imports it (T0.16 lesson).
PILOT: seed 90, disjoint from the registered seeds, prints and records
nothing — it exists to catch rig faults before the registered spend (SM.02
lesson). Gates do not move on its account.

PILOT RECORD, seed 90, kernel jack-ladder-1787246533 (P100, 0.147 h,
2026-08-20). NOT CLEAN, two rig faults, no registered dispatch:
  1. A2 and A3 — the two arms whose only shared novelty is modality
     dropout — never trained: loss 1.60->1.56 and 1.90->1.82 across all
     150 epochs (A1, same trunk, went 1.43->0.00), slot/vslot exactly 0.5
     (constant predictor), afell 1.0. vslot 0.5 is below MARGINAL_FLOOR ->
     the registered run would VOID on the learning gate. A4 carries the
     same dropout and trained fine; its clean-forward NCE pass is the
     visible difference. Fingerprint says audio-only basin: optimiser
     recipe suspected before architecture (T3.01 curves-probe precedent).
  2. The ensemble VOID gate fired on a provably clean fixture — see the
     amended ensemble section above.
Healthy elsewhere: params all within +-2.9%, canary intact, dropped_frac 0,
swap controls fire correctly for every trained arm (vision swap zeroes the
vision-dependent tasks), A0/A1/A4/A5 all at 1.0/1.0/1.0.

PROBE RECORD, seed 90, kernel jack-ladder-1787249890 (P100, 0.229 h,
2026-08-20; artifact /data/ub10_recipe_probe.json). NEITHER RECIPE CLEAN —
the pre-registered both-fail branch fired: NO registered dispatch, no third
recipe, the one-diagnostic cap is spent, and the arm-design question routes
through PROGRESS.
  warmup (LR 1e-3, 10% linear warmup): A2 and A3 still at slot/vslot 0.5
      with flat loss (1.62->1.56, 1.89->1.82); A0/A1/A4/A5 all >= 0.9875.
      NOT CLEAN: A2:marginal, A3:marginal.
  lolr (LR 3e-4, no warmup): A3 FIXED (1.0/1.0/1.0) but A4 BROKEN (slot
      0.5531, vslot 0.5625, loss 3.27->2.37, and its audio swap now
      IMPROVES slot by 0.2156). A2 unchanged at 0.5/flat.
      NOT CLEAN: A2:marginal, A4:marginal.
  THE FINDING (23rd audit B3): lolr fixing A3 while breaking A4 is not a
  stuck arm — it is RECIPE SENSITIVITY of the six-arm design itself. No
  single uniform recipe in {1e-3+warmup, 3e-4} trains all six matched-param
  arms, so "matched training" as specced under-determines the comparison;
  A2 (modality dropout, no aux loss) learned its marginals under NO tested
  recipe at matched budget. That finding is the input the redesign needs,
  and it is worth more than a third LR would have been. Verdict gates did
  not move on the probe's account in any branch.

UNPARKED 2026-09-01 UNDER THE 2026-08-25 DISPOSITION (Review, queue row
`recipe-sensitivity`): matched TUNING BUDGET, not matched hyperparameters.
The probe's finding stands — no uniform recipe trains all six arms — and
dropping the uniform-recipe constraint with no declared budget would let an
arm win by drawing a luckier LR. The replacement is strictly harder and the
BUDGET is what is matched. This is not a third diagnostic (the SM.02/B5 cap
stays spent): the probe answered "is it the recipe?", this is the redesigned
experiment that answer ordered.

  THE GRID — identical for every arm, K=5, declared here before any grid
  trial runs. Order is minimal-deviation-from-base first, and order is the
  ONLY tie-break, so selection never reads a score:
      base       LR 1e-3, warmup 0.00   (the original recipe)
      warmup     LR 1e-3, warmup 0.10   (probe arm 1)
      lolr       LR 3e-4, warmup 0.00   (probe arm 2)
      lolr_warm  LR 3e-4, warmup 0.10   (untested; the dropout-arm candidate)
      xlolr      LR 1e-4, warmup 0.00   (untested; the small-step fallback)

  SELECTION — same pre-registered criterion for every arm, computed by
  `_select_recipes` from the grid-pilot artifact (deterministic;
  known-answer + sabotage fixtures run in smoke). Per arm, a recipe is
  ELIGIBLE iff the arm's seed-90 row under it is clean on the ARM-LOCAL
  conjuncts (`_arm_reasons`: both marginals >= MARGINAL_FLOOR; loss fell;
  unimodal variants alive — own-sense marginal >= floor, losses fell, slot
  within 0.5 +/- (NULL_GATE-0.5); swap fires >= SWAP_HURT somewhere). The
  selected recipe is the FIRST eligible in grid order. The claim metric
  (the arm's own slot accuracy) plays NO role in selection — the smoke
  fixture perturbs slot readings and asserts selection is unmoved.

  SCORED-AND-INELIGIBLE (SYSTEM.md, 0345f0d): an arm eligible NOWHERE on
  the grid still runs in the registered dispatch (at `base`), is measured
  on the same ruler and recorded — but it is excluded from the winner
  argmax, the ranking-stability clause and the arm-local VOID conjuncts,
  because its instruments are dead and a dead instrument's 0.5 certifies
  nothing (23rd audit B1). Its ineligibility is itself a recorded per-arm
  finding, never a silent 0.5. Two hard floors keep the comparison real:
  A0 ineligible -> VOID (no null, no claim); zero eligible trunk arms ->
  VOID (non-learners cannot arbitrate, T2.02).

  COST: N -> N x K on the pilot side — one kernel, K x _run_seed(90), each
  ~0.12-0.15 h on P100 by the probe's own record, ~0.7 h total — plus the
  registered 3-seed run under the selected per-arm recipes. Verdict gates
  DO NOT MOVE on the grid's account; every threshold above predates it.

  SEQUENCING: `run()` REFUSES (loudly, before run_spec, no ledger row)
  until the grid pilot is harvested and SELECTED is committed with its
  SELECTION RECORD. The grid pilot goes out DETACHED —
      scripts/launch_detached.sh /data/tmp/ub10_grid.log \
        /data/venvs/jackthelearner/bin/python -m \
        experiments.tests.ub_10_fusion_bakeoff grid_pilot
  — and ONLY after D1.0 clears the GPU queue (Review 2026-09-01 item 3: no
  second job beside it; the gpu lock serialises them anyway, but a launch
  that immediately queues behind a ~20 h lock is a watcher wasted).

SELECTION RECORD, seed 90, kernel jack-ladder-1788289788 (P100, 0.403 h,
2026-09-01 19:09-19:34 UTC; artifact /data/ub10_grid_pilot.json; selection
recomputed locally by `_select_recipes` from the artifact and it matches the
detached run's print). Per-recipe row-clean status across all six arms:
  base       NOT CLEAN: A2:marginal, A3:marginal   (the probe's fault, again)
  warmup     NOT CLEAN: A2:marginal, A3:marginal, A4:uni_marginal
  lolr       NOT CLEAN: A2:marginal, A4:marginal   (A3 fixed, A4 broken —
             the probe's recipe-sensitivity finding, reproduced)
  lolr_warm  CLEAN — all six arms: every marginal >= 0.975, every loss fell
             (A2 1.64->0.99, A3 1.89->1.13, A4 3.42->1.58), unimodal
             instruments alive, every max_swap_drop >= 0.95
  xlolr      NOT CLEAN: A4:marginal (slot 0.5125)
SELECTED (first eligible in GRID order per arm; slot played no role):
  A0 base, A1 base, A2 lolr_warm, A3 lolr, A4 base, A5 base — every arm
  eligible somewhere, so NO arm is SCORED-AND-INELIGIBLE and all six enter
  the verdict conjuncts. Note for the record, not for selection: lolr_warm
  is the single recipe clean for ALL six arms simultaneously, and A2 — the
  arm the probe said "learned its marginals under NO tested recipe" — learns
  under both untested grid cells (lolr_warm 0.975, xlolr 1.0). The probe's
  finding was about its two-cell grid, not about the arm. Verdict gates did
  not move on the pilot's account; seed 90 stays disjoint from {0,1,2}.

REGISTERED RUN RECORD, attempt 1, seeds {0,1,2}, kernel
jack-ladder-1788293396 (P100, 0.304 h, 2026-09-01 20:09-20:28 UTC; head
7768a6d; ledger row committed 75aafd5; _check replayed offline against the
recorded row and Status.VOID reproduces). VOID on the pre-registered
marginal floor — 'any arm below MARGINAL_FLOOR on a marginal task on any
seed' — with the rig otherwise fully green (canary, params within tol of
anchor 314886, dropped_frac 0, unimodal instruments alive everywhere,
uni_slot_dev_max 0.0, every ctrl swap fires). Two findings, both routed to
the Review (queue row ub10-seed-fragility-and-saturated-battery, 09-06):
  1. THE RECIPE SENSITIVITY IS ALSO SEED SENSITIVITY. The two grid-selected
     arms each collapsed on exactly one registered seed: A2 (lolr_warm)
     seed 0 vslot 0.5 / slot 0.5 (loss still fell — learn_ok held), A3
     (lolr) seed 1 vslot 0.7 / slot 0.5094. Both were clean at seed 90,
     the only seed the selection criterion may read. Third independent
     demonstration (pilot, probe, now registered seeds) that the dropout
     arms' training is basin-fragile; a per-seed re-selection would tune on
     registered seeds and a seed re-roll is run-until-pass — neither is a
     legal repair, so the repair is an ARM/TASK REDESIGN, the Review's.
  2. THE BATTERY SATURATES — FAIL-shaped had the marginals held. A0 sits
     at slot 1.0 on ALL three seeds; winner A1 median 1.0 ties it
     (top1_stable 0, paired_boot_lo -0.0104, ranking gap 0.0). The claim
     conjunct 'winner > A0 on EVERY seed' is unfalsifiable against an
     anchor at ceiling: at this budget the fused task is too easy for
     every healthy arm, so the run cannot discriminate trunk designs even
     when nothing collapses. (The docstring already pre-registered A0
     tying as FAIL; what is new is that A0 is at 1.0, not merely tied.)
Artifact re-fetched post-hoc: /data/tmp/ub10_out/ub10.json (the watcher's
tmpdir copy is ephemeral; kaggle kernels output re-fetches it). Do NOT
re-dispatch UB.10 unchanged — the marginal VOID will re-fire at the seeds'
pleasure and a clean draw would land on the saturated-anchor FAIL.

BATTERY REDESIGN — PARTS 2 AND 3 LANDED 2026-09-13; PART 1 IS STILL OWED
(ordered on `ub10-seed-fragility-and-saturated-battery`, 2026-09-08, DUE
2026-09-15). The order lists the defects in the wrong order of importance:
repairing seed fragility alone buys a run that still returns no verdict,
because the PASS conjunct "winner > A0 on every seed" cannot fire against a
saturated anchor. So the anchor's ceiling is repaired first, as a RIG gate.

  PART 2 — `A0_HEADROOM` = 0.05, PRE-REGISTERED HERE BEFORE ANY RUN. A0's
  slot accuracy must read <= 0.95 on EVERY registered seed or the run is
  VOID on the rig, checked immediately after `params_ok` and BEFORE any arm
  is read. Same shape as `D1.0`'s learning gate: a property of the VENUE,
  decided before competitors are scored. The margin is DECLARED, not fitted
  — 0.05 is comfortably above the ~0.028 s.e. of a 320-example test accuracy,
  so 0.95 is distinguishable from ceiling. No arm-facing bar moves:
  `WINNER_GATE` 0.75, `MARGINAL_FLOOR` 0.80, `NULL_GATE` 0.60, `SWAP_HURT`
  0.10 are all untouched, in both directions.

  REPLAY AGAINST THE RECORDED ROW, so the gate is not merely asserted:
  attempt 1 (impl_sha 890f99a0d7844095) recorded A0 slot [1.0, 1.0, 1.0],
  so `a0_slot_max` 1.0 vs the 0.95 bar, margin -0.05 -> the gate FIRES on
  the row as it stands, and fires EARLIER than `marginal_ok` (0.0), which
  is what actually voided that attempt. The run that "returned no verdict"
  would now refuse on the venue and say which venue fact it refused on.

  PART 3 — PER-ARM STABILITY, a SCORED DISQUALIFICATION. An arm must train
  on ALL registered seeds to hold a seat. Attempt 1's `learn_ok` was one
  all-arms-all-seeds conjunct, so one arm failing one seed VOIDed the whole
  run and the ledger named nobody: basin fragility HID the finding instead
  of being one. Now `arm_trained_all_seeds` is per arm, a failing arm is
  named in `disqualified_arms`, it is still measured and recorded, and it
  cannot win or carry a conjunct. `learn_ok` keeps its original population
  and meaning and is REPORTED; only its consequence changed. The ANCHOR is
  the one exception — if A0 does not train there is no null and the run is
  VOID, because a claim needs something to be better than. On attempt 1's
  row `learn_ok` was 1.0, so part 3 disqualifies nobody there; it is written
  for the fragility the row's own note predicts on re-draw.
  REFUSED, and named so nobody re-proposes them: the TRAINING-BUDGET CUT
  (it makes every arm worse so the picture looks interesting, and silently
  rewrites the claim to "fusion helps when undertrained") and SEED-LEVEL
  scored-and-ineligible (it lets an arm that failed a registered seed keep
  competing on the seeds where it did — a seed lottery wearing a conjunct's
  clothes). The disqualification is WHOLE-ARM.

  PART 1 — EXECUTED 2026-09-13, AND IT RETURNS A FORECLOSURE RATHER THAN
  THE RECODING IT ORDERED. The order asked for "composite / cross-modal-XOR
  slots", reasoning that "no single modality carries the answer" was the
  missing discriminating structure. THAT PREMISE IS FALSE OF THIS VENUE and
  the falsification is on this spec's own row:
    * STRUCTURAL. `slot` IS the cross-modal XOR already. `hns_scene`
      expands one nuisance draw into the four (large_slot, faller_slot)
      cells and `faller_radius` is R_LARGE iff faller_slot == large_slot,
      so `slot = XNOR(vslot, afell)` identically. Re-derived from the
      generator alone by `_venue_label_identity()` — no render, no audio,
      no torch — 2000/2000 episodes, 0 mismatches, all four cells realised.
    * EMPIRICAL. Attempt 1 recorded `uni_slot_dev_max` **0.0**: every
      unimodal variant of every arm sat at exactly 0.5 on slot, on every
      seed. The leak detector built for this purpose says no modality
      carries the answer, at zero deviation.
  WHAT ACTUALLY SATURATES IS THE TWO MARGINALS. A0 read `vslot` 1.0 and
  `afell` 1.0 (reconstructed from the row's own `ctrl_swap_drops`: a
  vision-swap cost of 1.0 on vslot forces pre-swap accuracy to 1.0, and an
  audio swap puts a binary marginal at chance). For ANY deterministic
  f(vslot, afell), an arm holding both bits holds f, so its accuracy is at
  least p + q - 1 — a union bound, no independence assumed. At p = q = 1.0
  that floor is 1.0, above the 0.95 `A0_HEADROOM` permits, WHATEVER f is.
  So THE WHOLE FAMILY OF LABEL RE-CODINGS IS FORECLOSED BY ARITHMETIC,
  including the `(vslot + 2*afell) % 4` composite offered as a starting
  point — a bijection of the two bits, sitting exactly at A0's existing 1.0
  (and, incidentally, breaking the binary task heads and the leak gate's
  chance-0.5 referent).
  THE GUARD THAT LANDS INSTEAD: `_assert_venue_not_foreclosed()`, called
  from `run()` BEFORE any dispatch, refusing on positive evidence only —
  the label must be a function of the two marginals AND the committed row's
  anchor marginals must force the bound above `A0_HEADROOM`. It is the
  2026-09-13 lesson's "cheap corollary" (replay the null's recorded values
  before dispatching) turned from a prohibition into a branch that returns
  non-zero, and it deliberately OUTLIVES `_BATTERY_REDESIGN_OWED`: deleting
  that constant does not clear this one. Red-first in `_foreclosure_fixture`
  (run by `smoke`, or alone via `... ub_10_fusion_bakeoff fixtures`, 0.3 s):
  it fires on the committed attempt-1 row and stands down at vslot 0.90.
  `marginal_per_arm_per_seed` and `a0_foreclosure_bound` are now recorded so
  the next row states this directly instead of needing reconstruction.
  NO BAR MOVED, in either direction.
  WHAT IS STILL OWED, and it is NOT this desk's to choose: a venue that
  costs a MARGINAL its headroom (p or q below ~0.95). The candidates are
  arms and SYSTEM.md law 3 forbids picking between them by argument, so it
  is routed as `ub10-part1-premise-false-marginals-are-what-saturate`.
  `run()` KEEPS REFUSING and `UB.11` stays blocked behind a real verdict.

COVERS: one brain / unison (claim)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..protocol import Ledger, Status, run_spec
from ..registry import BY_ID
from ..gpu import build_job, submit

# The claim inherits UB.9's certificate; every file it rests on hashes into
# impl_sha so drift goes stale loudly.
IMPL_DEPS = ["experiments/hns_scene.py", "experiments/tests/pg_7_hns_leakage.py",
             "experiments/tests/ub_9_heard_not_seen.py", "ContactAudio.py",
             "experiments/tests/t1_08_seed_variance.py",
             "experiments/tests/t1_14_seed_noise_published.py"]

SEEDS = [0, 1, 2]
PILOT_SEED = 90

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")
TRUNK_ARMS = ("A1", "A2", "A3", "A4", "A5")

# tokens: 48x48 pooled frame -> 6x6 patches of 8x8; 14 audio features
PATCH = 8
N_VTOK = 36
VTOK_DIM = PATCH * PATCH
N_ATOK = 14
N_TOK = N_VTOK + N_ATOK

D_BASE = 128                 # A1's width; the param anchor
DEPTH = 2                    # A1-A4 trunk depth; A0/A5 use 2 depth-1 experts
N_HEAD = 4
HEAD_HIDDEN = 2              # head MLP hidden = HEAD_HIDDEN * d
D_SCAN = tuple(range(48, 260, 4))
PARAM_TOL = 0.05

EPOCHS = 150
BATCH = 128
LR = 1e-3
WARMUP_FRAC = 0.0            # linear LR warmup over this fraction of steps
WEIGHT_DECAY = 1e-4
P_DROP = 0.25                # A2+ modality dropout
LAMBDA_AUX = 0.5             # A3 mse / A4 nce weight
T_NCE = 0.2
PROJ_DIM = 64

# Matched TUNING BUDGET (unpark disposition 2026-08-25; docstring). GRID is
# identical for every arm; its order is the only selection tie-break.
GRID = (("base",      1e-3, 0.00),
        ("warmup",    1e-3, 0.10),
        ("lolr",      3e-4, 0.00),
        ("lolr_warm", 3e-4, 0.10),
        ("xlolr",     1e-4, 0.00))
# Written by hand ONLY from a harvested grid-pilot artifact, with the
# SELECTION RECORD added to the docstring in the same commit: {arm: recipe
# name, or None = SCORED-AND-INELIGIBLE (runs at "base", excluded from the
# verdict conjuncts)}. None as a whole means the grid pilot has not run yet,
# and run() refuses.
SELECTED: dict | None = {"A0": "base", "A1": "base", "A2": "lolr_warm",
                         "A3": "lolr", "A4": "base", "A5": "base"}

MARGINAL_FLOOR = 0.80        # learning gate on the unimodally-decodable tasks
NULL_GATE = 0.60             # UB.9's chance + ~3.5 sigma at n_test = 320
WINNER_GATE = 0.75           # UB.9's fused bar, inherited

# ── the battery redesign (ordered 2026-09-08 on
# `ub10-seed-fragility-and-saturated-battery`; parts 2 and 3 land here) ──
#
# A0_HEADROOM — the ANCHOR must read strictly below ceiling on EVERY registered
# seed, or the run VOIDs ON THE RIG before any arm is scored. Attempt 1 recorded
# A0 slot = 1.0 on all three seeds, which makes the PASS conjunct "winner > A0 on
# every seed" UNSATISFIABLE BY ARITHMETIC: nothing can exceed a saturated
# anchor, so the battery certified nothing and said so nowhere. That is the same
# shape as `D1.0`'s learning gate — a property of the VENUE, checked before any
# competitor is read — and it is a strengthening: the run now refuses loudly
# where it used to return a quiet no-verdict. The margin is DECLARED, not fitted:
# 0.05 is one part in twenty of the scale, comfortably above the ~0.028 s.e. of a
# 320-example test accuracy, so a seed at 0.95 is distinguishable from ceiling.
# It does NOT move WINNER_GATE, MARGINAL_FLOOR or any bar an arm is scored on.
A0_HEADROOM = 0.05           # A0 slot acc must be <= 1.0 - A0_HEADROOM, per seed

# PART 1 — ORDERED AS "COMPOSITE / CROSS-MODAL-XOR SLOTS", AND ITS PREMISE IS
# FALSE OF THIS VENUE (builder, 2026-09-13; measured, not argued). The order's
# stated rationale is *"no single modality carries the answer — the
# discriminating structure a fusion battery is supposed to have"*. This venue
# ALREADY has that structure and already measured it:
#
#   (a) STRUCTURALLY. `slot` IS the cross-modal XOR. `hns_scene.draw_quad`
#       expands one nuisance draw into the four (large_slot, faller_slot) cells
#       and `faller_radius` returns R_LARGE iff faller_slot == large_slot, so
#       `afell = 1 iff slot == vslot`, i.e. `slot = XNOR(vslot, afell)` — an
#       identity over the generator, not a property of a trained model.
#       `_venue_label_identity()` re-derives it from `hns_scene` alone (no
#       render, no audio, no torch) and is asserted in `smoke`.
#   (b) EMPIRICALLY. Attempt 1 recorded `uni_slot_dev_max` **0.0**: every
#       unimodal variant of every arm read slot at exactly 0.5 on every seed.
#       The leak detector this spec built for the purpose says no modality
#       carries the answer, at zero deviation.
#
# SO THE SATURATION HAS A DIFFERENT CAUSE, and naming it correctly forecloses
# the ordered repair: both MARGINALS are saturated, so their XOR is too. A0 read
# `vslot` at 1.0 and `afell` at 1.0 on attempt 1 (reconstructed below from the
# row's own swap drops). For ANY deterministic label f(vslot, afell), an arm
# that reads both bits with accuracies p and q gets f right whenever it has both
# bits right, so its accuracy is **at least p + q - 1** — a union bound, no
# independence assumed. At p = q = 1.0 that floor is 1.0, above the 0.95 that
# A0_HEADROOM demands, WHATEVER f is.
#
# That is a foreclosure, not an opinion: **re-coding the label as a function of
# the two marginals cannot lower the anchor's ceiling.** It kills the specific
# composite the previous iteration offered as a starting point,
# `(vslot + 2*afell) % 4`, which is a bijection of the two bits and therefore
# sits exactly at A0's existing 1.0 — and it kills the family, so nobody needs
# to re-derive it per candidate. (It would also have broken two other things
# while buying nothing: the task heads are binary, and the unimodal leak gate is
# declared against chance 0.5.)
#
# THE HONEST REPAIR IS A VENUE THAT COSTS A MARGINAL ITS HEADROOM — p or q must
# come down — and the candidates for that are ARMS, not a choice this desk may
# make by argument (SYSTEM.md law 3). Routed to the Review as
# `ub10-part1-premise-false-marginals-are-what-saturate`. `run()` KEEPS REFUSING
# until that lands: a dispatch under a foreclosed label is a guaranteed rig VOID
# and the refusal is part of the gate, not a nuisance beside it.
# PART 1 LANDED 2026-11-12 (ORDERS J4): the Review's 2026-09-29 ruling on
# `ub10-part1-premise-false-marginals-are-what-saturate` ordered a bakeoff over
# (a) a shorter audio observation window and (c) per-sense nuisance noise at a
# declared, matched level; criterion: at least one marginal at <= 0.95 with
# `slot = XNOR(vslot, afell)` intact. The CPU audio-side probe
# (`experiments/ub10_venue_probe.py`, PILOT seed 90 only, 1600 episodes, 0 XNOR
# mismatches; c940397) measured: (a) CANNOT do it alone — afell 1.0 at every
# window from 100 ms down to 1.25 ms, logreg and MLP. (c) at the full window:
# sd 2.0 -> 0.960/0.944 (edge), sd 2.5 -> 0.919/0.878, sd 3.0 -> 0.864/0.834
# and 0.861/0.819 on a second noise draw — i.e. sd 3 sits ON the 0.80 learning
# floor (MARGINAL_FLOOR) and would disqualify arms for a venue reason. sd 2.5
# is the one level measured inside [0.80, 0.95] on both probes with margin both
# sides, so arm (c) at VENUE_NOISE_SD = 2.5 is the venue. Declared here, from
# the seed-90 pilot, BEFORE any registered seed is read; no bar moves
# (WINNER_GATE, MARGINAL_FLOOR, NULL_GATE, A0_HEADROOM, SWAP_HURT unchanged).
#
# MATCHED means: the same sd in units of each sense's OWN train-set standard
# deviation, per feature — audio's 14 standardised features get N(0, 2.5^2);
# each vision patch element gets N(0, (2.5 * its train std)^2) (constant
# pixels have std 0 and get none: they carry nothing to hide). One fixed draw
# per EPISODE from a seed-keyed stream disjoint from the data-order stream, so
# noise is part of the observation (the swap ablation moves it with its
# episode) and every arm sees identical inputs. Vision almost certainly keeps
# vslot near 1.0 (36x64 redundant pixels average the noise out); the union
# bound needs only ONE marginal down, and the guard below checks it with a
# number, not this paragraph.
VENUE_NOISE_SD = 2.5
# THE MATCHED PREMISE WAS FALSIFIED (ORDERS J4, 2026-11-12). The seed-90 GPU
# pilot at matched 2.5 (Colab T4, 399 s; experiments/ub10_venue_pilot.json):
# vision did NOT average the noise out — vslot A0 0.756, A1 0.797, A2 0.728,
# A3 0.722, A4 0.613, A5 0.769; every unimodal-vision variant 0.74-0.79 — so
# all six arms are ineligible (marginal + uni_marginal), i.e. a dispatch would
# VOID on the learning gate for a VENUE reason. Train loss fell to ~4e-4 while
# test sat at ~0.7: the nets memorise the fixed per-episode draw. afell read
# 0.83-0.88 (A0 0.831, 0.03 above the floor). So the audio and vision levels
# are now declared separately (`VENUE_VISION_SD`), and the next venue is chosen
# by `_select_venue` from a seed-90 sweep over VENUE_SWEEP, under a rule written
# BEFORE the sweep was read. Bars unchanged.
# SWEEP HARVESTED 2026-11-13 (Colab T4, /data/ub10_venue_sweep.json; seed 90
# only, no registered seed read). `_select_venue` applied as declared:
#   (2.0,2.0) fails: A4 marginal (vslot .644), margin -.156
#   (2.0,1.0) fails: A4 marginal (vslot .750)
#   (2.5,0.0) qualifies, margin .0719 (floor .0719, A0 headroom .0844)  <- CHOSEN
#   (2.0,0.0) qualifies, margin .0125 (A0 slot .9375 vs ceiling .95)
# So vision is clean and audio alone carries the union bound (vslot ~1.0 for
# every arm; afell .87-.92). A0 train loss .21 vs ~4e-4 at matched 2.5: the
# memorise-the-draw gap is smaller here but the fixed per-episode draw is
# still a known property of the venue, not a thing to tune. Bars unchanged.
VENUE_VISION_SD = 0.0        # vision's level, in units of its own train std
# (audio_sd, vision_sd), in the order a tie is broken. Matched-but-lower first,
# then progressively less vision noise; audio alone can carry the union bound.
VENUE_SWEEP = ((2.0, 2.0), (2.0, 1.0), (2.5, 0.0), (2.0, 0.0))
NOISE_STREAM = 104729        # RandomState(seed * NOISE_STREAM + 17)
# A pilot at THIS venue writes its A0 marginals here (committed by hand with
# the pilot's numbers); `_assert_venue_not_foreclosed` reads it when the
# ledger row belongs to a different venue.
VENUE_PILOT = Path(__file__).resolve().parents[1] / "ub10_venue_pilot.json"
SWAP_HURT = 0.10             # a sense's swap must cost at least this, somewhere
SWAP_ROLL = 37               # coprime with 4-per-quad blocks: crosses quads
DROP_MAX = 0.02              # UB.9's whole-quad drop budget
N_BOOT = 1000

TASKS = ("slot", "vslot", "afell")


# ── part 1: the venue's label identity, and the foreclosure it implies ────

def _venue_label_identity(n_quads: int = 500, seed: int = 12345) -> dict:
    """Re-derive `slot = XNOR(vslot, afell)` from `hns_scene` alone.

    Deliberately cheap and dependency-free: `draw_quad` returns dataclasses and
    `faller_radius` is a property, so this touches no renderer, no audio synth
    and no torch. It is a statement about the GENERATOR, which is what makes it
    a foreclosure rather than a measurement of one trained model.
    """
    from ..hns_scene import draw_quad

    rng = np.random.RandomState(seed)
    n = mismatch = 0
    cells = set()
    for _ in range(n_quads):
        for ep in draw_quad(rng):
            v, s = int(ep.large_slot), int(ep.faller_slot)
            a = int(ep.faller_radius > 0.18)      # UB.9's own `y_large_fell`
            cells.add((v, a, s))
            n += 1
            mismatch += int(s != (v if a else 1 - v))
    return {"n_episodes": n, "mismatches": mismatch,
            "slot_is_xnor": mismatch == 0, "cells": sorted(cells)}


def _pilot_venue(rec: dict) -> tuple:
    """(audio_sd, vision_sd) of a venue record. Records written before the two
    levels were split carry only `venue_noise_sd`, which was then MATCHED."""
    a = float(rec.get("venue_noise_sd", -1))
    return (a, float(rec.get("venue_vision_sd", a)))


def _marginal_foreclosure_bound(p: float, q: float) -> float:
    """Union bound on an arm's accuracy over ANY deterministic f(vslot, afell).

    An arm reading vslot at `p` and afell at `q` has both bits right with
    probability >= p + q - 1, and whenever it has both bits it has f. No
    independence is assumed and none is available. This is a FLOOR on the
    anchor, so it is the right side of the inequality for a refusal: if the
    floor already exceeds what A0_HEADROOM permits, no choice of f can help.
    """
    return max(0.0, p + q - 1.0)


def _a0_marginals_from_row(row: dict) -> tuple[dict, str]:
    """A0's per-sense marginal accuracies from a committed UB.10 ledger row.

    Prefers `marginal_per_arm_per_seed`, which this module now records. Attempt
    1 predates that key, so there is a documented fallback: its `ctrl_swap_drops`
    record A0's vision-swap cost on `vslot` as 1.0 and its audio-swap cost on
    `afell` as 0.5. A drop of 1.0 forces pre-swap accuracy to 1.0 (accuracy
    cannot go below 0), and a swapped audio stream puts a binary marginal at
    chance, so 0.5 + 0.5 = 1.0. The provenance string is returned so a refusal
    can say which of the two it used rather than presenting an inference as a
    reading.
    """
    m = row.get("metrics", {})
    per = m.get("marginal_per_arm_per_seed")
    if isinstance(per, dict) and "A0" in per:
        a0 = per["A0"]
        return ({t: float(min(a0[t])) for t in ("vslot", "afell")},
                "recorded (`marginal_per_arm_per_seed`)")
    drops = row.get("control_metrics", {}).get("ctrl_swap_drops", {})
    d = drops.get("A0")
    if not d:
        return ({}, "unavailable")
    return ({"vslot": float(d["vision"]["vslot"]),
             "afell": float(d["audio"]["afell"]) + 0.5},
            "reconstructed from `ctrl_swap_drops` (vision-swap cost on vslot "
            "is a lower bound that forces pre-swap accuracy; audio swap puts a "
            "binary marginal at chance 0.5)")


def _assert_venue_not_foreclosed() -> None:
    """REFUSE a dispatch whose verdict the venue has already decided.

    This is the 2026-09-13 lesson (*"a saturated NULL makes the claim's own
    conjunct unsatisfiable"*) made mechanical. That lesson's cheap corollary was
    a REPLAY somebody has to remember to do; a prohibition nobody reads is not a
    guard (LESSONS.md, 2026-09-13: prohibition / warning / refusal). This is the
    branch that returns non-zero.

    It fires only on POSITIVE evidence, from this spec's own committed row:
    the label must be a deterministic function of the two marginals (structural,
    `_venue_label_identity`) AND the anchor's recorded marginal floor must
    already exceed what `A0_HEADROOM` permits. A venue that costs a marginal its
    headroom clears this by arithmetic, with no bar moved in either direction.
    """
    ident = _venue_label_identity(n_quads=120)
    if not ident["slot_is_xnor"]:
        return        # the label is no longer a function of the two marginals
    try:
        row = json.loads(
            (Path(__file__).resolve().parents[1] / "ledger.json").read_text()
        )["results"].get("UB.10")
    except Exception:
        return        # no committed row to replay: nothing positive to refuse on
    if not row:
        return
    rm = row.get("metrics", {})
    row_venue = float(rm.get("venue_noise_sd", 0.0))
    row_vvenue = float(rm.get("venue_vision_sd", row_venue))
    if (row_venue, row_vvenue) != (VENUE_NOISE_SD, VENUE_VISION_SD):
        # The committed row measured a DIFFERENT venue, so its marginals say
        # nothing about this one — and "nothing" is not "clear" (LESSONS_CORE
        # 11). This venue must show its own anchor marginals first: the seed-90
        # pilot (`... ub_10_fusion_bakeoff pilot`) writes them to VENUE_PILOT.
        try:
            pil = json.loads(VENUE_PILOT.read_text())
        except Exception:
            pil = None
        if not pil or _pilot_venue(pil) != (VENUE_NOISE_SD, VENUE_VISION_SD):
            raise SystemExit(
                "UB.10 REFUSES: the committed row (attempt "
                f"{row.get('attempt')}) measured venue_noise_sd {row_venue}, "
                f"this code's venue is ({VENUE_NOISE_SD}, {VENUE_VISION_SD}) "
                "(audio, vision), and no pilot record at "
                f"this venue exists ({VENUE_PILOT.name}). Run the seed-90 "
                "pilot first (`python -m experiments.tests.ub_10_fusion_bakeoff"
                " pilot`), commit its record, then dispatch. No ledger row is "
                "written by this refusal.")
        # A pilot that already shows arms failing the learning gate at this
        # venue predicts a rig VOID as surely as a saturated anchor does.
        inel = sorted(a for a, ok in pil.get("eligible", {}).items() if not ok)
        if inel:
            raise SystemExit(
                f"UB.10 REFUSES: the seed-90 pilot at this venue "
                f"({VENUE_NOISE_SD}, {VENUE_VISION_SD}) found arms INELIGIBLE: "
                f"{inel} — the registered run would VOID on the learning gate "
                "for a venue reason. Pick a venue with `venue_sweep` / "
                "`_select_venue` first. No ledger row is written by this "
                "refusal.")
        row = dict(pil, metrics={"marginal_per_arm_per_seed": {
            "A0": {t: [pil["a0"][t]] for t in ("vslot", "afell")}}})
    marg, prov = _a0_marginals_from_row(row)
    if not marg:
        return
    bound = _marginal_foreclosure_bound(marg["vslot"], marg["afell"])
    if bound <= 1.0 - A0_HEADROOM:
        return
    raise SystemExit(
        "UB.10 REFUSES: the venue has already decided the verdict.\n"
        f"  `slot` = XNOR(vslot, afell) — structural in hns_scene "
        f"({ident['n_episodes']} episodes, {ident['mismatches']} mismatches).\n"
        f"  A0 marginals, {prov}: vslot {marg['vslot']:.4f}, "
        f"afell {marg['afell']:.4f} (attempt {row.get('attempt')}, "
        f"{row.get('ran_at')}).\n"
        f"  Union bound on A0 over ANY f(vslot, afell): >= {bound:.4f}, "
        f"against the {1.0 - A0_HEADROOM:.2f} that A0_HEADROOM permits.\n"
        "  So no re-coding of the label can restore the anchor's headroom, and "
        "the run would VOID on the rig. The repair must cost a MARGINAL its "
        "headroom; the candidates are arms and the choice is the Review's "
        "(`ub10-part1-premise-false-marginals-are-what-saturate`). No ledger "
        "row is written by this refusal.")


# ── data: UB.9's certified rig, re-tokenised ─────────────────────────────

def _episode_tensors(seed: int):
    """Per-episode arrays from UB.9's cached generator: vision patches
    [N,36,64], audio features [N,14] (standardised by TRAIN stats), the three
    labels, quad ids, and the split. Train/test split is UB.9's own: the last
    N_TEST_QUADS quads are test, split by quad so no nuisance draw straddles
    the boundary."""
    from . import ub_9_heard_not_seen as ub9

    d = ub9._data_for(seed)
    quads = d["quad"]
    n = len(d["y"])
    frames = np.stack([d["frames"][(int(quads[i]), int(d["large_slot"][i]))]
                       for i in range(n)])                     # [N,48,48]
    side = frames.shape[1] // PATCH
    patches = (frames.reshape(n, side, PATCH, side, PATCH)
               .transpose(0, 1, 3, 2, 4).reshape(n, side * side, VTOK_DIM)
               .astype(np.float32))
    test_q = np.unique(quads)[-ub9.N_TEST_QUADS:]
    te = np.isin(quads, test_q)
    tr = ~te

    Xa = d["audio"].astype(np.float32)
    mu, sd = Xa[tr].mean(0), Xa[tr].std(0)
    sd[sd < 1e-9] = 1.0
    Xa = (Xa - mu) / sd

    # Part 1's venue (VENUE_NOISE_SD, declared above): matched per-sense noise.
    # Both draws are always taken, audio first, so the stream (and the 2.5/2.5
    # pilot) reproduces whatever the two levels are.
    if VENUE_NOISE_SD > 0 or VENUE_VISION_SD > 0:
        nr = np.random.RandomState(seed * NOISE_STREAM + 17)
        Xa = (Xa + VENUE_NOISE_SD * nr.randn(*Xa.shape)).astype(np.float32)
        psd = patches[tr].std(0)                               # [36,64]
        patches = (patches + VENUE_VISION_SD * psd[None]
                   * nr.randn(*patches.shape)).astype(np.float32)

    return {
        "Xv": patches, "Xa": Xa,
        "y": {"slot": d["y"].astype(np.int64),
              "vslot": d["large_slot"].astype(np.int64),
              "afell": d["y_large_fell"].astype(np.int64)},
        "quad": quads, "tr": tr, "te": te,
        "dropped_frac": d["dropped_frac"],
        "vmean_tok": patches[tr].mean(0),      # [36,64] train-mean vision
        "amean_tok": Xa[tr].mean(0),           # [14]    train-mean audio (~0)
    }


# ── the arms ─────────────────────────────────────────────────────────────

def _build_arm(arm: str, d: int, seed_init: int):
    """One arm at width d. Structure is fixed per arm; only d varies for the
    param match. Returns an nn.Module whose forward(v, a, mode, gen) yields
    (task_logits, extras)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed_init)

    def enc_layer(dm):
        return nn.TransformerEncoderLayer(
            d_model=dm, nhead=N_HEAD, dim_feedforward=2 * dm,
            dropout=0.0, batch_first=True, norm_first=True)

    class Stem(nn.Module):
        """Identical token interface for every arm: patch/scalar projections,
        positional + modality-ID embeddings."""

        def __init__(self):
            super().__init__()
            self.pv = nn.Linear(VTOK_DIM, d)
            self.pa = nn.Linear(1, d)
            self.pos = nn.Parameter(torch.randn(N_TOK, d) * 0.02)
            self.mod = nn.Parameter(torch.randn(2, d) * 0.02)

        def forward(self, v, a):
            tv = self.pv(v) + self.pos[:N_VTOK] + self.mod[0]
            ta = (self.pa(a.unsqueeze(-1))
                  + self.pos[N_VTOK:] + self.mod[1])
            return tv, ta

    class Heads(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d_in, HEAD_HIDDEN * d),
                                     nn.ReLU())
            self.task = nn.ModuleDict(
                {t: nn.Linear(HEAD_HIDDEN * d, 2) for t in TASKS})

        def forward(self, z):
            h = self.mlp(z)
            return {t: self.task[t](h) for t in TASKS}

    class Trunk(nn.Module):
        """A1-A4: one shared transformer over all tokens + CLS."""

        def __init__(self):
            super().__init__()
            self.stem = Stem()
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.enc = nn.TransformerEncoder(enc_layer(d), DEPTH)
            self.heads = Heads(d)
            if arm in ("A2", "A3", "A4"):
                self.missing = nn.Parameter(torch.randn(2, d) * 0.02)
            if arm == "A3":
                self.mask_tok = nn.Parameter(torch.randn(2, d) * 0.02)
                self.aux_v = nn.Linear(d, VTOK_DIM)
                self.aux_a = nn.Linear(d, 1)
            if arm == "A4":
                self.proj_v = nn.Linear(d, PROJ_DIM)
                self.proj_a = nn.Linear(d, PROJ_DIM)

        def _run(self, tv, ta):
            B = tv.shape[0]
            x = torch.cat([self.cls.expand(B, 1, d), tv, ta], dim=1)
            out = self.enc(x)
            return out[:, 0], out[:, 1:1 + N_VTOK], out[:, 1 + N_VTOK:]

        def forward(self, v, a, train_mode=False, gen=None):
            tv, ta = self.stem(v, a)
            if train_mode and arm in ("A2", "A3", "A4"):
                B = tv.shape[0]
                # one uniform per sample: drop vision below P_DROP, audio
                # above 1-P_DROP — exact rate each, never both at once.
                u = torch.rand(B, generator=gen).to(tv.device)
                drop_v = u < P_DROP
                drop_a = u > 1.0 - P_DROP
                tv = torch.where(drop_v[:, None, None],
                                 (self.missing[0] + self.stem.pos[:N_VTOK]
                                  ).expand(B, N_VTOK, d), tv)
                ta = torch.where(drop_a[:, None, None],
                                 (self.missing[1] + self.stem.pos[N_VTOK:]
                                  ).expand(B, N_ATOK, d), ta)
            z, ov, oa = self._run(tv, ta)
            return self.heads(z), (z, ov, oa, tv, ta)

        def aux_masked(self, v, a, which: int):
            """A3: modality `which` (0=vision, 1=audio) fully masked; linear
            heads reconstruct its raw content from trunk outputs."""
            tv, ta = self.stem(v, a)
            B = tv.shape[0]
            if which == 0:
                tv = (self.mask_tok[0] + self.stem.pos[:N_VTOK]
                      ).expand(B, N_VTOK, d)
            else:
                ta = (self.mask_tok[1] + self.stem.pos[N_VTOK:]
                      ).expand(B, N_ATOK, d)
            _, ov, oa = self._run(tv, ta)
            if which == 0:
                return ((self.aux_v(ov) - v) ** 2).mean()
            return ((self.aux_a(oa).squeeze(-1) - a) ** 2).mean()

    class TwoExpert(nn.Module):
        """A0 (concat head) and A5 (routed mix): per-modality depth-1
        encoders with private CLS tokens."""

        def __init__(self):
            super().__init__()
            self.stem = Stem()
            self.cls_v = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.cls_a = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.enc_v = nn.TransformerEncoder(enc_layer(d), 1)
            self.enc_a = nn.TransformerEncoder(enc_layer(d), 1)
            if arm == "A5":
                self.router = nn.Linear(d, 2)
                self.heads = Heads(d)
            else:
                self.heads = Heads(2 * d)

        def forward(self, v, a, train_mode=False, gen=None):
            tv, ta = self.stem(v, a)
            B = tv.shape[0]
            zv = self.enc_v(torch.cat([self.cls_v.expand(B, 1, d), tv], 1))[:, 0]
            za = self.enc_a(torch.cat([self.cls_a.expand(B, 1, d), ta], 1))[:, 0]
            if arm == "A5":
                w = torch.softmax(
                    self.router(torch.cat([tv, ta], 1).mean(1)), dim=-1)
                z = w[:, :1] * zv + w[:, 1:] * za
            else:
                z = torch.cat([zv, za], dim=-1)
            return self.heads(z), (z, None, None, tv, ta)

    return (TwoExpert() if arm in ("A0", "A5") else Trunk())


_WIDTH_CACHE: dict = {}


def _matched_width(arm: str) -> tuple:
    """Scan widths for the closest param count to A1@D_BASE. Deterministic,
    cheap (CPU instantiation only), cached per process."""
    if arm not in _WIDTH_CACHE:
        target = _WIDTH_CACHE.get("_target")
        if target is None:
            target = sum(p.numel()
                         for p in _build_arm("A1", D_BASE, 0).parameters())
            _WIDTH_CACHE["_target"] = target
        if arm == "A1":
            _WIDTH_CACHE[arm] = (D_BASE, target)
        else:
            best = None
            for dd in D_SCAN:
                n = sum(p.numel()
                        for p in _build_arm(arm, dd, 0).parameters())
                if best is None or abs(n - target) < abs(best[1] - target):
                    best = (dd, n)
            _WIDTH_CACHE[arm] = best
    return _WIDTH_CACHE[arm]


# ── training: matched steps, matched data order ──────────────────────────

def _train_arm(arm: str, seed: int, data: dict, perms: list,
               device: str, unimodal: str | None = None,
               lr: float | None = None,
               warmup_frac: float | None = None) -> dict:
    """Train one arm (or its unimodal variant) and evaluate the battery.
    `unimodal='vision'|'audio'` clamps the OTHER modality's raw input to its
    train mean everywhere (train and eval) — the ensemble construction.
    `lr`/`warmup_frac` are the arm's recipe (matched-budget grid); None
    falls back to the module defaults (the `base` recipe)."""
    import torch

    lr = LR if lr is None else lr
    warmup_frac = WARMUP_FRAC if warmup_frac is None else warmup_frac

    torch.set_num_threads(2)
    d, n_params = _matched_width(arm)
    arm_idx = ARMS.index(arm)
    variant = {"vision": 1, "audio": 2, None: 0}[unimodal]
    net = _build_arm(arm, d, seed * 1009 + arm_idx * 101 + variant * 7)
    net = net.to(device).train()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 60013 + arm_idx * 977 + variant * 31)

    tr = np.where(data["tr"])[0]
    te = np.where(data["te"])[0]

    def tensors(idx):
        v = data["Xv"][idx].copy()
        a = data["Xa"][idx].copy()
        if unimodal == "vision":
            a[:] = data["amean_tok"]
        elif unimodal == "audio":
            v[:] = data["vmean_tok"]
        return (torch.tensor(v, device=device),
                torch.tensor(a, device=device))

    Vtr, Atr = tensors(tr)
    ytr = {t: torch.tensor(data["y"][t][tr], device=device) for t in TASKS}
    quad_tr = torch.tensor(data["quad"][tr], device=device)

    opt = torch.optim.Adam(net.parameters(), lr=lr,
                           weight_decay=WEIGHT_DECAY)
    ce = torch.nn.CrossEntropyLoss()
    total_steps = len(perms) * int(np.ceil(len(perms[0]) / BATCH))
    warm_steps = int(round(warmup_frac * total_steps))
    step_i = 0
    losses = []
    for perm in perms:
        for i in range(0, len(perm), BATCH):
            if warm_steps:
                lr_now = lr * min(1.0, (step_i + 1) / warm_steps)
                for g in opt.param_groups:
                    g["lr"] = lr_now
            step_i += 1
            b = torch.tensor(perm[i:i + BATCH], device=device)
            v, a = Vtr[b], Atr[b]
            logits, (_, _, _, _, _) = net(v, a, train_mode=True, gen=gen)
            loss = sum(ce(logits[t], ytr[t][b]) for t in TASKS)
            if arm == "A3" and unimodal is None:
                which = int(torch.rand(1, generator=gen).item() < 0.5)
                loss = loss + LAMBDA_AUX * net.aux_masked(v, a, which)
            if arm == "A4" and unimodal is None:
                _, (_, ov, oa, _, _) = net(v, a)
                pv = torch.nn.functional.normalize(net.proj_v(ov.mean(1)), dim=-1)
                pa = torch.nn.functional.normalize(net.proj_a(oa.mean(1)), dim=-1)
                sim = pv @ pa.T / T_NCE
                q = quad_tr[b]
                pos = (q[:, None] == q[None, :])
                has_pos = pos.any(1)
                if bool(has_pos.any()):
                    lsm = torch.log_softmax(sim, dim=1)
                    nce = -(lsm[pos].sum() / pos.sum())
                    loss = loss + LAMBDA_AUX * nce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))

    net.eval()

    def probs(V, A):
        with torch.no_grad():
            out = {}
            for i in range(0, len(V), 512):
                logits, _ = net(V[i:i + 512], A[i:i + 512])
                for t in TASKS:
                    out.setdefault(t, []).append(
                        torch.softmax(logits[t], -1).cpu().numpy())
            return {t: np.concatenate(out[t]) for t in TASKS}

    Vte, Ate = tensors(te)
    p = probs(Vte, Ate)
    yte = {t: data["y"][t][te] for t in TASKS}
    acc = {t: float((p[t].argmax(1) == yte[t]).mean()) for t in TASKS}

    row = {
        "d": d, "n_params": int(n_params),
        "acc": {t: round(acc[t], 4) for t in TASKS},
        "loss_first": round(float(np.mean(losses[:max(1, len(losses) // 4)])), 4),
        "loss_last": round(float(np.mean(losses[-max(1, len(losses) // 4):])), 4),
        "probs_slot": p["slot"][:, 1].round(4).tolist(),
        "slot_correct": (p["slot"].argmax(1) == yte["slot"]
                         ).astype(int).tolist(),
    }
    if unimodal is None:
        # cross-episode SWAP per sense: roll the sense's raw rows so every
        # episode reads another quad's stream; everything else intact.
        swaps = {}
        for sense in ("vision", "audio"):
            Vs = Vte.roll(SWAP_ROLL, 0) if sense == "vision" else Vte
            As = Ate.roll(SWAP_ROLL, 0) if sense == "audio" else Ate
            ps = probs(Vs, As)
            swaps[sense] = {t: round(acc[t] - float(
                (ps[t].argmax(1) == yte[t]).mean()), 4) for t in TASKS}
        row["swap_drop"] = swaps
    return row


def _run_seed(seed: int, device: str,
              recipes: dict | None = None) -> dict:
    """Everything for one seed: data, 6 arms, 12 unimodal variants, swaps.
    `recipes` maps arm -> (lr, warmup_frac); an arm's unimodal variants train
    under the SAME recipe as the arm — they are that arm's instruments.
    None means the module defaults for every arm (the pre-grid behaviour,
    kept so remote_recipe_probe's globals()-override path still works)."""
    from . import ub_9_heard_not_seen as ub9

    data = _episode_tensors(seed)
    eye = ub9.get_eye()
    n_tr = int(data["tr"].sum())
    order_rng = np.random.RandomState(seed * 77 + 3)
    perms = [order_rng.permutation(n_tr) for _ in range(EPOCHS)]

    arms_out = {}
    for arm in ARMS:
        lr, wf = (recipes[arm] if recipes else (None, None))
        full = _train_arm(arm, seed, data, perms, device,
                          lr=lr, warmup_frac=wf)
        uni_v = _train_arm(arm, seed, data, perms, device, unimodal="vision",
                           lr=lr, warmup_frac=wf)
        uni_a = _train_arm(arm, seed, data, perms, device, unimodal="audio",
                           lr=lr, warmup_frac=wf)
        pv = np.asarray(full.pop("probs_slot"))
        pv_v = np.asarray(uni_v.pop("probs_slot"))
        pv_a = np.asarray(uni_a.pop("probs_slot"))
        te_y = data["y"]["slot"][data["te"]]
        ens = ((pv_v + pv_a) / 2.0 > 0.5).astype(int)
        full["ens_slot"] = round(float((ens == te_y).mean()), 4)
        full["uni_vision_slot"] = uni_v["acc"]["slot"]
        full["uni_audio_slot"] = uni_a["acc"]["slot"]
        # Liveness of the leak gate's own instruments (23rd audit, B1): a
        # constant predictor also reads exactly 0.5 on slot, so each unimodal
        # variant must demonstrably learn its own sense's marginal task for
        # its slot reading to mean anything.
        full["uni_vision_vslot"] = uni_v["acc"]["vslot"]
        full["uni_audio_afell"] = uni_a["acc"]["afell"]
        full["uni_vision_loss"] = [uni_v["loss_first"], uni_v["loss_last"]]
        full["uni_audio_loss"] = [uni_a["loss_first"], uni_a["loss_last"]]
        _ = pv  # per-episode slot probabilities live in slot_correct
        arms_out[arm] = full
        print("ARM_DONE", seed, arm, json.dumps(full["acc"]), flush=True)

    return {
        "seed": seed,
        "canary_ok": bool(eye.canary() == eye._canary_ref),
        "dropped_frac": round(float(data["dropped_frac"]), 4),
        "quads_test": data["quad"][data["te"]].astype(int).tolist(),
        "arms": arms_out,
    }


def remote_run(seeds: list, recipes: dict | None = None) -> dict:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rec = ({a: tuple(recipes[a]) for a in ARMS} if recipes else None)
    out = {"gpu": (torch.cuda.get_device_name(0) if device == "cuda"
                   else "cpu"),
           "widths": {a: list(_matched_width(a)) for a in ARMS},
           "seeds": []}
    for seed in seeds:
        row = _run_seed(seed, device, recipes=rec)
        out["seeds"].append(row)
        print("SEED_DONE", seed, flush=True)
    return out


def remote_venue_sweep(venues: list, recipes: dict | None = None) -> dict:
    """Runs REMOTELY. Seed-90 pilot of all six arms at each (audio_sd,
    vision_sd) in `venues`. The rendered world is cached per seed by UB.9, so
    only the noise and the trainings repeat. Measures; `_select_venue` chooses
    on the LOCAL side."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rec = ({a: tuple(recipes[a]) for a in ARMS} if recipes else None)
    out = {"gpu": (torch.cuda.get_device_name(0) if device == "cuda"
                   else "cpu"),
           "widths": {a: list(_matched_width(a)) for a in ARMS},
           "venues": []}
    g = globals()
    keep = (g["VENUE_NOISE_SD"], g["VENUE_VISION_SD"])
    try:
        for a_sd, v_sd in venues:
            g["VENUE_NOISE_SD"], g["VENUE_VISION_SD"] = float(a_sd), float(v_sd)
            row = _run_seed(PILOT_SEED, device, recipes=rec)
            out["venues"].append({"venue": [float(a_sd), float(v_sd)],
                                  "seed_row": row})
            print("VENUE_DONE", a_sd, v_sd, flush=True)
    finally:
        g["VENUE_NOISE_SD"], g["VENUE_VISION_SD"] = keep
    return out


def remote_grid_pilot() -> dict:
    """Runs REMOTELY. The matched-tuning-budget grid at seed 90: every GRID
    recipe applied uniformly to all six arms through the full _run_seed (18
    trainings each), so eligibility is read from the same instruments the
    registered run gates on. Selection happens on the LOCAL side, from the
    artifact, by `_select_recipes` — this function measures, it does not
    choose."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"gpu": (torch.cuda.get_device_name(0) if device == "cuda"
                   else "cpu"),
           "widths": {a: list(_matched_width(a)) for a in ARMS},
           "recipes": {}}
    for name, lr, wf in GRID:
        uniform = {a: (lr, wf) for a in ARMS}
        out["recipes"][name] = _run_seed(PILOT_SEED, device, recipes=uniform)
        print("RECIPE_DONE", name, flush=True)
    return out


# ── GPU submission (one per spec — module cache, T2.01 pattern) ──────────
JOB = r'''
import os as _o
_o.environ["MUJOCO_GL"] = "egl"   # preamble sets "disabled"; this job renders
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, "-m", "pip", "install", "mujoco==3.11.0"],
        check=True)
import json
from experiments.tests.ub_10_fusion_bakeoff import remote_run
out = remote_run(__SEEDS__, recipes=__RECIPES__)
json.dump(out, open(_o.path.join(_o.environ["JACK_OUT"], "ub10.json"), "w"))
print("JACKRESULT " + json.dumps(out), flush=True)
print("DONE", out["gpu"], flush=True)
'''

JOB_SWEEP = r'''
import os as _o
_o.environ["MUJOCO_GL"] = "egl"   # preamble sets "disabled"; this job renders
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, "-m", "pip", "install", "mujoco==3.11.0"],
        check=True)
import json
from experiments.tests.ub_10_fusion_bakeoff import remote_venue_sweep
out = remote_venue_sweep(__VENUES__, recipes=__RECIPES__)
json.dump(out, open(_o.path.join(_o.environ["JACK_OUT"], "ub10.json"), "w"))
print("JACKRESULT " + json.dumps(out), flush=True)
print("DONE", out["gpu"], flush=True)
'''

_CACHE: dict = {}


def _submit(seeds: list, prefer: str = "kaggle",
            venues: list | None = None) -> dict:
    from .t1_14_seed_noise_published import _payload_from_stdout
    rec = {a: list(_recipe_params(SELECTED)[a]) for a in ARMS}
    if venues is None:
        body = (JOB.replace("__SEEDS__", repr(list(seeds)))
                   .replace("__RECIPES__", repr(rec)))
        n_units = len(seeds)
    else:
        body = (JOB_SWEEP.replace("__VENUES__", repr([list(v) for v in venues]))
                         .replace("__RECIPES__", repr(rec)))
        n_units = len(venues)
    job = build_job(body)
    res = submit(job, prefer=prefer,
                 est_hours=round(0.20 + 0.35 * n_units, 2),
                 timeout_s=2400 + 1500 * n_units,
                 fetch=["ub10.json"])
    # Whole stdout to disk before anything can fail (T1.14 attempt 2 lost
    # 1.10 GPU-h to a Colab artifact download that killed the VM).
    try:
        d = Path("/data/jack-logs/gpu_stdout")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"UB.10-{res.job_id or 'nojob'}.stdout".replace("/", "_")
         ).write_text(res.stdout or "")
    except Exception:
        pass
    if not res.ok:
        raise RuntimeError(f"UB.10 job failed on {res.backend}: {res.message}")
    path = res.artifacts.get("ub10.json")
    if path:
        out = json.loads(Path(path).read_text())
    else:
        out = _payload_from_stdout(res.stdout)
        if out is None:
            raise RuntimeError(
                f"UB.10: no artifact and no JACKRESULT line from "
                f"{res.backend}. message={res.message!r}")
        out["recovered_from"] = "stdout JACKRESULT line"
    out["backend"] = res.backend
    return out


def _arm_reasons(r: dict) -> list:
    """The ARM-LOCAL conjuncts of the VOID checklist, for one arm's row.
    This list is also the grid-selection eligibility criterion (docstring,
    UNPARKED section) — it deliberately never reads the arm's own slot
    accuracy, so recipe selection cannot tune the claim metric."""
    reasons = []
    if any(r["acc"][t] < MARGINAL_FLOOR for t in ("vslot", "afell")):
        reasons.append("marginal")
    if not r["loss_last"] < r["loss_first"]:
        reasons.append("loss")
    if max(abs(r["uni_vision_slot"] - 0.5),
           abs(r["uni_audio_slot"] - 0.5)) > NULL_GATE - 0.5:
        reasons.append("uni_leak")
    if (r["uni_vision_vslot"] < MARGINAL_FLOOR
            or r["uni_audio_afell"] < MARGINAL_FLOOR):
        reasons.append("uni_marginal")
    if not (r["uni_vision_loss"][1] < r["uni_vision_loss"][0]
            and r["uni_audio_loss"][1] < r["uni_audio_loss"][0]):
        reasons.append("uni_loss")
    if max(r["swap_drop"][sn][t]
           for sn in ("vision", "audio") for t in TASKS) < SWAP_HURT:
        reasons.append("swap")
    return reasons


def _seed_row_clean(s: dict, arms=ARMS) -> tuple:
    """The registered run's VOID checklist applied to one seed row (over
    `arms` — the eligible set for a registered read, all six for a pilot).
    Returns (clean, reasons) so a pilot/probe read is one look."""
    reasons = []
    if not s["canary_ok"]:
        reasons.append("canary")
    if s["dropped_frac"] > DROP_MAX:
        reasons.append("dropped_frac")
    for a in arms:
        reasons.extend(f"{a}:{why}" for why in _arm_reasons(s["arms"][a]))
    return (not reasons, reasons)


def _select_recipes(grid_out: dict) -> dict:
    """The pre-registered selection, computed from the grid-pilot artifact:
    per arm, the FIRST recipe in GRID order whose seed-90 row is clean on
    the arm-local conjuncts (`_arm_reasons`); None = SCORED-AND-INELIGIBLE.
    Deterministic; order is the only tie-break; slot plays no role (the
    smoke fixture perturbs slot and asserts this)."""
    sel = {}
    for a in ARMS:
        sel[a] = None
        for name, _, _ in GRID:
            if not _arm_reasons(grid_out["recipes"][name]["arms"][a]):
                sel[a] = name
                break
    return sel


def _recipe_params(sel: dict) -> dict:
    """arm -> (lr, warmup_frac) from a selection; ineligible arms run at
    `base` (recorded, excluded from the verdict conjuncts)."""
    by_name = {name: (lr, wf) for name, lr, wf in GRID}
    return {a: by_name[sel[a] or "base"] for a in ARMS}


def _print_seed_row(s: dict):
    for a in ARMS:
        r = s["arms"][a]
        sw = max(r["swap_drop"][sn][t]
                 for sn in ("vision", "audio") for t in TASKS)
        print(f"  {a} acc={r['acc']} loss={r['loss_first']}->{r['loss_last']}"
              f" ens={r['ens_slot']} uni_v={r['uni_vision_slot']}"
              f" uni_a={r['uni_audio_slot']}"
              f" uni_vslot={r['uni_vision_vslot']}"
              f" uni_afell={r['uni_audio_afell']} max_swap_drop={sw}")
    clean, reasons = _seed_row_clean(s)
    print("  CLEAN" if clean else f"  NOT CLEAN: {reasons}")


def _venue_record(s0: dict, venue: tuple, backend) -> dict:
    """The VENUE_PILOT record for one seed-90 row at `venue`."""
    return {"venue_noise_sd": float(venue[0]),
            "venue_vision_sd": float(venue[1]), "seed": PILOT_SEED,
            "attempt": "pilot", "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "backend": backend,
            "a0": {t: s0["arms"]["A0"]["acc"][t] for t in TASKS},
            "acc": {a: s0["arms"][a]["acc"] for a in ARMS},
            "eligible": {a: not _arm_reasons(s0["arms"][a]) for a in ARMS}}


def _select_venue(sweep: dict) -> dict:
    """Choose the venue from a seed-90 sweep. RULE (declared 2026-11-12 before
    any sweep was read; pure, fixture-tested):
      a venue QUALIFIES iff every arm is eligible (`_arm_reasons` empty — the
      registered run's own arm-local VOID conjuncts) AND A0's slot accuracy is
      <= 1 - A0_HEADROOM (the anchor has headroom — the ruling's criterion
      through the gate that actually fires).
      margin = min(min over arms, over vslot/afell, of acc - MARGINAL_FLOOR,
                   (1 - A0_HEADROOM) - A0 slot acc)
      the qualifying venue with the LARGEST margin wins (it is the one least
      likely to fall off either edge on an unseen registered seed); a tie goes
      to the earlier entry. None qualifies -> chosen None, and the reasons.
    Never reads any arm's slot accuracy except A0's, so selection cannot tune
    the claim metric (the same discipline as `_select_recipes`)."""
    table, best = [], None
    for i, v in enumerate(sweep["venues"]):
        arms = v["seed_row"]["arms"]
        reasons = {a: _arm_reasons(arms[a]) for a in ARMS}
        a0_slot = float(arms["A0"]["acc"]["slot"])
        floor_m = min(float(arms[a]["acc"][t]) - MARGINAL_FLOOR
                      for a in ARMS for t in ("vslot", "afell"))
        head_m = (1.0 - A0_HEADROOM) - a0_slot
        ok = (not any(reasons.values())) and head_m >= 0
        m = round(min(floor_m, head_m), 4)
        table.append({"venue": list(v["venue"]), "qualifies": ok,
                      "margin": m, "floor_margin": round(floor_m, 4),
                      "a0_headroom_margin": round(head_m, 4),
                      "ineligible": {a: r for a, r in reasons.items() if r}})
        if ok and (best is None or m > table[best]["margin"]):
            best = i
    return {"chosen": (tuple(table[best]["venue"]) if best is not None
                       else None),
            "chosen_index": best, "table": table}


def venue_sweep():
    """Seed-90 sweep over VENUE_SWEEP on Colab; writes the raw sweep and the
    selection to /data (never the tree — see `pilot`). The harvesting worker
    declares the chosen venue in VENUE_NOISE_SD / VENUE_VISION_SD and commits
    the chosen venue's record as VENUE_PILOT."""
    os.environ["JACK_SPEC_ID"] = "UB.10"
    os.environ["JACK_SPEC_PHASE"] = "pilot"
    out = _submit([PILOT_SEED], prefer="colab", venues=list(VENUE_SWEEP))
    Path("/data/ub10_venue_sweep.json").write_text(json.dumps(out))
    for v in out["venues"]:
        print("VENUE", v["venue"])
        _print_seed_row(v["seed_row"])
    sel = _select_venue(out)
    print("SELECTION", json.dumps(sel, indent=1))
    if sel["chosen"] is not None:
        row = out["venues"][sel["chosen_index"]]["seed_row"]
        rec = _venue_record(row, sel["chosen"], out.get("backend"))
        Path("/data/ub10_venue_pilot.json").write_text(
            json.dumps(rec, indent=1) + "\n")
        print("VENUE PILOT RECORD (declare the venue, cp "
              f"/data/ub10_venue_pilot.json {VENUE_PILOT}, commit)",
              json.dumps(rec))
    return out, sel


def _venue_sweep_fixture():
    """`_select_venue` on hand-built rows: an ineligible venue loses however
    wide its margin, a saturated anchor disqualifies, the larger margin wins,
    ties go to the earlier entry, and nothing-qualifies says so."""
    def arm(vs, af, slot=0.7):
        return {"acc": {"slot": slot, "vslot": vs, "afell": af},
                "loss_first": 1.0, "loss_last": 0.1,
                "uni_vision_slot": 0.5, "uni_audio_slot": 0.5,
                "uni_vision_vslot": max(vs, 0.81), "uni_audio_afell": max(af, 0.81),
                "uni_vision_loss": [1.0, 0.5], "uni_audio_loss": [1.0, 0.5],
                "swap_drop": {"vision": {t: 0.3 for t in TASKS},
                              "audio": {t: 0.3 for t in TASKS}},
                "ens_slot": 0.5}

    def venue(v, vs, af, a0_slot=0.85, bad=None):
        arms = {a: arm(vs, af) for a in ARMS}
        arms["A0"]["acc"]["slot"] = a0_slot
        if bad:
            arms[bad]["acc"]["vslot"] = 0.70
        return {"venue": list(v), "seed_row": {"arms": arms}}

    # sanity: the hand-built arm is eligible under the real conjuncts
    assert not _arm_reasons(arm(0.9, 0.9)), _arm_reasons(arm(0.9, 0.9))
    sw = {"venues": [venue((2, 2), 0.99, 0.99, bad="A4"),   # ineligible
                     venue((2, 1), 0.99, 0.92, a0_slot=0.97),  # saturated A0
                     venue((2.5, 0), 0.99, 0.86, a0_slot=0.85),  # margin .06
                     venue((2, 0), 0.99, 0.90, a0_slot=0.89)]}   # margin .06
    sel = _select_venue(sw)
    assert sel["table"][0]["qualifies"] is False
    assert sel["table"][1]["qualifies"] is False
    assert sel["chosen"] == (2.5, 0.0), sel           # tie -> earlier
    sw["venues"][3] = venue((2, 0), 0.99, 0.89, a0_slot=0.87)  # margin .08
    assert _select_venue(sw)["chosen"] == (2.0, 0.0)
    none = {"venues": sw["venues"][:2]}
    assert _select_venue(none)["chosen"] is None
    # the falsified 2.5/2.5 pilot record is refused by the strengthened guard
    rec = json.loads(VENUE_PILOT.read_text()) if VENUE_PILOT.exists() else None
    if rec and _pilot_venue(rec) == (2.5, 2.5):
        assert not all(rec["eligible"].values())
    print("VENUE SWEEP FIXTURE OK (ineligible loses; saturated anchor loses; "
          "wider margin wins; tie -> earlier; none -> None)")


def pilot():
    """Seed-90 pilot at production scale, disjoint from the registered seeds.
    Prints, records nothing; numbers go to the docstring/journal by hand. The
    gates are exogenous and do NOT move on its account (SM.02 lesson)."""
    # A pilot runs outside run_spec, so JACK_SPEC_ID is unset and its receipt
    # would read spec:"" (58th audit B4; SM.02's pattern). Name the spend.
    os.environ["JACK_SPEC_ID"] = "UB.10"
    os.environ["JACK_SPEC_PHASE"] = "pilot"
    # ORDERS GPU routing: jobs <= 2 h go to Colab (Kaggle's week is spent).
    out = _submit([PILOT_SEED], prefer="colab")
    Path("/data/ub10_pilot.json").write_text(json.dumps(out))
    print(json.dumps({"widths": out["widths"]}, indent=1))
    for s in out["seeds"]:
        _print_seed_row(s)
    s0 = out["seeds"][0]
    rec = _venue_record(s0, (VENUE_NOISE_SD, VENUE_VISION_SD),
                        out.get("backend"))
    # Written to /data, NOT into the tree: the pilot may run chained ahead of
    # another spec's dispatch, and an uncommitted file under experiments/
    # would stamp that run dirty. The harvesting worker copies it to
    # VENUE_PILOT and commits it with the numbers in the message.
    Path("/data/ub10_venue_pilot.json").write_text(json.dumps(rec, indent=1)
                                                   + "\n")
    print("VENUE PILOT RECORD (cp /data/ub10_venue_pilot.json "
          f"{VENUE_PILOT} and commit)", json.dumps(rec))
    return out


RECIPES = (("warmup", 1e-3, 0.10), ("lolr", 3e-4, 0.0))


def remote_recipe_probe() -> dict:
    """Runs REMOTELY. The A2/A3 repair probe, pre-registered 2026-08-20
    BEFORE dispatch (T3.01 curves-probe pattern; this is UB.10's ONE
    diagnostic under the SM.02/B5 cap).

    FAULT: pilot seed 90 — A2/A3 (the modality-dropout trunk arms) sat at
    constant-predictor chance on slot/vslot with loss flat for 150 epochs,
    while A1 (same trunk, no dropout) and A4 (same dropout + NCE aux) both
    trained to 1.0. Suspect the optimiser recipe (norm_first transformer at
    Adam 1e-3, no warmup -> audio-only basin), not the architecture, per the
    T3.01 precedent.

    ARMS OF THE PROBE, uniform over all six bakeoff arms, full production
    scale, seed 90 only: (1) 'warmup' = LR 1e-3 with linear warmup over the
    first 10% of steps; (2) 'lolr' = LR 3e-4, no warmup. Same EPOCHS, same
    per-seed data order, same param match; each recipe runs the complete
    _run_seed (18 trainings) so the swap/ensemble/leak checks are read under
    the candidate recipe too.

    READINGS (observables, not premises): per recipe, the _seed_row_clean
    checklist — every arm >= 0.80 on both marginals, every loss decreasing,
    no unimodal slot acc off 0.5 by > 0.10, every arm's best swap drop
    >= 0.10, canary intact, dropped_frac <= 0.02.

    DECISION RULE: adopt the FIRST clean recipe in the order (warmup, lolr)
    — warmup preferred because it is the minimal deviation (identical LR for
    90% of steps, and the healthy arms provably train at 1e-3). Set LR /
    WARMUP_FRAC to the adopted values in a follow-up commit and dispatch the
    registered run via scripts/dispatch.sh UB.10; the adopted recipe's probe
    row IS the pilot (seed 90, disjoint). If NEITHER recipe is clean: no
    registered dispatch, no third recipe — the cap fires, record that A2/A3
    as specced cannot learn their marginals at matched budget under either
    standard recipe, and route the arm-design question through PROGRESS.
    Verdict gates do not move on this probe's account in any branch."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"gpu": (torch.cuda.get_device_name(0) if device == "cuda"
                   else "cpu"),
           "widths": {a: list(_matched_width(a)) for a in ARMS},
           "recipes": {}}
    for name, lr, wf in RECIPES:
        globals()["LR"] = lr
        globals()["WARMUP_FRAC"] = wf
        out["recipes"][name] = _run_seed(PILOT_SEED, device)
        print("RECIPE_DONE", name, flush=True)
    return out


JOB_PROBE = r'''
import os as _o
_o.environ["MUJOCO_GL"] = "egl"   # preamble sets "disabled"; this job renders
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, "-m", "pip", "install", "mujoco==3.11.0"],
        check=True)
import json
from experiments.tests.ub_10_fusion_bakeoff import remote_recipe_probe
out = remote_recipe_probe()
json.dump(out, open(_o.path.join(_o.environ["JACK_OUT"], "ub10_probe.json"),
                    "w"))
print("DONE", out["gpu"], flush=True)
'''


def recipe_probe():
    """Local side of the probe: submit, save the artifact where the next
    iteration expects it, print the decision-rule read per recipe."""
    os.environ["JACK_SPEC_ID"] = "UB.10"
    os.environ["JACK_SPEC_PHASE"] = "recipe_probe"
    job = build_job(JOB_PROBE)
    res = submit(job, prefer="kaggle", est_hours=0.5, timeout_s=4500,
                 fetch=["ub10_probe.json"])
    if not res.ok:
        raise RuntimeError(f"UB.10 recipe probe failed on {res.backend}: "
                           f"{res.message}")
    out = json.loads(Path(res.artifacts["ub10_probe.json"]).read_text())
    Path("/data/ub10_recipe_probe.json").write_text(json.dumps(out))
    for name, _, _ in RECIPES:
        print(f"RECIPE {name}:")
        _print_seed_row(out["recipes"][name])
    return out


JOB_GRID = r'''
import os as _o
_o.environ["MUJOCO_GL"] = "egl"   # preamble sets "disabled"; this job renders
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, "-m", "pip", "install", "mujoco==3.11.0"],
        check=True)
import json
from experiments.tests.ub_10_fusion_bakeoff import remote_grid_pilot
out = remote_grid_pilot()
json.dump(out, open(_o.path.join(_o.environ["JACK_OUT"], "ub10_grid.json"),
                    "w"))
print("DONE", out["gpu"], flush=True)
'''


def grid_pilot():
    """Local side of the matched-tuning-budget grid pilot (UNPARKED section
    of the docstring): one kernel, K x _run_seed(90), artifact saved to
    /data/ub10_grid_pilot.json, then the pre-registered selection printed.
    The follow-up commit writes SELECTED = that selection plus a SELECTION
    RECORD in the docstring; only then does run() stop refusing. Seed 90 is
    disjoint from the registered seeds; gates do not move on its account."""
    os.environ["JACK_SPEC_ID"] = "UB.10"
    os.environ["JACK_SPEC_PHASE"] = "grid_pilot"
    job = build_job(JOB_GRID)
    res = submit(job, prefer="kaggle",
                 est_hours=round(0.15 + 0.20 * len(GRID), 2),
                 timeout_s=3600 + 1200 * len(GRID),
                 fetch=["ub10_grid.json"])
    if not res.ok:
        raise RuntimeError(f"UB.10 grid pilot failed on {res.backend}: "
                           f"{res.message}")
    out = json.loads(Path(res.artifacts["ub10_grid.json"]).read_text())
    Path("/data/ub10_grid_pilot.json").write_text(json.dumps(out))
    for name, _, _ in GRID:
        print(f"RECIPE {name}:")
        _print_seed_row(out["recipes"][name])
    sel = _select_recipes(out)
    print("SELECTION (first eligible in grid order; None = "
          "SCORED-AND-INELIGIBLE):", json.dumps(sel))
    return out


# ── aggregation + verdict ────────────────────────────────────────────────

def _paired_boot_lo(rows: list, winner: str) -> float:
    """2.5th pct of the pooled per-episode paired difference in slot
    correctness (winner - A0), cluster-bootstrapped by (seed, quad)."""
    diffs, clusters = [], []
    for s in rows:
        cw = np.asarray(s["arms"][winner]["slot_correct"], dtype=float)
        c0 = np.asarray(s["arms"]["A0"]["slot_correct"], dtype=float)
        q = np.asarray(s["quads_test"])
        diffs.append(cw - c0)
        clusters.append(q + 100_000 * s["seed"])
    diff = np.concatenate(diffs)
    clu = np.concatenate(clusters)
    uc = np.unique(clu)
    by_c = {c: diff[clu == c] for c in uc}
    rng = np.random.RandomState(20260820)
    means = []
    for _ in range(N_BOOT):
        pick = rng.choice(uc, size=len(uc), replace=True)
        means.append(float(np.concatenate([by_c[c] for c in pick]).mean()))
    return float(np.percentile(means, 2.5))


def _aggregate() -> dict:
    rows = _CACHE["seeds"]
    target = _CACHE["widths"]["A1"][1]
    params = {a: _CACHE["widths"][a][1] for a in ARMS}
    params_ok = all(abs(params[a] - target) / target <= PARAM_TOL
                    for a in ARMS)

    # Matched-tuning-budget eligibility (unpark disposition, 2026-08-25):
    # every arm is scored, but only grid-eligible arms carry the verdict
    # conjuncts or may win — a dead instrument's 0.5 certifies nothing.
    selected = tuple(a for a in ARMS if SELECTED.get(a))

    # PER-ARM STABILITY (redesign part 3, ordered 2026-09-08). An arm must train
    # on ALL registered seeds to hold a seat. Attempt 1's `learn_ok` was a single
    # all-arms-all-seeds conjunct, so one arm failing to find a basin on one seed
    # VOIDed the entire run and the ledger recorded no arm's name — basin
    # fragility hid the finding instead of being one. It is now a SCORED
    # DISQUALIFICATION: the arm is measured, its numbers are recorded, it is
    # named in `disqualified_arms`, and it cannot win or carry a conjunct.
    #
    # The disqualification is WHOLE-ARM, never per-seed. Seed-level
    # scored-and-ineligible was offered and REFUSED on the order: it lets an arm
    # that failed to train on a registered seed keep competing on the seeds where
    # it did, which is a seed lottery wearing a conjunct's clothes.
    trained = {a: all(s["arms"][a]["loss_last"] < s["arms"][a]["loss_first"]
                      for s in rows) for a in ARMS}
    # PART 3, EXTENDED 2026-11-13 to the marginal floor (attempt 2's VOID).
    # Attempt 2 (cdcf1be) VOIDed on `marginal_ok` alone: ONE arm-seed, A4 seed 2,
    # collapsed into a basin (vslot .4844 < MARGINAL_FLOOR .80, slot .4969)
    # while its loss still FELL, so `trained` above did not catch it. That is
    # the same fragility part 3 was written for — one arm's bad basin on one
    # seed hiding every other arm's reading in a VOID that names nobody — so it
    # gets the same treatment, WHOLE-ARM: an arm whose vslot or afell is below
    # MARGINAL_FLOOR on ANY registered seed is disqualified, measured, recorded,
    # and cannot win or carry a conjunct. MARGINAL_FLOOR is untouched. The
    # ANCHOR stays the exception: A0 below the floor on any seed still VOIDs
    # (`a0_marginal_ok`), because without a null there is no claim. Declared
    # before attempt 3 is drawn; it cannot favour any claim, since a
    # disqualified arm only LEAVES the field (attempt 2's A4 had the lowest
    # median, .834, so the top arm per seed is unchanged by removing it).
    marg_floor = {a: all(s["arms"][a]["acc"][t] >= MARGINAL_FLOOR
                         for s in rows for t in ("vslot", "afell"))
                  for a in ARMS}
    qualified = {a: trained[a] and marg_floor[a] for a in ARMS}
    elig = tuple(a for a in selected if qualified[a])
    elig_trunk = tuple(a for a in TRUNK_ARMS if a in elig)
    disq = tuple(a for a in selected if not qualified[a])

    slot = {a: [s["arms"][a]["acc"]["slot"] for s in rows] for a in ARMS}
    med = {a: float(np.median(slot[a])) for a in ARMS}
    winner = (max(elig_trunk, key=lambda a: med[a]) if elig_trunk else None)
    top1 = ([max(elig_trunk, key=lambda a: s["arms"][a]["acc"]["slot"])
             for s in rows] if elig_trunk else [])

    # `marginal_ok` keeps attempt 2's population (every selected arm that
    # TRAINED) and meaning, so the number stays comparable; it is now REPORTED,
    # and its failure routes to `disqualified_arms` (part 3, extended).
    marginal_ok = all(
        s["arms"][a]["acc"][t] >= MARGINAL_FLOOR
        for s in rows for a in selected if trained[a]
        for t in ("vslot", "afell"))
    # `learn_ok` keeps its ORIGINAL population (every SELECTED arm) and its
    # original meaning, so the recorded number stays comparable across attempts.
    # What changed is its CONSEQUENCE: it no longer VOIDs the run — part 3 routes
    # that failure to `disqualified_arms` instead — and the anchor's own training
    # carries the VOID, because without a null there is no claim to make.
    learn_ok = all(s["arms"][a]["loss_last"] < s["arms"][a]["loss_first"]
                   for s in rows for a in selected)
    ens_max = max(s["arms"][a]["ens_slot"] for s in rows for a in ARMS)
    uni_dev_max = max(
        (abs(s["arms"][a][k] - 0.5)
         for s in rows for a in elig
         for k in ("uni_vision_slot", "uni_audio_slot")), default=0.0)
    uni_marginal_ok = all(
        s["arms"][a]["uni_vision_vslot"] >= MARGINAL_FLOOR
        and s["arms"][a]["uni_audio_afell"] >= MARGINAL_FLOOR
        for s in rows for a in elig)
    uni_learn_ok = all(
        s["arms"][a][k][1] < s["arms"][a][k][0]
        for s in rows for a in elig
        for k in ("uni_vision_loss", "uni_audio_loss"))
    swap_ok = all(
        max(s["arms"][a]["swap_drop"][sense][t]
            for sense in ("vision", "audio") for t in TASKS) >= SWAP_HURT
        for s in rows for a in elig)

    if winner is not None:
        beats_a0_all = all(s["arms"][winner]["acc"]["slot"]
                           > s["arms"]["A0"]["acc"]["slot"] for s in rows)
        beats_own_ens = all(s["arms"][winner]["acc"]["slot"]
                            > s["arms"][winner]["ens_slot"] for s in rows)
        boot_lo = _paired_boot_lo(rows, winner)
    else:
        beats_a0_all, beats_own_ens, boot_lo = False, False, -1.0

    return {
        "gpu": _CACHE["gpu"], "backend": _CACHE["backend"],
        "widths": {a: _CACHE["widths"][a][0] for a in ARMS},
        "n_params": params,
        "params_ok": float(params_ok),
        "selected_recipes": {a: (SELECTED[a] or "INELIGIBLE(base)")
                             for a in ARMS},
        "a0_eligible": float("A0" in elig),
        "n_eligible_trunk": float(len(elig_trunk)),
        # Redesign part 2: the anchor's headroom, per seed, checked on the RIG.
        "a0_slot_max": round(float(max(slot["A0"])), 4),
        "a0_headroom_ok": float(max(slot["A0"]) <= 1.0 - A0_HEADROOM),
        "a0_headroom_margin": round(float(1.0 - A0_HEADROOM - max(slot["A0"])),
                                    4),
        # Redesign part 3: who trained everywhere, and who lost a seat for not.
        "arm_trained_all_seeds": {a: float(trained[a]) for a in ARMS},
        "a0_trained": float(trained["A0"]),
        "arm_marginal_all_seeds": {a: float(marg_floor[a]) for a in ARMS},
        "a0_marginal_ok": float(marg_floor["A0"]),
        "disqualified_arms": list(disq),
        "n_disqualified": float(len(disq)),
        "slot_per_arm_per_seed": slot,
        # Redesign part 1: the two MARGINALS are what saturate, so they are now
        # first-class recorded readouts rather than a number reachable only by
        # reconstructing it from the swap-drop control. `a0_foreclosure_bound`
        # is the union bound `_assert_venue_not_foreclosed` refuses on — it is
        # REPORTED here, never gated on: the pre-dispatch refusal is where it
        # belongs, because by the time a row exists the hours are spent.
        "venue_noise_sd": VENUE_NOISE_SD,
        "venue_vision_sd": VENUE_VISION_SD,
        "marginal_per_arm_per_seed": {
            a: {t: [s["arms"][a]["acc"][t] for s in rows]
                for t in ("vslot", "afell")} for a in ARMS},
        "a0_foreclosure_bound": round(_marginal_foreclosure_bound(
            float(min(s["arms"]["A0"]["acc"]["vslot"] for s in rows)),
            float(min(s["arms"]["A0"]["acc"]["afell"] for s in rows))), 4),
        "slot_median": {a: round(med[a], 4) for a in ARMS},
        "arm_ranking_x_synergy_gap": round(
            (med[winner] - med["A0"]) if winner is not None else -1.0, 4),
        "winner": float(ARMS.index(winner) if winner is not None else -1),
        "top1_stable": float(bool(top1) and len(set(top1)) == 1),
        "winner_beats_a0_all_seeds": float(beats_a0_all),
        "winner_beats_own_ensemble": float(beats_own_ens),
        "paired_boot_lo": round(boot_lo, 4),
        "winner_slot_median": round(
            med[winner] if winner is not None else -1.0, 4),
        "a0_slot_median": round(med["A0"], 4),
        "ens_slot_max": round(ens_max, 4),
        "uni_slot_dev_max": round(uni_dev_max, 4),
        "uni_marginal_ok": float(uni_marginal_ok),
        "uni_learn_ok": float(uni_learn_ok),
        "marginal_ok": float(marginal_ok),
        "learn_ok": float(learn_ok),
        "swap_ok_all_arms": float(swap_ok),
        "canary_ok_all": float(all(s["canary_ok"] for s in rows)),
        "dropped_frac_max": max(s["dropped_frac"] for s in rows),
        "synergy_gap_per_arm": {
            a: round(float(np.median(
                [s["arms"][a]["acc"]["slot"] - s["arms"][a]["ens_slot"]
                 for s in rows])), 4) for a in ARMS},
    }


def _experiment(seed: int) -> dict:
    if not _CACHE:
        _CACHE.update(_submit(SEEDS))
    return _aggregate()


def _control(seed: int) -> dict:
    rows = _CACHE["seeds"]
    elig = tuple(a for a in ARMS if SELECTED.get(a))
    worst = min(
        (max(s["arms"][a]["swap_drop"][sense][t]
             for sense in ("vision", "audio") for t in TASKS)
         for s in rows for a in elig), default=-1.0)
    return {
        "ctrl_min_over_arms_of_max_swap_drop": round(worst, 4),
        "ctrl_swap_ok": float(worst >= SWAP_HURT),
        "ctrl_swap_drops": {
            a: {sense: s["arms"][a]["swap_drop"][sense]
                for sense in ("vision", "audio")}
            for s in rows[:1] for a in ARMS},
    }


def _check(m: dict, c: dict):
    # Rig first — an invalid run is VOID, not evidence about architecture.
    if m["canary_ok_all"] != 1.0:
        return Status.VOID          # the eye degraded mid-run
    if m["dropped_frac_max"] > DROP_MAX:
        return Status.VOID          # class balance no longer by construction
    if m["params_ok"] != 1.0:
        return Status.VOID          # the match failed; ranking measures size
    if m["a0_headroom_ok"] != 1.0:
        return Status.VOID          # redesign part 2: the ANCHOR is at ceiling
                                    # on some registered seed, so "winner > A0
                                    # on every seed" cannot fire against
                                    # anything. A property of the BATTERY, so it
                                    # is checked here with the other rig facts —
                                    # before any arm is read, let alone scored.
    if m["a0_trained"] != 1.0:
        return Status.VOID          # the anchor did not train: no null, no
                                    # claim. This is the ONE training failure
                                    # that still VOIDs; every other arm's is a
                                    # scored disqualification (part 3).
    # Matched-budget floors (unpark disposition, 2026-08-25). Below here,
    # every arm-local conjunct is computed over ELIGIBLE arms only; an
    # ineligible arm's rows are recorded, never certifying.
    if m["a0_eligible"] != 1.0:
        return Status.VOID          # no null, no claim
    if m["n_eligible_trunk"] < 1.0:
        return Status.VOID          # non-learners cannot arbitrate (T2.02)
    if m["a0_marginal_ok"] != 1.0:
        return Status.VOID          # the ANCHOR below the marginal floor on a
                                    # seed: no null, no claim (T2.02).
                                    # `learn_ok` and `marginal_ok` are REPORTED,
                                    # not gating: part 3 (extended 11-13) moves
                                    # a non-anchor arm's failure of either to
                                    # `disqualified_arms`, so the run names the
                                    # fragile arm instead of hiding it in a VOID.
    if m["uni_marginal_ok"] != 1.0 or m["uni_learn_ok"] != 1.0:
        return Status.VOID          # a dead unimodal variant blinds the
                                    # leak gate below: a constant predictor
                                    # reads exactly 0.5 whether the fixture
                                    # is clean or not (23rd audit, B1)
    if m["uni_slot_dev_max"] > NULL_GATE - 0.5:
        return Status.VOID          # a unimodal model off chance = fixture
                                    # leak (amended 2026-08-20: the old
                                    # ens_slot gate's premise was false —
                                    # additive ensembles reach 0.75 on clean
                                    # XOR; see docstring. ens stays reported.)
    if c["ctrl_swap_ok"] != 1.0:
        return Status.VOID          # a swap-invariant arm is uninterpretable
    # The claim.
    return (m["winner_beats_a0_all_seeds"] == 1.0
            and m["paired_boot_lo"] > 0.0
            and m["top1_stable"] == 1.0
            and m["winner_slot_median"] >= WINNER_GATE
            and m["winner_beats_own_ensemble"] == 1.0)


def run(ledger: Ledger | None = None):
    if SELECTED is None:
        raise SystemExit(
            "UB.10 REFUSES: the matched-tuning-budget grid pilot has not "
            "been harvested (SELECTED is None). Order of operations "
            "(docstring, UNPARKED section): (1) after D1.0 clears the GPU "
            "queue, launch the grid pilot detached — "
            "scripts/launch_detached.sh /data/tmp/ub10_grid.log "
            "/data/venvs/jackthelearner/bin/python -m "
            "experiments.tests.ub_10_fusion_bakeoff grid_pilot — "
            "(2) commit SELECTED = the printed selection with its SELECTION "
            "RECORD, (3) dispatch via scripts/dispatch.sh UB.10. No ledger "
            "row is written by this refusal.")
    # Part 1's guard, and it deliberately OUTLIVES `_BATTERY_REDESIGN_OWED`:
    # whoever deletes that constant must still face a venue whose anchor is
    # foreclosed, and must clear this branch with a number rather than a commit
    # message. Ordered last of the three because it is the one that reads the
    # ledger, and it fires only on positive evidence from a committed row.
    _assert_venue_not_foreclosed()
    return run_spec(BY_ID["UB.10"], _experiment, _check, control_fn=_control,
                    ledger=ledger)


def _selection_fixture():
    """Known-answer + sabotage battery for `_select_recipes`, run in smoke.
    Rows are synthetic; only the fields `_arm_reasons` reads exist."""
    def row(clean=True, slot=1.0):
        r = {"acc": {"slot": slot, "vslot": 1.0, "afell": 1.0},
             "loss_first": 1.0, "loss_last": 0.1,
             "uni_vision_slot": 0.5, "uni_audio_slot": 0.5,
             "uni_vision_vslot": 1.0, "uni_audio_afell": 1.0,
             "uni_vision_loss": [1.0, 0.1], "uni_audio_loss": [1.0, 0.1],
             "swap_drop": {"vision": {t: 0.5 for t in TASKS},
                           "audio": {t: 0.0 for t in TASKS}}}
        if not clean:
            r["loss_last"] = 2.0          # flat loss: the probe's fingerprint
        return r

    def grid_out(spec):
        # spec: arm -> set of recipe names under which the arm is clean
        return {"recipes": {name: {"arms": {a: row(clean=(name in spec[a]))
                                            for a in ARMS}}
                            for name, _, _ in GRID}}

    names = [g[0] for g in GRID]
    every = set(names)
    # Known answer: A2 clean only under lolr_warm; A3 clean nowhere
    # (SCORED-AND-INELIGIBLE); everyone else everywhere -> first in order.
    spec = {a: every for a in ARMS}
    spec["A2"] = {"lolr_warm"}
    spec["A3"] = set()
    sel = _select_recipes(grid_out(spec))
    assert sel["A2"] == "lolr_warm", sel
    assert sel["A3"] is None, sel
    assert all(sel[a] == "base" for a in ("A0", "A1", "A4", "A5")), sel
    # Order is the tie-break: clean under {warmup, lolr} only -> warmup.
    spec["A1"] = {"warmup", "lolr"}
    assert _select_recipes(grid_out(spec))["A1"] == "warmup"
    # Sabotage: selection must be blind to the claim metric. Make base's
    # slot terrible and lolr's perfect for A1 (clean under both) — the
    # selection must not move off first-in-order.
    spec["A1"] = every
    g = grid_out(spec)
    g["recipes"]["base"]["arms"]["A1"]["acc"]["slot"] = 0.0
    g["recipes"]["lolr"]["arms"]["A1"]["acc"]["slot"] = 1.0
    assert _select_recipes(g)["A1"] == "base", \
        "selection read the claim metric"
    # _recipe_params: ineligible arms fall back to base.
    p = _recipe_params({a: None for a in ARMS})
    assert all(p[a] == (1e-3, 0.0) for a in ARMS), p
    print("SELECTION FIXTURE OK")


def _foreclosure_fixture():
    """Red-first battery for part 1's venue guard (2026-09-13).

    RED FIRST for the same reason as the other two gates: a refusal that has
    never been seen to fire is a comment. Every case here is arithmetic or a
    structural re-derivation — no torch, no render, seconds.
    """
    # (1) The structural identity the whole foreclosure rests on. If this ever
    #     goes false, `hns_scene` changed and the guard correctly stands down.
    ident = _venue_label_identity(n_quads=200)
    assert ident["slot_is_xnor"], ident
    assert ident["mismatches"] == 0 and ident["n_episodes"] == 800, ident
    # All four (vslot, afell) cells are realised, so the identity is not an
    # accident of an unbalanced draw.
    assert {(v, a) for v, a, _ in ident["cells"]} == {(0, 0), (0, 1),
                                                      (1, 0), (1, 1)}, ident

    # (2) The union bound, at the corners and at the point that decides it.
    assert _marginal_foreclosure_bound(1.0, 1.0) == 1.0
    assert _marginal_foreclosure_bound(0.5, 0.5) == 0.0     # no floor at all
    assert _marginal_foreclosure_bound(0.95, 1.0) == pytest_approx(0.95)
    # The break-even a repair has to reach: with one marginal perfect, the
    # other must fall to 0.95 before the bound stops forcing the anchor above
    # A0_HEADROOM. That is the arithmetic the Review's arms are aimed at.
    assert _marginal_foreclosure_bound(0.96, 1.0) > 1.0 - A0_HEADROOM
    assert _marginal_foreclosure_bound(0.95, 1.0) <= 1.0 - A0_HEADROOM

    # (3) Attempt 1's reconstruction, from a row shaped like the committed one.
    row1 = {"attempt": 1, "ran_at": "2026-09-01T20:28:15",
            "control_metrics": {"ctrl_swap_drops": {
                "A0": {"vision": {"vslot": 1.0}, "audio": {"afell": 0.5}}}},
            "metrics": {}}
    marg, prov = _a0_marginals_from_row(row1)
    assert marg == {"vslot": 1.0, "afell": 1.0}, marg
    assert prov.startswith("reconstructed"), prov
    # ...and the recorded key wins over the reconstruction once a row has it.
    row2 = dict(row1, metrics={"marginal_per_arm_per_seed": {
        "A0": {"vslot": [0.90, 0.88, 0.91], "afell": [1.0, 1.0, 1.0]}}})
    marg2, prov2 = _a0_marginals_from_row(row2)
    assert marg2 == {"vslot": 0.88, "afell": 1.0}, marg2   # worst seed
    assert prov2.startswith("recorded"), prov2
    # A row with neither is UNAVAILABLE, and the guard stands down rather than
    # refusing on an absence — it fires on positive evidence only.
    assert _a0_marginals_from_row({"metrics": {}})[0] == {}

    # (4) The refusals, through the real `_assert_venue_not_foreclosed`, with
    #     the ledger row and the pilot record patched through `globals()`.
    #     Patch through `globals()`, NOT through an `import ... as _self`: run
    #     as `-m experiments.tests.ub_10_fusion_bakeoff` this file is
    #     `__main__` and the import would bind a SECOND module object, leaving
    #     the real lookup unpatched — a fixture that silently tests nothing.
    import tempfile
    g = globals()
    real_pilot, real_ledger_path = g["VENUE_PILOT"], Path(__file__)
    tmp = Path(tempfile.mkdtemp(prefix="ub10fx_"))
    (tmp / "tests").mkdir()

    def guard_with(row, pilot):
        (tmp / "ledger.json").write_text(json.dumps(
            {"results": {"UB.10": row} if row else {}}))
        pp = tmp / "pilot.json"
        if pilot is None:
            pp.unlink(missing_ok=True)
        else:
            pp.write_text(json.dumps(pilot))
        g["VENUE_PILOT"] = pp
        g["__file__"] = str(tmp / "tests" / "ub_10_fusion_bakeoff.py")
        try:
            _assert_venue_not_foreclosed()
            return None
        except SystemExit as e:
            return str(e)
        finally:
            g["VENUE_PILOT"], g["__file__"] = real_pilot, str(real_ledger_path)

    # (4a) A row AT this venue with saturated marginals: the case the guard was
    #      written for. It must FIRE on the union bound.
    sat = dict(row1, metrics={"venue_noise_sd": VENUE_NOISE_SD,
                              "venue_vision_sd": VENUE_VISION_SD,
                              "marginal_per_arm_per_seed": {"A0": {
                                  "vslot": [1.0] * 3, "afell": [1.0] * 3}}})
    msg = guard_with(sat, None)
    assert msg and "XNOR" in msg and "1.0000" in msg, msg
    # (4b) The committed attempt-1 row (venue 0.0) with NO pilot at this venue:
    #      a different venue's row is not evidence of headroom — must FIRE.
    msg = guard_with(row1, None)
    assert msg and "no pilot record" in msg, msg
    # (4c) A pilot record from yet another venue does not count either.
    msg = guard_with(row1, {"venue_noise_sd": VENUE_NOISE_SD + 1.0,
                            "venue_vision_sd": VENUE_VISION_SD,
                            "a0": {"vslot": 0.9, "afell": 0.9}})
    assert msg and "no pilot record" in msg, msg
    # (4d) A pilot AT this venue whose anchor is still saturated: must FIRE on
    #      the union bound — a pilot is evidence in both directions.
    msg = guard_with(row1, {"venue_noise_sd": VENUE_NOISE_SD,
                            "venue_vision_sd": VENUE_VISION_SD,
                            "a0": {"vslot": 1.0, "afell": 0.97}})
    assert msg and "XNOR" in msg and "0.9700" in msg, msg
    # (5) ...and it must STAND DOWN once a marginal has headroom, so it is a
    #     guard and not a permanent stop. Same code path, one number moved —
    #     from the pilot record, and from a venue-matched row.
    assert guard_with(row1, {"venue_noise_sd": VENUE_NOISE_SD,
                             "venue_vision_sd": VENUE_VISION_SD,
                             "a0": {"vslot": 1.0, "afell": 0.88}}) is None
    ok_row = dict(sat, metrics=dict(sat["metrics"], marginal_per_arm_per_seed={
        "A0": {"vslot": [0.90] * 3, "afell": [1.0] * 3}}))
    assert guard_with(ok_row, None) is None
    # (6) And against the REAL committed ledger + real pilot path, today: it
    #     must refuse until this venue's pilot record exists and clears.
    try:
        _assert_venue_not_foreclosed()
        live = None
    except SystemExit as e:
        live = str(e)
    print("live guard today:", "CLEAR" if live is None else live.splitlines()[0])
    print("FORECLOSURE FIXTURE OK (venue guard fires on a saturated row at "
          "this venue, on a foreign-venue row without a pilot, on a saturated "
          "pilot; stands down at afell 0.88 / vslot 0.90)")


def pytest_approx(x, tol=1e-9):
    """Tiny float comparator so the fixture reads as arithmetic, not as a
    dependency. (`0.95 + 1.0 - 1.0` is not exactly 0.95 in binary.)"""
    class _A:
        def __eq__(self, other):
            return abs(other - x) <= tol
        def __repr__(self):
            return f"~{x}"
    return _A()


def _redesign_fixture():
    """Red-first battery for the two gates the 2026-09-08 redesign added.

    RED FIRST, because the whole point of both gates is that attempt 1 was a
    quiet no-verdict: a gate that has never been seen to FIRE is a comment. Each
    case below constructs the exact defect the gate was ordered for, asserts
    VOID, and then asserts the same rig passes the gate once the defect is gone.
    `_check`'s later conjuncts are held green throughout so that the returned
    VOID is attributable to the gate under test and to nothing else.
    """
    N_EX = 40                                     # 10 test quads x 4 episodes

    def _correct(acc):
        k = int(round(acc * N_EX))
        return [1.0] * k + [0.0] * (N_EX - k)

    def rows(a0_slot, a0_trains=True, a1_trains=True, collapse=None):
        return [{"seed": sd,
                 "quads_test": [q for q in range(10) for _ in range(4)],
                 "arms": {a: {"loss_first": 1.0,
                              "loss_last": (0.1 if (a != "A0" or a0_trains)
                                            and (a != "A1" or a1_trains)
                                            else 2.0),
                              "acc": {"slot": a0_slot if a == "A0" else 0.90,
                                      # `collapse=(arm, seed)`: attempt 2's
                                      # A4-seed-2 basin — loss falls, vslot
                                      # sits below the marginal floor.
                                      "vslot": (0.4844 if (a, sd) == collapse
                                                else 1.0),
                                      "afell": 1.0},
                              "ens_slot": 0.5,
                              # Per-example correctness for the paired
                              # bootstrap, consistent with `acc["slot"]` above.
                              # The trunk arms lead A0 example-for-example, so
                              # the claim conjuncts are green throughout and any
                              # VOID below is attributable to the gate under
                              # test and to nothing else.
                              "slot_correct": _correct(
                                  a0_slot if a == "A0" else 0.90),
                              "uni_vision_slot": 0.5, "uni_audio_slot": 0.5,
                              "uni_vision_vslot": 1.0, "uni_audio_afell": 1.0,
                              "uni_vision_loss": [1.0, 0.1],
                              "uni_audio_loss": [1.0, 0.1],
                              "swap_drop": {"vision": {t: 0.5 for t in TASKS},
                                            "audio": {t: 0.5 for t in TASKS}}}
                          for a in ARMS},
                 "canary_ok": True, "dropped_frac": 0.0}
                for sd in SEEDS]

    def agg(**kw):
        _CACHE.clear()
        _CACHE.update({"seeds": rows(**kw), "gpu": "fixture",
                       "backend": "fixture",
                       "widths": {a: (D_BASE, 1000) for a in ARMS}})
        return _aggregate()

    ctrl_ok = {"ctrl_swap_ok": 1.0}

    # A0_HEADROOM — the defect it was ordered for: the anchor at ceiling.
    m = agg(a0_slot=1.0)
    assert m["a0_headroom_ok"] == 0.0 and m["a0_slot_max"] == 1.0, m
    assert _check(m, ctrl_ok) is Status.VOID, "A0 at ceiling must VOID the rig"
    # ...and at exactly the declared margin it is satisfied, not off-by-one.
    m = agg(a0_slot=1.0 - A0_HEADROOM)
    assert m["a0_headroom_ok"] == 1.0, m["a0_headroom_margin"]
    # ...and one step above it fires again: the bar is where it is declared.
    m = agg(a0_slot=1.0 - A0_HEADROOM + 0.01)
    assert m["a0_headroom_ok"] == 0.0, m
    assert _check(m, ctrl_ok) is Status.VOID

    # PER-ARM STABILITY — a trunk arm that fails a seed is DISQUALIFIED and
    # NAMED; it must not VOID the run, which is what attempt 1 did.
    m = agg(a0_slot=0.60, a1_trains=False)
    assert m["disqualified_arms"] == ["A1"], m["disqualified_arms"]
    assert m["learn_ok"] == 0.0, "the number keeps its original meaning"
    assert m["arm_trained_all_seeds"]["A1"] == 0.0
    assert _check(m, ctrl_ok) is not Status.VOID, \
        "a fragile TRUNK arm is a scored disqualification, never a rig VOID"
    assert ARMS[int(m["winner"])] != "A1", "a disqualified arm cannot win"
    # ...but the ANCHOR failing to train still VOIDs: no null, no claim.
    m = agg(a0_slot=0.60, a0_trains=False)
    assert m["a0_trained"] == 0.0 and "A0" in m["disqualified_arms"], m
    assert _check(m, ctrl_ok) is Status.VOID, "no null, no claim"

    # PART 3 EXTENDED (11-13) — attempt 2's exact defect: one non-anchor arm
    # below the marginal floor on ONE seed while its loss fell. Disqualified
    # and named, not a VOID; the reported `marginal_ok` still reads 0.
    m = agg(a0_slot=0.60, collapse=("A4", SEEDS[-1]))
    assert m["arm_trained_all_seeds"]["A4"] == 1.0, "loss fell, as on the row"
    assert m["disqualified_arms"] == ["A4"], m["disqualified_arms"]
    assert m["marginal_ok"] == 0.0, "the number keeps attempt 2's meaning"
    assert m["arm_marginal_all_seeds"]["A4"] == 0.0
    assert _check(m, ctrl_ok) is not Status.VOID, \
        "a collapsed non-anchor arm is a scored disqualification, not a VOID"
    assert ARMS[int(m["winner"])] != "A4", "a disqualified arm cannot win"
    # ...the ANCHOR below the floor on one seed still VOIDs.
    m = agg(a0_slot=0.60, collapse=("A0", SEEDS[0]))
    assert m["a0_marginal_ok"] == 0.0 and "A0" in m["disqualified_arms"], m
    assert _check(m, ctrl_ok) is Status.VOID, "no null, no claim"

    _CACHE.clear()
    print("REDESIGN FIXTURE OK (A0_HEADROOM fires; stability disqualifies; "
          "marginal floor disqualifies)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        # Local, CPU, minutes: every arm, every code path, at toy scale.
        # Patches the UB.9 rig's quad count DOWN (never the gates) so data
        # generation fits one free core; production shapes are preserved.
        _selection_fixture()
        _redesign_fixture()
        _foreclosure_fixture()
        from . import ub_9_heard_not_seen as ub9
        ub9.N_QUADS, ub9.N_TEST_QUADS = 24, 6
        globals()["EPOCHS"] = 2
        globals()["D_BASE"] = 48
        globals()["D_SCAN"] = (32, 40, 48, 56, 64)
        globals()["BATCH"] = 32
        # Exercise the per-arm recipe path exactly as a registered run
        # would: two distinct recipes across the arms.
        smoke_rec = {a: ((1e-3, 0.0) if i % 2 else (3e-4, 0.10))
                     for i, a in enumerate(ARMS)}
        out = remote_run([PILOT_SEED], recipes=smoke_rec)
        s = out["seeds"][0]
        assert s["canary_ok"], "eye canary moved in smoke"
        for a in ARMS:
            r = s["arms"][a]
            assert "swap_drop" in r and "ens_slot" in r, a
            assert "uni_vision_vslot" in r and "uni_audio_afell" in r, a
            assert "uni_vision_loss" in r and "uni_audio_loss" in r, a
            assert len(r["slot_correct"]) == 24, "test-episode count wrong"
        tgt = out["widths"]["A1"][1]
        spread = {a: round(abs(w[1] - tgt) / tgt, 3)
                  for a, w in out["widths"].items()}
        print("param spread vs anchor:", spread)
        print(json.dumps({a: s["arms"][a]["acc"] for a in ARMS}, indent=1))
        print("SMOKE OK")
    elif len(sys.argv) > 1 and sys.argv[1] == "pilot":
        pilot()
    elif len(sys.argv) > 1 and sys.argv[1] == "recipe_probe":
        recipe_probe()
    elif len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        # The three fixture batteries alone — no torch, no render, seconds.
        # `smoke` runs them too; this entry point exists so part 1's guard can
        # be re-checked for the price of reading a JSON file.
        _selection_fixture()
        _redesign_fixture()
        _foreclosure_fixture()
        _venue_sweep_fixture()
    elif len(sys.argv) > 1 and sys.argv[1] == "venue_sweep":
        venue_sweep()
    elif len(sys.argv) > 1 and sys.argv[1] == "venue_fixture":
        _venue_sweep_fixture()
    elif len(sys.argv) > 1 and sys.argv[1] == "grid_pilot":
        grid_pilot()
    else:
        run()
