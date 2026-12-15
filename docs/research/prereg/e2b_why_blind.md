# Pre-registration — E2b: why seeing made brain B worse than blind (ORDERS J53 step 3)

**STATUS: FROZEN 2026-12-15 03:30 UTC (JACK worker, rulings 127(c), 135, 216, 217). Venue Kaggle T4
(section "Venue"), priced by probe `jack-ladder-1797302291`; launcher venue `c41c8b0e`. Arms, seeds 3101–3103,
T 300k and the bar are as drafted. No seed of any arm had run at the stamp. Read ONCE by `e2b_read e2b`.**
(drafted: DRAFT 2026-12-14 08:20 UTC (JACK worker). NOT frozen. Freeze is the worker's own (rulings 127(c), 135) once the two missing pieces below are built, tested and timed. No seed of any arm has run.)

## The question

E2 (brain B on a row of 128 unlabelled rays, `paint="name"`) FELL 3/3 at 1M: 0.69 / 0.57 / 1.30
late meals a life against its eye-zeroed twin's 5.84 / 9.55 / 12.20 (J49). The published record
predicts "no better than blind" for plain SAC on wide raw input, not ten times worse. J53's probe
(`docs/research/e2_diagnosis.md`) found the first fault: E2's eye carries almost no food bearing
(ridge 0.180 / MLP 0.192 / conv 0.213 vs chance 0.160; bins16 0.566 / 0.428). The fixed eye
`paint="namebits"` (`49c71e8e`; each ray [distance, 8 bits hashed from the hit geom's name]; no
kind) reads above chance on every probe: ridge 0.308, MLP 0.209, conv 0.247, every control ≤
chance. This prereg asks, on that eye, what a learner does with it, and separates three causes:
the eye's WIDTH, its CONTENT, and the ENCODER.

## Prior (published)

Plain SAC on raw high-dimensional input fails or collapses without a learned encoder and
augmentation (SAC-AE, Yarats 2019; RAD, Laskin 2020; DrQ-v2, Yarats 2021: conv encoder, ±4 px
shift, n-step 3). Wide unscaled inputs destabilise the critic (SimBa 2024: running-stat input
norm is necessary). B already has the running-stat norm: `VecNormalize(norm_obs=True)`,
`pilot_b.py` l. 557. So the published fix B does NOT have is the encoder. That is why S below is
a shared 1-D conv, not RSNorm (an RSNorm arm would duplicate NB).

## Arms (one Kaggle kernel a seed, all four in it — venue: see "Venue")

All four: S2-B exactly as E2-B was raced (K1, ruling 185's settings, `ent_coef="auto"`,
`terminal_obs="dying"`, world `s2`, VecNormalize clip 10, no dark eye: E2's deviation 1b),
`eye="row128"`, `eye_frame="body"`. Vision 128 × 9 = 1152 wide in every arm.
- **Z**: `paint="namebits"`, `blind=True` (every vision number zero, the width kept). **MUST be
  the floor.** This is E2's twin on the new width.
- **N**: the vision block replaced by i.i.d. N(0, 1) noise drawn from a fixed-seed RNG each
  decision, 1152 wide. Same width and same scale after the normaliser, but no information.
  **BUILT 12-14 (JACK):** as a wrapper `blind_eye.NoiseEye` beside `BlindEye`/`ShuffledEye`
  (deviation from "a `jack_env` option": a wrapper leaves the world byte-equal by construction,
  and its noise stream is its own, seed + 7927). Arms `E2B-Z` / `E2B-N` / `E2B-NB` in
  `pilot_b2.PILOT_E2B_ARMS`. `tests/test_noise_eye.py` ALL PASS: 300 decisions of N and Z equal
  to NB after the eye; N's block mean/sd ≈ 0/1; ridge probe on 3k decisions (seed 7311): N 0.119
  ≤ chance 0.187 + 0.02, planted control NB 0.491 on the same decisions.
- **NB**: `paint="namebits"` as B sees it. No other change. This is the eye fix alone.
- **S**: NB through a shared circular 1-D conv encoder over the 128 azimuths (2 × Conv1d(16, k5),
  the probe's `_conv` shape), concatenated with the body/needs numbers before B's MLPs. Actor and
  critic each have their own copy (SB3 SAC default `share_features_extractor=False`). No
  augmentation: a ±k-ray circular shift is DrQ's idea, but it would rotate the body-frame bearing
  that is the thing to learn, so it is left out and listed as a deviation.
  **BUILT 12-14** (`experiments/conv_eye_s.py`, arm `E2B-S` = E2NB-B + `critic="conv_s"`, ONE
  key). Deviation from the draft's wording: B is sbx (JAX), which has no SB3
  `features_extractor_class`, so the encoder lives in sbx actor/critic classes (as J22's
  `conv_eye.py`): actor and critic each own one; ONE critic encoder feeds both Q heads; its
  target is sbx's Polyak copy; the flattened 128×16 map goes straight into B's [256, 256] MLP
  (the probe's linear readout = B's first layer). `tests/test_conv_eye_s.py` ALL PASS: a 1- and
  5-ray roll rolls the map by exactly that (err < 1e-5; zero-padding mutant caught, err 0.91);
  body numbers reach the heads; a real sbx SAC on E2B-S's world learns 600 decisions, params
  finite, critic encoder moved. NB/Z/N dicts unchanged. Still to do before freeze: timing cell.

The order's text has three arms (N, S, Z). **NB is added by this draft**, because the eye changed
between the order and the draft. Without NB, an S win cannot tell "the eye was the fault" from
"the encoder was needed". The added cost is one cell a kernel.

## Seeds, size

- Seeds **3101–3103**, E2's, paired with E2's lives. T **300,000** decisions a cell.
- One kernel a seed holding all four cells (nproc 4). The shape is new (4 cells, 1152 wide, a
  conv cell), so **a timing cell (< 1 kernel-h) comes first**. E2's 2-cell kernel on 256-wide input
  ran at 26.0 dec/s a cell. If 4 cells run at ≥ 10 dec/s, 300k ≈ 8.3 h a kernel, under one
  session's cap. Below 10 dec/s → `max_segments` 2 with a carry, stated before launch.
- At most 2 seats at once (order); the third seed waits for a seat.
- **Pre-freeze cost probe 12-14 17:42 (box, NOT the timing cell; `experiments/e2b_cost_probe.py`,
  seed 974, ONE pinned core, 1024 post-warmup decisions):** E2B-NB **10.19 dec/s**; E2B-S had not
  finished 2048 decisions in ~780 s → **S < 2.6 dec/s, ≥ 3.9 × NB's cost** (unpinned, the box's
  20k S cell ran > 43.9 min on 2.75 cores vs E2-B's 10.5 min, and was killed). If Kaggle's cores
  match, an S cell needs ≥ 32 h for 300k: `max_segments` 2 cannot hold it, and a unit is priced
  by its S cell, not by NB/Z/N. The timing cell decides; this only says it must time S pinned
  beside the others (four cells on nproc 4) and that the freeze must name max_segments from it.
- **Cost fault found and fixed 12-14 18:40 (JACK, box, pinned core 3, NOT the timing cell):** the
  "< 2.6" above was a code fault, not the arm. Pinned probe with `nn.Conv`: S **0.92 dec/s** (one
  `train(32)` = 34.6 s vs NB 2.94 s; acting/env equal). Cause: sbx runs its gradient steps in
  `lax.fori_loop`, and XLA:CPU's conv inside a loop body costs **442.7 ms** a gradient (batch 256)
  vs **20.8 ms** outside it. `conv_eye_s.CircConv1D` = the same conv as unfold + one matmul (24.3
  ms in the loop; same params, init bit-equal, outputs within 6e-7; test (4b), mutant caught).
  Re-probe, same seed/pin, 1024 decisions: **S 3.95 dec/s = 2.6 × NB's cost** → a 300k S cell
  ≈ 21 h on one box core. Still > one session: the timing cell must still name max_segments.
  Probe JSONs + benches: `/data/jack-logs/e2b/cost_probe/`.
- **All four arms box-priced 12-14 20:15 (JACK, same probe, seed 974, pinned core, 1024
  decisions; NOT the timing cell):** Z **10.18**, N **10.21**, NB 10.19, S 3.95 dec/s. Reference
  arm with a Kaggle timing on file: E2-B pinned on box **21.84 dec/s**; Kaggle's E2 timing kernel
  (pin `248a263e`, 2 cells on nproc 4) gave 26.0 dec/s a cell at 1.52 cores a cell = **17.08
  decisions a CPU-second → Kaggle ≈ 0.78 × a box core**. In a 4-cell kernel a cell has ≤ 1 vCPU,
  so the estimate is S ≈ 3.1 dec/s → a 300k S cell ≈ **27 h = 3.6 segments of 7.5 h**; Z/N/NB ≈
  8.0 dec/s → 10.5 h (2 segments). So `max_segments` 2 (today's j24_launch value) would cut every
  S cell; the floor is **4**, and 5 if Kaggle's 4 vCPUs are 2 hyper-threaded cores (the 2-cell
  ratio cannot see that contention). A unit is priced ≈ 4 sessions = 30 kernel-h; the family
  ≈ 90 kernel-h. The timing cell still decides; this is what it must be checked against.

## Venue (ruling 217 (d)–(e); written 12-15 03:25 UTC, BEFORE the stamp, by the JACK worker)

**Kaggle GPU (T4), all arms of all three seeds. Not CPU; never mixed.** The switch rule was
fixed before the price was seen (ruling 217 (d)); it fired on all three clauses:
- **Price.** Probe `jack-ladder-1797302291` (pin `85c0c048`, timing seed 972, 20k a cell, S and Z
  at once; `/data/jack-logs/e2b/timing_kernel_gpu.json`): jax backend `gpu` in both cells
  (devices cuda:0, cuda:1), both rc 0, **S 45.58, Z 50.35 dec/s a cell**; setup 80 s; billed
  0.208 h. Each cell was CPU-bound (cpu_s/wall 0.88 S, 1.00 Z). S binds: 300k / 45.58 = 1.83 h
  + ≈ 0.1 h boot/setup ≈ **1.9 h a seed-kernel → ≈ 5.8 T4-h for 3**. The probe ran 2 cells, a
  race kernel runs 4 on nproc 4 (possibly 2 hyper-threaded cores): the unmeasured contention is
  bounded by assuming every cell's rate HALVES → S 22.8 dec/s, 3.66 h + 0.1 ≈ 3.8 h a kernel →
  **≈ 11.3 T4-h for 3 ≤ 12**. Both the measured and the halved price pass.
- **Home by Fri 12-18 18:00Z.** ≤ 2 seats; even serial at the halved rate, 3 × 3.8 h ≈ 11.3 h.
- **Before e2b's first CPU unit seats.** None has: the CPU seats are 5/5 B-mem (J48).
Consequence for size: a cell's 300k fits ONE Kaggle session (12 h cap) even at the halved rate;
no carry is needed (the CPU section's `max_segments` 4–5 does not apply on this venue). Each
cell must print jax's backend and exit FAILED unless it is the GPU (as the probe's did).
Built `c41c8b0e`: the venue is the `e2b` variant's own key (no flag can send a race kernel to CPU);
every race kernel refuses without JACK_NO_FAILOVER=1 (Kaggle only, never Colab).

## The bar (written before any seed)

Per run: late meals a life, where a late life is one starting at ≥ 150,000 decisions (the second
half, as E2's ≥ 500k was of 1M).
- An arm **"eats"**: late meals a life > 2 × Z's, on ≥ 2 of 3 seeds (E2's own bar).
- An arm **"harms"**: late meals a life < 0.5 × Z's, on ≥ 2 of 3 seeds (the "worse than blind"
  E2 showed, made into a ruler).
- A run with no late life is refused by name (S21); its seed counts as neither.
- Read ONCE by `e2_read` extended with a planted test (four arms, the two rulers above). BUILT 12-14 `4103391c`: `experiments/e2b_read.py` (`tests/test_e2b_read.py` ALL PASS).

## What each reading means (J53's branches, mapped)

- **N harms** → width/scale alone poisons B: the fault is the input's size, not its content. S is
  the repair candidate only if S eats.
- **N does not harm, NB eats** → the eye was the fault. The fixed eye is the race's eye and needs
  no encoder. INBOX first line.
- **NB does not eat, S eats** → B needs the published encoder on raw sight. S IS B's arm for the
  redrafted race.
- **N does not harm, NB and S both fall** → raw sight is where the record says a world model earns
  its seat. INBOX first line; J54's read of brain A decides.
- **Unclear** → said so. No extension without a sitting.
- A pilot (3 seeds, 300k): a direction, not a race verdict.

## Settings that differ from S2-B as raced

1. Eye `bins16`/`kind` → `row128`/`namebits` (Z, NB, S); noise (N).
2. No `eye_blackout` (E2's 1b).
3. Seeds 3101–3103; n = 3; T 300k, not 1M.
4. S only: a conv encoder in front of B's MLPs. No shift augmentation and no n-step 3 (DrQ-v2's
   other settings), so B's update rule is unchanged.
