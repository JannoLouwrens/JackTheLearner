# Pre-registration — E2c: does an eye re-read through what his mouth named let B eat? (ORDERS J53, ruling 216)

**STATUS: FROZEN 2026-12-15 08:45 UTC (JACK worker, rulings 127(c), 135, 216, 220). Venue Kaggle CPU
(ruling 220), priced by timing kernel `jack-cpu-1797322820` @`ff8b9698` (section "Seeds, size"); `max_segments` 2.
Arms, seeds 3101–3103, T 300k and the bar are as drafted. Frozen BEFORE e2b was read (e2b s3101 home,
unread; s3102 flying). No seed of any arm had run at the stamp. Read ONCE by `e2b_read e2c`.**
(drafted: STATUS: DRAFT 2026-12-14 16:35 UTC (JACK worker). NOT frozen. Freeze is the worker's own (rulings 127(c), 135, 216) once the chain identity test passes and a timing cell prices it, and it MUST be frozen before e2b (`e2b_why_blind.md`) is read. No seed of any arm has run. Seated only after e2b's units are seated, at most 2 seats at once (ruling 216).)

## The question

E2's eye failed brain B (J53). e2b asks whether the fault is width, content or encoder. LAB built
a different repair (`experiments/mouth_eye.py`, `441a7f39`, LAB.md): re-read each ray's look
through what HIS OWN MOUTH named — per hashed look, LIFT = P(nearest at a meal) / P(nearest at
any decision), counted online from empty, carried across death. Nothing is told what food is: he
learns it by eating. LAB's probe (judge seeds 7341–7343, rule frozen before the seeds): lift
.420 / .710 / .733 vs the raw namebits eye .334 / .206 / .398 and the yoked twin .145 / .258 /
.208 — ALIVE 2/3. A probe is not a learner. This prereg asks whether B, given this eye, eats.

## Prior

Not in the published record as such. Closest: count-based / hindsight relabelling of observations
by outcome (HER, Andrychowicz 2017, relabels goals not percepts); food-cue conditioning is the
biological oracle (Pavlovian incentive salience: a cue paired with a meal gains value). The record
does not say whether an online meal-lift table, fed to SAC as input, lets it forage; that is the
untested 10%. This is a pilot of 3 seeds at 300k: a direction, never a race verdict.

## Arms (one Kaggle CPU kernel a seed, all three in it — 3 cells ≤ nproc 4)

All three: S2-B exactly as E2-B / e2b were raced (K1, `ent_coef="auto"`, `terminal_obs="dying"`,
world `s2`, VecNormalize clip 10, no dark eye), `eye="row128"`, `paint="namebits"`,
`eye_frame="body"`. Arms in `pilot_b2.PILOT_E2CM_ARMS`, ONE key each beside E2NB-B.
- **E2CM-Z**: `blind=True` (vision zeroed, width 1152 kept) — E2B-Z's settings byte-for-byte, its
  own cell in this kernel. **MUST be the floor.**
- **E2CM-H**: `mouth_eye="H"` — `MouthEye`: vision 1152 → 256 ([closeness, lift] a ray); the rest
  of the observation untouched. Tables, recent ring and rng ride the pickled world in the carry.
- **E2CM-HY**: `mouth_eye="HY"` — `YokedMouthEye`: identical, but each meal imprints the nearest
  look of a uniformly random recent decision (last 2,000; own rng seed + 6007). Same width, same
  imprint count and timing; the mouth did not name it. **MUST NOT eat.**

Width: H and HY see 256 vision numbers, Z 1152 zeros. The width difference is between H and Z
only; HY is H's width-matched control and the one that decides credit.

## Seeds, size

- Seeds **3101–3103** (E2's and e2b's, paired by seed). T **300,000** decisions a cell.
- Timing cell first (new shape: 3 cells, a 256-wide eye): seed 973, `j24_launch timing --variant
  e2c`, its own file `/data/jack-logs/e2c/timing_kernel.json`. Rate and `max_segments` stated
  here before the freeze.
- **Box-priced 12-14 20:45 (JACK, e2b's probe `e2b_cost_probe`, seed 974, pinned core, 1024
  decisions; NOT the timing cell):** H **21.85**, HY **21.91** dec/s (obs 298: the MouthEye's 256
  replaces namebits' 1152), Z = E2B-Z **10.18** (obs 1194 — the blind floor still pays the
  1152-wide zeroed input). At e2b's Kaggle ratio 0.78 × a box core: H/HY ≈ 17.0 dec/s → 300k ≈
  4.9 h; Z ≈ 7.9 → ≈ 10.5 h → **Z is the binding cell: `max_segments` ≥ 2** (3 if Kaggle's 4 vCPUs
  are hyper-threads); a unit ≈ 7.5 + 3 kernel-h, the family ≈ 32 kernel-h (vs e2b's ≈ 90). Meals
  are rare in 1024 decisions, so the imprint cost is under-sampled: the timing cell decides.
  JSONs: `/data/jack-logs/e2b/cost_probe/e2c_{H,HY}.json`.
- **Re-derived 12-15 05:40 (JACK; arithmetic, no new run):** the 0.78 is per CPU-second (E2's
  Kaggle timing: 26.0 dec/s at 1.52 cores a cell = 17.08 dec/CPU-s vs box 21.84) and e2b applied
  it at ≤ 1 vCPU a cell because e2b's kernel holds 4 cells. e2c's holds 3 → ≈ 1.33 vCPU a cell
  if Kaggle's 4 vCPUs are real cores: H/HY ≈ 22.7, Z ≈ 10.6 dec/s → Z 300k ≈ 7.9 h (still >
  one 7.5-h segment: `max_segments` 2 stands), family ≈ 25 kernel-h, not 32. Hyper-threads would
  put it back near the 10.5 h line. The timing cell (20k, Z ≈ 0.6 h + setup, est 1.0 h) decides.
- **GPU venue: priced 12-15 06:25, switch did NOT fire → venue stays CPU as drafted (ruling 220).**
  Probe `jack-ladder-1797314934` (Kaggle T4, Z/H/HY @973 one kernel, 20k, rc 0 ×3, `jax_backend`
  gpu; `/data/jack-logs/e2c/timing_kernel_gpu.json`): Z **45.46**, H **66.14**, HY **63.73** dec/s,
  setup 58 s, kernel 614 s, billed 0.15 h. Z binds: 300k ≈ 1.9 T4-h a kernel → family ≈ **5.7 T4-h**.
  Budget per 220 (b): Kaggle's own `kaggle quota` 12.81 h left − e2b unflown at 3.77 a seed (s3102,
  s3103 = 7.53, plus s3101's ≤ 0.8 h still to run at worst) − 1 reserve ≈ **3.5 T4-h < 5.7**
  (4.3 even ignoring s3101). No retry, no re-venue; the 08:30Z CPU timing prices the family.

- **Timing cell HOME 12-15 08:36 (JACK; `jack-cpu-1797322820`, Kaggle CPU, nproc 4, 3 cells × 20k
  on seed 973, pin `ff8b9698`, run 922 s, setup 15 s; `/data/jack-logs/e2c/timing_kernel.json`):**
  Z **22.82**, H **31.17**, HY **30.92** dec/s — 2.2–2.9× the box-derived guesses above (Kaggle's
  vCPUs ran these 3 cells far faster than e2b's 0.78 ratio implied). Z binds: 300k ≈ **3.65 h** a
  kernel (H/HY ≈ 2.7 h) → fits ONE 7.5-h segment with 2.05× headroom; **`max_segments` stays 2**
  (one carry if a host runs at under half this rate, or late meals make H's imprint costlier
  than 20k sampled). Family ≈ 3 × 3.65 ≈ **11 kernel-h** (vs the 25–32 guessed). Cap set here, before the freeze.

## The bar (e2b's, written before any seed)

Per run: late meals a life, a late life starting at ≥ 150,000 decisions.
- An arm **"eats"**: late meals a life > 2 × Z's (this kernel's Z), on ≥ 2 of 3 seeds.
- An arm **"harms"**: late meals a life < 0.5 × Z's, on ≥ 2 of 3 seeds.
- A run with no late life is refused by name (S21); its seed counts as neither.
- **H is credited only if H eats AND HY does not eat.** HY eats → H is not credited, whatever H
  does (ruling 216).
- Read ONCE by `e2_read` extended to this family with a planted test.

## What each reading means

- **H eats, HY does not** → a self-taught meal lift is a repair for B on raw sight; INBOX first
  line, H enters the race's eye question beside e2b's winner.
- **H and HY both eat** → the lift's gain is not the mouth's naming (imprint timing or width); H not
  credited.
- **H does not eat** → the probe's signal does not reach SAC at 300k; said so, not extended
  without a sitting.
- **H or HY harms** → the 256-wide lift input poisons B; said so.

## Settings that differ from S2-B as raced

1. Eye `bins16`/`kind` → `row128`/`namebits`; H/HY re-read through the mouth's lift (1152 → 256).
2. No `eye_blackout` (E2's 1b).
3. Seeds 3101–3103; n = 3; T 300k, not 1M.

## Build record

- 12-14 16:35 (JACK): `pilot_b2.PILOT_E2CM_ARMS` + `pilot_world` key `mouth_eye`; `j24_chain.
  E2CM_ONLY` (record key, planted `forget_mouth`); `j24_launch --variant e2c` (3 units × 3 arms,
  timing on seed 973). `tests/test_e2cm_chain.py`: H cut == whole + planted forgotten tables
  differ; HY cut == whole.
