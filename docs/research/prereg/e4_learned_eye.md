# E4 — a learned filter in front of the hashed-name eye (DRAFT)

**STATUS: DRAFT 2026-12-16 13:27 UTC (JACK worker, order J59, ruling 231). NOT frozen, NOT built,
NOT seated. Text only. The sitting that holds E3's read ranks it against H; nothing here runs
before that sitting says so.**
**STATUS-A: FROZEN 2026-12-21 ~19:00 UTC (JACK worker, J61 step 3, ruling 239) — PART (a) ONLY, at venue
T4. Pin = the commit that adds this line. Unchanged from the draft: the pair (ANF-SAC vs dense SAC,
HalfCheetah-v4, 0.98 noise, 1M, the table below), seeds 3101–3105, the band ([0.75, 1.25] × 9250.4 /
6124.3), the rule (ANF > dense on ≥ 4 of 5 paired seeds AND both means in band), the score (mean of the
last 10 % of evaluations, 5 eps every 5k). Venue per ruling 239: one Kaggle T4 session a seed, both arms at
once (the measured harness, `e4_anf_timing.render`), serial chain `experiments/e4_anf_chain.py`,
`JACK_NO_FAILOVER=1`; row cap 15.0 T4-h — a seed is submitted only if billed + the next session's
estimate (max of 2.95 h and the longest session seen) ≤ 15.0; a pair left over goes to a Kaggle CPU
seat whole. A life still running at 4.5 h (1.55 × the measured 2.90 h) is CUT, scores nothing, and stops
the chain (ruling 197's one relaunch is the next worker's). Part (b) stays DRAFT.**
**STATUS-B: FROZEN 2026-12-23 (JACK worker, ruling 261) — PART (b), A SCREEN: IT SEATS NOBODY.** No cell of D, G, A or their -N twins
on seeds 3101–3103 had run at the stamp. Frozen: 18 cells (300k, 3 a kernel, 6 units, Kaggle CPU), the arms as built, and the reader's rule as the draft proposed it:
"eats" beats 2 × the HIGHER of the two blind rows and "harms" is under half the LOWER; a twin "eats" and "filters" against the LOWER; ≥ 2 of 3 seeds.
- **Three seeds are enough only because this seats nobody.** An arm it credits must repeat on five fresh seeds 3111–3115 beside its own fresh Z, its own twin and
  H, ≥ 4 of 5, on its own page, before any claim.
- K1's resets keep redrawing A's mask every 50k: one base for every arm. If A loses, the words are "A loses with resets every 50k".
- Order of flight: a timing kernel (D, G, A; seed 976; 20,000 decisions; speed only). More than 70 kernel-h for the six units → nothing is queued, a sitting is asked.

Plan: part Eye, stage 2, steps 1 → 3 written here (step 4's cook-off drafted, not bought).
Priors: PUBLISHED_PRIORS §35 (long form `/data/jack-research/j53_trunk_1215/B_noise.md`), §12.

## Why

e2b at 300k (B, seeds 3101–3103): late meals a life against the eye-zeroed twin Z —
N ×0.31–0.48, NB ×0.10–0.29, S ×0.15–0.33. 1152 of ~1164 inputs carry no food signal at any one
decision: ANF's 0.98–0.99 noise regime, where dense SAC [256,256] is "unable to learn a decent
policy" at 1M (2302.06548). The record's fixes with numbers sit in FRONT of the learner: a
sparse input layer (ANF) or a learned per-input gate (Senapati & Hanna, RLJ 2026 #113). Both are
learned from scratch inside him (philosophy 2): no pretrained part, no handed kind. H (e2c) eats
2/3 because a hand-made table already links looks to food (OUTSIDER 12-16); E4 asks whether a
LEARNED filter on the raw named rays gets B eating with no such table.

## Part (a) — step 3 first: the known-answer row (must reproduce before any arm is trusted)

**Task:** MuJoCo HalfCheetah, SAC, 17 state dims + i.i.d. N(0,1) dims to noise fraction 0.98
(850 inputs). **Band (2302.06548, App. tab:non-zero, μ = 0, 5 seeds, 1M):** dense SAC **6124.3**,
ANF-SAC **9250.4**. Score = mean return over the last 10 % of training (theirs).
**Reproduced when:** our ANF-SAC mean over 5 seeds > our dense mean on ≥ 4 of 5 paired seeds AND
our ANF mean lands in [0.75, 1.25] × 9250.4 AND our dense mean in [0.75, 1.25] × 6124.3
(band width fixed here, before any run; the paper prints means only, no spread — so the ±25 % is
ours, and is written as ours).

| setting | published (2302.06548 §3–4, App. hyper) | ours | why |
|---|---|---|---|
| env | HalfCheetah-v3 (mujoco-py) | HalfCheetah-v4 (mujoco 3.2.3; the kernels pin 3.17.0, `pilot_b.KERNEL_PINS`) | v3 needs mujoco-py, not installable here; same model XML, v4's obs identical (17) |
| learner | SAC [256,256] ReLU | sbx 0.28.0 SAC [256,256] ReLU, NO LayerNorm | sbx is our B; LN off to match theirs |
| optimiser | Adam lr 1e-3, wd 2e-4 (all arms) | same (optax adamw 2e-4) | as published |
| batch / buffer | 100 / 1e6 | same | — |
| steps / seeds | 1M / 5 | 1M / 5 (3101–3105) | — |
| ANF layer | input layer 80 % sparse, SET prune/regrow every 1000 steps, drop 0.05, regrow at random; actor and critic | same, built as a mask on the first Dense kernel | written against their code if public; else from §3 text |
| noise | N(0,1), fresh each step | same, own rng | — |

Price (MEASURED 12-16 13:25, `docs/research/prereg/e4_probe/anf_timing_probe.py`, jack-std venv, one pinned
box core, nice 19, dense SAC at 850 inputs, 2000 decisions after 1500 warm): **30.9 dec/s → 1M ≈
9.0 h a run.** ANF's mask adds one elementwise multiply (≈ same cost; a timing cell confirms).
10 runs (2 arms × 5 seeds) ≈ 90 cell-h; on Kaggle CPU at 3–4 cells a kernel (e2c's kernels ran
faster per cell than the box) ≈ **23–30 kernel-h**, 2 segments of 7.5 h each. **Under the 40
kernel-h branch.** A 300k cut (≈ 7–9 kernel-h) shows only the direction (no published 300k number)
and would be called a pilot. GPU not priced: sbx on 850-d MLP is CPU-bound per step.

T4 price (MEASURED 12-21 13:22, kernel `jack-ladder-1797858614` at pin `8520c2b2`, seed 911, both arms
at once on one T4×2 session, 0.20 T4-h): trained rate anf **105.8** / dense 127.6 steps per wall-s;
evals 6.1 s each (200 a life). Whole life (warm-up + 975k trained + 200 evals): anf **2.90 h**, dense
2.47 h → **10 runs ≈ 14.5 T4-h** (5 sessions of 2 lives). The trained-only price (12.8) left the
evals out; the read now bills them (`e4_anf_timing.read`, test + mutant). 14.5 > 10 T4-h, so by
J61 (4) part (a) runs on Kaggle CPU seats whatever the CPU rate; the CPU timing cell prices those.

Kaggle-CPU price (MEASURED 12-21 17:38, kernel `jack-cpu-1797874384` (Kaggle: COMPLETE) at pin `8520c2b2`,
seed 911, T 30000 / warm-up 25000, both arms at once on one 4-core session, setup 14.8 s): trained rate
anf **30.3** / dense 32.0 steps per wall-s (T4 is 3.5× faster). Whole life anf **9.12 h** / dense 8.64 h →
one kernel of 2 lives 9.12 h → `life_fits_session` **True** (≤ 10.8 h; no resume needed) → **10 runs ≈
45.6 kernel-h — OVER the 40 kernel-h branch** (the 12-16 box guess of 23–30 assumed 3–4 cells a kernel;
measured, a kernel holds 2 at this rate). Per J61's branch the sitting picks: a cheaper published pair,
or the same pair on T4 (14.5 T4-h, which fits W52's fresh 30 h but breaks J61 (4)'s 10 T4-h cap).
NOT frozen. Record `/data/jack-logs/e4/timing_kaggle-cpu.json`.

## Part (a) — the published code, read (J61 step 1, 2026-12-21 08:45 UTC, JACK)

Source read: `github.com/bramgrooten/automatic-noise-filtering` @ `6d3bca27affb4036e6e0bd60ef5b9a4ccdfc6daa`
(files `algorithms/sac_based/{anf_sac,sac}.py`, `utils/{core_anf_sac,core_sac,sparse_utils,utils}.py`,
`algorithms/run_sac.py`). Their own `compute_sparsity_per_layer` was RUN here on our shapes
(input_layer_sparsity 0.8, global 0.0, uniform): critic [856,256,256,1] → **[0.8, 0.0, 0.0]**, actor
[850,256,256,12] → **[0.8, 0.0, 0.0]** — only the input layer is sparse; the draft's table row stands.
The draft's table is WRONG or silent on six settings. Corrected (these bind the build; the draft
table above is history):

| setting | published CODE (default unless README sets it) | draft said | build must |
|---|---|---|---|
| where the noise lives | `add_fake_features` INSIDE every forward of actor, critic and critic-target (`core_anf_sac.py:80,151,236`; dense `core_sac.py:65,117,183`): fresh N(0,1) per forward, the replay buffer holds only the 17 real dims | env wrapper, noise stored in the buffer | append fresh noise at train-time sampling (obs and next_obs drawn independently) and at action selection — NOT in the buffer. Our difference: actor and critic losses in one update share one noise draw for `obs` (theirs draw per forward); stated as ours |
| critic input layer | 850 + 6 action columns = 856, 80 % sparse over ALL of them (action columns can be pruned too) | "first Dense kernel" | mask the critic's concat(obs, act) kernel, 856 × 256 |
| optimiser | torch `Adam(lr 1e-3, weight_decay 2e-4)` = L2 added to the gradient (coupled) | optax adamw (decoupled) | `optax.chain(add_decayed_weights(2e-4), adam(1e-3))`, both arms |
| entropy | fixed α = `--temperature` 0.2; `--automatic_entropy_tuning` OFF by default and not set in the README command | sbx default `auto` | `ent_coef=0.2`. **Closed 12-21:** the paper's own Table tab:hyper (arXiv e-print 2302.06548, `sections/appendix.tex` l. 161–162, "SAC and ANF-SAC") reads temperature α 0.2, automatic temperature tuning **False**; tab:non-zero is "HalfCheetah-v3, n_f .98, 5 seeds" under the same table — no difference |
| warm-up | `start_timesteps` 25,000 uniform-random actions | sbx default (100) | `learning_starts=25000` |
| SET schedule | at every update where `total_it % 1000 == 2`: prune ζ = 0.05 of ACTIVE weights by smallest abs value (`prune_set_only_active`), regrow the same count uniformly at random among inactive (`grow_set`); masks re-applied (weights zeroed) after EVERY optimiser step, so a regrown weight starts at 0; actor and critic (Q1, Q2 each own mask) | "every 1000 steps, drop 0.05, regrow at random" | as the code; the target critic is soft-updated (τ 0.005, every update) from the masked online critic, no own mask |
| initial mask | exactly ⌊0.2 · n_in · n_out⌋ active, positions uniform at random | — | same |
| score | eval every 5,000 steps, 5 deterministic episodes on a separate env; the paper's number = mean over the last 10 % | as draft | same |

Unchanged and confirmed: [256,256] ReLU, batch 100, buffer 1e6, γ 0.99, τ 0.005, 1 update a step,
fake-noise std 1.0. Fake features are CONCATENATED at the end (no permutation unless
`adjust_env_period` > 0; it is −1 by default).

Build plan (step 1 of J61, next slot): `experiments/e4_anf_sac.py` — sbx SAC with a custom flax
actor and critic whose first kernel is multiplied by a stored 0/1 mask, a train-step wrapper that
appends fresh noise to sampled obs/next_obs, a SET callback every 1000 updates. Planted test: on a
toy 2-real + 98-noise regression, SET drives the fraction of active input weights on the 2 real
columns well above 0.2 within a few topology changes; mutant: prune by LARGEST abs value must fail
that test. Timing cell (step 2) only after the test passes.

## Part (a) — RESULT: REPRODUCES (read ONCE by its waiter, 2026-12-22 15:20:08Z, pin `88fc1a39`)

| seed | sparse (ANF) | dense | venue |
|---|---|---|---|
| 3101 | 10346 | 5905 | T4 |
| 3102 | 10815 | 5996 | T4 |
| 3103 | 6444 | 5388 | T4 |
| 3104 | 10118 | 5916 | Kaggle CPU |
| 3105 | 10628 | 6020 | Kaggle CPU |
| **mean** | **9670** (published 9250.4, × 1.05; band 6938–11563) | **5845** (published 6124.3, × 0.95; band 4593–7655) | |

All three clauses hold: sparse beats dense on 5 of 5 pairs (needed 4), both means in band. Our sparse input layer does what the
published one does on the published task. Seed 3103 won by only × 1.20, the others by × 1.71–1.80; nothing is made of it. This says
nothing yet about Jack's world: a cheetah's 17 useful inputs carry signal at every step, his rays mostly do not. Each pair ran whole on one venue.

## Part (b) — RESULT: D IS CREDITED (read ONCE by its waiter, 2026-12-24 07:30Z, pin `06e191f4`, 18 whole cells, 60.3 kernel-h). A screen; it seats nobody.

Late meals a life (late lives in brackets):

| arm | s3101 | s3102 | s3103 | its noise twin | verdict |
|---|---|---|---|---|---|
| blind, two rows on file | 2.91–3.63 | 1.21–1.77 | 1.65–2.47 | | |
| **D**, shared ray decoder | 4.81 (31) | **16.59** (22) | **16.45** (20) | 2.44 / 3.20 / 1.84 | **EATS 2 of 3, twin 1 of 3: CREDITED** |
| G, learned gate | 0.79 | 0.65 | 1.43 | 2.03 / 1.79 / 1.36 | neither (harms 1) |
| A, sparse layer | 0.56 | 0.50 | 0.96 | 1.12 / 1.24 / 1.74 | HARMS 2 of 3 |
| H, on file (e2c) | 9.54 | 1.24 | 10.92 | HY harms | |

**What it says.** One small net shared by all his rays, learned from scratch by B's own losses, turns the raw named rays that harmed him into food: on two seeds
8 and 10 of his 20-odd late lives reached the 30-minute cap. It hands him no table of kinds. On this screen's own numbers it is the first wholly learned eye that eats.
**Beside.** All three twins "filter" (≥ 0.8 × blind on ≥ 2 of 3), so all three nets cope with noise; only D also uses the picture. G and A eat LESS than their own noise
twins on 3 of 3 (A) and 2 of 3 (G): the names themselves mislead a net that must learn each ray apart. That is an after-the-fact reading, not a test.
**What it does not say.** Three seeds; s3101 misses (1.33 × the harder blind row). Not "better than H": H's rows flew ten days earlier on other machines. A loses with
resets every 50k, as worded at the freeze. Next: `e4_d_repeat.md`, five fresh seeds.

## Part (b) — step 4, the cook-off (drafted, NOT to be bought before (a) reproduces)

Base: B exactly as e2b's `E2B-NB` (`paint="namebits"`, `eye="row128"`, `eye_frame="body"`, 1152
wide, SBX SAC + LN 2×256, VecNormalize). Only the filter in front of B's MLP changes.

| arm | filter (published) | ours differs | reason |
|---|---|---|---|
| **G** gate | one logit per input, init 0, σ(·) ⊙ s; trained by ONE loss (actor or critic, other detached); temperature 1 (RLJ 2026 §4) | trained by the **critic** loss (their figures show both; critic chosen because B's failure is a TD failure, §24) | stated before any seed; the actor-trained twin is a later arm if G fails |
| **A** ANF | 80 % sparse input layer, SET every 1000 steps, drop 0.05 (2302.06548) | applied AFTER VecNormalize; B keeps its LayerNorm | their dense rows had no LN; LN is B's seat, kept |
| **D** ray decoder | shared per-ray MLP on each ray's 9 numbers → pooled to ≤ 64-d (min/mean pool, §12 cand. B; 2610.31891 min-pool 64-d) | 9→32→16 per ray, ReLU, then 4 sectors × 16 = 64-d; no published per-ray decoder on hashed names | §12: "low resolution beat high coverage"; size is ours, written as ours |

Each arm has its **noise twin** (`-N`): the same filter in front of e2b's N eye (i.i.d. N(0,1)
in place of the rays, own stream). The twin has nothing to see, so it isolates FILTERING from
SEEING (§35 E-T). Rows beside it, **not re-run**: e2b's E2B-Z / E2B-N / E2B-NB and e2c's E2CM-H
(seeds 3101–3103, read 12-15).

**Arm D's four sectors, checked with a hand creature (12-22, JACK; `experiments/e4_sector_probe.py`, no learner).**
A forager that walks at the closest food, told only which SECTOR holds it, 10,000 decisions, floor meals per 1k on
seeds 4491 / 4492 / 4493: 16 sectors 3.1 / 2.5 / 2.5 · 8 sectors 2.8 / 4.0 / 2.5 · 4 sectors 1.9 / 1.0 / 2.3 · no eye
0.9 / 1.4 / 1.3. **Rule, written before the fresh seeds ran:** on seeds
4481–4486, D moves to 8 sectors × 8 features (still 64 numbers) iff 8 beats 4 on ≥ 5 of 6; otherwise it stays 4 × 16.
A size choice for a draft arm; it says nothing about whether B eats.
**Read 12-22 12:22: 8 beats 4 on 4 of 6, so D stays 4 × 16.** Seeds 4481–4486: 8 sectors 2.2 / 2.8 / 3.4 / 4.2 / 3.7 / 3.0
(mean 3.2), 4 sectors 1.6 / 4.4 / 3.3 / 1.6 / 4.7 / 2.8 (3.1). The first look's gap (3.1 against 1.7) did not repeat: a hand
creature told only the quarter finds about as much food as one told the eighth. D's pooling is not what would starve B.

**Seeds, size, bar — taken from e2c unchanged:** seeds 3101–3103, T 300k, late life = starts at
≥ 150,000. An arm **eats**: late meals a life > 2 × Z's on ≥ 2 of 3 seeds; **harms** < 0.5 × Z
on ≥ 2 of 3. An arm is **credited only if it eats AND its -N twin does not eat** (e2c's H/HY rule).
A filter **filters** when its -N twin's late meals ≥ 0.8 × Z on ≥ 2 of 3 (e2b's N was ×0.31–0.48).
**Which Z (added 12-22, before any seed; `experiments/e4b_read.py`).** The blind row flew twice on these seeds, and one
seed's late meals moved ×0.67–0.80 with nothing changed but the machine (3.63 / 1.78 / 2.47 on T4 in e2b, 2.91 / 1.21 / 1.65
on CPU in e2c). So each clause names its Z: "eats" beats 2 × the HIGHER; "harms" is under half the LOWER; a twin "eats"
against the LOWER (the easier bar, so the credit is harder to earn). Credit also needs the twin read on all 3 seeds.
**"Filters" as drafted cannot tell filtering from luck against the higher Z:** a blind creature flown again fails it on 2 of 3.
Against the lower Z, that blind creature passes and e2b's unfiltered N still fails 3 of 3, so the reader uses the lower. It
words a branch and never decides the credit. **For the sitting to confirm before a freeze.** Known rows through the reader:
e2c's H eats, e2b's NB harms, N does not filter. Late meals per 1k decisions, unfinished lives included, print beside.
Note for the sitting: E3 moved to 5 seeds / ≥ 4 of 5 (ruling 228); this draft keeps e2c's 3 / ≥ 2
of 3 as the order says — the sitting may raise it before a freeze, never lower it.

**Price.** Box single-core rates (e2b probes): NB/N/Z 10.2 dec/s; S (conv encoder) 3.95. G and A
cost ≈ NB; D ≈ S. Kaggle CPU at e2b's 0.78 ratio: G, A, their twins ≈ 8 dec/s → 300k ≈ 10.5 h
(2 segments); D and D-N ≈ 3.1 dec/s → 27 h (4 segments). 18 cells: 12 × 10.5 + 6 × 27 ≈ 288
cell-h ≈ **72 Kaggle-CPU kernel-h** at 4 cells a kernel. **On T4** (e2b's measured S 45.6, Z 50.4
dec/s a cell, 2 cells a kernel): 300k ≈ 1.7–1.9 h a cell → 9 kernels ≈ **17–20 T4-h** — the GPU is
the right venue for (b); D must be timed first (one ≤ 1 T4-h timing cell for G, A, D at 20k).

**Price, re-derived 12-22 from kernels that flew (JACK, J61; replaces the guesses above; no arm, seed or bar
moved).** Measured: 1152-wide cells on Kaggle CPU, 3 a kernel, 17.2–17.8 dec/s (e2c, E3; two slow hosts 10.5 and
11.3); on T4, 4 a kernel, 22–30 dec/s with the conv cell slowest (e2b: 3.0–3.9 h a kernel). ANF over dense: wall
× 1.10 on T4 (part (a), 3 seeds), × 1.04 on CPU (1 seed). INFERRED: G costs what ANF costs; D costs what e2b's conv cell S
does, which on CPU is known only from the box (3.95 against 10.2 dec/s, × 2.6).

**D's guess above was wrong (MEASURED 12-22 11:02, box, one pinned core each, seed 974, 1,024 trained decisions
twice):** NB 8.4 / 8.7 dec/s, D 8.5 / 8.5, G 8.9 / 8.5. The shared decoder costs what the plain net costs, not × 2.6. At NB's
Kaggle rate the 12 built cells are ≈ 4 kernels × 5.3 h = **21 kernel-h** (35 on slow hosts), and all 18 with arm A ≈ **32** (53),
not 46 (75); 5 seeds ≈ 53 (88). The Kaggle timing cell still stands between this and a freeze. The table below is the older guess.

| cells (300k, 3 seeds) | Kaggle CPU, 3 a kernel (slow host) | T4, 4 a kernel (worst) | CPU seat? |
|---|---|---|---|
| G, G-N, A, A-N — 12 | 4 kernels × 5.3 h = **21 kernel-h** (35; 2 segments) | 3 × 3.6 = 11 T4-h (13) | yes |
| D, D-N — 6 | 2 kernels × 12.4 h = **25 kernel-h** (40; 2–3 segments) | 1.5 × 3.6 = 5.4 T4-h (6.5) | yes, after a timing cell |
| all 18 | **≈ 46 kernel-h (75), 0 T4-h** | ≈ 16–20 T4-h | |

At 5 seeds: ≈ 77 kernel-h (125) or ≈ 27–33 T4-h, which does not safely fit one 30 h week. So the whole cook-off CAN
fly on free CPU seats and leave W52's T4 hours for something that needs them. One venue for every arm, chosen
before the freeze: the Z / NB rows it reads beside flew on T4 (e2b), H and its Z on CPU (e2c).
**No job could be dry-printed: G, A and D are not built in B's world yet** (`e4_anf_sac.py` is part (a)'s
HalfCheetah learner). (12-22: all three are now built; a job dry-prints only in the launcher test, with the stamp frozen in memory.) Owed after (a) reproduces and before a freeze: the three filters + `-N` twins as `pilot_b2`
arms, a carry test each, a launcher variant, one timing cell for G, A, D.

**Arm A built (12-22, J61, after part (a)'s read; `learned_eye.SparseSAC`, `critic: "sparse"`).** Same prune rule as the code that
reproduced (test (7): the two drop the same weights). Two of part (a)'s own differences are gone: the mask is applied after every
optimiser step inside the update, and a regrown weight starts at exactly 0. Ours, not theirs: B's Adam 3e-4 with no weight decay (theirs
1e-3, 2e-4), LayerNorm in the critic, batch 256, learned temperature, after VecNormalize, and K1's resets, which draw a new mask and restart
the 1000-update clock. At 50k decisions between resets SET changes a mask about 50 times, against ≈ 975 in part (a)'s life; each change
moves 5 %. **For the sitting:** that is the setting most likely to weaken A here, and it is stated before any seed.
**Found on the way:** the toy that guards part (a)'s SET passes its 0.3 bar on seeds 0–2 by luck; on seeds 0–9 the same code misses it 5
times (mean 0.322, sd 0.071). A's layer reads 0.342, sd 0.056, on that toy. The new test reads the same 0.3 on the ten-seed mean. Part
(a)'s verdict does not rest on the toy. The pack is now 18 cells, 6 units; the timing kernel holds D, G and A.
Cut-and-carry identity holds for A-N (`test_e4b_chain.py A`); a carry loaded as plain SAC differs. Cost, box, one pinned core, seed 974, 1,024
trained decisions twice: A 8.1 / 9.3 dec/s, plain net 9.7 / 9.5 (A's first run, beside another job of mine, 7.7 / 7.5). So A costs about
× 1.1, and the cook-off stays ≈ 32–34 kernel-h on normal hosts (≈ 55 on slow ones), 0 T4-h. A Kaggle timing cell is still owed.

## Branches

- (a) does not reproduce (ANF not above dense, or outside the band) → no arm A in (b); find why
  (our SET build vs theirs) before any seat; G and D proceed only if the sitting says so.
- An arm's published settings cannot be found (ANF's code; RLJ's Appendix C) → `RESEARCH:` INBOX
  line; that arm waits.
- G or A credited → a learned filter lets B eat from raw named rays: H's rival, raced by cook-off.
- Only twins filter, no arm eats → filtering is solved, identity from 8 hashed bits is the
  remaining fault (§35 E-K): the `kind` row128 eye is the next row.
- Nothing filters at 300k → said as "not shown at 300k (pilot n = 3)", never extended in place.

## Not verified / open

**G's settings, read from the authors' code (12-22, `github.com/nshmn/architectural-bias-for-state-abstraction` @ `0a05f587`,
`only_sac_20_20_distractors_critic_attention.py`; the paper's Appendix C was in our copy all along, and this page said it was not).**
Two settings of our first build were wrong and now match: the gate's Adam lr is 1e-3 (ours was 3e-4), and the target critic
reads the live gate (ours read a Polyak copy). Still ours: B's critic at lr 3e-4 with LayerNorm (theirs 1e-3, none), the gate after
VecNormalize (theirs on the raw state), K1's resets. Same: logits start at 0, observations gated and actions not, one gate
for actor and critics, trained by the critic loss, batch 256, τ 0.005. Paper table 1 lists a max grad norm of 10; the
code has that line commented out, and so do we. Test (6) in `test_learned_eye.py`, mutant caught; G's cut-and-carry identity re-run and holds.
On the toy (`e4_probe/gate_speed_probe.py`: 10 useful of 1194 inputs), gate on useful / other inputs after 5,000 gradients: 0.645 / 0.422
(was 0.557 / 0.473); after 10,000: 0.651 / 0.361. Error 0.003 at 5,000, the same as before: the toy is solved either way, so this shows
a faster filter, not a better learner. Not run to the 50,000 gradients between two resets.

ANF's public code READ 12-21 (section above; six settings corrected); RLJ #113's code READ 12-22 (above); HalfCheetah-v3 vs v4 equivalence asserted from gym docs,
not measured; Kaggle rate for an 850-wide MLP inferred from e2b/e2c, not timed.

## Part (a) — built (J61 step 1, 2026-12-21, JACK)
`experiments/e4_anf_sac.py` (sbx SAC subclass, arms `anf` / `dense`) per the table above. Planted test
`tests/test_e4_anf_set.py` (run `python -m tests.test_e4_anf_set`; no pytest in the venv): toy 2 real +
98 noise, real-column density after 60 SET changes 0.44 / 0.34 / 0.31 (seeds 0–2, start 0.2) vs MUTANT
(prune largest) 0.03 / 0.03 / 0.00; the mutant applied to the module's own code path turns the test red.
The test's bar was guessed at 0.5 before any run and missed (plateau, not a slow climb); now ≥ 0.3 / < 0.1 —
a unit-test bar, not a pre-registered threshold. Smoke on HalfCheetah-v4 at 850 inputs: buffer holds 17
dims, both input kernels exactly 20 % nonzero, off-mask max 0, α constant 0.2. Two differences added to
the module docstring: one noise draw shared by the critic and actor losses of one update; the re-mask runs
after the whole sbx update (the actor step and the target soft-update see one un-re-masked critic step).
