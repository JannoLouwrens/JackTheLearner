# E4 — a learned filter in front of the hashed-name eye (DRAFT)

**STATUS: DRAFT 2026-12-16 13:27 UTC (JACK worker, order J59, ruling 231). NOT frozen, NOT built,
NOT seated. Text only. The sitting that holds E3's read ranks it against H; nothing here runs
before that sitting says so.**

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
| env | HalfCheetah-v3 (mujoco-py) | HalfCheetah-v4 (mujoco 3.2.3) | v3 needs mujoco-py, not installable here; same model XML, v4's obs identical (17) |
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

**Seeds, size, bar — taken from e2c unchanged:** seeds 3101–3103, T 300k, late life = starts at
≥ 150,000. An arm **eats**: late meals a life > 2 × Z's on ≥ 2 of 3 seeds; **harms** < 0.5 × Z
on ≥ 2 of 3. An arm is **credited only if it eats AND its -N twin does not eat** (e2c's H/HY rule).
A filter **filters** when its -N twin's late meals ≥ 0.8 × Z on ≥ 2 of 3 (e2b's N was ×0.31–0.48).
Note for the sitting: E3 moved to 5 seeds / ≥ 4 of 5 (ruling 228); this draft keeps e2c's 3 / ≥ 2
of 3 as the order says — the sitting may raise it before a freeze, never lower it.

**Price.** Box single-core rates (e2b probes): NB/N/Z 10.2 dec/s; S (conv encoder) 3.95. G and A
cost ≈ NB; D ≈ S. Kaggle CPU at e2b's 0.78 ratio: G, A, their twins ≈ 8 dec/s → 300k ≈ 10.5 h
(2 segments); D and D-N ≈ 3.1 dec/s → 27 h (4 segments). 18 cells: 12 × 10.5 + 6 × 27 ≈ 288
cell-h ≈ **72 Kaggle-CPU kernel-h** at 4 cells a kernel. **On T4** (e2b's measured S 45.6, Z 50.4
dec/s a cell, 2 cells a kernel): 300k ≈ 1.7–1.9 h a cell → 9 kernels ≈ **17–20 T4-h** — the GPU is
the right venue for (b); D must be timed first (one ≤ 1 T4-h timing cell for G, A, D at 20k).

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

ANF's public code not yet read (SET details from §3 text); RLJ #113's Appendix C hyper-parameters
(lr for the gate) not in our text copy; HalfCheetah-v3 vs v4 equivalence asserted from gym docs,
not measured; Kaggle rate for an 850-wide MLP inferred from e2b/e2c, not timed.
