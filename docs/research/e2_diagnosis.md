# E2 diagnosis — is the food in the unlabelled eye at all? (J53 step 1; 2026-12-14, JACK)

Instrument check, names no brain. Code: `experiments/e2_diagnosis.py` (run
`PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.e2_diagnosis 20000`,
then `... e2_diagnosis conv 20000`). Raw: `docs/research/world_card_data/e2_diagnosis/*.json`
(copies of `/data/jack-logs/e2_diagnosis/`). Box, jack-std (mujoco 3.17.0), nice 19,
≈ 12.5 CPU-min in all.

**Data.** Brain A's in-world makers, which build each world through `pilot_world` the same way
B's chains do: `world="e2"` = `PILOT_E2_ARMS["E2-B"]` (row128 eye, `paint="name"`, no dark eye),
`world="s2"` = S2-B (bins16, kind paint, dark eye). Random policy (`action_space.sample()`),
seed 7301 (not a race, pilot or timing seed), 20,000 decisions per world, **the same lives in
both** (same seed, same actions, 6 deaths each, identical labels). Label = the bearing of the
nearest floor food in the body frame, 8 bins of 45°. Split in time: first 70 % train (about
4 lives), last 30 % held out (unseen lives and layouts). Chance = the held-out majority class.
Must-fail control = the same probe trained on permuted labels.

## (b) Is the food in the eye? Held-out accuracy on unseen lives (vision slice only)

| eye | chance | ridge | 2-layer MLP (128) | circular 1-D conv | permuted control (ridge / MLP / conv) |
|---|---|---|---|---|---|
| **E2: row128 + name paint** | 0.160 | **0.180** | **0.192** | **0.213** | 0.117 / 0.124 / 0.123 |
| S2: bins16 (kind paint) | 0.160 | 0.566 | 0.428 | — | 0.120 / 0.136 / — |

Every control reads at or below chance, so these probes can fail. **On E2's eye, none of the
three probe families reads the food's bearing on new lives much above chance (0.18–0.21 against
0.16). On the same lives, bins16 reads it at 0.57.** The conv probe shares weights across
directions, like the encoders in DrQ and SAC-AE: if the food were plainly in the row, it should
have read it. It gains 0.05 over chance.

A trap the smoke runs exposed: at 1,500 decisions (no deaths, so the held-out part is the same
life) E2's eye read 0.71 / 0.78 / conv 0.70 (800 decisions). That was the probe learning one
place, not reading the food. Only the 20k run, scored on new lives, measures the eye.

**What the name paint shows of food (an observation; nothing here tests it as the cause).**
The paint gives one texture number per ray, a hash of the geom's name. The two floor foods are
`obj0` = 0.784 and `obj1` = 0.150. Of the 39 geoms, `wall0` (0.763) and `stair0` (0.808) sit
within 0.03 of obj0, and `obj2` (0.114, not a floor food) sits within 0.04 of obj1. So food is
two arbitrary numbers among 39, and its nearest neighbours are walls and stairs. Nothing marks
food as a kind. bins16 is built from the same 128 rays (same geometry, same hits) with a kind
channel per ray. The difference between the two eyes is **what a ray says it hit**, not where
it looks.

## (a) The observation's scale, raw and as B sees it (first 5,000 decisions)

B's normaliser is SB3 `VecNormalize(norm_obs=True, clip_obs=10)` (`pilot_b.run_b`). The
statistics below are its final running stats over these 5k decisions.

| | E2 vision (256) | S2 vision (80) | the rest (42: audio, touch, proprio, needs), both |
|---|---|---|---|
| raw range / median sd | 0..1 / 0.244 | 0..0.996 / 0.116 | −3.90..13.38 / 0.165 |
| constant channels (sd < 1e-6) | 0 | 29 (kinds not seen in 5k) | 8 |
| normalised: share of input variance from vision | **0.902** | 0.632 | — |
| normalised: fraction clipped at ±10 | 0 | 0 | 0.0004 |

The normaliser does what it should: no blown-up channels, and almost nothing clipped. The
width effect is real, though. After normalising, **90 % of what reaches B's first layer is
eye** (bins16: 63 %), and on E2 that eye carries almost no food direction that can be read
across lives. This matches J17's 91 % on row128 (PUBLISHED_PRIORS §24). J17's hunt already ran
four published critic cures on row128 under B, one seed each at 100k: SimBa (which includes
RSNorm), AdamW with weight decay, a split first layer, and OFN. None held, and SimBa's sighted
arm ate less than its blind twin (WORLD_CARD § J17 hunt).

## Reading (J53's branches)

- **The probe reads at or near chance → the eye is broken, not the brain** (J53's first branch).
  "Worse than blind" now has a fault that fits: 90 % of B's input is a block that, at this
  sample size, says almost nothing about where food is. B has to fit that block, and the blind
  twin does not. This fits the record's "plain SAC fails on wide raw input". It is the order's
  pipeline-fault reading, with the fault in the eye's content rather than its scale.
- So, per the branches: **no learner seed on E2's eye until a probe reads above chance**, and
  **J54 step 3 (brain A's three lives on this eye) is held**. J54's step 1 (timing) still runs.
  The three-arm N/S/Z prereg (step 3) waits for the fixed eye, because S would only repair an
  eye that carries nothing.
- **Limits (stated, not hidden):** one seed. A random policy. About 4 training lives, so the
  probe saw about 4 layouts, while a learner at 1M decisions sees hundreds of lives. This
  measures how easily food can be read from a small sample, which is a lower bound on what is
  there. The comparison stands because bins16 reads 0.57 on the same small sample.
- **Next (J53, the eye fix):** add a `jack_env` option, byte-equal by default, that keeps "no
  kind handed" but makes looks distinguishable. Candidates: a texture code that is not one
  scalar (e.g. a few hashed bits per ray), or spreading the name hash so no two geoms sit within
  Δ. Re-run this probe (20k, seed 7301, same split) on it beside bins16. Only an eye that reads
  above chance gets learner seeds. The record's encoders (DrQ-v2 conv with a ±4 px shift,
  SimBa RSNorm) come after that, as J53's S arm.

## The eye fix, first try: `paint="namebits"` (J53, 2026-12-14, `49c71e8e`)

Option in `jack_env` (row128 only; every existing paint byte-equal — `test_jack_env_namebits`
ALL PASS, name/kind paint tests still pass): each ray reads [distance, 8 bits hashed from the hit
geom's NAME], zero on a miss. No kind handed over; obj0/obj1/obj2 each have a look no other geom
shares (38 distinct codes among 40 geoms). Vision 128 × 9 = 1152. Same probe, same seed 7301,
same 20k random decisions (same lives: 6 deaths in each world), same held-out split; JSON
`/data/jack-logs/e2_diagnosis/e2_diagnosis_namebits.json`:

| eye (vision only) | ridge | MLP | permuted ridge / MLP | chance |
|---|---|---|---|---|
| E2 (name paint, 1 scalar a ray) | 0.180 | 0.192 | ≤ 0.136 | 0.160 |
| **namebits** (8 bits a ray) | **0.308** | **0.209** | 0.111 / 0.158 | 0.160 |
| bins16 (kind handed; re-run in the same job, reproduces exactly) | 0.566 | 0.428 | 0.120 / 0.136 | 0.160 |

- **Reads above chance, but half of bins16.** Ridge gains 7× E2's margin over chance (+0.148
  vs +0.020) and its control falls to chance; the MLP barely moves (1152 wide on 14k
  decisions from ~4 lives — it overfits; a probe size limit, said, not a property of the eye).
- Bit-hashed looks are *linearly* readable where one scalar was not. The rest of the gap to
  bins16 is what a kind channel gives for free: 128 separate rays, each needing its own weights
  to learn "this code = food". A shared per-ray encoder (1-D conv — DrQ-v2's idea on a row) is
  the published answer to exactly that, and it is J53's S arm.
- **Next:** the conv1d probe (`e2_diagnosis conv 20000 e2nb`, launched 07:45Z detached → `e2_diagnosis_conv_e2nb.json`, log `namebits_conv.log`) on namebits beside E2's 0.213; if it reads
  well above E2's, namebits is the eye the N/S/Z prereg is drafted on (S = shared conv encoder).

## The conv1d probe on namebits (J53, 2026-12-14 07:49Z, harvested 08:10Z)

Same seed 7301, same 20k decisions and split, same circular 1-D conv (2 × Conv1d(16, k5), shared
over the 128 azimuths, linear readout), `ch = 9` per ray. JSON
`/data/jack-logs/e2_diagnosis/e2_diagnosis_conv_e2nb.json`, cpu 410 s:

| eye | conv1d | permuted-label control | chance |
|---|---|---|---|
| E2 | 0.213 | 0.123 | 0.160 |
| **namebits** | **0.247** | 0.115 | 0.160 |

- **Above chance and above its control, but NOT "well above" E2's 0.213** (+0.034). The
  previous worker's informal bar does not fire; said plainly. On namebits the conv reads *below*
  the ridge (0.247 vs 0.308): at ~4 lives / 14k decisions a 2-layer conv with a 2048-wide
  readout is sample-starved, the same way the MLP was. All three probes are lower bounds.
- **What this settles for the N/S/Z draft.** (i) J53's branch rule — "no learner seed until it
  reads above chance" — is met by namebits on all three probes (ridge +0.148, MLP +0.049, conv
  +0.087 over chance; every control ≤ chance). (ii) S cannot be RSNorm: B already standardises
  its input with running stats (`pilot_b.py` l. 557, `VecNormalize(norm_obs=True)`), and the
  ridge's 0.308 is read on exactly such standardised input — RSNorm would be a no-op arm. So S is
  the **shared 1-D conv encoder** (DrQ-v2's idea cut to a row), the only published fix B does not
  already have. (iii) Because the eye itself changed, an arm with the namebits eye and NO encoder
  is needed to tell "the eye was the fault" from "the encoder was" — see the draft.
