# A2-off — brain A at the authors' CURRENT preset, read at 200K: FROZEN 12-03 10:45 (ruling 135)

STATUS: FROZEN 2026-12-03 10:45 UTC (JACK) under ruling 135 — intent posted in ORDERS INBOX 07:45, 3 h passed, no sitting objected. No term below moves; OPEN 2 (the layer-by-layer size print vs Ext. Data Table 4) is apparatus still owed before any score is read; OPEN 3 takes its default (lr-0 = rows.py's frozen `learning_starts = 2 × total`).
Order J37; ruling 154 (terms), ruling 135 (freeze after a 3 h INBOX intent). Re-drafted
2026-12-03 07:45 UTC (JACK) from ruling 154 + PUBLISHED_PRIORS §33. The 11-28 "DRAFT-BLOCKED"
text (no band at an affordable frame count) is in git history (`git log -- this file`); §33 found
the band it lacked. Nothing below was measured by us unless it says "ours".

## Published number (the known answer)
Nature 2025 (s41586-025-08744-2), supplement MOESM1 Fig. 5 (vector `curves_dmcp.pdf`, read from
the path coordinates, §33 / `/data/jack-research/sec33_E/`): DreamerV3 at the DMC-proprio preset of
Ext. Data Table 2 (size 1M, replay ratio 1024, action repeat 1, 16 envs), 5 seeds, mean ± 1 std:
- **200K env steps: 811.4 ± 29.4** (a real plotted point) — the row is read here.
- 120K: 645.4 ± 56.1 — printed beside, decides nothing.
Five of five published seeds reach ~811 at 200K: the task is learnable at this size.

## The rule (ruling 154 — not the worker's to move)
- Task: DMC `cartpole_swingup`, proprio (state vector), the official preset unchanged except the
  differences listed below.
- Seeds **30, 31, 32**. Never-trains twin: seed 30, learning rate 0 (no gradient changes weights).
- Score of a run at P = mean return of training episodes ENDING in **(P − 40K, P]** (the curve's
  40K bin; env steps = decisions at repeat 1). No episode in the window = NOT JUDGED.
- **REPRODUCES iff the 3-seed mean @200K lies in 752.6 – 870.2** (rows.py's convention, mean ± 2
  × the published std). Above → MISS ABOVE; below → MISS BELOW.
- The twin must score **below 752.6** @200K, else the row is **VOID** (the window or task would not
  separate learning from not learning).
- **No extension.** A lost seed or twin = NOT JUDGED, never re-bought on another seed.
- Scorer: `experiments/brain_a/a2_off.py` (`judge`), planted cases each way in
  `experiments/tests/test_a2_off.py` (6/6 PASS 12-03; mutants "window closed on the left" and
  "twin never voids" both caught). It refuses any seed outside 30–32.

## Ours beside theirs
| setting | Nature Fig. 5 | ours (A2-off) | same? |
|---|---|---|---|
| code | official JAX (`e01491f` preset) | sheeprl `dreamer_v3_5` port (`rows.py` BASE) | port vs official — the thing under test |
| size | 1M (hidden 64, 512 rec., 4 codes) | `dreamer_v3_5_1M` | same by name; layer-by-layer check is OPEN 2 |
| train / replay ratio | 1024 | `algo.replay_ratio=1.0` (= 1024 / (16 × 64)) | same if "replay ratio" = `train_ratio` (unverified, §33) |
| action repeat | 1 | `env.action_repeat=1` | same |
| envs | 16 | 4 | **differs** — changes batch timing, not the ratio |
| x axis | env steps = decisions | `algo.total_steps=200000` | same at repeat 1 |
| score | 40K-binned curve | episodes ending in (P−40K, P] | binning vs smoothing unverified (§33) |
| seeds | 5, mean ± std | 3 + lr-0 twin, mean | a 3-seed mean against a 5-seed spread — said here, not corrected |
| hardware | GPU (1.5 GPU-days for 1M) | Kaggle / Colab T4, 1 seed per session | apparatus |

## Cost (inferred, ours)
200K gradient steps a seed at 25.9 steps/s (size 1m, T4, compiled; §2 "ours") ≈ **2.1 T4-h a
seed**; 3 seeds + twin (the twin takes no gradient steps) ≈ 6.5–8.5 T4-h. If a seed's first-hour
rate projects > 3 T4-h, it is stopped, the rate written, INBOX (order J37's branch).

## Launch (order J37 (2))
After J36's five sessions are seated: as many seeds as W48's spare still takes before Sat 00:00
(Kaggle's refusal is the truth), the rest on W49 from Sat 00:05. Score ONCE into `KNOWN_ANSWERS.md`.

## OPEN (for the freeze; none moves a term above)
1. **Kernel not built.** `rows.py`'s parser and unit check assume repeat 2 (env step = 2 ×
   policy_step; first episode line at policy_step 2,000). A2-off's kernel needs its own: at repeat 1
   with 4 envs the first episode line reads policy_step = 4,000 and env step = policy_step. Built
   and planted before any launch; `rows.py` itself stays untouched.
   **BUILT 12-03 08:40** in `a2_off.py` (own overrides = rows.BASE with repeat 1 + replay_ratio 1.0,
   parser env step = policy_step, unit check 4,000 for envs 0–3, runner, one-seed kernel body);
   `experiments/tests/test_a2_off_kernel.py` 6/6, mutants "repeat 2" and "twin trains" caught.
   No push subcommand yet (it waits for the freeze).
2. Size 1M layer-by-layer against Ext. Data Table 4 (hidden 64, 512 recurrent, 4 codes) — a print
   at kernel start, compared before any score is read.
   **BUILT 12-03 12:40** in `a2_off.py` (no term moved): the kernel composes this arm's overrides,
   builds the agent on CPU and measures the torch modules (not config keys) against `EXPECT_1M` =
   official configs.yaml agent defaults + `size1m` (deter 512, hidden 64, stoch 32 × 4 codes, blocks
   8, img/obs/dyn layers 2/1/1, enc/dec 3 layers, reward/continue 1, actor/critic 3, all 64 units,
   255 bins); a mismatch runs no GPU step, and `score` refuses any file without an OK print. Ours,
   measured (probe venv, sheeprl 0.8.5): **all 21 lines match**; params 521,669 + 49,666 + 66,111 =
   637,446 (beside; nominal "1M"). Real-build mutants deter 1024 / units 128 / 16 codes / the 12M
   preset each caught. `experiments/tests/test_a2_off_size.py` 5/5 (EXPECT re-derived from the
   authors' yaml). Found + fixed: `score` passed the runner's (step, return, env) triples to a
   judge that unpacks pairs — it would have crashed on the first real file.
3. The twin's lr-0 mechanism: `rows.py`'s frozen twin used `learning_starts = 2 × total` (no
   gradient step). Default: the same mechanism here (it is the arm's established "never trains").
