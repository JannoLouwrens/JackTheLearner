# KNOWN_ANSWERS — our builds against published numbers (ORDERS J3, PUBLISHED_PRIORS §5)

A build is trusted only after it lands a published number on a small standard
task. Environment: `/data/venvs/jack-std` (§5 pins). Code: `experiments/brain_b.py`.
Rules are in that file's docstring, committed before each run.

| # | task | run | steps | published | ours | seeds | verdict |
|---|---|---|---|---|---|---|---|
| 1 | Pendulum-v1 | SB3 SAC, Zoo entry unmodified (`lib`) | 20,000 | −298.4 ± 10.3; accept −314.7…−282.1 | −319.5 ± 34.8 (−312.5 −281.8 −305.6 −321.8 −376.0) | 0–4 | **MISS** |
| 1 | Pendulum-v1 | Brain B: SBX SAC + LayerNorm, Zoo entry (`ours`) | 20,000 | same band | −285.9 ± 10.0 (in band; does not count — lib missed) | 0–4 | not judged |
| 1 | Pendulum-v1 | control: never trains (`ctrl`), must fail | 20,000 | outside band | Kaggle 11-16: −1227.6 ± 35.5 | 0–4 | holds |
| 1b | Pendulum-v1 | re-registration, 15 fresh seeds, `lib` (rule in `brain_b.py`) | 20,000 | same band, unchanged | −309.3 ± 13.7 (SE 3.5) | 5–19 | **REPRODUCES** |
| 1b | Pendulum-v1 | Brain B `ours` (SBX SAC + LayerNorm) | 20,000 | same band | −302.0 ± 22.2 (SE 5.7) | 5–19 | **REPRODUCES** |
| 1b | Pendulum-v1 | control `ctrl`, must fail | 20,000 | VOID if ≥ −314.7 | −1227.7 ± 58.8 | 5–9 | holds |
| 2 | Pendulum-v1 | SB3 PPO, Zoo `ppo.yml` entry unmodified (`r2lib`; rule `7df7160e`) | 102,400 | −187.6 ± 17.0; accept −213.2…−162.0 (5-seed mean of last-100-episode return) | −221.5 ± 44.6 (−204.6 −178.5 −210.5 −217.2 −297.0; Kaggle jack-cpu-1794807554) | 0–4 | **MISS** |
| 2 | Pendulum-v1 | control `r2ctrl` (learning rate 0), must fail | 102,400 | VOID unless every seed < −213.2 | −1257.7 −1214.1 −1239.3 −1236.2 −1239.4 | 0–4 | holds |
| 2b | Pendulum-v1 | re-registration, 15 fresh seeds, `r2lib` (rule `c442a757`) | 102,400 | same band, unchanged | −199.5 ± 24.1 (SE 6.2; −195.8 −192.7 −195.0 −260.9 −211.6 −228.9 −165.6 −193.2 −173.7 −189.8 −183.3 −177.8 −217.2 −192.7 −214.2; Kaggle jack-cpu-1794808095) | 5–19 | **REPRODUCES** |
| 2b | Pendulum-v1 | control `r2ctrl`, must fail | 102,400 | VOID unless every seed < −213.2 | −1241.5 −1229.3 −1224.5 −1266.3 −1235.5 | 5–9 | holds |
| 3 | MountainCarContinuous-v0 | SB3 SAC gSDE Zoo entry unmodified (`r3lib`; rule `824b0a2a`) | 50,000 | deterministic eval > 90 on ≥ 3 of 5 (public 9/10 in 93.4–95.3) | 94.8 94.5 95.5 95.0 93.5 — 5 of 5 | 0–4 | **REPRODUCES** |
| 3 | MountainCarContinuous-v0 | control `r3ctrl` (no gradient step), must fail | 50,000 | VOID if > 90 on any seed | −0.3 −2.8 −3.5 −0.9 −0.8 — 0 of 5 | 0–4 | holds |
| 3b | MountainCarContinuous-v0 | Brain B `r3ours`: SBX SAC + LayerNorm, Zoo numbers (rule `b09adb6a`); ctrl `r3octrl` | 50,000 | same bar | 96.0 96.0 94.9 95.2 95.5 — 5 of 5 (Kaggle jack-cpu-1794805793) | 0–4 | **REPRODUCES** |
| 3b | MountainCarContinuous-v0 | control `r3octrl` (SBX, no gradient step), must fail | 50,000 | VOID if > 90 on any seed | −0.3 −0.1 −20.6 −0.1 −0.0 — 0 of 5 | 0–4 | holds |
| 4 | MountainCarContinuous-v0 | SB3 PPO, Zoo `ppo.yml` entry unmodified (`r4lib`; rule `5d794fba`), ctrl `r4ctrl` lr 0 | 20,000 | training return 87.5 ± 4.2 (n 10); accept 80.6…94.4 (m ± 3s√(1/5+1/10)) | 78.2 (87.4 92.9 84.0 82.1 44.9; seed 4 solved, then collapsed to ≈0 over its last 12 episodes; Kaggle jack-cpu-1794809416) | 0–4 | **MISSES** |
| 4 | MountainCarContinuous-v0 | control `r4ctrl`, must fail | 20,000 | VOID unless every seed < 80.6 | −1.0 −7.8 −2.2 −6.2 −4.9 | 0–4 | holds |
| 4b | MountainCarContinuous-v0 | re-registration, 15 fresh seeds, `r4lib` (rule `9147eef5`) | 20,000 | STRICTER: formula at k 15 → 82.4…92.6 (k 5 band reported only) | 72.6 ± 25.7 (86.4 18.0 22.3 84.9 72.4 85.1 92.3 79.7 66.5 92.0 82.6 90.1 87.3 92.7 35.9; median 84.9; seeds 6, 7, 19 solved then collapsed; Kaggle jack-cpu-1794810241) | 5–19 | **MISSES** → stack hunt |
| 4b | MountainCarContinuous-v0 | control `r4ctrl`, must fail | 20,000 | VOID unless every seed < 82.4 | 18.7 −1.5 −4.4 −9.5 −6.3 | 5–9 | holds |
| 4c | MountainCarContinuous-v0 | stack hunt: same entry under the PUBLIC store's own stack (py3.9, SB3 1.7.0, gym 0.21.0, torch 1.12.0, numpy 1.23.1; `r4pub`, rule `aa209cd5`, `experiments/row4_stack.py`, box) | 20,000 | reading A ≥ 3/20 collapse (< 60) / B ≤ 1 and mean in 82.6…92.4 / C otherwise | 82.3 ± 11.6, median 84.2 (86.0 82.4 82.7 78.9 83.9 91.4 80.1 88.6 93.5 82.0 88.3 42.1 92.4 68.7 88.9 84.0 85.9 84.4 69.2 92.0); 1/20 < 60 (seed 11 solved then collapsed), 2 more partial; vs ours (rows 4+4b, 20 seeds, 74.0 ± 23.9, 4/20): Mann-Whitney p 0.66, Fisher collapses p 0.34 | 0–19 | **VOID** (control) — data: C |
| 4c | MountainCarContinuous-v0 | control `r4pubctrl` lr 0, must fail | 20,000 | VOID unless every seed < 60 | **98.0** −2.1 −1.6 −8.6 −0.7 — seed 0's frozen initial policy solves every episode (98 each, 191–430 steps) | 0–4 | **BREACHED** |
| 4d | MountainCarContinuous-v0 | same-against-same, both stacks on the box: ours `r4dours` (SB3 2.9.2/gymnasium 1.4) vs published `r4dpub` (SB3 1.7.0/gym 0.21); rule `5d62e91a`, `experiments/row4d.py` | 20,000 | REPRODUCES iff Hodges-Lehmann 90% CI of ours − pub ⊂ ±5 AND collapse Fisher p ≥ .05; DIFFERS iff MW or Fisher p < .05; else extend to 40/arm | n 20: ours 74.2 ± 16.0 (4/20 < 60), pub 81.8 ± 15.8 (1/20 < 60; seed 25 = 20.6); HL −7.0, 90% CI [−15.7, −0.8]; MW p 0.064; Fisher p 0.34 | 20–39 | **INCONCLUSIVE** at 20 → extension (seeds 40–59) harvested below |
| 4d | MountainCarContinuous-v0 | the one pre-registered extension, pooled n 40 per arm (same rule, `experiments/row4d.py`) | 20,000 | same three readings; INCONCLUSIVE at 40 = MISSES | ours 72.6 ± 19.0, median 79.4, 9/40 < 60 (seeds 40–59: 71.0); pub 73.4 ± 28.5, median 83.1, 6/40 < 60 (seeds 40–59: 65.0, three runs end below 0); HL −3.75, 90% CI [−9.1, +0.6]; MW p 0.16; Fisher collapses p 0.57 | 20–59 | **MISSES** (not shown equivalent at 40) |
| 4d | MountainCarContinuous-v0 | control lr 0, 10 per stack | 20,000 | VOID if > 3/20 reach 60 or learners-vs-ctrl Fisher p ≥ .001 | 1/20 ≥ 60; learners vs ctrl Fisher p 2.3e−10 | 20–29 | holds |
| 4d | MountainCarContinuous-v0 | control lr 0, 10 per stack, on its distribution | 20,000 | VOID if > 3/20 reach 60 or learners-vs-ctrl Fisher p ≥ .001 | 1/20 ≥ 60 (pub seed 29 = 86.4; two more at 53.6, 50.4); Fisher p 3.7e−10 | 20–29 | holds |
| J10-1 | Humanoid-v5 (Gymnasium 1.4.0, MuJoCo 3.17.0, defaults) | floor: random actions / zero actions, 100 episodes each, reset seeds 0–99 (rule `c4dfd21c`, `experiments/humanoid_floor.py`, box, 3 CPU-s) | ≤ 1,000 per episode | §4: random 110 ± 30 in 23.5 steps; zero 199 ± 3 in 40 steps — an EARLIER ON-BOX measurement, not a literature figure; accept random mean in [80, 140], zero in [196, 202] | random 109.9 (SD 30.3, SE 3.0) in 23.47 steps (16–58); zero 198.5 (SD 3.2) in 40.32 steps (40–41); zero beats random | 0–99 | **REPRODUCES** (the floor; the reference's ± is the per-episode SD) |
| N1-dyna | Dyna maze 6×9 (Sutton & Barto Ex. 8.1 / Fig. 8.2), γ 0.95, α 0.1, ε 0.1 | upstream `ShangtongZhang/reinforcement-learning-an-introduction@96bc2036` `chapter08/maze.py` UNMODIFIED, 30 runs (book; repo uses 10), seeded per run (rule `f6c3f074`, control re-registered `b4aa7f65`, `experiments/dyna_maze.py`, box, 146 CPU-s) | 50 episodes | book: ~25 episodes to ε-optimal at n = 0, ~5 at n = 5, 3 at n = 50; E = first episode the 30-run mean is ≤ 21 steps 5 in a row; accept E0 15–40, E5 3–8, E50 2–5, ordered | E0 = 28, E5 = 6, E50 = 3; episode-2 mean 743 / 150 / 39 steps; last-10 mean 17.7 / 17.1 / 17.0 (optimum 14) | 0–29 | **REPRODUCES** |
| N1-dyna | control: never trains (n 0, α 0), must never settle | 50 episodes | VOID unless E = ∞ and last-10 > 100 | E = ∞, last-10 mean 930 steps | 0–29 | holds |
| N6-rl2-task | Bernoulli bandits k 5, n 100 pulls, p_i ~ U[0,1] (Duan et al. 2016, arXiv:1611.02779 Table 1) | TASK CHECK, learner-free: random / greedy (Beta(1,1) counts) / Thompson, 1,000 instances (rule `74371e09`, `experiments/rl2_bandits.py`, box, 6 CPU-s) | 100 pulls | random 49.9, greedy 74.8, TS 74.7; accept \|ours − pub\| ≤ 3·SE·√2 | random 49.60, greedy 75.59, TS 74.80 (SE 0.43–0.53, tol ±1.8–2.3) | instances 10000–10999 | **REPRODUCES** (the task, not RL²) |
| N6-rl2-task | control: Thompson updated by an unrelated coin, must leave TS's band | 100 pulls | VOID unless outside 74.7 ± 2.20 | 49.43 | same | holds |
| N7-sc-task | Speech Commands v2, 35 words (Warden 2018, arXiv:1804.03209 §6) | TASK CHECK, learner-free: corpus counts + split disjointness (rule `b857ff29`, `experiments/speech_commands_task.py`, box, 0.8 CPU-s) | — | 105,829 utterances, 35 words, 2,618 speakers, exact; splits speaker-disjoint | 105,829 / 35 / 2,618; shared speakers 0/0/0; lists = TF `which_set` SHA-1 rule on 100% of files; split 84,843 / 9,981 / 11,005 | `/data/jack_corpora/speech_commands_v2` | **REPRODUCES** (the data, not an ear) |
| N7-sc-task | control: same files re-split at random (seed 0), same sizes; must share speakers | — | VOID unless shared > 0 | shared 2,115 / 2,255 / 2,307 | same | holds |
| N7-sc-testset | Speech Commands v0.02 official 12-class TEST archive (`speech_commands_test_set_v0.02.tar.gz`, the one `bcresnet@656f947a` main.py downloads) | TASK CHECK, learner-free: folders, the authors' test cap, speaker-disjointness from our train split (rule `ecc7c086`, `experiments/speech_commands_testset.py`, box, < 1 CPU-min; fetched 11-18 03:23, 112,563,277 B, sha256 cc2a00c1…acd51df) | — | 12 folders = authors' `label_dict`; `_silence_` = `_unknown_` = 408 (= `sample_per_cls_v2[2]`); 0 test speakers in train | 12 folders exact; 408 / 408; **4,890 clips**, 239 speakers, shared with train 0, with validation 0. Beside the rule: all 4,074 keyword + 408 unknown clips exist in our corpus and are in `testing_list.txt`; 3,775 + 382 byte-identical, the other 299 + 26 are short clips the archive zero-pads to 16,000 samples (the authors' `Padding` pads anyway) | `/data/jack_corpora/speech_commands_test_set_v0.02` | **REPRODUCES** (the test data, not an ear) |
| N7-sc-testset | control: 4,482 clips drawn at random (seed 0) from our train split through the same speaker check; must share speakers | — | VOID unless shared > 0 | shared 1,511 speakers | same | holds |
| N6-rl2 | RL² itself (TRPO, GRU 256, batch 250,000, ≤ 1,000 iterations; published 78.7) | not run: `experiments/rl2_cost_probe.py` floors one iteration at ≥ 138 CPU-s → ≥ 23 CPU-h a seed at 600 iterations (ruling 32: Kaggle or wait) | — | 78.7 | — | — | **NOT RUN** |
| N7-kws | BC-ResNet-1 keyword spotting, Speech Commands v2 12-class (Kim et al. 2021, arXiv:2106.04140; the paper's own table, read from its e-print 11-18: **v2 96.9 ± 0.30**, v1 96.6 ± 0.21 — PRIORS §7's "96.6–96.9%" was the two datasets, not a band; the rule must use 96.9 ± 0.30) | not run: `experiments/kws_cost_probe.py` (11-18, box, 1 thread) on the authors' model VENDORED VERBATIM (`Qualcomm-AI-research/bcresnet@656f947a` → `experiments/kws_bcresnet/`): 9,232 weights (published 9.2K, exact); 785 ms a training step at batch 100 + 59 ms log-mel → 200 epochs × 849 steps = 39.8 CPU-h train + 1.5 valid = **≈ 41 CPU-h a seed** — not an idle-slot row and not one Kaggle CPU session (PRIORS §7's "one CPU session each" is wrong for the published recipe); a free-GPU row. **CORRECTED 11-18:** the authors' `utils.py` caps `_unknown_`/`_silence_` at `sample_per_cls_v2` = [3077, 371, 408], so train is 36,923 clips (paper e-print: 36,923 / 4,445 / 4,890), not 84,843 → 370 steps/epoch → 200 × 370 × 844 ms = 17.4 CPU-h train + ~0.7 valid = **≈ 18 CPU-h a seed** (checked on our corpus: 30,769 train clips of the 10 words + 2 × 3,077 = 36,923 exactly; arithmetic from the stored step timings; probe constants fixed, not re-run). Still not an idle-slot row; at 4 threads it may fit one 12 h Kaggle CPU session — unmeasured. **THREADS 11-18 06:45** (`experiments/kws_thread_probe.py`, box, nice 19, 20 steps): 1 thread 741 ms wall (786 CPU) a step, 2 threads 453 ms wall (895 CPU) → 1.64× → 200 × 370 steps = 9.3 h wall train at 2 threads, + log-mel (~1.2 h at 1 thread, unthreaded here) + valid ≈ 10.5–11 h: at the edge of a 12 h cut ON THIS ARM BOX. 4 threads not run (customer cores); Kaggle is x86 — only a < 1 h Kaggle probe (queue rank 0) settles the fit. Published band per the paper: v2 96.9 ± 0.30 over 5 seeds (Table 1), 96.9 as a 10-seed mean (Table 2). Also: the official 12-class test set is a separate download — fetched and checked 11-18 03:30, row N7-sc-testset (4,890 clips, speaker-disjoint from train) | 200 epochs | v2 96.9 ± 0.30 | — | — | **NOT RUN** |
| J3-4 | Pendulum-v1 | in-house `ppo-needs` (the seated tanh-AWR learner) through the one adapter (rule `3054fbe6`, `experiments/inhouse_rows.py`, box) | 60,000 (3× 20,000) | a 100-episode training window ≥ −314.7 on ≥ 3 of 5 | best windows −578.4 −937.8 −1005.4 −1062.0 −1119.8 — 0 of 5 | 0–4 | **FAIL** (set aside, ruling 24) |
| J3-4 | Pendulum-v1 | control: same core, optimiser never stepped | 60,000 | reaches on ≤ 1 of 5 | −1215.5 −1199.1 −1227.4 −1214.6 −1234.7 — 0 of 5 | 0–4 | holds |
| J3-4 | MountainCarContinuous-v0 | in-house `ppo-needs`, same rule | 150,000 (3× 50,000) | deterministic eval > 90 at 50k/100k/150k on ≥ 3 of 5 | best checkpoints −0.016 −0.004 −0.001 −0.016 −0.008 — 0 of 5; **0 goals in 750 training episodes** | 0–4 | **FAIL** (set aside) |
| J3-4 | MountainCarContinuous-v0 | control, optimiser never stepped | 150,000 | reaches on ≤ 1 of 5 | −0.0004 −0.0012 −0.0001 −0.0009 −0.0006 — 0 of 5 | 0–4 | holds |

## Where each brain stands against the record (ORDERS Next-up 2; written 2026-11-24, B-6c-2 + A2-v1S-enc lines added 11-25; from the rows below — no verdict changed here)

One line per row of brain A and brain B. **In band** = the row's frozen rule reads REPRODUCES/PASS; **named miss** =
the rule ran to its end (extension included where it had one) and missed; **void** = the run could not test the claim.
For B, a row counts for `ours` (SBX SAC + LayerNorm) only when `lib` (the unmodified recipe) reproduces first.

| brain | row | task, steps | published | ours (mean) | stands |
|---|---|---|---|---|---|
| B | 1 | Pendulum-v1, 20k | −298.4 (band −314.7…−282.1) | lib −319.5 (5 seeds); ours −285.9 not judged | **named miss** (lib), superseded by 1b |
| B | 1b | Pendulum-v1, 20k, 15 fresh seeds | same band | lib −309.3; ours −302.0 | **in band** (lib and ours) |
| B | 3 | MountainCarContinuous-v0, 50k | > 90 on ≥ 3/5 (public 93.4–95.3) | lib 5/5 (93.5–95.5) | **in band** (lib) |
| B | 3b | MountainCarContinuous-v0, 50k | same bar | ours 5/5 (94.9–96.0) | **in band** (ours) |
| B | B-5 | DMC cartpole-swingup, 50k, 15 seeds | 853.0 (band 841.7–864.3 at k 15) | lib 833.8; ours 862.6 not counted | **named miss** (lib; one outlier seed 643.6, without it 847.4 — stated, not used) |
| B | B-6a | DMC cartpole-swingup_sparse, 150k | 776.5 (726.9–826.1) | lib 541.1; ours 172.4 not counted | **named miss** — the learner, not the eval (J19: frozen explorer s3 + win-then-lose s1) |
| B | B-6b | DMC reacher-easy, 150k | 929.9–1000 | lib 953.7; ours 958.1 | **in band** (lib and ours) |
| B | B-6c | DMC reacher-hard, 150k | 955.8 (905.7–1000) | lib 824.9 (10-ep eval); ours 888.7 not counted | **named miss**; under a 100-ep reference-style eval lib reads 908.3, in band by 2.6 — re-registration allowed once (ruling 70) → B-6c-2 |
| B | B-6c-2 | DMC reacher-hard, 150k, fresh seeds 5–9, mean of 100 re-seeded episodes (ruling 70's one re-registration) | 905.7–1000 | lib 933.8 (956.1/952.8/845.9/962.6/951.7), ctrl ≤ 7.6 | **in band** (lib); 6c stays a named miss beside it |
| A | A1 | DMC cartpole_balance, size 1m, 3 seeds | 100K 690–898 / 200K 932–1000 | 782.3 / 984.1 | **in band** |
| A | A2 | DMC cartpole_swingup, size 1m, 5 seeds | 100K 438–518 / 200K 740–816 | 393.3 / 788.2 | **named miss** at 100K (in band at 200K) |
| A | A2-v1S | DMC cartpole_swingup, size S (enc+dec 2×512, not the published 5×1,024), 3 seeds | same bands | 610.0 / 835.3 | **named miss — ABOVE** both bands; extension not run (ruling 78); matched arm A2-v1S-enc → next line |
| A | A2-v1S-enc | DMC cartpole_swingup, size S with the matched encoder (4 keys, 53/56 settings same), seeds 10–12 | same bands | **583.3 / 837.7** on the prereg window [P−30K, P) (seeds 575.9–587.8 / 818.3–853.3; never-trains twin s10 42.6 / 51.5, below band; all 4 commands = the frozen overrides). Beside, not read: (0.9P, P] 671.9 / 845.1, (P−30K, P] 597.3 / 839.9 — all MISS above. Read ONCE 12-02 by `rows.py enc-score` (`/data/jack-logs/brain_a/rows/enc_score_1202.json`) | **named miss — ABOVE** both bands, as A2-v1S was; matching the encoder did not bring it in. Prereg miss branch: a BUILD fault remains → diff vs official `ec526b9` (precision, replay size, pretrain first). Extension seeds 13–14 not run (J14 order: a miss is not re-run; QUESTION in ORDERS INBOX). **12-03: closed MISS ABOVE, ruling 154; TD-MPC2 676.7 @100K beside** (deciding nothing) |
| A | A2-off | DMC cartpole_swingup at the authors' CURRENT preset (Nature 2025, ratio 1024 → our replay_ratio 1.0, action repeat 1, 4 envs vs 16), seeds 30–32, `prereg/a2_official.md` FROZEN `530e8aa3` | 200K **752.6–870.2** (811.4 ± 29.4, 5 seeds, ESM Fig. 5); 120K 533.2–757.6 beside | **851.8** @200K window (P−40K, P] — s30 853.3 / s31 844.7 / s32 857.3; never-trains twin s30 (lr 0) **34.3**, below band. Beside, deciding nothing: 120K 771.3 / 817.8 / 796.9 (s31, s32 above that band). All three whole by `run_lost` (rc 0, uncut, unit ok); s32 `jack-ladder-1796429103` W49 (wall 7,915 s). Read ONCE 12-05 02:25Z by `a2_off score` (`/data/jack-logs/brain_a/a2off/reads/score_20261205T0225Z.json`) | **REPRODUCES** — gate 2 met: brain A reproduces a published number at its authors' current preset |
| A | A3 | DMC ball_in_cup_catch, size 1m, 3 seeds | 200K 931–967 | 956.1 | **in band** |
| A | smoke | his world, 20k, 1 seed | — (no published number) | (1)–(4) hold | not a record row — a smoke |
| B+K1 | J30 | his world, kind eye `bins16`, 500k, seeds 941–943, sighted vs blind + shuffled-bin twins | — (no published number; J24's EATS bar: above both twins 3/3 AND mean ≥ 2× higher twin) | sighted 27.41 / blind 3.34 / shuffled 2.36 (3/3 above both) | **EATS** — his own known answer, not a record row (`WORLD_CARD.md` § J30); J24 plain SAC 0.229 stays NOT SHOWN beside it |
| B+K1 vs B | r1L look 1 | E-food, rung L 1M, seeds 1421–1430, lock `9d3feb7e`, pin `495a766d` | — (no published long-life number, §20) | primary crossing: K1 10/10, baseline 9/10, identical times on 9 seeds; late-half rate K1 0.906 / K2 0.827 / baseline 0.000 / twin 0.007 | **NEEDS_LOOK_2** (p1 0.8376) — his own answer, not a record row; FORGE.md 12-02 |
| B+K1 vs B | r1L look 2 + Test A | E-food, rung L 1M; look 2 tranches 1+2 (1421–1440); Test A tranche 2 only (1431–1440, `r1L_late.md` FROZEN `09ce3928`), pin `495a766d` | — (no published long-life number, §20) | log-rank NOT_DISTINGUISHED (p2 0.5912); late-half keepers (rate ≥ 0.5) K1 10/10 vs E-food 0/10, Boschloo p < 0.0001; K1 late 0.86–0.97, baseline 0.00 ×10 | **K1 KEEPS EATING LATE — A_DIFFERS_LATE** (12-04, read ONCE, FORGE.md); his own answer, not a record row |

**B in one line:** reproduces on Pendulum (1b), MountainCarContinuous (3/3b), reacher-easy (B-6b) and reacher-hard on
the reference's test (B-6c-2, 11-25); three named misses on DMC stay (B-5, B-6a, B-6c), of which 6c was mostly our
eval's size and 6a is the learner. **A in one line:** 2 of 3
size-1m rows in band (A1, A3); A2 misses early at 1m and overshoots at size S (A2-v1S-enc); at the authors' CURRENT preset
A2-off REPRODUCES (851.8 in 752.6–870.2 @200K, 3/3 seeds, twin 34.3; 12-05) — gate 2 met. Not listed, because they are not brain A or B: the PPO library rows (2/2b, 4–4d), the
walking layer (J10-1 FAIL, J10-2 PASS 4/5 at 2M, 11-25), the in-house learners (J3-4…J3-6, set aside), Dulberg's grid (NH-1/NH-2),
the ear (N7-kws VOID) and the learner-free task checks (N1, N6, N7).

## Row 1 — the miss, and what it is not (11-16)

**The reference is right.** Pulled 11-16 from the Open RL Benchmark store
(project `openrlbenchmark/sb3`, anonymous GraphQL read; raw at
`/data/jack-logs/brain_b/orb/`): 14 finished SB3 SAC Pendulum-v1 runs with the
Zoo entry, final `rollout/ep_rew_mean` at 20,000 steps (= the mean of all 100
training episodes): −298.3 ± 9.9, range −315.1 … −283.5. Per seed: −315.1
−314.7 −308.1 −304.6 −302.5 −299.6 −297.8 −297.2 −293.8 −292.3 −290.8 −289.2
−286.4 −283.5. Stack in their configs: Python 3.8, SB3 1.x, gym 0.21
(Apr 2022 – Jan 2023).

**Our lib is worse, in both phases.** Two of five seeds fall below the
reference's worst. By 4-episode blocks: seed 4 learns about one block late
(eps 13–16 −757; reference mean −277, worst −609) and collapses once after
learning (eps 21–24 −903). Eps 21–100: lib −170.6 (seeds −173.5 −146.3
−177.6 −158.7 −196.7) vs reference −156.8 (−178.0 … −131.4). SBX `ours`
on the same seeds: −162.7.

**Why row 1b and not a fix yet.** Our lib's seed-level sd (34.8) puts the
5-seed mean's standard error (15.6) at the band's half-width (16.3): five
seeds cannot separate a broken stack from a heavy tail (rank argument: two of
five below the min of 14 has p ≈ 0.06 under one distribution). Row 1b runs
15 fresh seeds against the unchanged band; row 1 stays a miss. If lib misses
1b, the stack is the suspect: SB3 1.x / gym 0.21 / Python 3.8 against ours,
one difference at a time.

## Row 1b — both arms reproduce, with one honest caveat (11-16, kernel jack-cpu-1794795073)

Verdict by the pre-registered rule: **lib REPRODUCES (−309.3), ours
REPRODUCES (−302.0)**, control −1227.7 (run valid). Per seed, lib: −301.8
−315.6 −310.2 −300.1 −314.8 −295.5 −311.0 −311.9 −332.7 −317.9 −273.5 −322.5
−314.3 −316.7 −301.7; ours: −287.6 −303.9 −310.9 −308.3 −294.9 −293.1 −313.7
−316.9 −295.9 −358.1 −251.8 −304.9 −306.2 −300.8 −282.9.

Secondary (registered as reported, not deciding): two-sided Mann-Whitney
against the reference's 14 runs — **lib p = 0.011**, ours p = 0.42. Seeds
below the reference's worst (−315.1): lib 5 of 15, ours 2 of 15. So our
PyTorch `lib` stack sits about 11 points below the 2022–23 reference stack
(Python 3.8 / SB3 1.x / gym 0.21) — inside the band, but distinguishable from
it; lib over all 20 seeds (rows 1 + 1b) is −311.9. Brain B (SBX) is not
distinguishable from the reference. Read: the build is not broken (the rule
the order set is met), and the residual lib-vs-reference shift is a stack
difference to remember when row 3 compares SB3 numbers, not a reason to stop.

## Row 3 — the library reproduces; Brain B's exploration is a different recipe (11-16, kernel jack-cpu-1794803164)

`r3lib` (SB3 SAC, Zoo gSDE entry unmodified) solved all 5 seeds, deterministic
eval 93.5–95.5 — inside the public store's 93.4–95.3; first training episode
above 90 at episode 2–4; 352–459 training episodes in 50k steps. Control
(uniform random, no gradient step): −3.5 … −0.3, 0 of 5. Stack on the kernel:
Python 3.13, SB3 2.9.2, torch 2.11.0+cpu, gymnasium 1.4.0.

Before row 3b ran, the SBX source was read (sbx 0.28.0): `SACPolicy` accepts
`log_std_init` and `use_expln` and **silently ignores both** — the actor's
log-std is a state-dependent head (initial std ≈ 1, not exp(−3.67) = 0.025);
and SBX's `use_sde` holds one noise draw between `reset_noise()` calls (every
32-step rollout here), which is not gSDE's state-dependent noise matrix. So
row 3b tests whether B as built explores well enough for sparse reward under
the Zoo's numbers; a miss sends B to the pink-noise rule (§5), not a re-run.

## Row 3b — Brain B reproduces on sparse reward (11-16 05:19, kernel jack-cpu-1794805793)

`r3ours` (SBX SAC + LayerNorm, Zoo numbers, rule `b09adb6a`) solved all 5
seeds: deterministic eval 94.9–96.0 (worst single eval episode 94.5), against
the bar > 90 on ≥ 3 of 5 and the public store's 93.4–95.3. First training
episode above 90 at episode 1–4; 402–532 training episodes in 50k steps;
~335 s a seed. Control `r3octrl` (SBX, uniform random, no gradient step):
−20.6 … −0.0, 0 of 5 → valid. Stack: Python 3.13.18, sbx-rl 0.28.0, jax/jaxlib
0.11.1, flax 0.12.12, gymnasium 1.4.0.
So the two SBX departures named before the run (std starts ≈ 1; noise held
per 32-step rollout rather than gSDE) did not cost the sparse-reward row:
B may use its own exploration as built; the pink-noise fallback is not
triggered. Rows 1b and 3b are both reproduced by B; owed: rows 2 and 4 (PPO).

## Row 4c — the stack hunt (11-16)

**What was diffed.** The public store's runs (wandb `openrlbenchmark/sb3`, run
`2guwltm4` requirements.txt) used Python 3.9.16, SB3 1.7.0a12, rl-zoo3 1.7.0a12,
gym 0.21.0, torch 1.12.0, numpy 1.23.1. Source diff against ours (SB3 2.9.2,
gymnasium 1.4.0): the MountainCarContinuous step function is identical; rl-zoo3
1.7.0 copies gamma into VecNormalize as 2.9.2 does and its ppo.yml entry is the
same; PPO rollouts, timeout bootstrap and VecNormalize are behaviourally equal.
The one behavioural line, SB3 1.7's per-minibatch `reset_noise` in PPO.train,
only consumes RNG.

**What the machine said.** The published stack itself, run here on 20 seeds,
gives 82.3 ± 11.6 — the same solve-then-collapse failure (seed 11: 42.1) and
two partial ones (68.7, 69.2). It would itself miss row 4b's band
[82.4, 92.6]. Against ours it is indistinguishable at 20 seeds (Mann-Whitney
p 0.66; collapses 4/20 vs 1/20, Fisher p 0.34). The store's 10-seed sd 4.2
understates the recipe's spread: our band, built from it, is narrower than the
published code can meet on this machine.

**Why it is VOID anyway.** The registered control (`lr 0`, every seed < 60)
breached: seed 0's untrained initial policy solves MountainCarContinuous on
every episode (98.0). A frozen random network that pushes with the velocity's
sign solves this task; ours drew 0 of 10 such inits, the public stack 1 of 5.
A per-seed "every control below" clause is brittle on a task a lucky init can
solve; the next rule must state its control on the control's distribution,
written before it runs, not relaxed after it.

## Row 4d — same-against-same, first 20 seeds (11-16 13:05)

Both stacks on the box, fresh seeds 20–39, so host and seeds are not factors.
The control held on its distribution (1 of 20 frozen inits reach 60). At 20
seeds the reading is INCONCLUSIVE by the rule, but not neutral: the 90% CI of
ours − published, [−15.7, −0.8], lies wholly below zero (point −7.0) and the
Mann-Whitney p is 0.064 — ours scores lower, mostly by partial runs (30.4,
54.9, 58.4, 59.6) rather than more total collapses (4 vs 1, p 0.34). Row 4c's
20 seeds pointed the other way (HL −1.3, MW p 0.66). The rule's one
extension (seeds 40–59, 40/arm) decides; no verdict is read from these 20.

## Row 4d — the extension, 40 seeds per arm (11-16 14:15)

**Verdict by the rule: MISSES** — the HL 90% CI of ours − published,
[−9.1, +0.6], does not fit inside ±5, and neither DIFFERS clause fires
(Mann-Whitney p 0.16, collapse Fisher p 0.57). The control held (1/20 frozen
inits ≥ 60; learners vs control p 2e−10).

**What the 40 seeds say beyond the verdict.** The two means are now 0.8 apart
(ours 72.6, published code 73.4). The 20-seed lean against ours (HL −7.0)
did not survive: on seeds 40–59 the published stack scored LOWER (65.0 vs
71.0), with three runs ending below zero (−8.4, −9.7, −4.6). The published
code, on this box, at 40 seeds, gives 73.4 ± 28.5 with 6/40 collapses —
against the store's 87.5 ± 4.2 at n 10, which is the number row 4's band was
built from. The rule's sizing note predicted a CI width of ~6.5 at n 40; the
realised width is 9.7, because the reference itself is that spread out.
Equivalence within ±5 cannot be shown between two learners each with sd
19–28 at 40 seeds unless the point estimate sits near zero (the width shrinks only as 1/√n: ~6.1 at n 100).

**Reading.** Row 4's published number does not reproduce with the published
code on this machine (rows 4c and 4d, 60 seeds of the public stack: 76.4
pooled mean, 7/60 collapses). Our build is not shown different from that
code (two tests, MW p 0.66 and 0.16), and not shown equivalent. No
threshold is moved; rows 4, 4b, 4d stay MISSES. No further extension exists
in the rule. Whether row 4 is closed as "the reference does not reproduce
its own number" or re-registered at a size that can show ±5 is the
Director's (INBOX, 11-16 14:15).

**Row 4 CLOSED (Director ruling 33, 11-17 06:50).** The PPO reference
does not reproduce its own stored number on this box (published code, 60
seeds over rows 4c+4d: pooled 76.4, 7/60 collapses, against the store's
87.5 ± 4.2 at n 10); ours matches the reference code as far as 40 seeds per
arm can show (72.6 vs 73.4; MW p 0.66 and 0.16; equivalence within ±5 not
shown, CI [−9.1, +0.6]). Recorded as a **miss of the stored number, not a
pass**. Not re-registered at 100 per arm (~3 Kaggle CPU-h for a row no seat
rests on). Nothing more is run on row 4; Brain B's seat rests on rows 1b
and 3b.

## Row J10-PPO-pre (was J10-2 until 11-24) — Yu, Turk & Liu 2018 (arXiv:1801.08093): PIN and pre-flight, not yet run (11-16 17:55)

Published code, code only (no weights in it): `github.com/VincentYu68/SymmetryCurriculumLocomotion`
at `b50478f8eca673730e3ce1a5441b1948b31a5187` (2019-01-31, last commit; repo
has no licence file — code read and run, not redistributed). Entry point
`siggraph_script/run_script_humanoid.sh`: `mpirun -np 8 python3
baselines/baselines/siggraph/humanoid_walk.py --seed 0`, env
`DartHumanWalker-v1`, PPO1 + `MlpMirrorPolicy` + staged helping forces
(`train_mirror_sig`).

Stack it needs (from `prereq_install.sh`): DART **v6.3.0 built from source**
with the repo's patched `external/lcp.cpp`; `pydart2` built from source with
the repo's `pydart2_draw.cpp`; the bundled `dart-env` (a forked gym) and
bundled `baselines` (`tensorflow >= 1.0.0`, TF1 graph API → Python ≤ 3.7;
Kaggle's image is 3.11, so a separate 3.7 env inside the kernel); MPI
(`libopenmpi-dev`, `mpi4py`). Tested by the authors on Ubuntu 16.04/18.04.

Settings that already differ before we touch anything:
| setting | paper | released script |
|---|---|---|
| total samples | 10–30 M (500–1,500 iters × 20k) | `num_timesteps=5,000,000` |
| workers | 8 threads on a 16-vCPU EC2 node | `mpirun -np 8` |
| our kernel | — | Kaggle CPU: 4 cores, 12 h cap |

Pre-flight cost (arithmetic, not measured): paper 25–45 s/iteration on 8
threads; on 4 cores ≈ 50–90 s → the released 5 M (250 iters) ≈ 3.5–6.3 h,
the paper's 10–30 M ≈ 7–37 h. Plus the DART + pydart2 compile (unmeasured,
expect tens of minutes). So: the RELEASED script fits one kernel; the
paper's upper budget does not.

The rule (not yet committed — next slot, before any kernel): run the
released script unmodified at 5 M on one Kaggle CPU kernel, `-np 4`
(the one forced change, listed); the never-trains control = the same
policy evaluated at iteration 0 (and the ablation without helping forces
if time allows); accept iff the final policy walks UNAIDED (forces at 0)
for a full rollout and its symmetry index is within the published class
(≈ 0.01; Table 2 walk 0.0082). A build that will not compile on Kaggle is
recorded here as such, not worked around with a different simulator.

**11-16 18:30 — correction and RULE COMMITTED (`experiments/yu2018_walk.py`).**
The pre-flight above misread the budget: `num_timesteps=5,000,000` is passed
as `max_timesteps` to EACH curriculum stage's `learn` call
(`training_utils.py:65-80`), and a stage ends early once rollouts outlast
`assist_schedule[2][0]/dt` at > 0.5 × target speed (`pposgd_mirror.py:337-350`).
Forces start at 2,000 N and shrink ×0.75 per stage to < 5 N, then one unaided
stage: ≈ 22 stages. The released script's TOTAL is therefore what the
curriculum takes — expect the paper's 10–30 M — and "5 M fits one kernel" was
wrong; the full run needs chained kernels resumed from the authors' own
10-iteration saves (their commented hook, `training_utils.py:54-55`).
`-np 4` is dropped from the draft: it would halve the 20k batch. Ours keeps
8 ranks, oversubscribed on 4 cores (the batch kept, wall clock ≈ 2×).
Rule (full text in the module docstring): smoke first — one Kaggle CPU
kernel, build only + a 20-minute slice, recording every build stage and the
measured s/iteration; then kernels = ⌈1,500 × s/it ÷ 11 h⌉ registered in a
follow-up commit. Seeds 0, 1, 2 (one landing = PILOT). Primary accept: the
final policy, forces at 0, deterministic, ≥ 9 of 10 full 500-step rollouts
at ≥ 0.75 m/s mean forward speed (the script's own stage criterion); control
= the same seed's iteration-0 policy must fail it, else VOID. Symmetry index
reported only until its definition is pinned from the paper text. Pins:
DART v6.3.0 = `8090aaec`, pydart2 `113132ac`, TF 1.15.5 on Python 3.7 (uv),
FCL 0.5.0 from source as the one automatic fallback if the image's FCL 0.7
breaks DART 6.3.

## Row J3-4 — the seated in-house learner (`ppo-needs`) misses both rows (11-17 01:30, box)

Rule `3054fbe6` (committed before any cell), run on the box when all four Kaggle
CPU sessions were held (log `/data/jack-logs/j3_inhouse/box_ppo-needs.log`,
cells in `/data/jack-logs/j3_inhouse/cells/`). Both rows FAIL; both controls hold,
so the rows are valid. Predicted in the rule's Prior line.

- **Row 1 (Pendulum): learning, too slowly.** Every seed's three windows improve
  monotonically (e.g. s0 −1254 → −968 → −578; s4 −1229 → −1146 → −1120); the
  frozen twin stays at −1199…−1235. Best seed is 1.8× short of the band edge at
  3× the published budget. Reads as rate: 0.25 updates/decision, batch 16 from a
  256-row ring, γ 0.95 vs SAC's 1 update/step, batch 256, 1e6 replay, γ 0.99.
- **Row 3 (sparse MountainCar): never sampled the reward.** Across 5 seeds × 150
  training episodes the car reached the flag **0 times** (max training return
  −0.98). Returns climb from ≈ −23 to ≈ −1.1: the learner correctly learned to
  stop paying the action cost, the "do nothing" optimum. This is an exploration
  failure before it is a credit-assignment one — i.i.d. Gaussian noise (std
  0.5 → 0.1) does not produce the sustained push that reaches the flag; the
  published recipe uses gSDE (state-dependent, temporally correlated), and
  Brain B passed this row only with it (row 3b). γ 0.95 (~20-step horizon on a
  999-step task) would bite next, but it was never reached.
- **What would repair it (not run; a repaired arm returns under the same rule):**
  temporally correlated exploration (gSDE or pink noise at action choice) for
  row 3; replay/update ratio and γ for row 1. Those are the same settings the
  record says separate it from SAC, i.e. a repaired `ppo-needs` converges
  toward Brain B.

## Row J3-4b — `wm-latent` and `ppo-lp` miss both rows; wm-latent's row 1 is a near-miss (11-17, Kaggle CPU)

Rule `3054fbe6`, unchanged. Kernels jack-cpu-1794892152 (wm-latent) and
jack-cpu-1794896687 (ppo-lp); results `/data/jack-logs/j3_inhouse/{wm-latent,ppo-lp}.json`.
Both controls reach 0/5 on both rows, so all four readings are valid FAILs.

| arm | row 1 best 100-ep window per seed (band edge −314.7) | reached | row 3 flag reaches in training (5 × 150 eps) | reached |
|---|---|---|---|---|
| wm-latent | −396.7, −321.0, −397.2, −349.2, −358.0 | 0/5 | 0 | 0/5 |
| ppo-lp | −880.6, −867.2, −1058.8, −960.3, −823.8 | 0/5 | 0 | 0/5 |
| controls (both) | −1194…−1254 | 0/5 | 0 | 0/5 |

- **wm-latent row 1 learns; the 3× budget is the binding clause.** Its last 10
  training episodes average −231…−335 on all 5 seeds (in or at the band), but no
  aligned 100-episode window reaches −314.7 (best s1 −321.0, 6.3 short). The rule
  names no extension, so this is a miss (ruling 33). Cost: ~1,190 CPU-s a seed.
- **ppo-lp row 1 learns slowly** (first 10 eps ≈ −1,240 → last 10 −366…−958).
- **Row 3, both arms: the reward is never sampled** — 0 flag reaches in 1,500
  training episodes per arm, same as ppo-needs.
- **Correction to Row J3-4's reading.** The rise of row 3 training returns from
  ≈ −22 to ≈ −1.3 is shared by the NEVER-TRAINED controls (ctrl first 10 −22.0,
  last 10 −1.3 on every seed, every arm). It is the exploration-noise schedule
  shrinking the action, not learning. "The learner learned to stop paying the
  action cost" (J3-4, ppo-needs) is therefore not evidenced by these data; the
  exploration failure stands.
- Set aside with numbers (ruling 24). A repaired arm returns under this rule:
  row 3 needs temporally correlated exploration (gSDE / pink); wm-latent row 1
  needs only to be ~2× faster in sample terms.

## Row J3-4c — `wm-dyn` misses both rows, further from the band than `wm-latent` (11-19, Kaggle CPU)

Rule `3054fbe6`, unchanged. Kernel jack-cpu-1795050581 (67 min); result
`/data/jack-logs/j3_inhouse/wm-dyn.json` (torch 2.11.0+cpu, gymnasium 1.1.1).
Controls reach 0/5 on both rows → both readings are valid FAILs.

| arm | row 1 best 100-ep window per seed (band edge −314.7) | reached | row 3 flag reaches (5 × 150 eps) | reached |
|---|---|---|---|---|
| wm-dyn | −674.9, −771.9, −547.0, −710.2, −874.2 | 0/5 | 0 | 0/5 |
| control | −1192.1…−1255.3 | 0/5 | 0 | 0/5 |

- **Row 1 learns, slowly:** first 10 → last 10 training episodes −1307→−1111, −1177→−737,
  −1230→−646, −1342→−928, −1482→−1132 (300 eps, ~640 CPU-s a seed). Best seed −547.0 is
  232 short of the band; wm-latent's worst seed (−397.2) beats wm-dyn's best. Ranking so far on
  row 1: wm-latent > wm-dyn > ppo-lp > ppo-needs; none reaches.
- **Row 3: the reward is never sampled** (0 flag reaches), as for every in-house arm — the shared
  learner's white action noise; the named cure (correlated noise, §15) is J3 (5)'s repaired entry.
- Remaining under (4): `dreamer-xs` (jack-cpu-1795054996, launched 11-19 02:23), then `wm-latent+ring`.

## Row J3-4d — `dreamer-xs` misses both rows; the first in-house seed to reach row 1's band (11-19, Kaggle CPU)

Rule `3054fbe6`, unchanged. Kernel jack-cpu-1795054996 (home 03:45); result
`/data/jack-logs/j3_inhouse/dreamer-xs.json`. Controls reach 0/5 on both rows → valid FAILs
(PASS needs ≥ 3 of 5 arm seeds).

| arm | row 1 best 100-ep window per seed (band edge −314.7) | reached | row 3 flag reaches (5 × 150 eps) | reached |
|---|---|---|---|---|
| dreamer-xs | −392.7, −398.9, −340.0, **−286.2**, −378.5 | 1/5 | 0 | 0/5 |
| control | −1195.3…−1258.5 | 0/5 | 0 | 0/5 |

- **Row 1: seed 3 reaches (−286.2)** — the first in-house seed under this rule to do so; 2 more
  were needed. Last 10 training eps per seed −429.8, −311.5, −283.7, −277.0, −228.0. Cost ~844
  CPU-s a seed (wm-latent 1,188), row 3 ~2,022 (wm-latent 2,783).
- **J3 (6), dreamer-xs beside wm-latent: equal within seed noise.** Mean best window −359.2 vs
  −364.4 (wm-latent −396.7, −321.0, −397.2, −349.2, −358.0); 1/5 vs 0/5 reaches. By (6)'s own
  reading, wm-latent's distance from PPO was not its home-made losses — the shared learner at this
  network size is what both are. (`wm-efe` = `dreamer-xs` on these rows, ruling 44: same row.)
- **Correction to Row J3-4b.** Recomputed from `wm-latent.json`: wm-latent seed 0's last 10 training
  eps average −839.6 (it collapsed late: −2.8 … −1,365 alternating), not "−231…−335 on all 5 seeds";
  seeds 1–4 are −334.9, −231.5, −274.0, −247.1. The near-miss reading for row 1 stands on 4 of 5.
- **Row 3: 0 flag reaches**, as every in-house arm (white action noise; J3 (5) is the cure).
- Remaining under (4): `wm-latent+ring`.

## Row J3-4e — `wm-latent+ring` misses both rows; the ring adds nothing measurable (11-19, Kaggle CPU)

Rule `3054fbe6`, unchanged. Kernel jack-cpu-1795090393 at `71324fae` (home 14:45, 9,115 s; receipt
in `gpu_submissions.jsonl` — the launch log names the killed duplicate `…090752`, whose watcher
never wrote); result `/data/jack-logs/j3_inhouse/wm-latent+ring.json`. Controls reach 0/5 on both
rows → valid FAILs (PASS needs ≥ 3 of 5 arm seeds).

| arm | row 1 best 100-ep window per seed (band edge −314.7) | reached | row 3 flag reaches (5 × 150 eps) | reached |
|---|---|---|---|---|
| wm-latent+ring | −425.7, −453.0, −347.3, **−263.2**, −353.7 | 1/5 | 0 | 0/5 |
| control | −1199.2…−1252.3 | 0/5 | 0 | 0/5 |

- **Row 1: seed 3 reaches (−263.2)**; 2 more were needed. Learns on all 5 (first 10 eps
  −1138…−1479 → last 10 −246.3, −481.7, −354.7, −207.7, −188.5). Mean best window −368.6 vs
  wm-latent −364.4 and dreamer-xs −359.2: **the ring adds nothing measurable** — the third arm on
  the same shared learner landing at the same place. Cost ~1,560 CPU-s a seed (wm-latent 1,188).
- **Row 3: 0 flag reaches** (best training return −0.99), as every in-house arm.
- **J3 (4) is complete:** all plain arms have rows, all FAIL with controls holding. J3 (5)
  `wm-latent@repair` launched 11-19 15:24 (jack-cpu-1795101867).

## Row J3-5 — the repaired entry `wm-latent@repair`: row 3 PASSES (the first in-house row reproduced), row 1 collapses (11-19, Kaggle CPU)

Rule `3054fbe6` + the repair block `94406999` (noise direction held 32 decisions, GAE γ 0.99, fresh
seeds 5–9, same verdict clause), unchanged. Kernel jack-cpu-1795101867 at `66b1920c` (home 17:06,
6,113 s; receipt in `gpu_submissions.jsonl`, `74c883e5`); result
`/data/jack-logs/j3_inhouse/wm-latent@repair.json` (torch 2.11.0+cpu, gymnasium 1.1.1).

| arm | row 1 best 100-ep window per seed (edge −314.7) | reached | row 3 best deterministic eval per seed (> 90) | reached |
|---|---|---|---|---|
| wm-latent@repair | −1279.0, −1290.2, −1187.7, −1288.4, −1216.5 | 0/5 → **FAIL** | **95.8, 95.3, 92.6**, 89.4, **94.4** | 4/5 → **PASS** |
| never-trains control | −1193.4…−1239.1 | 0/5 | −0.005…−0.00004 | 0/5 |

- **Row 3 PASS — the first row any in-house arm has reproduced.** 4 of 5 seeds above 90 at the
  **50k** checkpoint, i.e. inside the published SAC budget (§5: 50k), not only the 3× allowance;
  seed 8 is 88.7 at 50k and 89.4 at 150k (a miss by 0.6, counted as a miss). Every plain arm read 0
  flag reaches. Not monotone: at 100k three seeds dipped (59.3, −56.1, −58.5) and recovered by 150k.
  **Disclosed:** the held noise alone finds the flag — the never-trains control's TRAINING episodes
  reach it (first-10 mean 54–79) — but its deterministic eval (the frozen mean) reads ~0, so the
  PASS is the learned policy, as the rule measures. The repair is the exploration (§15 candidate 1).
- **Row 1 FAIL, and worse than the unrepaired arm:** no learning at all — first-10 → last-10
  episode means −1310 → −1192, −1299 → −1449, −1346 → −1126, −1272 → −1476, −1371 → −1306, inside
  the control's range (best windows −1188…−1290 vs control −1193…−1239). Plain `wm-latent` reached
  a best window of −364 mean on seeds 0–4 and learned −1300 → −650. The repair traded row 1 for row 3.
- **Which change broke row 1 is not measured.** Priced candidate (not a finding): value targets are
  in raw task units (docstring "reward raw"); at γ 0.99 Pendulum's discounted return reaches ~−600
  vs ~−120 at 0.95, so the value-loss term is ~25× larger in the core's shared loss. The other
  candidate: noise held 32 decisions (16% of a 200-step episode) on a task that needs fine torque
  corrections. One kernel with `hold-only` and `gamma-only` cells on row 1 separates them.
- **Addendum 11-20 12:20 — measured: the HELD NOISE broke row 1, not γ.** Diagnostic J3 (5′)
  (`a377e014`, reading fixed in `inhouse_rows.py` before any cell; kernel jack-cpu-1795170409, home
  ~11:58, 5,519 s; result `/data/jack-logs/j3_inhouse/wm-latent@gamma-only__wm-latent@hold-only__wm-latent@plain59.json`;
  `inhouse_rows diag` reads **"HELD NOISE kills row 1"**). Row 1 only, seeds 5–9, learns iff best window ≥ −800:
  `@plain59` (neither change) −520.7, −390.3, −364.1, −354.4, −369.4 → KEEPS 5/5 (seed set is not the cause; not VOID);
  `@gamma-only` (γ 0.99, white noise) −567.8, −283.7, −598.9, −758.9, −736.8 → KEEPS 5/5;
  `@hold-only` (held 32, γ 0.95) −1199.1, −1219.6, −1265.3, −1245.0, −1220.2 → KILLS 0/5 (≈ never-trains control).
  The priced γ/value-scale suspect above is **refuted**: γ 0.99 alone still learns row 1 (mean −549 vs plain −400,
  somewhat worse). Held noise is what found row 3's flag and what erased row 1's learning. Diagnostic, reported-only:
  no verdict row moves; which repair goes to the other arms (e.g. hold on sparse-reward rows only, or a shorter hold)
  is the Director's split ruling, now with its cause measured.

## Row J3-6 — the one-setting entry `wm-latent@hold8`: row 3 PASSES 3/5, row 1 FAILS 0/5 → J3 CLOSES (11-20, Kaggle CPU)

Rule written before any cell `5ec9879e` (ruling 59: ONE setting for both rows — noise held 8 decisions,
GAE γ 0.99, everything else as `@repair`; fresh seeds 10–14; the same verdict clauses; never-trains
control must fail; no extension). Kernel jack-cpu-1795198133 at `22d82a05` (launched 18:08, home 19:58,
6,594 s; receipt in `gpu_submissions.jsonl`); result `/data/jack-logs/j3_inhouse/wm-latent@hold8.json`
(python 3.13.18, torch 2.11.0+cpu, gymnasium 1.1.1).

| arm | row 1 best 100-ep window per seed (edge −314.7) | reached | row 3 best deterministic eval per seed (> 90) | reached |
|---|---|---|---|---|
| wm-latent@hold8 | −1097.5, −992.6, −1000.9, −1063.1, −999.6 | 0/5 → **FAIL** | **95.6**, 88.6, 82.9, **94.4**, **91.5** | 3/5 → **PASS** |
| never-trains control | −1171.0…−1225.1 | 0/5 | −0.031…−0.0001 | 0/5 |

- **Row 1: the shorter hold gives back a little learning, nowhere near the band.** First-10 → last-10
  episode means −1253 → −1030, −1435 → −1345, −1148 → −990, −1316 → −1316, −1300 → −1132 (seeds 10–14).
  Best windows sit ~150–200 above the control and ~200 above `@repair` (the same γ 0.99 with hold 32:
  −1188…−1290), but ~600 below `@gamma-only` (γ 0.99, white noise: −284…−759) and ~700 below the edge.
  Held noise at 8 still kills most of dense row 1's learning; shortening the hold 32 → 8 helps a little
  (different seed sets, 5 each — a direction, not a measured dose curve).
- **Row 3 still PASSES but weaker than hold 32:** 3/5 vs `@repair`'s 4/5; seed 11 peaks 88.6, seed 12
  82.9 at 50k then decays to 67–70; seed 14 reaches only at 100k (−18.0 at 50k).
- **The finding kept (ruling 59):** on this on-policy AWR core, temporally held exploration noise is what
  finds the sparse MountainCar flag and what erases the dense Pendulum learning; neither hold tried (8, 32)
  passes both rows. No setting of this learner reproduces both published rows.
- **J3 CLOSES (ruling 59, no third entry).** Every in-house arm is set aside with its numbers on record
  (J3-4 `ppo-needs`; J3-4b `wm-latent`, `ppo-lp`; J3-4c `wm-dyn`; J3-4d `dreamer-xs`; J3-4e
  `wm-latent+ring`; J3-5 `@repair`; J3-6 `@hold8`). Per PLAN they may return only if repaired — the
  measured repair target is an exploration scheme that does not break dense-reward control (e.g. one
  learned or annealed rather than a fixed hold), entered through `docs/FORGE_POOL.md` with its prior.

## Row J10-1 — SAC, the RL Zoo's Humanoid entry on Humanoid-v4: **FAIL** (decided at 2 of 3 seeds; s2 still running) (11-21 00:12, Kaggle CPU)

Rule frozen in `experiments/humanoid_sac_row.py` (`23e375be` era, before seed 0): PASS = at 2M R ≥ 5,950 AND
M ≥ 12 m/1,000 steps on ≥ 2 of 3 seeds; 1M median in [3,784, 5,866]; late-start control < 500 else VOID.
Segments of 500k chained through Kaggle kernel sources; results `/data/jack-logs/j10/sac_row/s<seed>_seg<n>.json`.

| seed | 1M R | 1M M | 1M fell | 2M R | 2M M | 2M fell | reading |
|---|---|---|---|---|---|---|---|
| 0 | 4,065 | 3.47 | 3/10 | **5,834** | 11.91 | 0/10 | misses by 116 R and 0.09 m |
| 1 | 5,294 | 5.08 | 0/10 | **585** | 3.28 | **10/10** | COLLAPSED (`jack-cpu-1795205296`) |
| 2 | 3,650 | 7.25 | 6/10 | — | — | — | seg2 running `jack-cpu-1795212583` |
| control (late start, 50k) | | | | R 68.0, M 0.03 | | | holds (< 500) → run valid |

- **1M check: IN BAND** — median 4,065 inside [3,784, 5,866]. Our build tracks the published 1M curve.
- **2M: FAIL.** Seeds 0 and 1 both miss, so 2 of 3 can no longer walk whatever seed 2 does. STANDS is also out (it
  needs R ≥ 5,950 on 2 seeds). Seed 2's 2M reading is recorded when it lands, and cannot change this one.
- **What the miss is:** seed 0 is a near-miss of the published 6,232 ± 280 (one model, Humanoid-v3). Seed 1 learned a
  gait and then lost it between 1M and 2M (5,294 → 585, every eval episode falls). There was no eval at 1.5M, so it is
  not known whether the loss came in segment 2 or segment 3. The resume path did not break seed 0, so the resume is not
  shown to be the cause, and it is not ruled out either.
- **Cheapest next check (not run):** evaluate seed 1's 1.5M checkpoint (output of `s1_seg2`'s kernel) with the frozen
  10-episode eval. That shows which segment the collapse happened in. Late-run collapse of SAC on Humanoid is a known
  instability. It was not in the rule's prior (§16 quotes one model at 2M).

**Addendum 11-21 01:15 — the cheapest check, RUN (descriptive; the row's verdict does not move).** `1fdd3d58`
`experiments/j10_ckpt_curve.py`: each segment kernel's `model.zip` (20 MB) read on the box with the rule's own eval.
**Validity:** the pre-set gate (box must reproduce the kernels' own 1M/2M evals within 1% R) **FAILED on 4 of 5**
(1.7, 4.8, 4.9, 13%, both signs). A check added afterwards (post-hoc): 12 of 17 early falls land on the IDENTICAL step,
so the weights load exactly, and the gap is late-episode MuJoCo chaos between x86 and ARM. Read these as box numbers:

| seed | 0.5M R / M / fell | 1M | 1.5M | 2M | α 0.5→2M |
|---|---|---|---|---|---|
| 0 | 5,282 / 4.7 / 0 | 3,995 / 3.2 / 4 | 5,580 / 8.7 / 0 | 5,552 / 11.0 / 1 | .022 .013 .008 .009 |
| 1 | 4,501 / 3.9 / 2 | 5,035 / 4.9 / 1 | **5,621 / 9.2 / 0** | **581 / 3.6 / 10** | .022 .013 .009 **.024** |
| 2 | 4,577 / 5.9 / 5 | 4,136 / 7.5 / 5 | **6,039 / 14.4 / 0** | seg3 `jack-cpu-1795223814` | .025 .017 .011 |

- **Seed 1 collapsed inside the LAST segment (1.5M→2M), from its best point** (0/10 fell at 1.5M). It was a resumed
  segment; 7 other resumes did not break, so the resume is still not shown to be the cause. In that segment α rose 2.6×
  (the auto-entropy target pushed back as the policy narrowed), and the critic's Q at the start state rose 514 → 547,
  while the return actually earned fell to ~291 (flat-rate discount). That is the same overestimate-while-losing shape
  E2c showed. It is a lead, not a cause.
- **The eval's own noise is about the size of seed 0's miss:** the same weights read 5,834 on Kaggle and 5,552 on the box,
  because one episode falls at step 633 on the box only. The 116-R miss sits inside cross-CPU noise of the 10-episode
  eval. The rule is frozen, so this is recorded, not used.
- Seed 2 at 1.5M clears both 2M thresholds (not the rule's mark). Its seg3 is running, to 2M as the order says.

**Addendum 11-21 04:45 — seed 2 at 2M home, and the first chaos-or-recipe fork (record only; the FAIL stands).**
- **Seed 2, 2M** (`jack-cpu-1795223814`, `s2_seg3.json`, Kaggle CPU, the rule's eval): **R 6,490, M 20.07, 0/10 fell**
  (worst episode 6,468). By the rule's own per-seed marks (R ≥ 5,950 AND M ≥ 12) seed 2 passes — so the row is
  **1 of 3** (needs 2): s0 5,834/11.91 near-miss, s1 585 collapsed, s2 6,490/20.07. Verdict unchanged: FAIL.
- **Fork f1** (`experiments/j10_fork.py`, rule in docstring `30447a6f` before either fork; `jack-cpu-1795225164`,
  `fork/f1.json`): seed 1 resumed from its 1.5M model + replay, reseeded (model, JAX key, env), to 2M →
  **R 5,863, M 12.19, 0/10 fell = KEPT** (and above both row thresholds). Seed 1's own continuation lost the walk
  (585, 10/10 fell); one other draw of the same segment keeps it. Fork f2 (`jack-cpu-1795225181`) RUNNING. The
  reading is f1 KEPT + f2: KEPT → CHAOS, otherwise MIXED. RECIPE is now impossible.

**Addendum 11-21 05:15 — fork f2 home: the reading is CHAOS (record only; the FAIL stands).**
- **Fork f2** (`jack-cpu-1795225181`, `fork/f2.json`, reseeded `set_random_seed`, `key`, `env`): seed 1 from 1.5M to
  2M → **R 5,303, M 14.07, 2/10 fell = KEPT** (on the edge: KEPT allows ≤ 2 falls; falls at 259 and 560 steps, the
  other 8 episodes R 5,992–6,071). By the row's per-seed marks f2 would miss (R < 5,950); f1 would miss by 87 R.
- `j10_fork.reading` over f1 + f2: **{1: KEPT, 2: KEPT} → CHAOS**. Seed 1's collapse (585, 10/10 fell) was one
  unlucky continuation, not the recipe driving this policy off its walk. Two forks say nothing about a RATE of
  collapse (the rule's limit). So Row J10-1's 1-of-3 reading is noise-limited: two of three seeds end at or
  near the PASS line and one fell, and three seeds cannot tell this recipe's PASS rate from a coin. The FAIL stands
  (a miss is a miss). Next is for the Director: §21's cures (LN critic, resets, TQC) or more seeds of the frozen recipe.

**Addendum 11-21 08:45 — J10 (a), ruling 72: the resume is NOT a clean twin; the differing item is NAMED (box, toy size).**
- `experiments/j10_resume_twin.py`, run under `/data/venvs/jack-std` (the kernel's pins: sbx 0.28.0, SB3 2.9.2,
  MuJoCo 3.17.0, jax 0.11.2), the row's own `train_segment` unedited. Seed 0, T = 1,000, 2,000 steps, learning_starts
  500, 1,500 updates. Arms: U1 and U2 unbroken; R = segment 0 to 1,000, save, load, segment 1 to 2,000. Output
  `/data/jack-logs/j10_twin/T1000/compare.json`.
- **Control U1 vs U2: bit-identical on every item** (params, all three optimiser states, sbx PRNG key, replay). So the
  box is deterministic and the twin can be read.
- **Twin U1 vs R:** step counter, update count (1,500), buffer pos and the **PRNG key are equal**. The **first 1,000 replay
  rows are bit-identical, and from row 1,000 on every row differs** (1,000 of 1,000; obs, actions, rewards, dones). All weights
  and optimiser states differ at 2,000 (critic max |Δ| 0.155). Cause, seen in the rows: at load the R run does NOT continue the episode
  in progress (R's row 1,000 obs ≠ U1's row-999 next_obs; U1 continues it). SB3 keeps no `_last_obs` in the save, so `learn()`
  resets the env, and `train_segment` re-seeds that env with `seed*1000 + segment`. Learner state carried exactly
  (`resume_check` 11-18: load_equal). **What a resume changes is the world's stream:** a cut episode plus fresh env randomness
  at every 500k mark. That is the same class of change as the forks' re-seed, which both KEPT.
- Reading: no learner-state fault, so this does not explain s1's collapse by itself. But Row J10-1's runs are not "one unbroken
  run" as §16's are; each 2M seed is 4 env streams. Two fixes would make the twin bit-identical: carry env RNG state +
  `_last_obs` + episode step count across the save, or disclose the difference in J10-2's rule. Not yet built; it is the Director's ruling.
  Limit: toy size (2k steps, 1 seed); the first 1,000 updates after the resume were not traced step by step, only the end state.

**Addendum 11-21 20:35 — J10 (a)'s named fix is BUILT behind an option and the twin reads CLEAN (box, toy size; not yet in any row).**
- `humanoid_sac_row.train_segment(carry_life=True)`, default False, so J10-1's path and its kernels are unchanged (arm R below
  re-reads exactly as the 08:45 addendum did). Save/load goes through B's `brain_b.save_life`/`resume_life` (pickled env +
  wrappers, `_last_obs`, episode starts, numpy/python RNG, PRNG key), **plus `physics.pkl`**: gymnasium's MujocoEnv pickles
  through EzPickle, which rebuilds a FRESH env from its constructor args. So `save_life` alone carried the wrappers' counters
  but not the physics. Measured: with save_life only, obs/action row 1,000 were equal but reward/next_obs at row 1,000 differed
  (999 + 1,000 rows), and so did every weight. MjData (pickled, bit-exact) + the env's `np_random` state close it.
- `j10_resume_twin.py` arm RC (same seed 0, same SAC_KW toy settings, jack-std pins) — **T = 1,000: control U1 = U2
  bit-identical; R DIFFERS from row 1,000 (as before); RC = U1 on EVERY item** (all params, all three optimiser states,
  PRNG key, replay obs/actions/rewards/dones/next_obs, 1,500 updates). The cut there fell 1 step into an episode (done at 998),
  which is a weak cut, so it was **re-run at T = 1,010 (cut 16 steps into the episode that ends at 1,019): control equal, R differs from
  row 1,010, RC CLEAN** (2,020 steps, 1,515 updates). Outputs `/data/jack-logs/j10_twin/carry_T{1000,1010}/compare.json`.
- Two planted breaks both fired: R (no carry) and the save_life-only RC (no physics). Limit: toy size, 1 seed, box (aarch64);
  the Kaggle segment kernel (`segment_job_body`) still calls the default, and nothing checks that the mounted previous kernel carries
  `life.pkl` + `physics.pkl` (~0.7 MB). Wiring that in is J10-2's rule text, once the Director rules carry vs disclose.

## Row J10-2 (SAC, carried) — the RL Zoo's Humanoid entry again, life carried across segments: **PASS** (4 of 5 seeds at 2M; 1M IN BAND) (11-25 14:30, Kaggle CPU)

**Name clash resolved (ruling 95, 11-25):** the 11-16 PPO pre-flight above is now "Row J10-PPO-pre (was J10-2 until
11-24)"; `yu2018_walk.py`'s "§Row J10-2" means that one. This row is ruling 82's J10-2 and keeps the id.

- Rule: `RULE_J10_2` in `experiments/humanoid_sac_row.py`, frozen at `b609b142` before seed 3 ran. J10-1's recipe exactly,
  no cures; ONLY changes: `carry_life=True` (a segment > 0 without `life.pkl` + `physics.pkl` REFUSES), fresh seeds 3–7,
  eval 50 deterministic episodes (env seeds 10,000–10,049) on Kaggle CPU only.
- PASS at 2M: R ≥ 5,950 AND ≥ 12.0 m/1,000 steps on ≥ 4 of 5 seeds. 1M check: median R in [3,784, 5,866] else a NAMED MISS.
  Control: J10-1's reading stands (same recipe and eval code). No extension.
- Published: 4,825 [3,784–5,866] at 1M (10 seeds), 6,232 ± 280 at 2M, each ONE unbroken run (§16).
- Outputs → `/data/jack-logs/j10/sac_row2`. Launch: `humanoid_sac_row kernel2 <seed> [segment]`, ≤ 2 Kaggle sessions.
- Status: not launched — Kaggle 5/5 sessions busy at 07:40 and again at 09:40 (J17 h0, J19 6a/6c, forge chains A/B).
- **1M check (11-25 12:25, all five seeds home): IN BAND** — median 5,219.8 in [3,784, 5,866] (s3 4,500.9, s4 5,420.2,
  s5 5,219.8, s6 4,541.3, s7 5,282.8). 2M so far: s3 5,649.4 / 12.08 MISS; s4 6,254.3 / 17.16, s5 6,107.9 / 17.26,
  s6 5,993.5 / 17.92 MEET; s7 seg3 on `jack-cpu-1795600347`. Read with `python -m experiments.j10_2_read` (the frozen
  `verdict_j10_2` over the files; control = J10-1's 68.0, as the rule says); it prints PROVISIONAL until s7's 2M is home.
- **VERDICT (11-25 14:30, all five seeds home, read by the frozen `verdict_j10_2` via `python -m experiments.j10_2_read`):
  PASS.** s7 seg3 (`jack-cpu-1795600347`, 12,971 s train, hit 2,000,000) R 6,419.2 / 20.81 m/1k → meets.

  | seed | 1M R | 1M m/1k | 2M R | 2M m/1k | 2M bar (R ≥ 5,950 AND ≥ 12) |
  |---|---|---|---|---|---|
  | 3 | 4,500.9 | 5.34 | 5,649.4 | 12.08 | MISS (R) |
  | 4 | 5,420.2 | 6.61 | 6,254.3 | 17.16 | meets |
  | 5 | 5,219.8 | 5.94 | 6,107.9 | 17.26 | meets |
  | 6 | 4,541.3 | 4.70 | 5,993.5 | 17.92 | meets |
  | 7 | 5,282.8 | 6.34 | 6,419.2 | 20.81 | meets |

  4 of 5 meet (bar ≥ 4) → **REPRODUCES** the Zoo's SAC Humanoid at 2M; 2M mean 6,084.9 against published 6,232 ± 280.
  1M median 5,219.8 IN BAND [3,784, 5,866]. Row J10-1 (unbroken-but-uncarried segments, 1 of 3) stays FAIL; the
  difference between the rows is the carried life, which is what this row was registered to test. World: Gymnasium
  Humanoid-v4, not his body — a reproduced learner for the walking layer, not a claim that Jack walks.
  Raw: `/data/jack-logs/j10/sac_row2/s{3..7}_seg{1,3}.json`.

## Row B-5 — DMC cartpole-swingup, 50k decisions: **lib MISSES** at 5 seeds; ours in band but not counted; the one extension is due (11-21 00:12, Kaggle CPU)

Rule `experiments/brain_b_dmc.py` (committed 11-18 before any seed, `0bf84989`): band 837.9–868.1 (853.0 ± 9.2, k = 5);
`ours` counts only if `lib` reproduces; VOID if any ctrl seed ≥ 837.9. Kernel `jack-cpu-1795209812` (launched 11-20
21:23, home in 8,790 s); result `/data/jack-logs/brain_b/row5_dmc.json`.

| arm | per seed (0–4) | mean | reading |
|---|---|---|---|
| lib (SBX SAC, SimBa recipe) | 808.1, 832.4, 843.3, **643.6**, 853.5 | **796.2** | below the band → **lib MISSES** |
| ours (lib + layer_norm, Brain B) | 863.0, 872.0, 875.0, 856.0, 871.9 | 867.6 | inside the band, but not counted (lib missed) |
| ctrl (never trains, seeds 0–2) | 69.2, 162.4, 73.3 | 101.6 | fails as it must → run valid |

- Without seed 3, lib's mean is 834.3, still just under 837.9. Every lib seed scores at or below ours, and the
  10-episode evals are almost deterministic (spread < 3 within a seed), so these are differences between seeds.
- **The rule's ONE extension applies** ("a task that misses at 5 seeds runs seeds 5..14 and is judged once more at
  k = 15", band 841.7–864.3). Not yet built: `kernel 5` runs seeds 0–4 only. Row 6 waits, because the rule says a
  miss on row 5 is fixed first, not stacked.

**Addendum 11-21 05:15 — the one extension home: lib MISSES at k = 15 (final; no further extension).**
Kernel `jack-cpu-1795219999` (`kernel 5 ext`, Kaggle CPU, 16,541 s), `/data/jack-logs/brain_b/row5_dmc_ext.json`,
judged by `judge_ext` over seeds 0–14, band 841.7–864.3.

| arm | seeds 5–14 | mean 5–14 | mean 0–14 | reading |
|---|---|---|---|---|
| lib (SBX SAC, SimBa recipe) | 857.8, 856.1, 846.5, 872.2, 849.3, 834.2, 849.3, 853.5, 858.7, 849.1 | 852.7 | **833.8** | below 841.7 → **lib MISSES** |
| ours (lib + layer_norm, Brain B) | 857.9, 864.9, 870.7, 864.4, 855.6, 852.1, 877.5, 817.9, 867.5, 872.2 | 860.1 | 862.6 | in band, not counted (lib missed) |

- The fresh 10 lib seeds sit inside the band (852.7 ± 9.8); the k = 15 mean misses because seed 3 (643.6) drags it
  21 points down. Without seed 3: 847.4 (in band). Median 849.3. Stated, NOT used — the rule judges the mean.
- So the miss is one outlier seed out of 15, not a shifted curve; our build of the library is close to the
  published 853.0. That is a description; the row is a named MISS and stays one. Row 6 still waits (the rule fixes
  a miss on row 5 first). What a fix would be (the one outlier: an apparatus question about seed 3's cell) is for the Director.

## Row B-6a — DMC cartpole-swingup_sparse, 150k decisions: **lib MISSES** at 5 seeds (11-21 22:09, Kaggle CPU `jack-cpu-1795282735`)

Rule `experiments/brain_b_dmc.py` (committed 11-18 before any seed; row 6 judged per task, REPRODUCES only if all three).
Kernel 16,208 s; file `/data/jack-logs/brain_b/row6_dmc_cartpole-swingup_sparse.json` (sha256 5a7c5918…), verdict written
by the kernel's own `verdict()`. Band 776.5 ± 30.2 (SimBa `results/sac.csv`, 10 seeds) → 726.9–826.1. Pins: sbx-rl 0.28.0,
SB3 2.9.2, gymnasium 1.4.0, mujoco 3.17.0, jax 0.11.1, Python 3.13.18.

| arm | seeds 0–4 @150k | mean | reading |
|---|---|---|---|
| lib (SBX SAC, SimBa recipe) | 777.4, 407.6, 766.5, 0.0, 754.1 | **541.1** | below 726.9 → **lib MISSES** |
| ours (lib + layer_norm, Brain B) | 0.0, 0.0, 832.2, 29.8, 0.0 | 172.4 | not counted (lib missed) |
| ctrl (never trains, seeds 0–2) | 0.0, 0.0, 0.0 | 0.0 | fails as it must → run valid |

- Reported, not judged (the 25k-mark evaluations): lib s3 scores 0 at every mark (it never found the sparse reward); lib s1 reached
  772.2 @125k and fell to 407.6 @150k (reached, then lost); the three lib seeds that solve sit at 754–777, beside the published 776.5.
  §5's "sparse near zero at 50K on most seeds" holds: 9 of 10 learning cells ≤ 73 at 50k (lib s2 610.8).
- ours (LayerNorm critic) never finds the reward on 3 seeds and barely on a 4th (29.8); the one that does scores 832.2, above every lib
  seed. On this task LN went with failing to discover the reward (4/5 vs lib 1/5): 5 seeds, a description, not a test.
- The rule's ONE extension (seeds 5–14, k = 15, band 739.5–813.5) is NOT launched: (1) as built, `kernel 6 <task> ext` is 20 cells
  ≈ 13–14 h on 4 workers (cells ran 5,350–6,480 s) against REMOTE_TIMEOUT 9.5 h and Kaggle's 12 h session; (2) to pass, the 10 fresh
  lib seeds would need a mean of 838.7, above every lib seed seen (max 777.4). Director's call (INBOX). Candidates for the miss, from the
  rule's own list: flax lecun-normal init vs orthogonal √2; log-std clip vs tanh rescale; eval env seed + 10,000. Reacher-easy/-hard home ~22:40.

## Row B-6b — DMC reacher-easy, 150k decisions: **lib REPRODUCES; ours REPRODUCES** at 5 seeds (11-22 01:43 harvest, Kaggle CPU `jack-cpu-1795282752`)

Same rule and pins as B-6a. Kernel 28,760 s; file `/data/jack-logs/brain_b/row6_dmc_reacher-easy.json` (sha256 3b75ccd8…),
verdict written by the kernel's own `verdict()`. Band (SimBa `results/sac.csv`, k = 5) 929.9–1000.

| arm | seeds 0–4 @150k | mean | reading |
|---|---|---|---|
| lib (SBX SAC, SimBa recipe) | 981.4, 866.9, 973.5, 972.4, 974.5 | **953.7** | in band → **lib REPRODUCES** |
| ours (lib + layer_norm, Brain B) | 983.2, 968.4, 978.7, 879.6, 980.6 | **958.1** | in band → **ours REPRODUCES** |
| ctrl (never trains, seeds 0–2) | 163.7, 50.2, 77.9 | 97.3 | fails as it must → run valid |

- Reported, not judged: the two low seeds are each ONE zero-ish eval episode of 10 (lib s1 min 0.0, ours s3 min 11.0); every other
  learner seed 0/10 below 100 (min 937–958). The same eval-episode-zero shape as B-6c, rarer on the easy task.
- Row 6 now reads 1 of 3 tasks reproduced (6a, 6c lib MISS); the row's REPRODUCE claim stays open on 6a/6c (Director's call, INBOX).

## Row B-6c — DMC reacher-hard, 150k decisions: **lib MISSES** at 5 seeds (11-22 00:10 harvest, Kaggle CPU `jack-cpu-1795282800`)

Same rule and pins as B-6a. Kernel 23,339 s; file `/data/jack-logs/brain_b/row6_dmc_reacher-hard.json` (sha256 143e269e…),
verdict written by the kernel's own `verdict()`. Band 955.8 ± 30.5 (SimBa `results/sac.csv`) → 905.7–1000 at k = 5.

| arm | seeds 0–4 @150k | mean | reading |
|---|---|---|---|
| lib (SBX SAC, SimBa recipe) | 869.3, 960.8, 956.9, 852.7, 485.0 | **824.9** | below 905.7 → **lib MISSES** |
| ours (lib + layer_norm, Brain B) | 957.7, 962.0, 584.5, 968.8, 970.7 | 888.7 | not counted (lib missed) |
| ctrl (never trains, seeds 0–2) | 1.5, 0.2, 1.7 | 1.1 | fails as it must → run valid |

- Reported, not judged: the misses are bimodal EVAL episodes, not a low plateau — of 10 eval episodes, lib s4 has 5 below 100
  (the rest 950–983), lib s0 and s3 one each, ours s2 four; every other seed 0/10. A solved seed scores 950–970 (published 955.8).
  25k marks: lib s4 peaked 763.0 @100k and fell to 485.0 (reached, then lost — the B-6a s1 shape again); ours s3 sat ≤ 191.5 to 125k, then 968.8.
- Two of three row-6 tasks now miss on the published library recipe (6a 541.1, 6c 824.9); 6b (reacher-easy) still running.
  The rule's extension (k = 15, band 918.4–993.2) would need 10 fresh lib seeds averaging 965.2 — above every lib seed seen (max 960.8);
  as built 20 cells ≈ 47 cell-hours ≈ 12 h on 4 workers > the 9.5 h timeout. Not launched; Director's call (INBOX). Candidates from the rule's list, unchanged:
  flax lecun-normal init vs orthogonal √2; log-std clip vs tanh rescale; eval env seed + 10,000 (an eval-episode zero is where that would show).

**Addendum 11-22 00:25 — B-5/6 code diff against the reference (no run; rows stay named MISSES).** SimBa cloned at the rule's
`7d0358b1` (`/data/tmp/simba_ref/src`) and read beside `brain_b_dmc.py` + installed sbx 0.28.0 (`/data/venvs/jack-std`).
- MATCH, line for line: env stack (`suite.load(task_kwargs random=seed)` → shimmy → Flatten → RescaleAction → TimeLimit(1000 frames)
  → RepeatAction(2), spaces seeded); γ = 0.99 (base.yaml heuristic, 500 decisions); 2 updates/decision after 5,000 uniform; batch 256;
  τ .005; CDQ; 2×256 ReLU MLP actor + critic, no obs norm, weight decay 0 (adamw = adam); α init 1.0, target −|A|, lr 3e-4 all three;
  terminal flag only on `terminated` (SimBa `1 − terminated`; SB3 `handle_timeout_termination`); deterministic tanh-mean eval, 10 episodes.
  Critic loss SimBa = MSE₁+MSE₂, SBX = ½·Σ — a constant factor, invisible to Adam.
- NOT in the rule's list (named now, unmeasured as a cause): (1) **update order** — SimBa: actor → α → critic, the critic's target
  using the NEW actor and NEW α (`sac_agent.py:198–219`); SBX: critic → target soft-update → actor → α. (2) **temperature loss**
  — SimBa `α·(H − tgt)`, SBX `log α·(H − tgt)` (both parameterise log α). Open-loop arithmetic (`experiments/b6_temp_adam.py`, Adam,
  300k updates): drift +0.2 ± 1 → α < .01 at update 78,484 (SBX) vs 83,182 (SimBa); constant drive 15,351 vs 20,034; at target
  identical to 3 digits. A ≤ 1.3× timing difference, not a mechanism by itself; closed-loop effect untested. (3) **eval stream** —
  SimBa never re-seeds its eval env (each mark draws the NEXT 10 targets of one stream); ours re-seeds at seed + 10,000 every mark,
  so a seed's 10 eval targets are the SAME 10 at every mark. Unbiased either way, but our per-seed zeros (lib s4 5/10) are
  the same positions re-tested, not fresh draws — a fixed-set failure the reference's marks would re-sample.
- So no wiring fault was found; the candidates for a cause are now 6 (3 listed + 3 above), all settings, none a broken build.
  The one a box twin can settle cheapest is (3): re-evaluate a lib cell at 150k on fresh targets — but the kernels saved no model.

**Addendum 11-22 07:25 — the cause twin (ORDERS J19, ruling 81): the READING, written before any twin result or re-evaluation exists.**
Not a third try at the rows: 5, 6a, 6c stay named MISSES whatever the twin scores. `brain_b_dmc twin <task>` = the row's `lib` arm only,
seeds 0–4, 150k decisions, plus two read-only additions (`test_twin_reads_only`: evals, marks and training returns identical with them
on and off; each saved file loaded back replays its mark's ten returns exactly): actor + critic weights saved at every 25k mark, and a
10k-step trace of critic_loss, actor_loss (Q = −actor_loss) and α. 6a launched 07:16 (`jack-cpu-1795331794`); 6c takes the next free session.
Step (2), box, jack-std (`brain_b_dmc reeval <task>`): every saved model, 100 deterministic episodes, two ways — **fixed** (our row's
eval: a fresh env at seed + 10,000, re-seeded each mark → the same targets every mark; its first 10 are the row's own 10) and **stream**
(the reference's: one eval env from the run's own seed, never re-seeded → each mark draws the next 100). Read per task, at 150k, in this order:
1. **OUR EVAL** — the 5-seed mean of **stream** is in the row's band (6a 726.9–826.1, 6c 905.7–1000) while **fixed** is out. Then the
   miss was our fixed target set; the eval is fixed and the row may be re-registered once (ruling 70).
2. **AN EXPLORATION DRAW** — still out under stream, and the low seed(s) are flat from the start (every mark's fixed-100 mean < 100).
   Reported with that seed's Q / critic-loss trace beside J17's sighted shape (Q climb 50k→100k ≥ 1.32 = "the same climb", else not).
3. **WIN-THEN-LOSE** — still out under stream, and a low seed had a mark with fixed-100 mean ≥ the band's lower edge before ending
   below it: the J10 / E2c shape on a published task; said in one line beside §21.
4. Out under stream with neither shape (a seed that is low but neither flat nor fallen, e.g. a rising late learner): reported as
   UNCLASSIFIED with its curve; no fourth story is fitted after the fact.
Also printed, not read: `replay_gap` (fixed's first 10 vs the kernel's own 10 — 0 means the box replays Kaggle's evaluation exactly);
whether the twin's 150k scores equal the 11-21 row's per seed (same code path, same pins — if not, Kaggle itself is another draw).

**Addendum 11-22 12:30 — both twins HOME (6a `jack-cpu-1795331794`, 6c `jack-cpu-1795334933`); kernel side only, step (2) not yet run.**
Files `/data/jack-logs/brain_b/j19_twin_<task>/twin.json` + 30 msgpack models each. The rows' verdicts are untouched.
- **The twin IS the row:** on all 10 seeds the twin's eval lists and 25k marks equal the 11-21 row's (`row6_dmc_<task>.json`)
  exactly → 6a 541.1, 6c 824.9 again. Kaggle CPU replays this build bit for bit; the miss is not a Kaggle draw.
- Q below = −actor_loss (α·logπ is < 1 at these α). Action repeat 2 → 500 decisions, reward ≤ 2 each → Q ceiling ≈ 200; no
  seed exceeds it (max 182, 6c s4), so nothing here is a runaway past the reward's own bound.
- **6a s3 (0.0 at every mark):** α → 0 by 40k (5.0e-2 @10k, 3e-5 @40k, 0 from 60k), critic loss 0 from 40k, Q ≈ 0
  throughout; Q 50k→100k climb 0.01 (bar 1.32) → **not** J17's sighted climb. With no reward ever seen the entropy sits above
  target, the α loss drives α to zero, and the actor's gradient vanishes with it: a frozen explorer, not a runaway critic.
- **6a s1 (772.2 @125k → 407.6 @150k) and 6c s4 (763.0 @100k → 485.0 @150k):** reached, then lost on the kernel's 10, Q still
  climbing as the score fell (s1 80→105, s4 141→179) and critic loss at its run high (s1 .48, s4 1.0–1.4) — the J10 1M-s1 shape
  (Q rising while return fell). Whether this is the win-then-lose of reading 3 is the reeval's call (fixed-100 ≥ band edge), not this note's.
- Trace gap: the order asked for "mean Q"; the twin logged actor_loss, not the critic's mean on a batch. −actor_loss is the actor's
  min-of-two Q on its own actions — a usable proxy, named as one.

**Addendum 11-24 10:30 — step (2) READ: the box re-evaluation (`brain_b_dmc reeval`, jack-std, 100 deterministic episodes per
saved model, fixed and stream), scored against the 07:25 readings exactly as written.** Files
`/data/jack-logs/brain_b/j19_twin_<task>/reeval.json` (+ `reeval_s<k>.json`). Rows 5, 6a, 6c stay named MISSES (ruling 81).
`replay_gap` = 0.0 at 150k on all 10 seeds (fixed's first 10 = the kernel's 10): the box replays Kaggle's evaluation exactly.

| task @150k | band | eval | s0 | s1 | s2 | s3 | s4 | mean | episodes < 100 (of 500) |
|---|---|---|---|---|---|---|---|---|---|
| 6a swingup_sparse | 726.9–826.1 | kernel 10 | 777.4 | 407.6 | 766.5 | 0.0 | 754.1 | 541.1 | — |
| | | fixed 100 | 777.1 | 407.7 | 766.7 | 0.0 | 754.0 | **541.1** | 100 (all s3) |
| | | stream 100 | 777.1 | 407.8 | 766.6 | 0.0 | 754.0 | **541.1** | 100 (all s3) |
| 6c reacher-hard | 905.7–1000 | kernel 10 | 869.3 | 960.8 | 956.9 | 852.7 | 485.0 | 824.9 | — |
| | | fixed 100 | 904.0 | 938.4 | 919.8 | 949.1 | 719.0 | **886.1** | 42 (26 in s4) |
| | | stream 100 | 927.9 | 946.8 | 958.8 | 957.4 | 750.6 | **908.3** | 30 (22 in s4) |

5-seed means by mark (fixed / stream): 6a 2.0/2.2, 143.0/143.0, 391.5/392.0, 554.1/554.1, 610.1/610.0, 541.1/541.1 (25k…150k);
6c 34.1/33.9, 122.9/125.0, 374.7/365.3, 680.4/666.7, 864.0/877.1, 886.1/908.3.

- **6c reacher-hard → reading 1, OUR EVAL, as the rule is written** (stream 908.3 in band, fixed 886.1 out). Said with its size:
  the margin is 2.6 points; an episode bootstrap of the stream mean gives 888.0–927.1 (95%), the seed SE is 39.8, and fixed vs
  stream zeros (42 vs 30 of 500) is not a separable difference at this n. Most of the row's miss was the EVAL'S SIZE, not its
  target set: the same fixed targets read 824.9 on 10 episodes and 886.1 on 100 (s4 485.0 → 719.0; its 5/10 zeros are 26/100).
  s4 is a real partial failure under every eval (22–26% of episodes < 100): a bimodal policy, the "reached then lost" seed
  of the 12:30 addendum (763.0 @100k on the kernel's 10; fixed-100 816.5 @100k → 719.0 @150k). Note the published band is itself
  built from 10-episode evals, so stream-100 is the reference's stream at a lower variance, not its exact protocol.
- **6a swingup_sparse → reading 2, AN EXPLORATION DRAW, and reading 3 beside it** (stream = fixed = 541.1, out; the eval is not
  the cause — every seed's three readings agree within 0.3). s3 is flat from the start (fixed-100 = 0.0 at every mark, 100/100
  episodes zero): the frozen explorer of the 12:30 addendum, Q climb 50k→100k 0.01 < 1.32 → **not J17's sighted climb**. s1 is
  WIN-THEN-LOSE: fixed-100 772.2 @125k (≥ 726.9) → 407.7 @150k — the J10 / E2c shape on a published task (§21). Neither alone
  carries the miss: s3 at its 4 peers' mean leaves 676.5; s1 held at 772.2 leaves 614.0. Both are needed to explain 541.1.
- **One line:** on reacher-hard the library's miss is mostly how few episodes we scored (10) — under 100 reference-style episodes
  it sits on the band's edge; on swingup_sparse it is the learner, two ways: one seed that never found the sparse reward
  (α → 0 before any reward), one that found it and lost it. Re-registering 6c with a 100-episode stream eval is allowed once
  (ruling 70) and is the Director's to order; 6a's two failure shapes are B's to cure, not the eval's.

## Row B-6c-2 — DMC reacher-hard, 150k, re-registered ONCE (ruling 70, ordered by J23 / ruling 94): RULE frozen 11-24 18:35 before any seed

Rows 5, 6a, 6c stay named MISSES whatever this reads. This is the one re-registration ruling 70 allows, for 6c only.
- **Arm:** LIBRARY (`lib`, SBX SAC on the SimBa recipe), recipe, pins, env stack and 150k decisions exactly as Row B-6c
  (`brain_b_dmc.make_model("lib", …)`, `KERNEL_PINS`). No `ours` arm in this row.
- **Seeds:** FRESH, 5–9 (never run on this task). k = 5. **No extension.**
- **Score:** per seed, the mean of **100 deterministic episodes on the reference's stream** at the last mark (150k): ONE eval env
  from the run's own seed, never re-seeded, each 25k mark drawing the next 100 in order (exactly `reeval_seed`'s "stream", the
  method behind the 11-24 10:30 reading of 908.3). The row's own 10-episode fixed eval and fixed-100 are printed beside, not read.
- **Band unchanged:** 955.8 ± 30.5 at k = 5 → **905.7–1000**. 5-seed mean in band → **lib REPRODUCES on reacher-hard**; below → a
  named miss, final for this task (no third registration).
- **Control as row 6:** `ctrl` (never trains), seeds 0–2, same steps and same stream-100 score; the run is VOID if any ctrl seed
  scores ≥ 905.7. Models (actor + critic weights) saved at every 25k mark for every cell.
- **Venue:** one Kaggle CPU kernel (`brain_b_dmc b6c2-kernel`), models home to `/data/jack-logs/brain_b/b6c2/`; scored on the box
  under jack-std by `brain_b_dmc b6c2-score` (scoring is deterministic given the saved weights: J19's `replay_gap` was 0.0).
- On reading: one line into `docs/research/prereg/stage2_a_vs_b.md` gate 2b; 6a is not re-run (its two faults → `FORGE_POOL.md`).

### Row B-6c-2 READ — **lib REPRODUCES on reacher-hard** (11-24 23:05 box scorer; written 11-25 00:20)

Kernel `jack-cpu-1795545474` HOME 22:05 (48/48 models); scored by the frozen `brain_b_dmc b6c2-score` (`0c2b7884`;
`1db139a1` only silenced a warning flood) under jack-std, `verdict.json` + 8 `score_*.json` in `/data/jack-logs/brain_b/b6c2/`.

| @150k | s5 | s6 | s7 | s8 | s9 | **mean** | band | ctrl s0 / s1 / s2 |
|---|---|---|---|---|---|---|---|---|
| **stream-100 (the row's score)** | 956.1 | 952.8 | 845.9 | 962.6 | 951.7 | **933.8** | 905.7–1000 | 5.8 / 1.3 / 7.6 |
| fixed-100 (beside, not read) | 948.6 | 955.2 | 869.0 | 959.4 | 960.6 | 938.6 | | |
| kernel's own 10 (beside) | 965.5 | 960.2 | 861.0 | 978.3 | 950.7 | 943.1 | | 1.5 / 0.2 / 1.7 |

- **In band; control VALID** (every ctrl seed far under 905.7). The library recipe reproduces the published reacher-hard row
  on fresh seeds once the test is the reference's size. Rows 5, 6a, 6c stay named misses (rule above).
- Replay check: `replay_gap` = 0.0 at 150k on all 8 cells (the box's replay of the kernel's first 10 fixed episodes is exact).
  Disclosed, not read: some EARLIER marks differ (s7 up to 5.0 at 50k, s9 24.0, s8 1.0), so the box/kernel bit-identity holds at
  the scored mark, not at every mark.
- One seed (s7, 845.9) sits under the band alone; the rule judges the 5-seed mean. s7 was still climbing (785.0 @125k).

## Row A1 — brain A (sheeprl `dreamer_v3_5`, size 1m) on DMC cartpole_balance: **PASS** at 3 seeds (11-21 02:30, Colab T4)

Rule `experiments/brain_a/rows.py` (frozen `286d6451` before any seed; control corrected to no gradient step before
any seed ran). Kaggle refused the first push at pip (torch pin, fixed `01561922`); the job fell back to Colab
`ladder-1795219944` (1.90 GPU-h, result recovered from stdout). File `/data/jack-logs/brain_a/rows/rows_A1.json`;
scored by `python -m experiments.brain_a.rows score A1`. Unit check passed on all 4 runs (first episode at
policy_step 2,000 for all 4 envs).

| point (env steps) | band | s0 | s1 | s2 | mean | never-trains control | reading |
|---|---|---|---|---|---|---|---|
| 100K | 690–898 | 826.3 | 843.5 | 677.0 | **782.3** | 312.5 | in band |
| 200K | 932–1000 | 973.8 | 994.1 | 984.3 | **984.1** | 296.9 | in band |

- **Verdict PASS; no extension due.** The control sits far below both bands → the row is valid. This is brain A's
  first reproduced published row (and the first reproduced row of any candidate on a DreamerV3 curve).
- Seed 2 alone is under the 100K band (677 < 690); the rule judges the 3-seed mean, which is inside. Stated, not used.
- Not readable: §2's step-0 check. The first logged scalars are at policy step 5,000 (after training began:
  reward_loss 3.29–3.32, value 2.56–2.85), not step 0. The box smoke (11-17) read 5.541 at step 1,100 — the
  only step-0 reading we hold.
- Settings that differ from the published protocol stay as the rule lists them (v2 port, size 1m not S, compile
  on). Wall per seed on the T4: 1,970–2,665 s for 200K env steps.

## Row A2 — brain A on DMC cartpole_swingup: **MISS at 100K, in band at 200K** → the rule's one extension (seeds 3–4) is due (11-21 02:40, Kaggle T4)

Same rule (`286d6451`). Kaggle `jack-ladder-1795220186` (A2b, after the torch re-pin `01561922`), COMPLETE; the
watcher died AFTER the job finished — `kaggle kernels output` of the whole 1.2 GB output dir hit gpu.py's 300 s
timeout (INBOX) — but `brain_a_rows_A2.json` had landed whole (4 runs, rc 0, none cut, 200 episodes each); copied
to `/data/jack-logs/brain_a/rows/rows_A2.json` and scored by `rows score A2`.

| point (env steps) | band | s0 | s1 | s2 | mean | never-trains control | reading |
|---|---|---|---|---|---|---|---|
| 100K | 438–518 | 415.2 | 466.5 | 328.6 | **403.4** | 51.9 | **MISS** (35 under the edge) |
| 200K | 740–816 | 758.6 | 800.3 | 760.3 | **773.0** | 57.2 | in band |

- Control valid at both points. Verdict MISS at 3 seeds → **seeds 3 and 4 run fresh** (`rows kernel A2 --ext`) and
  the row is judged once at 5 seeds, same bands. Nothing after that.
- Two readings, neither explained away (the rule's own words): a broken build, or size 1m (~0.64M params, no
  published score) being slower early than size S. Seen, not a test: by 200K all three seeds are in band, so the
  build learns the task; the miss is the EARLY point, and seed 2 carries most of it (328.6).

### Row A2 at 5 seeds — **named MISS at 100K, in band at 200K** (11-21 04:30, Kaggle T4 `jack-ladder-1795228778`)

The rule's one extension, judged once (`rows score A2` over `rows_A2.json` + `rows_A2_ext.json`; all runs rc 0, none cut;
control from the base file). Nothing runs after this: a miss at 5 seeds is a named miss.

| point | band | s0 | s1 | s2 | s3 | s4 | mean | control | reading |
|---|---|---|---|---|---|---|---|---|---|
| 100K | 438–518 | 415.2 | 466.5 | 328.6 | 349.0 | 407.2 | **393.3** | 51.9 | **MISS** (45 under the edge) |
| 200K | 740–816 | 758.6 | 800.3 | 760.3 | 822.8 | 799.1 | **788.2** | 57.2 | in band |

- The fresh seeds did NOT pull the mean up (3-seed 403.4 → 5-seed 393.3): seed 2 was not the outlier, the EARLY point
  is. 1 of 5 seeds reaches the band at 100K; 5 of 5 are at or above its lower edge by 200K.
- Both readings the rule named stay open: a broken build, or size `1m` (~0.64M params, no published score) learning
  slower early than the published size S. Seen, not a test: every row that passes (A1, A3) and A2 at 200K say the build
  learns; what is short is speed at the first point. The test that separates them is the same row at size S (published
  recipe) — a fix of A, owed before A's pilot (ruling 62: "If A misses a row: fix A, no pilot").
- **Brain A: 2 of 3 rows PASS (A1, A3); A2 a named miss at 100K.**

### Brain A rows — ADDENDUM 11-21 18:30: the bands were computed on a 30K window; the score reads 10% of P (no verdict changed)

`python -m experiments.brain_a.band_recompute` over the official per-seed file (`dreamerv3@e01491f`
`scores/dmc_proprio-dreamerv3.json.gz`, 10K bins, `plot.py` np.histogram [lo, hi) labelled by right edge). Every cited
number in `rows.py` (794±52, 966±17, 478±20, 778±19, 949±9; also 853±13, reacher 929±19, walker 799±87) is reproduced
to ±0.5 by ONE method: per seed, the mean of the file's points {P−20K, P−10K, P}, then population SD over 5 seeds. That
is a ~30K window. The frozen score window is (0.9P, P] — 10K at 100K, 20K at 200K. On a rising curve the wider
window sits lower: at the file's single bin P, swingup 100K is **527.7 ± 36.4** (band 455–601), 200K 787.7 ± 28.2.
PUBLISHED_PRIORS §7 had flagged it ("528 ± 36 vs 478 ± 20 … recompute from the per-seed file before use"); never done.

| row · point | frozen band | 3-seed mean, rule's window | same seeds, band's 30K window | reading either way |
|---|---|---|---|---|
| A1 100K | 690–898 | 782.3 | **691.2** | in band (by 1.2 on the 30K window) |
| A1 200K | 932–1000 | 984.1 | 986.4 | in band |
| A2 (1m, 5 seeds) 100K | 438–518 | 393.3 | ≈ 347.6 | MISS both ways |
| A2 (1m, 5 seeds) 200K | 740–816 | 788.2 | ≈ 763.0 | in band both ways |
| A3 200K | 931–967 | 956.0 | 952.5 | in band |
| A2-v1S s0, s2 100K | 438–518 | 576.2, 596.7 | 540.6, 531.8 | ABOVE both ways (+18 to +23 on 30K) |
| A2-v1S s0, s2 200K | 740–816 | 843.5, 849.0 | 831.3, 846.3 | ABOVE both ways |

- No ledger verdict moves: every frozen row reads the same on either window. A1's 100K pass is 1.2 from the edge on
  the band's own window: thinner than it looked.
- A2-v1S's excess at 100K is ~108 on the rule's window and ~58 on the band's own window. **The window mismatch explains
  about half of it, not all.** Against the file's 10K-bin band (455–601) both seeds are IN at 100K; at 200K the 10K/20K
  readings (843.5–850.8) are at or just above 844. n = 2 seeds; s1 not home.
- Not a re-registration and not a pass: the frozen band stands until the Director rules (INBOX 11-21 18:30).

### Row A2-v1S — ADDENDUM 11-21 19:15: ours beside the official recipe, setting by setting (reads configs only; no verdict changed)

Done BEFORE s1 is home, because the frozen reading orders it on a miss and two seeds already sit above the band.
`/data/venvs/jack-a-probe/bin/python -m experiments.brain_a.v1s_diff`: theirs = `configs.yaml` at
danijar/dreamerv3 `ec526b9`, `defaults` + `dmc_proprio`, resolved by that commit's OWN `embodied/core/config.py`;
ours = sheeprl 0.8.5 composed with `rows.BASE_V1S`. **49 of 56 settings SAME; 7 DIFFER:**

| setting | theirs (official v1, dmc_proprio) | ours (A2-v1S as run) | named before? |
|---|---|---|---|
| **encoder MLP** | **5 layers × 1,024 units** | **2 × 512** | **NO — the freeze note said "Matches; nothing to name"** |
| **decoder MLP** | **5 layers × 1,024 units** | **2 × 512** | **NO — same** |
| precision | float16 | 32-true | yes (ruling 67's pin) |
| replay size | 1e6 | 500,000 | no; cannot bind inside 250K decisions |
| pretrain steps | 1 | 0 | no; one gradient step |

- **Why the freeze note was wrong:** `dmc_proprio` says `.*\.layers: 2` and `.*\.units: 512`. The official `Config.update`
  `re.match`es those against flat keys; `encoder.mlp_layers` / `encoder.mlp_units` hold no literal `.layers` / `.units`,
  so they keep the defaults (5, 1,024). Heads, actor, critic and RSSM do shrink to 2 × 512. sheeprl's `dreamer_v3_S`
  shrinks everything. So A2-v1S is NOT the published size: its encoder and decoder are smaller.
- Control (must flip, did): `--planted` loosens the two patterns to what a reader assumes they do → the four
  encoder/decoder rows read SAME (53/56). The control also caught the tool's first table (unresolved `${…}` values; 10 false DIFFERS).
- Code read beside it (official `agent.py`/`nets.py`/`run/train.py` vs sheeprl `dreamer_v3.py`/`agent.py`), each SAME:
  chunk start forced `is_first`; KL free bits max(1, ·); layer-norm eps 1e-3; GRU update gate −1; continuous actor
  Normal(tanh μ, (max−min)·sigmoid(σ+2)+min); imagined continue = mode; weight = cumprod(γ·cont)/γ; λ-return; critic
  loss + slow-critic log-prob regulariser; first slow update is a hard copy; return norm 5–95 pct; sampled actions
  in training episodes. Not checked: weight init, replay sampling order, reward/action row alignment.
- **Ours beside the file's own five seeds** (`band_recompute` §5, the band's 30K window): file 100K = 444.5, 469.4, 481.7,
  491.8, 503.4 (n = 5, sample SD 22.6); ours 540.6, 531.8 — above all five. 200K file = 748.2 … 801.6; ours 831.3, 846.3 —
  above all five. A band of mean ± 2 SD from 5 seeds is narrow for judging ONE new seed (the 95% one-seed interval is
  409–547 at 100K, 713–843 at 200K: three of our four cells are inside it), but 2 of ours above all 5 of theirs has a
  chance of 1 in 21 if they were the same build (1 in 56 if s1 lands above too). Weak, and it points the same way twice.
- **Reading, a hypothesis not a verdict:** the only recipe-level difference that could move learning speed is the smaller
  encoder/decoder (or float32). The frozen rule's "miss → build fault" would then be a SIZE fault of the port's `S` file,
  in the faster direction. The arm that tests it is one override set, composes today (checked, no run):
  `algo.world_model.encoder.mlp_layers=5 …encoder.dense_units=1024 …observation_model.mlp_layers=5
  …observation_model.dense_units=1024`. It is a NEW arm (ruling 70's terms if the Director reads it so; fault named: the port's size
  file is not the published size) — the Director's to freeze; ~4.3 T4-h a seed, so W48.
- No band, seed or verdict is changed by this addendum. s1 is still running; `rows v1s-score` judges at 3.

### Row A2-v1S — ADDENDUM 11-21 19:35: the matched-encoder arm checked before anyone freezes it (configs + parameter count; no run)

- `v1s_diff --matched-enc` (the four overrides, now `v1s_diff.MATCHED_ENC`) composes on `BASE_V1S` and **moves exactly 4
  flat keys** (encoder/decoder `mlp_layers` 2→5, `dense_units` 512→1024); the table then reads **53/56 SAME**, leaving
  precision, replay size and pretrain steps (all named above). Only size moves.
- Control for the blast check (must fire, did): `--extra algo.dense_units=1024` (the "obvious" one-line override) moves 8 keys
  through interpolation and breaks 6 rows that are SAME today (46/56: rssm units, reward/cont heads, actor, critic) — the
  arm must use the four targeted keys, never the global one.
- `experiments.brain_a.v1s_params` (sheeprl's own `build_agent`, CPU, cartpole_swingup's 5-dim obs): encoder 266,752 →
  4,209,664; decoder 1,053,189 → 5,782,533; **world model 7.49M → 16.43M (×2.19)**; actor 1.05M, critic 1.18M unchanged.
- So the addendum above's "~4.3 T4-h a seed" for this arm is v1S's measured cost, not this arm's: the world model is
  2.2× larger and nobody has timed it. If frozen, its timing cell goes first (as v1S's did). No speed is claimed here.

### Rows A1–A3 (1m, v2 agent) — ADDENDUM 11-21 20:40: the same diff against THEIR official config (configs only; no verdict changed)

INBOX 19:15 (2): the 1m rows were never diffed by the official resolver (the 11-16 README line diff was read by eye).
`python -m experiments.brain_a.v2_diff` (probe venv): theirs = `dreamerv3@e01491f` `defaults` + `dmc_proprio` resolved by
the OFFICIAL `elements.Config` (3.19.1, the commit's requirements floor; v2 has no in-repo config.py); ours = sheeprl 0.8.5
composed with `rows.overrides("A2", 0)`, exactly what the A2 kernels ran.
- **67/73 SAME; UNDISCLOSED DIFFERS: none.** Unlike v1, v2's `.*\.units` / `.*\.depth` / `.*\.rssm` patterns DO match
  every flat key: enc/dec/heads/actor/critic all 64 units, rssm 512/64/4, enc/dec 3 layers — the 1m size A1–A3 ran IS the
  official proprio size (`dmc_proprio` carries the 1m block itself).
- The 6 DIFFERS, all already named: train ratio 1024 vs 512, repeat 1 vs 2, envs 16 vs 4, bfloat16 vs 32-true (the
  rule's "ours beside theirs"); replay 5e6 vs 500,000 and prefill none vs `learning_starts` 1024 (README line diff only —
  the rule's text omits these two; neither binds below 500k decisions except the 1,024-step prefill).
- Also checked by source, not in the table: norm eps 1e-4 = 1e-4, AGC pmin 1e-3 = 1e-3, LaProp both, `bounded_normal`
  actor (tanh mean, (max−min)·σ(s+2)+min) both, reward head outscale 0 / continue 1 both.
- Control (must fire, did): `--planted` resolves theirs from `defaults` alone → **11/11 size rows flip to DIFFERS**
  (rssm deter 8192, units 1024 …), rc 0. `v1s_diff` after the shared `ours(base=)` change still reads 49/56 (unchanged).
- Reading: A2's 1m MISS at 100K (393.3) is NOT a hidden-config fault of the v1S kind. What is left is what the rule named:
  the 2023 recipe (ratio 512, repeat 2, 4 envs) run on the v2 agent at 1m — a recipe nobody published a score for — or the
  v2 port's code. No band, seed or verdict changed.

### Row A2-v1S — 3 SEEDS HOME 11-21 23:41: **MISS (ABOVE band at both points)**; extension due, not fundable in W47

s1 `jack-ladder-1795268291` (launched 13:38, Kaggle run 18:33–23:41 on T4 = ~5.1 h; the ~4.9 h before it waited for a session). `rows v1s-score` over
`/data/jack-logs/brain_a/rows/v1s_*.json` — the frozen rule (ruling 67), nothing moved:

| point | band | s0 | s1 | s2 | mean | control | reading |
|---|---|---|---|---|---|---|---|
| 100K | 438–518 | 576.2 | 657.2 | 596.7 | **610.0** | 61.8 | MISS (above) |
| 200K | 740–816 | 843.5 | 813.5 | 849.0 | **835.3** | 53.6 | MISS (above) |

- On the band's own 30K window (`band_recompute`, §5): 100K 540.6 / 614.2 / 531.8 (mean 562.2), 200K 831.3 / 813.9 /
  846.3 (mean 830.5) — **every one of the 6 seed-points sits above all 5 of the official file's seeds**. Above both
  ways; the window mismatch (addendum 18:30) does not explain it.
- `extension_due: true` (seeds 3–4). Arithmetic, not a ruling: for the 5-seed 100K mean to reach 518, s3 + s4 must
  average ≤ 380 — below every v1S seed (min 576) and below the published mean (478). At 200K they must average ≤ 731.
- Not run this week: a seed costs ~4.3 T4-h; W47 has ~1.6 h by Kaggle's own run time (the meter reads 33.3 of 30
  because it billed s1 from launch: 10.02 h charged for ~5.1 h run — INBOX).
- Reading carried from the rule's table: a MISS → build suspect. The named suspect is already on the record (19:15):
  v1S's encoder + decoder are 2×512, the official size-S recipe's are 5×1,024 — **ours is smaller and learns faster
  than published**, so size alone does not explain the direction. No verdict, band or seed changed.

## Row A3 — brain A on DMC ball_in_cup_catch: **PASS** at 3 seeds (11-21 02:40, Kaggle T4)

Kaggle `jack-ladder-1795220723`, COMPLETE; result file read from the watcher's download dir (4 runs rc 0, none cut).

| point | band | s0 | s1 | s2 | mean | control | reading |
|---|---|---|---|---|---|---|---|
| 200K | 931–967 | 960.0 | 955.8 | 952.4 | **956.1** | 8.0 | in band |

- **Brain A: 2 of 3 rows PASS (A1, A3), A2 owes its extension.**

## A's smoke in his world (J14 b) — **DONE (1)–(4) all hold** (11-21 03:30, Kaggle T4)

Kaggle `jack-ladder-1795227930`, COMPLETE, watcher exited clean (`/data/jack-logs/brain_a/in_world/inworld.json`; GPU receipt 1,485 s). Rule: `experiments/brain_a/in_world.py` docstring, written 11-18 before any run. Flat keys, body motor, seed 0, Tesla T4, torch re-pinned 2.6.0+cu126 (`A_TORCH_REPIN 0`).

| clause | reading |
|---|---|
| (1) STEPS | rc 0, last logged step 20,000 of 20,000, not cut |
| (2) LEARNS | `Loss/world_model_loss` logged at 19 steps: 26.19 @2k → 5.27 @20k; observation 17.14 → 1.80; reward 5.26 → 0.43 |
| (3) NO NaN | every Loss/* finite; 4 episode returns finite |
| (4) SPEED | **18.7 decisions/s** wall (20k / 1,069 s, incl. compile); sheeprl's own sps_env 186, sps_train 29 at replay_ratio 0.5 |

- Not read (the rule forbids it at 20k): meals, lives, return. The 4 finished lives (−97, −97, −99, +100) are a smoke, not A eating.
- Seen, descriptive: `Loss/state_loss` (KL) rises 1.14 @3k → 3.02 @20k while reconstruction falls — the posterior using more of the senses; no claim.
- Cost for the pilot draft: 300k decisions at 18.7 dec/s ≈ 4.5 T4-h a run (an upper figure: compile time amortises), not ruling 62's ≈ 1.6 h. sheeprl reports sps_train 29 vs sps_env 186: the slow part is training, not his world.

### Row A2-v1S-enc — ADDENDUM 12-02 15:40: the code diff vs official `ec526b9` that the miss branch orders (source read; no run; no verdict changed)

J14, ruling 78's "next": the matched-encoder arm missed ABOVE (583.3 / 837.7), so the remaining build differences were
read in source. Theirs = danijar/dreamerv3 `ec526b9` (`/data/src/dreamerv3_e01491f`, `git show ec526b9:…`); ours =
sheeprl 0.8.5 as the kernels install it (`pip sheeprl==0.8.5`; the PyPI wheel's `data/buffers.py` and
`algos/dreamer_v2/utils.py` were downloaded and are byte-identical to the probe venv's, which match their RECORD hashes).

| setting | theirs | ours | reading |
|---|---|---|---|
| update count | `Ratio(512 / batch_steps 1024)` on a step counting decisions × 4 envs (logged × repeat 2) | `replay_ratio 0.5` on policy_step = decisions × 4 envs | SAME |
| replay size | 1e6 | 500,000 | cannot bind: ≤ 100K transitions an env-set at 200K frames |
| pretrain | 1 step | 0 | cannot bind: one gradient step |
| prefill | `train_fill = max(batch_steps 1024, 0)` random steps | `learning_starts 1024`, uniform-random actions | SAME |
| weight init | `winit normal, fan avg`; reward/critic heads outscale 0 | trunc-normal fan-avg; same heads zero-scaled | SAME (read only, not tested) |
| sampling: what a sample is | every step of a worker's stream closes a 64-step window (stride 1, `overlap None`); FIFO remover; `selectors.Uniform` draws one window per batch row, with replacement | per row: env drawn uniformly, then a start uniform in that env's buffer, valid starts `[0, pos−64]`, with replacement | SAME in distribution: envs run in lockstep, so each env holds equally many windows and "uniform over all windows" = "uniform env, then uniform start" |
| sampling: episode edges | windows cross resets; `is_first[0]` forced True | windows cross resets; chunk start forced `is_first` | SAME (the carried `state[0]` the official `agent.train` passes on is masked by that forced `is_first`) |
| sampling: freshness | `embodied.Prefetch`, 8 loaders, `prefetch=4`: a batch can be drawn ≈ 4–5 batches early (≈ 8–10 env steps at 0.5 updates a step) | sampled at train time from the current buffer (2 updates an iteration) | DIFFERS, theirs staler by ≲ 10 env steps of ≥ 1,024 held; cannot plausibly move return by +65 |
| online queue | `replay_online: False` | `buffer.online: False` (default) | SAME |
| precision | float16 | 32-true | DIFFERS, named (ruling 67); untestable here — the fp16 cell crashed and is closed unrun |

| row alignment | driver row = `{**obs, **acts}`: obs_t with the reward that arrived with it, and the action taken from it; RSSM gets `prev_actions = [carried, action[:-1]]`, masked to 0 by `is_first` (`nets.py` obs_step) | row = obs_t, `rewards` = the step's reward written on the NEXT row (`dreamer_v3.py:837`), action taken from obs_t; `batch_actions = [0, actions[:-1]]` | SAME (reward clipping off: `env.clip_rewards: False`) |

- **Reading:** every item of ruling 78's list is now read (precision, replay, pretrain, init, sampling order, row
  alignment). Only **precision** (fp16 vs 32-true) and the ≲ 10-step prefetch staleness differ; precision cannot be run
  on our build. No source-level build fault was found to explain the faster-than-published curve.
- Nothing here re-scores a seed, moves a band or reopens the miss: A2-v1S-enc stays a **named miss, ABOVE**, final at 3.

### A's smoke, per-sense keys (Next-up 1, §18 item 2) — **(1)–(3) hold; (4) not comparable** (11-21 05:45)

Colab GPU session `ladder-1795237765` (Kaggle refused: 2-session cap held by ear + needs-hidden), rc 0, receipt 1,433 s; `/data/jack-logs/brain_a/in_world/inworld_per_sense.json`. Same rule as the flat smoke (`in_world.py` docstring), same seed 0, body motor, 20k decisions, compile on; only change: `keys=per_sense` (5 encoder AND decoder mlp keys: vision, audio, touch, proprio, needs). GPU model not recorded by the job.

| clause | flat (Kaggle T4) | per-sense (Colab) |
|---|---|---|
| (1) STEPS | 20,000/20,000, rc 0 | 20,000/20,000, rc 0, not cut |
| (2) LEARNS | wm loss 26.19 → 5.27; obs 17.14 → 1.80; reward 5.26 → 0.43 | wm loss 25.38 → 5.30; obs 16.47 → 1.85; reward 5.26 → 0.36 |
| (3) NO NaN | all Loss/* finite | all 8 Loss/* finite at 19 logged steps; 2 lives finite (−98.8, +2.5) |
| (4) SPEED | 18.7 dec/s; sps_env 186, sps_train 29 | 14.4 dec/s; sps_env 104, sps_train 29 |

- Speed is NOT read as a per-sense cost: different host (Colab vs Kaggle), and the gap is all in env interaction (104 vs 186 sps) while training is identical (29 vs 29) — a host difference, not the decoder heads.
- Descriptive: per-sense wm loss plateaus 5.5–5.8 from 6k to 17k before falling to 5.30; KL (state_loss) 3.38 → 3.06 (flat rose 1.14 → 3.02). No claim at 20k; the frozen A1–A3 rows untouched. Next-up 1 is DONE: the per-sense path runs end to end on a GPU. Whether one key per sense HELPS is a race (flat vs per-sense) for a later rule, not this smoke.

## Row NH-1 — Dulberg's homeostatic grid (needs-hidden row, §18 item 4): **R1 FAIL, R2 FAIL** — learning shown, ~10–20× off the published Δ (11-21 06:14, Kaggle T4 `jack-ladder-1795234980`)

Rule frozen `5464c5b8` (`experiments/needs_grid_row.py` docstring), 6 cells × seeds 0–9, one kernel, ~1.9 T4-h (DQN 86 s/run, GmQ 185–194 s/run). `needs_grid_row score` over `/data/jack-logs/needs_grid_row/needs_grid_frozen5000_dqn5000_gmq5000_hidden5000_dqn1_gmq1.json`, verdict SCORED.

| cell | published median [IQR] (figure reading) | ours median Δ (10 seeds) | per-seed Δ |
|---|---|---|---|
| frozen@5000 (CONTROL, must be > 5.0) | — | **384.4** → row valid | 155–685 |
| dqn@5000 (R1) | 0.95 [0.75, 1.35] → band [0.65, 1.45] | **16.8** — MISS | 3.9 3.9 6.4 9.3 16.4 17.2 18.7 25.0 28.1 99.7 |
| gmq@5000 (R1) | 0.5 [0.42, 0.6] → band [0.32, 0.70] | **8.2** — MISS | 2.0 2.5 2.5 3.1 6.1 10.2 16.8 18.6 42.3 61.8 |
| dqn@1 (R2, must be ≥ 1.8) | 3.2 [1.9, 6.0] | **40.8** — holds | 11–116 |
| gmq@1 (R2, must be ≤ 0.80) | 0.6 [0.5, 0.7] | **5.4** — MISS | 2.9–19.0 |
| hidden@5000 (R3, TEST) | no arm | **112.9**; > dqn@5000 on 9/10 seeds | 93–167 |

- **R1 FAIL, R2 FAIL** (gmq@1 5.4 > 0.80). R3 computes MET (112.9 > 1.45, 9/10 pairs) but per the rule is **reported, not read**: R1 failed. No extension seeds; no band moves.
- What DID reproduce (direction only, not a pass): every learner beats the never-trains control 23–70×; GmQ < DQN at both annealing lengths (8.2 vs 16.8; 5.4 vs 40.8); 1-step annealing hurts DQN (40.8 vs 16.8) and not GmQ (5.4 vs 8.2) — the paper's Fig 3a pattern. The MAGNITUDE is off by 10–20× in every learner cell.
- Why, descriptive (from `h_final`, the only per-run state the job kept): the deviation is mostly STARVATION, not overshoot — dqn@5000 has 21 of 40 final stats below 4 and 12 above 6; several sit at −119.5 = 0.5 − 0.004 × 30,000, i.e. that resource was never eaten in the whole life. Only 1 of 10 dqn@5000 runs ends with Σ|h*−h| < 4 (GmQ@1: 5 of 10). The agents keep one or two corners and abandon the rest.
- Candidate causes in OUR apparatus (untested, each one a setting listed "ours" in the rule's table): (a) the Gaussian is the pdf with Σ = I in CELL units, so the 5×5 centre reads < 1e-5 and γ = 0.5 sees ~2 steps — a corner 6 cells away is invisible to both the view and the value; the paper's grid coordinates may not be cells; (b) unbounded stats (−119…+519) feed raw into the net and into an n=4 drive — huge rewards; the paper may clip; (c) our Δ reading of the figure (per-stat vs summed). Next step: read the PNAS 2023 text / code for (a)–(c) before any rerun; rerun is a re-registered rule, not this one.

### NH-1 addendum — the published resource map, read off `Figures/res_map.png` (e-print 2204.06608, 11-21 06:25, descriptive)

- The text (`rldm.tex`) settles (c): Δ is SUMMED over the 4 stats per step (its eq. `delta`), exactly ours — the miss is not a reading of the score.
- (a) gains evidence: in all four published maps the BRIGHTEST cell (viridis yellow) is the walkable CORNER cell, inside the dark wall ring. Ours puts the Gaussian's peak ON the wall cell (10, 10), so our best walkable cell (9, 9) gets e^−1/(2π) = 0.059 — 37 % of the peak — and its edge neighbour 8 % of the peak.
- Pixel colours along res 1's bottom edge from the corner (cells ≈ 24.5 px; background 0.12 on the viridis scale, wall 0): ≈ 1, 0.72, 0.34, 0.2 of the peak above background. Σ = I in cell units gives 1, 0.61, 0.14, 0.01 — the drawn map falls off more slowly (σ ≈ 1.4 cells fits better). Colour → value is our reading, ± ~0.1.
- Also in all four maps: one dark (= wall-valued) cell at walkable (1, 1) from the top-left — an obstacle or an agent marker; the text says neither. Ours has no such cell.
- Not yet a fix: the re-registered rule must pick μ ON the walkable corner (the figure's reading) and say whether σ stays 1 (the text) or not. Cheapest test first: one dqn@5000 seed with μ moved, as a pilot (stated so), before a 60-run kernel.

### NH-1 addendum 2 — the μ-inside PILOT read (11-21 07:30, box, 2 seeds; a pilot, NOT a row)

`needs_grid_row pilot 2|5`: dqn@5000, 30,000 steps, the ONE change = each Gaussian's peak on the walkable
corner (`MUS_INSIDE`), 3,686 s / 3,689 s wall on the box.

| seed | Δ frozen μ (NH-1, peaks in the wall) | Δ μ inside (pilot) | final stats h (target 5.0) |
|---|---|---|---|
| 2 | 17.2 | **1.22** | 4.53 / 5.33 / 5.05 / 4.66 |
| 5 | 25.0 | **1.87** | 4.59 / 5.53 / 5.14 / 5.01 |

Gate (written 06:45 in `prereg/needs_hidden_nh2.md`, before either seed read): launch NH-2 iff BOTH < 5.0 →
**OPEN** (`needs_grid_row gate-nh2`, enforced inside `kernel --mu-inside`). Reading: moving the peak onto a
cell he can stand on cuts Δ 14× (s2) and 13× (s5), to the published order of magnitude; all four needs end near 5 (no
starved need). It is two seeds of one cell: s2 sits inside the published DQN band 0.65–1.45, s5 above it —
that is what NH-2's ten fresh seeds (10–19) are for. NH-1 stays FAIL. **NH-2 RUNNING** since 07:34 (Colab T4,
all six cells, tag `nh2_grid_all6_s10_19`).

## Row NH-2 — Dulberg's grid, μ on the walkable corner (re-registered ONCE, ruling 70): **R1 FAIL (narrowly), R2 FAIL** (11-21 09:22, Colab T4 `ladder-1795246472`)

Rule `docs/research/prereg/needs_hidden_nh2.md` FROZEN `37dcc858` (the one change against NH-1: `MUS_INSIDE`); seeds 10–19, no extension. `needs_grid_row score-nh2` over `/data/jack-logs/needs_grid_row/nh2_grid_all6_s10_19.json` (60 runs, every cell n = 10), verdict SCORED. Kaggle refused the push (2-session cap: ear + A2-v1S); ran on Colab, file recovered from stdout.

| cell | published median [IQR] → band | NH-1 median | **NH-2 median** | NH-2 per-seed Δ (sorted) |
|---|---|---|---|---|
| frozen@5000 (CONTROL, > 5.0) | — | 384.4 | **1,233.7** → row valid | 333–1,406 |
| dqn@5000 (R1) | 0.95 → [0.65, 1.45] | 16.8 | **1.10 — IN BAND** | .59 .80 .82 .89 1.04 1.17 1.18 2.08 3.12 21.3 |
| gmq@5000 (R1) | 0.5 → [0.32, 0.70] | 8.2 | **0.79 — MISS by 0.09** | .47 .55 .55 .56 .72 .86 1.28 1.77 1.94 3.05 |
| dqn@1 (R2, ≥ 1.8) | 3.2 [1.9, 6.0] | 40.8 | **7.06 — holds** | 3.1–53.7 |
| gmq@1 (R2, ≤ 0.80) | 0.6 [0.5, 0.7] | 5.4 | **7.58 — MISS 9×** | .69 3.46 4.17 5.10 5.71 9.45 46.1 61.5 71.0 90.1 |
| hidden@5000 (R3, TEST) | no arm | 112.9 | **104.5**; > dqn@5000 10/10 pairs | 75–128 |

- **R1 FAIL** (gmq@5000 0.79 > 0.70; dqn in band; gmq < dqn holds). **R2 FAIL** (gmq@1 7.58 > 0.80). R3 computes MET but is **reported, not read** (R1 failed). A second miss is a miss: NH-1 and NH-2 both stand FAIL. No band moves, no extension.
- What the one change bought: every learner cell 2–15× closer to the paper (dqn@5000 16.8 → 1.10, into the band; gmq@5000 8.2 → 0.79; dqn@1 40.8 → 7.06). Every one of the 20 @5000 runs ends with Σ|5 − h| < 4 (NH-1: 1 of 10 dqn). The "starvation" miss of NH-1 is gone at 5,000-step annealing.
- Where it still misses, descriptive (`h_final`): gmq@1 is BIMODAL — 6 seeds at 0.7–9.5, 4 seeds at 46–90. Of those 4, three OVERSHOOT (s11 h up to 89, s17 up to 106, s18 21–40: he keeps eating a resource far past the target 5) and one starves (s13, all four ≈ 1.5–3.2). dqn@1 has the same two tails smaller (s10 to 23.9; s15 near 0). NH-1 named cause (b) — unbounded stats, raw into the net and the n = 4 drive — and NH-2 held it; the overshoot tail is what (b) predicts, but it is not tested here.
- gmq@5000's miss is a median 0.09 above a band built from a figure reading ± 0.1; 6 of 10 seeds are inside it, 3 tail seeds (1.77–3.05) carry the median. Not a pass and not argued as one.
- Next (not this rule): (b) bounded stats as its OWN pilot then its own rule, per the NH-2 gate text; the Director rules whether the row is worth a third registration (ruling 70 said "re-registered ONCE").

## Row N7-kws — the ear (BC-ResNet-1, GSC v2 12-class, authors' code unmodified): **VOID — no seed finished; the kernel cut seed 0 at epoch 199 of 200** (11-21 13:28, Kaggle T4 `jack-ladder-1795231396`)

- Plan `s0 s1 s2 twin` in ONE kernel (EST_HOURS_PER_RUN = 1.5, a guess). Source pins held (`source_ok`), data counts 36,923 / 4,445 / 4,890 = EXPECT_COUNTS, prepare 258 s.
- **Measured cost (replaces the guess):** 182 s an epoch (198 epochs, 180–198 s; 2.2 it/s at batch 100, 370 steps) → 200 epochs ≈ **10.1 h a seed on a Kaggle T4**, ~7× the guess. The in-kernel `RUN_DEADLINE_S` = 10.0 h killed seed 0 (rc −9, 35,741 s) one epoch short, so main.py never printed `test acc:` — **no score exists.** s1, s2, twin: not started (kernel deadline). Billed 10.08 T4-h against 6.3 declared.
- Reported, not read: seed 0's valid acc at epoch 198 = 96.38 (valid set, not the rule's test set).
- What must change before a rerun (not done here): one seed per kernel, deadline lifted to fit 10.1 h + prepare under Kaggle's 12 h; at 10 T4-h a seed, 3 seeds = a whole week's GPU quota. The step rate (2.2 it/s for a 9.2K-weight model) says the GPU idles behind main.py's per-clip loading (num_workers 0, unmodifiable under the rule) — a Kaggle CPU session at 4 threads may cost the same wall and no GPU hours; unmeasured. Row stays **NOT RUN** in the table above.
- **GPU timing cell READ 11-24 20:15** (J14 (c), ruling 79; `experiments/kws_cuda_timing.py`, Colab T4, torch 2.6.0+cu126, authors' source sha-checked, 5,000 word clips, batch 0 dropped, 4,900 counted, `torch.cuda.synchronize` per stage; raw `/data/jack-logs/speech_commands/kws_cuda_timing.json`). Per clip, ms (decode / augment / mel / step): **authors as written 5.19 / 1.11 / 0.014 / 0.28** → 243.7 s a train epoch → 13.5 h a seed (train only); **noise held on the device 3.82 / 0.25 / 0.014 / 0.28** → 161.1 s → 8.9 h.
  * The suspect is confirmed but small: the per-clip noise copy costs 0.86 ms a clip = **31.7 s an epoch** (augment −77%). The decode gap (1.37 ms) is NOT the arm's doing: both arms decode the same clips with the same code, and `authors` ran first on a cold page cache — confound, not credited.
  * **The cost is decoding** (`torchaudio.load` via main.py's DataLoader, num_workers 0): 79–88% of the epoch; 3.8–5.2 ms a clip on the GPU VM vs 0.22 ms on this box (17–23×). The training step is 10 s of the epoch: the T4 idles ~94% of a seed.
  * Fit (one seed in one session with 20% spare → ≤ 10.0 h in Kaggle's 12 h; Colab ≤ 3 h, `kws_row` has no resume): **authors as written: does NOT fit** (Kaggle's own measured 182 s × 200 + prepare = 10.2 h). Noise on device: Kaggle 182 − 31.7 ≈ 150 s → ≈ **8.4 h — fits, by ESTIMATE** (Colab's saving subtracted from Kaggle's epoch; unmeasured on Kaggle). Neither fits Colab.
  * Not adopted: holding the noise on the device is a wrapper change to this row's frozen "unmodified" rule (like the seeding wrapper, same arithmetic, but not yet ruled). Even with it, 3 seeds + twin ≈ 34 T4-h > one week's 30. Row stays VOID; no seed launched (J14 (c) rule → INBOX).

## Row N7-kws-2 — the ear, re-registered ONCE with plumbing only (ruling 106): **RULE FROZEN 11-25; READ 11-28 — PASS (in band)**

Frozen before any seed (rulings 33, 70, 106). N7-kws stays VOID; this is the one re-registration ruling 70 allows.
- **Unchanged from N7-kws (`kws_row.py` THE RULE, word for word):** the authors' source `bcresnet@656f947a`
  sha-pinned; `python main.py --ver 2 --tau 1`; 200 epochs, 5 warm-up, SGD lr 0.1 cosine, momentum 0.9,
  wd 1e-3, batch 100, noise p 0.8, SpecAugment off; final-epoch model on the official v0.02 test set;
  score = main.py's `test acc:`; band **96.3 .. 97.5** (published 96.9 ± 2 × 0.30) on the 3-seed mean;
  seeds 0, 1, 2; ONE extension (a miss at 3 → seeds 3, 4, judged once more at 5, same band); data check
  36923/4445/4890 or DATA_MISMATCH; control = shuffled-label twin seed 0, must score **≤ 15.0%** or VOID;
  a cut / crashed / unprinted run is NOT JUDGED, not a zero; our seeding wrapper.
- **Added — plumbing only (`experiments/kws_plumbing.py`, installed on the authors' classes in-process,
  their files untouched):** (i) each clip decoded once (`SpeechCommand.__getitem__` keeps
  `torchaudio.load`'s tensor, returns a clone, their `Padding` after); (ii) `Preprocess.background_noise`
  moved to the device once after their constructor (their per-clip `.to(device)` becomes a no-op).
  No RNG call is added, removed or reordered. Cost: ~3 GB host RAM for the cached waveforms (float32).
- **Admission, before any seed (ruling 106):** `kws_plumbing.admission` — same seed, same 300 clips (30 on
  the label-0 noise branch), the authors' DataLoader + Preprocess(augment, train) + LogMel, 2 epochs × 3
  batches, with and without the plumbing: max |Δmel| ≤ 1e-6 on all 6 batches, labels equal, epoch 2 read
  wholly from the cache. **Box CPU, 11-25: PASS — Δ = 0.0 on 6/6, hits 300 / misses 300**; planted
  wrong-clip cache caught (epoch 2 Δ > 1e-3, epoch 1 blind — why 2 epochs), planted noise ×(1+1e-3)
  caught (`tests/test_kws_plumbing.py`, 3/3). **Also required on CUDA**, where (ii) is not a no-op: the
  timing cell runs the same function on the T4 first and a fail there stops the row (no seed).
- **Fit, read by the timing cell (unchanged rule):** one seed (200 epochs) fits one session with 20% to
  spare — Kaggle ≤ 10.0 h, Colab ≤ 2.4 h (`kws_row` has no resume). Estimate only, from the 11-24 Colab
  stages with decode paid once: (0.25 + 0.014 + 0.28) ms × 36,923 ≈ 20 s an epoch + one decode epoch
  ≈ 1.2 h a seed. Not a number until the timing cell measures it. No fit → INBOX with the stage table, no seed.
- Settings that differ from the published protocol: N7-kws's list, plus (i) and (ii) above.
- **CUDA admission + timing cell READ 11-25 08:34** (`experiments/kws2_timing.py`, Colab Tesla T4, torch 2.6.0+cu126, source pins held, prepare 202 s; raw `/data/jack-logs/speech_commands/kws2_timing.json`). **Admission on CUDA: PASS** — max |Δmel| 0.0 on 6/6 batches, labels equal, epoch 2 cache hits 300/300. Timing, plumbed, 5,000 word clips, batch 0 dropped, 4,900 counted, ms a clip (decode / augment / mel / step): pass 1 (decoding) **5.64 / 0.26 / 0.014 / 0.29** → 229 s an epoch; pass 2 (cache) **0.15 / 0.25 / 0.012 / 0.24** → **23.7 s an epoch** (authors as written on Colab 11-24: 243.7 s). Seed = 229 + 199 × 23.7 s = **1.38 h train, ≤ 1.54 h with valid** (upper bound) → **FITS Colab (≤ 2.4 h) and Kaggle (≤ 10 h)** by the frozen fit rule. Next by the rule: seeds 0, 1, 2 + the shuffled twin, one per Colab job, as a chain.

- **READ 11-28 09:30 — PASS (in band)** (`python -m experiments.kws_row score2`, the frozen judge; output `/data/jack-logs/kws_row2/score2_1128.json`). Seeds 0 / 1 / 2: 97.137 / 97.055 / **96.646** (s2 on Kaggle GPU `jack-ladder-1795825269`, W48, fired by `scripts/kws_w48_launch.py` 00:21); **mean 96.946, sd 0.263, n 3** — inside 96.3 … 97.5 (published 96.9 ± 0.30). Twin (shuffled labels, seed 0, `jack-ladder-1795830285`): **8.569 % ≤ 15.0 %**, the control holds. No extension due. Source `bcresnet@656f947a` held on both runs.

## Row B-7 — velocity-only Pendulum, recurrent SAC (Ni, Eysenbach & Salakhutdinov 2022, arXiv 2110.05038): **RULE FROZEN 11-27 09:40 (ORDERS J29 (4), ruling 136) before any seed; band read off a figure by pixel** (draft 11-27 00:20, Next-up 2)
- **Why this row:** brain B with memory (`stage2_a_vs_b.md`'s B-with-memory arm) has no reproduced number yet; this is the smallest published recurrent-SAC task, and Jack's world will need in-episode memory (PUBLISHED_PRIORS l.1089).
- **Task:** Pendulum-V = gym Pendulum with angle/position entries removed (observation = angular velocity only; appendix.tex l.195). 200-step episodes.
- **Run:** the authors' own config `pomdp-baselines@e7c19c32` `configs/pomdp/pendulum/v/rnn.yml` (row 7 correction, 11-18): `sac-lstm-200-oar-separate` — LSTM 128, separate actor/critic RNNs, whole-episode sequences, batch 32, gamma 0.9, lr 3e-4, auto-entropy, 1 update a step, 5 random episodes + 250 × 200 = 51,000 steps, 20 deterministic eval episodes.
- **Band — figure only, said plainly.** The paper gives Pendulum-V ONLY in appendix Fig. `separate_vs_shared` (`figs/results/pomdp/pendulumv/diagnosis.png`); no table row (the numeric table, appendix l.252ff, lists only Ant/Cheetah/Hopper/Walker). 4 seeds (appendix l.167); the paper's own final-performance metric = mean of the last 20% of steps (l.170) = 40k–50k here; the shade is seaborn `lineplot`'s default (95% bootstrap CI of the 4-seed mean; `scripts/plot_csv.py` l.164, `ci=` left default).
  Read by pixel, not by eye: `experiments/b7_digitize.py` calibrates on the plot's own gridlines (y −500/−1000/−1500 at rows 160/325/490 → 3.0 return a pixel; x 10k–40k at cols 466/672/877/1083); readings `docs/research/b7_pendulumv_readings.json` (14k/16k are contaminated by the legend's sample line — outside the window).
  **separate, 40k–50k (6 points):** mean line −165 … −176, **mean of points −170.1**; shade envelope −154.5 … −190.9. Reached ≈ −215 by 12k and ≈ −185 by 18k.
  **shared (the paper's own worse arm), 40k–50k:** mean line −350 … −515, mean of points ≈ −438.
- **Proposed rule (for a sitting to freeze, not frozen):** 5 seeds; score = mean deterministic eval return over 40k–51k a seed; **REPRODUCES = the 5-seed mean inside −191 … −155** (the published shade over the window, widened by nothing). The old "−168.6 ± 3.5" (source untraced since 11-18) sits inside this and is NOT used. Must-fail control: the same arm with the LSTM fed zeros (memoryless) — the paper publishes no feed-forward number on Pendulum-V, so the control's bar is ours, stated before the run: control mean below −400 (our bar, not a published number; the shared arm's ≈ −438 shows memory that trains badly already lands near it). Shared arm reported beside, deciding nothing.
- **Debts said before any seed:** (i) a band read off a 95% CI of 4 seeds is a range for a mean, not for single seeds; (ii) pixel resolution ≈ 3 return a pixel and the line is ≈ 4 px thick → ± 6 on every reading; (iii) the raw curves (`data.zip`, Drive id 1dfulN8acol-qaNR2h4PDpIaWBg9Ck4pY) still 404 — if they come back, they replace this reading.
- **FROZEN RULE (11-27 09:40, J29 (4); supersedes the "proposed rule" above where they differ — the order sets 4 seeds, the paper's n, and a memoryless-B twin).** Nothing has been run under it; no seed of `brain_b_mem` has trained past the 40-update timing probe.
  - **Arm `B7mem`:** `experiments/brain_b_mem.py` (Ni's `sac-lstm-200-oar-separate`, its ours-beside-theirs table; any further difference is a port bug, not a choice), Pendulum-V, **51,000 env steps** (5 random episodes + 250 × 200, 1 update a step), **seeds 0, 1, 2, 3**. Eval as theirs: 20 deterministic episodes every 5 iterations (`log_interval: 5`) = every 1,000 env steps counting the 1,000 random-start steps.
  - **Score a seed** = mean of the eval returns at every eval point with env step in **[40,000, 50,000]** (11 points; the paper's last-20 % window). **Score the arm** = mean of the 4 seed scores.
  - **REPRODUCES** iff the arm score lies inside **−190.9 … −154.5** (the pixel-read shade envelope over 40k–50k, unwidened). Otherwise **MISS** — written as a miss, the arm a suspect, INBOX with the curve. **No extension, no fifth seed.**
  - **Twin `B7flat` (must fail):** memoryless Brain B (`brain_b.py` `ours`: SBX SAC + LayerNorm, its Zoo Pendulum-v1 settings that reproduced row 1b) on the SAME Pendulum-V wrapper, same 51,000 steps, seeds 0–3, same eval schedule and score. **VOID — "not a memory test as built", stop and INBOX — if the twin's arm score is ≥ −190.9** (inside or above the band). A REPRODUCES with the twin holding is the only pass.
  - **Beside, deciding nothing:** the shared-encoder arm (Ni's worse arm, ≈ −438 by pixel), seeds 0–3 if budget allows; expected below the separate arm. Not built yet; its absence does not delay the read.
  - **Cuts:** a seed may be cut and carried across kernels only by a carry proven bit-equal to an unbroken run (as J24's); a seed that cannot be completed makes the row VOID — it is never replaced by another seed number.
  - **Debts carried from above, unchanged:** (i) the band is a 95 % CI of a 4-seed mean — our 4-seed mean is the matching quantity, single seeds are not judged; (ii) ± 6 pixel error on every reading; (iii) raw curves still 404.
- **READ 11-28 09:23 — REPRODUCES** (`python -m experiments.b7_read`, reader sealed `127a6bc4` before any seed; pin `4caae6c3`, row FROZEN there; output `/data/jack-logs/j29/b7mem/b7_read.json`). Kaggle CPU kernels `jack-cpu-1795789543/-1795812142` (s0, s1) and `-1795789578/-1795809660` (s2, s3), each one segment 0 → 51,000 COMPLETE, none lost.
  - `B7mem` seed scores (40k–50k, 11 points): s0 −174.14 · s1 −170.45 · s2 −162.05 · s3 −183.88 → **arm −172.63**, inside −190.9 … −154.5 (paper's pixel mean −170.1).
  - Twin `B7flat` (memoryless B): −1490.06 / −1483.27 / −1495.15 / −1492.46 → −1490.23, fails as required (not VOID).
  - Beside, not run: the shared-encoder arm (expected ≈ −438) — its absence does not change the read. Debts (i)–(iii) above stand.
- **FROZEN B-7c 2026-12-03 10:50 UTC (JACK) under ruling 135** — intent posted in ORDERS INBOX 07:50, 3 h passed, no sitting objected; the terms below are sealed as drafted, nothing run before this line. OPEN 2 takes its default (re-use B-7's twin read; `brain_b.py` unchanged since `4caae6c3`, re-checked 10:50).
- **B-7c ADDENDUM — drafted 12-03 (ORDERS J39 (2), ruling 157); FROZEN by the line above.** The race's memory control must replay long lives in chunks (a 1M-decision life cannot be replayed whole), and a changed learner re-earns its row (PLAN step 3).
  - **Terms: Row B-7's FROZEN RULE above, unchanged** — task, 51,000 steps, seeds 0–3, eval schedule, score window [40k, 50k], band −190.9 … −154.5, twin VOID clause, no extension, a lost seed makes the row VOID. **The one difference:** `brain_b_mem --chunk 64,32` (stored-state windows of 64 steps with 32 steps of burn-in, R2D2's form, §6), passed by `b7mem_launch --chunk 64,32` (`deeda8c0`; files `b7c_s<seed>.*` under `/data/jack-logs/j39/b7c`, never B-7's).
  - **Ours beside theirs:** | setting | Ni 2022 (and B-7) | B-7c | — | replay unit | whole 200-step episode, zero initial state | 64-step window, stored LSTM state at its start, first 32 steps burn-in (no loss) | — | everything else | as B-7 | as B-7 |. R2D2's own setting (80-step windows, 40 burn-in, Atari) differs; 64/32 is ruling 157's, kept.
  - **Apparatus already checked:** `tests.test_brain_b_mem_chunk` 5/5 (bit-equal to whole-window at chunk = (200, 0); carry bit-equal); `tests/test_b7mem_launch.py` 9/9 (the chunk reaches the run's argv; the job refuses until this addendum carries its FREEZE mark).
  - **Read:** B-7's reader `experiments/b7_read.py` unchanged in judgement, pointed at the b7c files.
  - **OPEN 1 (apparatus) — CLOSED 12-03:** `b7_read --chunked` reads `b7c_s<seed>.json`, same judgement; refuses an unfrozen B-7c and any file without chunk [64, 32] (`tests/test_b7_read.py` 10/10, 2 mutants caught).
  - **OPEN 2 (for the sitting):** the twin `B7flat` is memoryless Brain B and never replays windows, so `--chunk` cannot reach it; B-7's twin read (−1490.23, 11-28) is that same code. Default: **re-use B-7's twin read** (saves ≈ 4 kernel-h) unless `brain_b.py` moved since `4caae6c3` (`git diff 4caae6c3 -- experiments/brain_b.py`), in which case re-run B7flat seeds 0–3 as one chain. Checked 12-03: no diff — re-use holds today.
  - **Cost:** 4 seeds × 1–3 Kaggle CPU segments of 7.5 h (B-7's seeds each finished in one segment); chunked updates are no costlier per sampled step.
  - **READ 12-03 17:15 — REPRODUCES** (`python -m experiments.b7_read --chunked` ONCE, reader unchanged since OPEN 1; pin `bdc728a5`, B-7c FROZEN there; output `/data/jack-logs/j39/b7c/b7c_read.json`). Arm **−175.32** in −190.9…−154.5; seeds s0 −174.47 · s1 −172.23 · s2 −196.38 · s3 −158.21 (the rule judges the 4-seed mean; s2 alone sits below the band, written, decides nothing). Twin B7flat re-used per OPEN 2's default (`brain_b.py` re-checked: no diff since `4caae6c3` at read time) −1490.23 → not VOID. Each seed one segment 0 → 51,000 COMPLETE, none lost: Kaggle CPU `jack-cpu-1796295026` (s0), s1 in chain `-1796300628`, s2 `-1796305989` (COMPLETE on Kaggle, watcher killed by the 14:25 429, pulled by hand and filed through `b7mem_launch.kernel` itself), s3 `-1796312355`.
  - **Beside B-7 (whole-window, −172.63):** chunked replay costs 2.7 points on the mean and widens the seed spread (−196.4…−158.2 vs B-7's); inside the band, so chunked B-mem is the race's memory control (J39 branch).

## Row B-7d — the memory arm at the race's shape: GRU, 0.25 updates a step, chunk 128 / burn-in 32 (J42, ruling 174; `prereg/b7d.md` FROZEN `a7be7d46`)
- **READ 12-05 16:40 — REPRODUCES** (`python -m experiments.b7_read --b7d --pin a7be7d46` ONCE, jack-std; output `/data/jack-logs/b7d/b7d_read.json`). Arm **−171.69** in −190.9…−154.5 (Ni 2023); seeds s100 −165.03 · s101 −190.70 · s102 −161.44 · s103 −169.61 (the rule judges the 4-seed mean; s101 sits just inside the band's floor). Twin B7flat re-used (`brain_b.py` no diff since `4caae6c3` at read) −1490.23 → not VOID. Box, nice 19, 1 thread, each seed 0 → 51,000 COMPLETE, none lost.
- **Beside B-7c (LSTM, ratio 1.0, chunk 64/32, −175.32) and B-7 (whole window, −172.63):** a quarter of the updates and a GRU core lose nothing on the mean; the gradient now spans 96 steps, past the race's longest dark spell D 64 (the record's reason for this row: R2I/Memoroids — a window bounds what memory learns).
- **Cost:** 2.566 / 2.512 / 2.401 / 2.416 core-h a seed, **9.89 total** (est in the prereg < 5; its "est > 8 after the first seed → stop" branch was missed at 10:10Z and waived by ruling 179, cap 11 — kept). His 1M life at this shape INFERRED ≈ 49–64 core-h (S17).

## Row WM — the memory arm on the water maze (J68; `prereg/watermaze.md` FROZEN `7adbcfd6`)
- **READ 12-23 13:54Z — MISS** (Yang & Nguyen 2021, 77.9 at 200k steps; bar 58.4 and 4 of 5 wins). B-mem at the race's shape, discount 0.99: **56.4, 3 of 5**; memory wiped 24.7; plain SAC 34.6 (theirs 29.1, seeds 8–44). B-mem is a suspect, not a contestant.
- Beside it, exploratory: led to the platform once and let go, he is back on it from memory on 0.48–1.00 of places (memory emptied 0.07–0.25), so the memory works; one seed lost its search at 187k, one goes back only half the time. Cost 4.6 kernel-h a `mem` cell.

## Row J30 — his world: brain B with K1 resets EATS on the kind eye (11-27 14:25, Kaggle CPU `jack-cpu-1795764111/-132/-177`)
- Not a record row (no published number): his own known answer, held to J24's frozen bar unchanged (`prereg/eye_bins16_k1.md`, FROZEN `21a45857`, read once by `j24_read --variant k1`).
- Late meals a life (lives starting ≥ 250k), sighted / blind / shuffled-bin: s941 32.03 / 3.43 / 2.59 · s942 17.74 / 4.84 / 1.78 · s943 32.45 / 1.75 / 2.70; means **27.41** / 3.34 / 2.36 → above both 3/3, 27.41 ≥ 6.68 → **EATS**.
- Beside it, unchanged: J24 (same eye, world, seeds, twins, plain SAC) 0.229 / 0.887 / 2.338 → NOT SHOWN AT 500k. The one difference is the resets — the record's cure for a learner that stops learning (Nikishin 2022; Nauman 2024) reproduces its direction here.
- Debts: 500k only; the blind twin also climbs late (2.6–8.0 meals a life by 450k); per-geom paint untested (ruling 111). Window table and touch counts: `WORLD_CARD.md` § J30.

## Row J32 — his world: brain B + K1 still eats at 1M on the kind eye, 20 seeds: **HOLDS** (12-02, Kaggle CPU chains b20; read ONCE `pilot_b20_read` at pin `01d1857a`)
- Not a record row (no published small agent still improving at the end of a long life, §20): his own known answer, frozen bar "≥ 15 of 20 seeds end above twice the blind-twin mean", read once.
- Late meals a life (start ≥ 500k): sighted 33.20 ± 3.29 (25.89–39.10); blind twin mean 9.09 → bar 18.17; **20/20 above** (share 1.00, CI 0.83–1.00) → **HOLDS**. n a arm for 80 % power at worse-arm 0.7 / 0.6 / 0.5: 21 / 13 / 10 (from the point 1.00; larger from the CI floor).
- Debts: the blind twin climbs to 1M (9.40 late, 13.0 last window); last-window dip probably censoring, unmeasured; per-geom paint untested (ruling 111). Windows: `WORLD_CARD.md` § J32.

## Row J38 — the eye's seat race: bins16 (holder) vs the hindsight eye, 20 seeds, 500k: **NOT SHOWN — width** (12-05 19:25, Kaggle CPU chains er1–er5 + relaunch 110; read ONCE `eye_race_read`)
- Not a record row (no published agent number at our size, §26/§28): his own known answer, `prereg/eye_race.md` FROZEN `63297429`, read once.
- Late meals / 1k decisions (≥ 250k): H-bins16 **3.400** (20 seeds) · C-hind **3.354** (20) · T-randlit 3.614 · T-noext 3.730 (beside) · F-blind 0.535 (5 shared seeds each). Ruler and learnability pass (holder 5/5 above blind, 6.4×); **twin gate fails: C-hind > T-randlit on 1/5** → the table's contribution is not shown; primary not read.
- Consequence: bins16 keeps the eye seat BY VERDICT (J30); stage 2's B launches on it (S24). The outcome-built table, as the lab built it, adds nothing usable at 500k in the relocated world — the random-lit and never-unlearning tables did as well or better.
- Debts: one world, 500k (published foragers 1–3e6), count-store table only; 55/55 cells whole (2 via the one relaunch).

## Row W-1 — the body's known-answer row, Playground `WalkerWalk` Brax PPO (ruling 133, FROZEN 12-03 06:50 ruling 152): **REPRODUCES** (read ONCE 12-03 14:50 UTC, JACK)

Rule `docs/research/prereg/w1_walkerwalk.md` (FROZEN before any seed). Kernel `experiments/body/w1_walker.py`, pinned triple jax 0.9.2 / brax 0.14.2 / playground 0.2.0 / mujoco(-mjx) 4.1.0, IMPL `Impl.JAX` printed on every seed, `CONFIG_DIFF []`, true steps 88,473,600 on every seed; `check` void `[]` on every file. Kaggle 2 × T4 each.

| Seed | Venue / slug | Final eval reward @ 88,473,600 | First eval (step 0) |
|---|---|---|---|
| 0 | Kaggle `jack-ladder-1796281719` (`w1_WalkerWalk_s0.json`) | **972.3** | 33.2 |
| 1 | Kaggle `jack-ladder-1796281740` (`w1_WalkerWalk_s1.json`) | **971.9** | 33.9 |
| 2 | Kaggle `jack-ladder-1796293709` @ `9a3469fd` (`w1_WalkerWalk_s2.kaggle.json`, ruling 162) | **970.6** | 32.4 |
| twin (seed 0, lr 0) | Kaggle `jack-ladder-1796283751` (`w1_WalkerWalk_s0_lr0.json`) | **30.0** (< 300 → not VOID) | — |

- **Verdict: REPRODUCES** — every seed ≥ 900 (lowest 970.6); twin 30.0 < 300; no LOST seed; extension not triggered. Published: Playground Fig. 9 mean 968.5, seeds 965.9–972.3 (ours 970.6–972.3, inside the authors' own spread); SLM-Lab's different PPO 945.3.
- **Beside, deciding nothing:** Colab 1 × T4 seed 2 (`ladder-1796281787`, off-venue, ruling 162) 967.7. HumanoidStand seed 0 (Kaggle `jack-ladder-1796296717`, watcher killed by the 14:25 429, COMPLETE on Kaggle, pulled by hand 12-03 17:08 into `w1/harvest_hum_1796296717/`; `check` void [], IMPL JAX, CONFIG_DIFF [], 88,473,600 true steps, 3,877 s to the last eval) **531.3** (eval std 270.0). Curve: 9.6 @0 · 37.1 @9.8M · 55.4 @39.3M · 70.8 @59.0M · 97.5 @68.8M · 202.5 @78.6M · 531.3 @88.5M — flat under 100 until ~65M, then a late jump still rising at the end. **§30's written prediction (< 100, after #171's ~50 and SLM-Lab's 115) is WRONG for our path**; the paper's ~795.5 (seeds 625.8–841.0) is not reached at one seed. One seed, beside, decides nothing.
- Harvest note: s2's watcher died on a Kaggle status 429 at 14:25 after a COMPLETE run; output pulled by hand (`kaggle kernels output`) into `/data/jack-logs/body/w1/harvest_s2k_1796293709/` and copied to the judged name; `RESULT` line in the kernel log matches the artifact (970.625).
- Means: the MJX + Brax PPO path on free Kaggle GPU is trusted for stage 3's body work at this scale (branch REPRODUCES of the rule).
