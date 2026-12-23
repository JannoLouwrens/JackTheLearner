# Pre-registration — does B eat RELIABLY through eye H at 1,000,000 decisions? (ORDERS J65, ruling 247)

**STATUS: FROZEN 2026-12-22 (JACK worker, at ORDERS J65 Do (3): nothing but length and seeds moved from
`e2c_mouth_eye.md`). No H1M cell had run at the stamp. Read ONCE by `experiments.h1m_read`, when all ten cells are home.**

An EYE question. It names no brain, has no look and no θ_late, and its cells never enter a race.

## The question

H (`MouthEye`) is the only eye he names himself. At 300k plain B on H ate (> 2 × its own blind twin) on
3 of 5 seeds: ×3.28 / 1.02 / 6.62 / 1.10 / 2.03 (`e2c_mouth_eye.md`, `e3_teacher_labels.md`). Are the flat
seeds SLOW (they eat given 1M) or STUCK?

## Prior

- Ours: on `bins16` B eats at 1M on every seed run (late meals a life 20.18–40.96 over 21 seeds, blind twins
  4.47–14.85 over 5; stage-2 cells). That eye is told the kinds; H is not.
- Published: no row exists on a learned-name eye. PUBLISHED_PRIORS §5 has nothing on slow versus stuck
  seeds. Nearest: at replay ratio 1 full resets did not help SAC on DMC (Nikishin 2022, 401 vs 500 IQM), so the
  record gives no reason to expect resets to free a stuck seed; and no test of replay SAC past ~4M decisions.
- Prediction (the Director's, from `bins16`): ≥ 4 of 5.

## Arms (one seed's pair in one Kaggle CPU kernel)

- **H1M-H** = `E2CM-H`, **H1M-Z** = `E2CM-Z` (vision zeroed; the floor). Configs byte-equal to e2c's
  (`tests/test_h1m.py`); K1's 1M reset schedule (every 50k to 950k) was already in them. No dark eye.
- HY (the yoked twin) is not re-run: it settled at 300k that the mouth's naming earns the gain. This row
  therefore says nothing new about credit.

## Seeds, size, price

- T 1,000,000; late = finished lives STARTING ≥ 500,000. Seeds **3201–3205**, H and Z on each. New to H, Z and
  every MouthEye run; as world seeds the closed eye race (J38) used them with other eyes.
- Price from the same cells flown at 300k: Z 17.2–17.8 dec/s on a normal host, 10.5–11.3 on a slow one;
  H 23–25 (three cells a kernel; here two). 1M ≈ 16 h a unit, 26.5 h slow → 3 segments, cap **4**;
  family ≈ 80 kernel-h (the order guessed 56). Free Kaggle CPU.
- New at this length: the replay saved at a cut is 9.6 GB (Z, 1194 wide) + 2.4 GB (H), ten times any carry flown.
  `h1m_carry_probe` (seed 975, no learner seed) cuts and resumes both cells once on Kaggle; the five rows enter
  `seat_queue.txt` only if it passes. A failed probe is a machine fault, not a reading.

## The bar

Per seed: H **eats** iff its late meals a life > **2 ×** its own seed's Z.
- **≥ 4 of 5 → "H is reliable at 1M". ≤ 3 → "H is a coin at 1M too".**
- A seed where either arm has no finished late life counts as NOT eating and is named.
- **VOID (world leak)** iff Z ≥ **20.18** late meals a life — the lowest `bins16` seed at 1M — on ≥ 2 of 5.
- Beside, deciding nothing: late meals per 1k decisions, every life prorated, unfinished included.
- A cell not whole: ruling 197's one relaunch, same seed; nothing is read until all ten are whole, on one pin.

## What each reading means

- Reliable → H is the holder E4's eye must beat, at 1M. · Coin → H stays a candidate only; no more H seeds.
- VOID → the blind twin finds food without sight; nothing is said about H.

## Settings that differ from e2c

T 300k → 1M; late from 150k → 500k; seeds; HY not run; two cells a kernel, not three.

## RESULT

**Read ONCE 2026-12-23 11:12Z by `h1m_read`, ten whole cells on one pin. RELIABLE at 1M: H eats on 4 of 5 (4 needed).** No seed was VOID-like
(Z ≥ 20.18 on 0 of 5). Record: `h_1m_result/read.jsonl`.

| seed | H late meals a life (lives) | Z, blind (lives) | × | eats | per 1k, beside |
|---|---|---|---|---|---|
| 3201 | 27.06 (65) | 11.01 (71) | 2.46 | yes | 3.55 / 1.58 |
| 3202 | 16.60 (75) | 8.04 (79) | 2.07 | yes, barely | 2.51 / 1.28 (1.96 ×) |
| 3203 | 21.17 (66) | 5.51 (98) | 3.84 | yes | 2.87 / 1.10 |
| 3204 | 24.00 (68) | 7.20 (81) | 3.33 | yes | 3.30 / 1.18 |
| 3205 | 17.04 (75) | 13.80 (70) | 1.23 | **no** | 2.58 / 1.94 |

**What it says:** the eye whose food names come only from his own mouth feeds this learner on 4 of 5 fresh seeds, given 1M decisions. H is the
holder E4's eye must beat, at 1M.

**What it does not say.** (1) The pass is exactly at the bar and one of the four is thin: s3202 is 2.07 × by the ruler and 1.96 × by the
count beside it. (2) "Slow, not stuck" is not shown: these are new seeds, not the flat 300k ones flown longer, and 3 of 5 against 4 of 5 is no
measured difference. (3) On s3205 the blind twin did well (13.80, inside the 4.47–14.85 of blind twins on file) and H was ordinary, so that miss
is the floor's as much as the eye's. (4) Nothing about credit (no yoked twin here) and nothing about any brain race.
