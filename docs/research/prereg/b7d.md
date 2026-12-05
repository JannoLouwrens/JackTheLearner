# Row B-7d — the memory arm at the shape the record recommends re-earns B-7's band

**FROZEN 2026-12-05 07:38 UTC (JACK, ORDERS J42; ruling 174 — "this order is the freeze").**
Written and stamped in the same slot, before any seed of this shape has trained.

## Why
B-7c (LSTM, ratio 1.0, chunk 64 / burn-in 32) REPRODUCES −175.32 but trains memory
over ≤ 31 steps, while the race's dark spells are D 32 / 64. The record (PRIORS §6:
R2I — a 64-step window gives zero past 64; Memoroids — truncation hurts even at
window = memory length, burn-in does not fix it) predicts that arm cannot learn to
hold D 64. The candidate shape for B-mem must earn the same published row first.

## Arm `B7d` — the ONLY changes from B-7c
| setting | Ni 2022 / B-7 | B-7c | **B-7d** | source |
|---|---|---|---|---|
| recurrent core | LSTM | LSTM | **GRU** | POPGym (GRU preferred) |
| updates per env step | 1.0 | 1.0 | **0.25** | Ni et al. 2023 App. C.4 (memory tasks) |
| replay window / burn-in | whole 200-step episode | 64 / 32 | **128 / 32** (gradient over 96 > D 64) | ruling 174 |
| seeds | 0–3 | 0–3 | **100, 101, 102, 103** (B-7c's + 100) | ruling 174 |
Everything else = B-7c = B-7, unchanged: `experiments/brain_b_mem.py`, core lr as
B-7c's, Pendulum-V, **51,000 env steps**, eval 20 deterministic episodes every
1,000 env steps.
Command (one seed): `python -m experiments.brain_b_mem run --seed S --core gru --ratio 0.25 --chunk 128,32 --threads 1 --out /data/jack-logs/b7d/b7d_sS.json`

## Rule (B-7's, unwidened)
- **Score a seed** = mean eval return over env steps [40,000, 50,000] (11 points).
  **Score the arm** = mean of the 4 seed scores.
- **REPRODUCES** iff arm score in **−190.9 … −154.5**. Otherwise **MISS** — written.
  **No extension, no fifth seed, no replacement seed.** A seed not completed → VOID.
- **Twin (must fail), UNCHANGED:** B-7's memoryless `B7flat` (−1490.23), re-used as
  B-7c re-used it, on the condition `brain_b.py` has no diff since `4caae6c3` at read
  time; VOID if the twin's score is ≥ −190.9.

## Branches (ORDERS J42)
- REPRODUCES → B-mem's proposed stage-2 shape = B-7d; 21 lives priced in kernel-h in
  `stage2_freeze_sheet.md` (S4/S17).
- MISS → written as a miss; B-mem stays B-7c's shape; the freeze sheet carries the
  record's prediction "no hold at D 64" beside it.
- est > 8 core-h after the first seed → finish that seed, write the rate, stop; INBOX.

## Apparatus OPEN 1 (must close before the read, not before the run)
`experiments/b7_read.py` refuses any file without chunk [64, 32]; the read needs a
`--b7d` mode reading `b7d_s<seed>.json` (refusing anything not gru / 0.25 / [128, 32]
or not seeds 100–103), same judgement code, planted tests. Built before scoring;
it may not see a seed file first.

## Run
Box, detached, nice 19, ONE box job: seeds run in order 100 → 103 in one script,
results under `/data/jack-logs/b7d/`. Scored ONCE → `KNOWN_ANSWERS.md` (row B-7d),
S4/S17 in `stage2_a_vs_b.md`.

## READ 12-05 16:40 UTC (JACK) — REPRODUCES
`b7_read --b7d --pin a7be7d46` ONCE: arm −171.69 (s100 −165.03 · s101 −190.70 · s102 −161.44 · s103 −169.61) in −190.9…−154.5; twin −1490.23 fails → REPRODUCES. 9.89 core-h total (budget branch missed at 10:10Z, waived by ruling 179, cap 11). Branch: B-mem's proposed stage-2 shape = GRU / 0.25 / chunk 128,32. Row in `KNOWN_ANSWERS.md` § B-7d.
