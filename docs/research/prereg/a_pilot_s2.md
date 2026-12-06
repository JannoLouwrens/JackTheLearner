# Brain A's first lives in his world — pilot (J37 (2), ruling 173)

**STATUS: FROZEN 2026-12-05 (JACK, ORDERS J37 — "this order is the freeze").**
A **pilot**: it decides no verdict, writes no ledger row and no KNOWN_ANSWERS row.
It answers stage 2's OPEN S2 ("A's half has no pilot") in one word: does A, as
reproduced, eat late in his world at all?

## Prior

DreamerV3 at the authors' current preset: cartpole_swingup 645 @120K, 811 @200K
(5 seeds). Ours REPRODUCES at A2-off (851.8 @200K in 752.6–870.2, `a2_official.md`).
PLAN stage 2: "B eats reliably after 100–200K decisions, A close behind on a simple
body." No published A number in a foraging world at our size.

## Terms (from the order; nothing here chosen by the worker except N by its rule)

| term | value |
|---|---|
| learner | brain A as reproduced: `in_world(world="s2", preset="a2off")` (sheeprl DreamerV3, replay ratio 1.0, 4 envs) |
| world | `s2` (B's stage-2 race world, obs equal to `s2_world`, life uncapped) |
| seeds | **4101, 4102** (never race seeds) |
| twin | **lr-0 on 4101** (every optimiser's lr = 0; same decisions, same cost) |
| length N | **300,000 decisions** — the largest multiple of 50k ≤ 300k that fits ONE 8.5-h session at the measured price: 13.69–15.21 dec/s (J37 timing cell, `jack-ladder-1796466596`) + 266 s overhead → 415k–461k fit; 300k ≈ 5.6–6.2 T4-h |
| venue | Kaggle T4, one session a life, W49 only, never after Fri 12-11 12:00Z |
| seating | after J41's row has pushed or been ruled out; two at a time; one detached waiter that reads PUSHES (`.try.log` / `gpu_submissions.jsonl` receipt) |

## Reads — printed, deciding nothing

1. Late-half meals a life per seed: lives that start ≥ 150k and end ≤ 300k decisions,
   meals counted by the world's own meal counter.
2. Beside it, J32's B (B+K1, sighted, bins16) cut at the same 300k by the same rule:
   **13.5 late meals a life, late sustained 0.352 (0.097–0.778), 20 runs**
   (`experiments/forge/r2_ruler.py`, metric ff3b46358c5b).
3. The twin's late meals a life.

**Owed before launch (build, not a term):** the run record today keeps
(step, return, env) per episode — no meal count. The pilot kernel must record
meals per life from the world; a reader with a planted test reads them.

## Branches (the order's, verbatim in meaning)

- the twin eats like the learner → **VOID** (the world leaks reward), INBOX first line.
- A eats late on both seeds → S2 answered "A learns here".
- A does not → written as the pilot's reading, NOT a verdict on A; curves to INBOX.
- a session lost (refused, quota, crash) → not re-bought.

## What this pilot cannot show

Late collapse: plain B's collapse appears only past 500k (STAGE2_PREDICTION §6), so a
300k life cannot say whether A keeps eating. Nor can two seeds say "A eats reliably".

## READ — 2026-12-06 22:30Z (JACK, J37; `a_pilot_read` once → `/data/jack-logs/brain_a/a_pilot/read/read.json`)

| life | late meals a life | late lives | steps |
|---|---|---|---|
| s4101 (A2-off) | **8.0** | 16 of 59 | 300,000, whole |
| twin s4101 lr 0 | 1.26 | 34 of 77 | 300,000, whole |
| s4102 | LOST — NOT SEATED | — | — |
| beside: B+K1 @300k (J32) | 13.5 | 20 runs | — |

- **Branch (ruling 182): one seed — S2 not answered (ruling 177); s4101 eats late**
  (8.0 ≥ 2 × 1.26 and ≥ 1.26 + 1.0). Not VOID: the twin does not eat like the learner.
- s4102 NOT SEATED: twin home 22:19Z, meter 5.13 h ≥ ruling 183's 4.5 h, but
  `gpu.submit` refused the push (needs 6.5 h, its own estimate) — a non-capacity
  refusal, lane stopped; W49 ends after Fri 12-11 12:00Z, so it cannot be seated in time.
  Read with `--accept-lost s4102` (a session lost is not re-bought).
- Charges: s4101 3.62 T4-h, twin 3.49 T4-h (12,552 s; ≈ 16.3 h of it queued, not charged).
- A at 300k eats 8.0 late meals a life, below B+K1's 13.5 at the same cut — one seed,
  a reading, not a verdict. Gate 4 (stamp A's arm) is the sitting's call.
