# Brain A on the unlabelled eye — pilot (J54 (2), ruling 210)

**STATUS: FROZEN 2026-12-14 (JACK, ORDERS J54 step 2 — ruling 127(c): the worker freezes its own pilot).**
A **pilot**: it decides no verdict, writes no ledger row and no KNOWN_ANSWERS row.
Its question, in one word: does A, as reproduced, eat late on the eye where B fell
(E2: B 0.69 / 0.57 / 1.30 late meals a life vs its eye-zeroed twin 5.84 / 9.55 / 12.20)?

Shape and bar are `a_pilot_s2.md`'s, unchanged. **Only the world differs.**

## Prior

DreamerV3 learns from raw vectors and pixels with ONE preset (symlog inputs, no per-task
tuning; Hafner 2023/2025); raw high-dimensional input is where it beats model-free learners
(MR.Q 2025 tables). Predicts A eats on the eye where B fell. Ours on `bins16` (s2): s4101
8.0 late meals a life vs lr-0 twin 1.26 (`a_pilot_s2.md` READ, one seed).

## Terms (from the order; nothing chosen by the worker except the eye, by J53's branch)

| term | value |
|---|---|
| learner | brain A as reproduced: `in_world(world="e2nb", preset="a2off")` — the s2 pilot's learner, byte-equal |
| world | **`e2nb`** = `pilot_b2.PILOT_E2NB_ARMS["E2NB-B"]`: E2-B (row128 eye, no dark eye) with J53's fixed paint `"namebits"`. Obs 1194 wide (s2 122, e2 298). Every other world setting is S2-B's (test `tests/test_in_world_e2.py`). |
| why namebits, not E2's `name` | J53 step 1: E2's eye reads food at chance (ridge 0.180 vs 0.160); `namebits` reads 0.308 (`e2_diagnosis.md`). The order's held branch: "probe at chance → hold step 3 until the eye is fixed"; this is the fixed eye. |
| seeds | **4103, 4104** (never race seeds; not 4101/4102, not timing 4201/4202) |
| twin | **lr-0 on 4103** (every optimiser's lr = 0; same decisions, same cost) |
| length N | **300,000 decisions**, cut at 8.2 h (a cut life still reads; unfinished lives never count) |
| venue | Kaggle T4, ONE session a life (`in_world kernel --pilot SEED [--lr0] --e2`), W50 only |
| reader | `a_pilot_read`'s rule: `in_world.read_lives` on the record's raw lives, window 150k–300k total decisions |

## Price (said before launch)

J54 step 1 timed `e2` (name paint, 298 wide): 13.20 / 13.13 dec/s a life paired, single cell
13.69–15.21. `namebits` is UNTIMED on GPU; box CPU smoke (400 decisions, 4 envs, seed 4299,
2026-12-14): e2 58.7 s vs e2nb 64.9 s wall = **1.11×** (includes start-up; an upper-ish bound on
the encoder's share). Priced: 300k / (13.69 / 1.11) ≈ **6.8 T4-h a life**, 3 lives ≈ **20 T4-h**
— under the order's 24 T4-h refusal line, inside the 8.2-h cut. W50 used 0.51 h before launch.
If the first life is cut at 8.2 h, it is read as cut, and 4104 is NOT launched (price wrong).

## Reads — printed, deciding nothing

1. Late meals a life per seed (lives starting ≥ 150k, ending ≤ 300k total decisions).
2. Beside it: E2-B (B on `name`) 0.69 / 0.57 / 1.30 and its eye-zeroed twin 5.84 / 9.55 / 12.20;
   A on `bins16` s4101 8.0; B+K1 @300k on `bins16` 13.5 (J32).
3. The twin's late meals a life.

## Branches (ruling 182's margin, as `a_pilot_s2.md`)

- "eats late" for a seed = late meals a life ≥ 2 × twin AND ≥ twin + 1.0.
- the twin eats like the learner → **VOID** (the world leaks reward), INBOX first line.
- A eats late on both seeds, twin does not → INBOX first line "A eats where B fell".
- A falls → with J53's three-arm read (e2b_why_blind): both brains fail on raw sight at 300k
  → the sitting orders the eye/curriculum question; written as the pilot's reading, not a verdict.
- one seed only (a session lost) → "one seed — not answered", as `a_pilot_s2.md`. Not re-bought.

## What this pilot cannot show

Late collapse (B's appears past 500k); "reliably" (two seeds). Not comparable to E2-B number for
number: E2-B ran on `name`, A runs on `namebits` — the eye fix moved between them. J53's arm NB
(B on `namebits`) is the like-for-like B number when it lands.
