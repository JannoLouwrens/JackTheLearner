# Brain A on the mouth-named eye H — pilot (J58, ruling 229)

**STATUS: DRAFT 2026-12-16 (JACK, ORDERS J58 step 2). Not frozen: the timing cell prices it first
(step 3); the worker freezes it under 127(c) — only the eye moved from `a_pilot_e2.md`.**
A **pilot**: it decides no verdict, writes no ledger row and no KNOWN_ANSWERS row.
Its question, in one word: does A, as reproduced, eat late through the eye B eats through
(e2c: B on H 9.54 / 1.24 / 10.92 late meals a life vs its blind Z 2.91 / 1.21 / 1.65)?

Shape and bar are `a_pilot_e2.md`'s (FROZEN `f8515b7c`, read VOID), unchanged, except
**the eye** and **the VOID clause** (ruling 219 (c) binds every prereg not yet frozen).

## Prior

DreamerV3 learns from low-dimensional vectors with ONE preset (symlog inputs; Hafner 2023/2025)
and matches or beats model-free learners per decision on them (PUBLISHED_PRIORS §1, §5). H is a
256-wide vector whose numbers mean something he learned (e2c: a plain learner, B, eats through it
2 of 3 seeds at 300k; its random-name twin HY harms 3/3). Predicts A eats at least as early as B
on H. Ours: A on `bins16` s4101 8.0 late meals a life (twin 1.26); A on `namebits` VOID
(0.93 / 1.49, twin 1.42) — the raw eye, which B also did not eat through.

## Terms (from the order; nothing chosen by the worker except what is marked DRAFT)

| term | value |
|---|---|
| learner | brain A as reproduced: `in_world(world="e2h", preset="a2off")` — the e2 pilot's learner, byte-equal |
| world | **`e2h`** = `pilot_b2.PILOT_E2CM_ARMS["E2CM-H"]` built by B's own `pilot_world`: `e2nb` (E2-B on `namebits`) with `experiments/mouth_eye.MouthEye` on it — vision 1152 → 256, tables start EMPTY at birth and are carried across death within the life's session (the wrapper outlives sheeprl's episode resets). Every other world setting is `e2nb`'s (test `tests/test_in_world_e2.py::test_e2h_world_is_e2cm_h_exactly`, `4238c7f7`). |
| what A's eye is NOT | not the E3 teacher, not HY, not a B-side wrapper: the same class and arm B ran in e2c |
| seeds | **4103, 4104** (as `a_pilot_e2.md`; never race seeds, not timing seeds) |
| twin | **lr-0 on 4103** (every optimiser's lr = 0; H's tables still learn — they are the eye, not A) |
| length N | **300,000 decisions**, cut at 8.2 h (a cut life still reads; unfinished lives never count) |
| venue | Kaggle T4, ONE session a life, `JACK_NO_FAILOVER=1` (ruling 222). W50 only if `kaggle quota` left ≥ the life's priced worst case + 0.5 h, else W51's first hours (ruling 229) |
| reader | `a_pilot_read`'s rule: `in_world.read_lives` on the record's raw lives, window 150k–300k total decisions |

## Price (said before launch)

Timing cell: `in_world kernel --paired-timing --e2h` (two 20k-decision lives, one T4 session,
≤ 40 min), launched 12-16 09:24Z, kernel `jack-ladder-1797413088`, → `a_timing_e2h_paired.json`.
**Price: filled in from that cell before the freeze.** Reference: A on `e2nb` ran 3.77–3.85 T4-h a
300k life; H's eye is narrower (298 vs 1194 obs wide), so the record predicts ≤ that. If the cell
prices a life > 5 T4-h, still freeze; all lives on W51 (order's branch).

## Reads — printed, deciding nothing

1. Late meals a life per seed (lives starting ≥ 150k, ending ≤ 300k total decisions).
2. Beside it, not re-run: B on H (E2CM-H) 9.54 / 1.24 / 10.92; B blind (E2CM-Z) 2.91 / 1.21 / 1.65
   (s3101–3103, `STAGE2_PREDICTION.md` §12); A on `bins16` s4101 8.0; A on `namebits` VOID.
3. The twin's late meals a life.

## Branches (ruling 182's margin; VOID by ruling 219 (c))

- **VOID first, by itself (ruling 219 (c)):** VOID iff the twin's own late meals a life ≥
  **2.84** — DRAFT floor = 2 × the highest lr-0 A twin seen on this world family (1.42 on
  `namebits`; 1.26 on `bins16`). Evaluated BEFORE and independently of the learner's branch.
  A VOID read is "the world leaks reward", INBOX first line, and no learner branch is printed.
- Not VOID → per seed, "eats late" = late meals a life ≥ 2 × twin AND ≥ twin + 1.0.
- A eats late on both seeds → INBOX first line "A eats through H"; the sitting drafts
  `stage2_race_e2.md` on H.
- A eats on neither / one seed → "A below B's 2-of-3 on H at 300k (pilot)", no verdict; the
  sitting weighs 1M.
- one seed only (a session lost) → "one seed — not answered". Not re-bought.

## What this pilot cannot show

Late collapse (B's appears past 500k); "reliably" (two seeds); A vs B as a race (different seeds,
venues and twins — B's rows are beside it, not against it).

## Owed before the freeze

- the timing cell's price in §Price;
- `in_world.PILOTS["h"]` = `{"world": "e2h", "seeds": (4103, 4104), "twin": 4103}` + `kernel
  --pilot SEED [--lr0] --h`, a planted test that its body differs from the e2 pilot's only in
  name and world, and `a_pilot_read --pilot h` with the VOID-first floor in code (planted twin at
  2.84 → VOID; at 2.83 → learner branch);
- dry-print each of the three jobs at the pin.
