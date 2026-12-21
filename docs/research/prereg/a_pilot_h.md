# Brain A on the mouth-named eye H — pilot (J58, ruling 229)

**STATUS: FROZEN 2026-12-16 (JACK, ORDERS J58 step 4 — ruling 127(c): the worker freezes its own pilot;
only the eye moved from `a_pilot_e2.md`, plus the VOID floor ruling 219 (c) requires and the price).**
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
**Price (home 12-16 ~09:55Z, billed 0.43 h):** H paired **13.36 / 13.16 dec/s** a life (s4201 / s4202,
20k each, rc 0, wall 1496 / 1520 s) against e2's paired 13.20 / 13.13 — the same rate (H/e2 = 1.007).
A single-life session on `e2nb` ran 21.7–22.1 dec/s (wall 3.77–3.85 h) and was BILLED 3.85 / 3.91 /
3.95 h for its three lives. So an H life ≈ 3.9 T4-h; **worst case priced 4.0 T4-h** (the slowest billed
e2nb life × e2/H paired 13.165 / 13.16, rounded up), 3 lives ≈ 12 T4-h. Under the 5-h branch line.
The launcher declares 4.0 (`in_world.PILOT_EST_H["h"]`). If a life is cut at 8.2 h, it is read as cut
and the price was wrong: the next life is NOT launched until a sitting re-prices it.
**Venue by the order's rule:** `kaggle quota` 12-16 10:10Z = 4.77 h left of W50 ≥ 4.0 + 0.5 → s4103
on W50 now; the twin (4103 lr 0) and 4104 serially from W51's first hour (Sat 12-19 00:00Z), each
only if quota left ≥ 4.5.

## Reads — printed, deciding nothing

1. Late meals a life per seed (lives starting ≥ 150k, ending ≤ 300k total decisions).
2. Beside it, not re-run: B on H (E2CM-H) 9.54 / 1.24 / 10.92; B blind (E2CM-Z) 2.91 / 1.21 / 1.65
   (s3101–3103, `STAGE2_PREDICTION.md` §12); A on `bins16` s4101 8.0; A on `namebits` VOID.
3. The twin's late meals a life.

## Branches (ruling 182's margin; VOID by ruling 219 (c))

- **VOID first, by itself (ruling 219 (c)):** VOID iff the twin's own late meals a life ≥
  **2.84** — floor (fixed at the freeze) = 2 × the highest lr-0 A twin seen on this world family (1.42 on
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

## Owed before the freeze — all discharged 12-16 (timing home; `14f1eca4` code + planted tests, 31 reader tests PASS; jobs dry-printed at the pin, see ORDERS J58)

- the timing cell's price in §Price;
- `in_world.PILOTS["h"]` = `{"world": "e2h", "seeds": (4103, 4104), "twin": 4103}` + `kernel
  --pilot SEED [--lr0] --h`, a planted test that its body differs from the e2 pilot's only in
  name and world, and `a_pilot_read --pilot h` with the VOID-first floor in code (planted twin at
  2.84 → VOID; at 2.83 → learner branch);
- dry-print each of the three jobs at the pin.

## RESULT — read ONCE 2026-12-21 07:08Z (JACK, J58; `a_pilot_read --pilot h` → `/data/jack-logs/brain_a/a_pilot_h/read/read.json`)

All three lives home whole: rc 0, 300,000 decisions, not cut (23.6 / 23.7 / 24.2 dec/s on T4).

| life | late meals a life (150k–300k) | late lives | label (ruling 182) |
|---|---|---|---|
| twin 4103 (lr 0) | **1.37** | 35 of 80 | VOID gate: 1.37 < floor 2.84 → **not VOID** |
| A 4103 | **1.75** | 20 of 60 | does not eat late (needs ≥ 2.74) |
| A 4104 | **21.82** | 11 of 54 | **eats late** (15.9 × twin) |

Beside (not re-run): B on H 9.54 / 1.24 / 10.92; B blind 2.91 / 1.21 / 1.65; A on bins16 8.0; A on namebits VOID.

**Branch: "A below B's 2-of-3 on H at 300k (pilot)" — no verdict; the sitting weighs 1M.** One of two seeds
eats, and that one eats twice B's best seed on H.

Looked at AFTER the read (descriptive, decides nothing): meals a life per 50k of total decisions —
A 4103: 2.2 · 3.4 · **9.1** · 1.2 · 2.5; A 4104: 1.4 · 3.9 · 7.0 · **29.7** · 13.0 · 10.0; twin: 2.8 · 0.9 · 2.3
· 2.8 · 0.7 · 0.9. Both learner seeds climbed above the twin by 100–150k; 4103 then FELL back to the
twin's level in the late window. 4103 is a learned-then-lost seed, not a never-learned one — the same
shape as B's late collapse (§"What this pilot cannot show"), seen here earlier. Every late death on all
three lives is energy (starvation).
