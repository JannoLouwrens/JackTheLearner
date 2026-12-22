# A-H2 — brain A on H, two more seeds at 300k (J60 part (c), proposed in `stage2_race_h.md`)

**STATUS: DRAFT 2026-12-22 (JACK).** Not frozen, nothing launched: J60 says "the sitting rules" A-H2.
`stage2_race_h.md` §Branches: once accepted, a worker may freeze this file **only if it differs from
`a_pilot_h.md` (FROZEN `b21894de`) in seeds alone** — it does (below), so a "yes" can fly the same slot.
A **pilot**: no verdict, no ledger row, no KNOWN_ANSWERS row.

## Question

A ate late through H on one seed of two (4104 21.82, 4103 1.75 against twin 1.37; `a_pilot_h.md` RESULT).
Is that a coin, or is A at least as reliable on H as B (2 of 3)?

## Terms — `a_pilot_h.md`'s, byte for byte, except the seeds

| term | value |
|---|---|
| learner, world, length, cut, venue, preset | exactly `a_pilot_h.md` (e2h = E2CM-H, a2off, 300,000 decisions, cut 8.2 h, one Kaggle T4 session a life, `JACK_NO_FAILOVER=1`) |
| seeds | **4105, 4106** (new; never race seeds, never timing seeds) |
| twin | **none run.** The h twin (4103, lr 0) read once at **1.37** (exact 1.3714) and its VOID gate (< 2.84) already passed; it is the twin for all four seeds |
| reader | `a_pilot_read --pilot h2` (built `bbab9602`): `in_world.read_lives`, window 150k–300k, on the two new records; 4103 / 4104 / twin from the h pilot's once-read `read.json`, refused if that file is missing or no longer says 1.37 / 1.75 / 21.82 |

Code: `in_world.PILOTS["h2"]`, `kernel --pilot SEED --h2`. The h2 kernel body equals the h body with only
the name and seed moved (test `test_a_pilot_h2.py`); the h body hashes the same (`b283cf49…`, 9,703 B) at
the h freeze `b21894de` and at `bbab9602`. Code that moved under it since the freeze (in_world LifeLog /
read_lives / overrides, jack_env blackout) is opt-in (`JACK_UNBROKEN=1`, `extra=None`,
`eye_blackout=None`) and inert on this path; listed, not hidden.

## Price (said before launch)

`a_pilot_h.md`'s: 4.0 T4-h a life worst case (its three lives billed within that), **8.0 T4-h** for both.
Serial, one session a life. Kaggle's week (W51 key in `gpu_budget.json`) shows 18.62 h used at
12-22 06:30Z → ≈ 11.4 h left, expiring Sat 12-26 00:00Z: both lives fit with ≥ 0.5 h spare each.

## Rule (fixed now, from `stage2_race_h.md`)

- Each seed "eats late" by ruling 182 against the exact twin: late meals a life ≥ 2 × 1.3714 (= 2.743)
  AND ≥ 2.371 — so ≥ 2.743. (The draft's "2.74" is this bar rounded; the reader uses the exact value.)
- **A eats on H at 300k iff ≥ 3 of the 4 seeds (4103–4106) eat late** — B's 2-of-3 rate or better →
  INBOX first line; an A arm at 1M is worth pricing (the sitting).
- 2 of 4 → "A as reliable as a coin on H at 300k" — no arm.
- ≤ 1 of 4 → A is not raced on H at 300k.
- A new life lost or cut with no complete late life → "not answered", not re-bought.

Printed beside, deciding nothing: each seed's late window and best 50k window ("learned then lost", as
4103 did), B on H 9.54 / 1.24 / 10.92, B blind 2.91 / 1.21 / 1.65.

## What it cannot show

Anything at 1M; A against B (different seeds, venues and twins); whether 4103 re-learns after losing it.

## Owed before the freeze

- the sitting's yes (J60 part (c));
- dry-print both jobs at the freeze pin (done at `bbab9602`: `a_pilot_h2_s4105` / `_s4106`, est 4.0,
  checkout pinned to the full sha);
- `kaggle quota` ≥ 4.5 before each life (`a_pilot_h.md`'s rule).
