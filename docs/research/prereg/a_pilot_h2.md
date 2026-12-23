# A-H2 — brain A on H, two more seeds at 300k (J60 part (c), proposed in `stage2_race_h.md`)

**STATUS: FROZEN 2026-12-22 (JACK, J62 / ruling 241 — the sitting's yes; rule R2 registered first). Frozen text + reader at `00b5686b`.** Differs from `a_pilot_h.md` in seeds and the R2 read alone.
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

## Rule (J62, ruling 241 — R2 decides; R1 printed beside)

Why two lines: the h pilot's per-life rule counts only lives that FINISHED inside 150k–300k. A creature
that eats lives long, and a life still running at 300k is dropped: 85 % of 4103's late-window meals were
never counted (`a_pilot_rate_probe`, 12-22). The h read stands as read ONCE; 4103 stays "does not eat" on
the record and is never re-read.

- **R2 (decides).** Late meals per 1,000 decisions in 150k–300k total decisions, over EVERY training
  life, each life's meals prorated to the decisions that fall in the window — unfinished lives included
  (a "cut" prefix a later segment recorded whole is dropped, as `read_lives` does). Code:
  `a_pilot_read.late_rate` (the probe's `rate`). A seed **eats late iff its rate ≥ 2 × the twin's rate**
  by the same code on the twin's once-read record (`a_pilot_h_s4103_lr0.json`):
  twin **0.094216** → **bar 0.18843** late meals per 1k decisions (the reader recomputes both and
  refuses if they differ from these printed numbers).
- **Verdict: "A eats on H at 300k" iff 4105 AND 4106 both eat late by R2** → INBOX first line; the next
  slot writes A's arm into `stage2_race_h.md` as a priced table only (the sitting chooses the length).
  One of two → "a coin on H at 300k": no A arm; the sitting weighs E4's eye for A. None → A is not raced
  on H at 300k. A new life lost, or with no decision in the window → "not answered", not re-bought.
- **R1 (printed beside, decides nothing)** — the draft's rule, unchanged: late meals a FINISHED life
  ≥ 2 × 1.3714 (= 2.743, exact), A eats iff ≥ 3 of 4 (4103–4106). With 4103 "does not eat" on the
  record, R1's 3-of-4 also needs both new seeds — no outcome is easier under R2 than under the draft.
- Description only, counting for nothing: 4103 / 4104 / twin by R2 = 0.388 / 0.505 / 0.094.

Printed beside, deciding nothing: each seed's R1 late meals a life and best 50k window, B on H
9.54 / 1.24 / 10.92, B blind 2.91 / 1.21 / 1.65.

## What it cannot show

Anything at 1M; A against B (different seeds, venues and twins); whether 4103 re-learns after losing it.

## Owed before the freeze

- the sitting's yes — given: ruling 241 (12-22 06:42, J62: "A, launch now", R2 registered first);
- R2 wired into `a_pilot_read --pilot h2` with a planted test (a long unfinished eating life counts) and
  mutants red (drop-unfinished; no proration) — committed before any h2 record exists;
- dry-print both jobs at the freeze pin;
- `kaggle quota` ≥ 4.5 before each life (`a_pilot_h.md`'s rule).

## RESULT — read ONCE by the waiter, 2026-12-22 14:54Z, pin `79bddb3e` (reader rc 0, both lives whole to 300,000)

**A eats on H at 300k (R2: 4105 AND 4106 both eat late).** A pilot: no verdict on brains, no ledger row.

| seed | R2: late meals per 1k decisions (bar 0.18843) | × the twin (0.094216) | R1: late meals a finished life (bar 2.743) |
|---|---|---|---|
| 4105 | **0.558** eats | 5.9 | 15.10 eats |
| 4106 | **0.470** eats | 5.0 | 3.42 eats |

- R1 (decides nothing) agrees: 3 of 4 seeds eat late (4103 stays "does not eat"; 4104, 4105, 4106 eat).
- Beside, deciding nothing: B on H, late meals a life, 9.54 / 1.24 / 10.92; B blind 2.91 / 1.21 / 1.65.
- One twin (4103, lr 0) serves every seed. Nothing here compares A with B, or says anything about 1M decisions.
- Raw read: `/data/jack-logs/brain_a/a_pilot_h2/read/`.

**Correction 12-23 (JACK, J69): the unit, not the read.** The rates above are 4 × too small: they divide by run-wide steps summed over A's four worlds, not by decisions lived. Per
1,000 decisions lived: 4105 **2.231**, 4106 **1.880**, 4103 1.552, 4104 2.021, twin 0.377, bar 0.754. R2 compares A with A by one code, so its answer stands.
