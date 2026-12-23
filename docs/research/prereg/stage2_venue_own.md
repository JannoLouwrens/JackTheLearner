# Pre-registration — can the memory that pays be kept on his OWN senses? (ORDERS J63, ruling 255 point 5)

**STATUS: FROZEN 2026-12-22 19:09Z (JACK worker, ruling 256). No gate cell of any arm below had run at the stamp.** The reading was
written (`0c0a59a8`) before any meal was counted; the smoke seeds 4498 and 4499 are not gate seeds and are not pooled in. An instrument: hand foragers, no
learner. It cannot fail or pass the venue. It decides one thing: does he need a felt turn before a memory race is run in it?

## Why

M, the hand memory of the venue gate, is TOLD his place and heading. No learner is: his body sense holds two root speeds
(forward, left) and no turn (`w0.py:303`). PUBLISHED_PRIORS §36 (E2) predicts most of M's gain is lost without a sense of turning.
The published balance sense is gravity 3 + gyro 3 (PUBLISHED_PRIORS §18: quadruped 2306.17101, biped 2608.29487).

## Arms (`experiments/stage2_venue_own.py`; M's own table, not one line of it edited)

The table is handed a BELIEVED pose in place of the true one. Belief starts at zero at each birth.

| arm | place | heading | does he have it? |
|---|---|---|---|
| Mo | felt speed, added up | none: he believes he faces as at birth | **yes, today** |
| Mg | as Mo | gravity 3 + gyro 3, one reading a look (0.2 s): tilt from gravity, turn about the vertical added up | no |
| Mt | as Mo | how far he turned since the last look, without error: the ceiling of any inner ear | no |
| Mo-x, Mg-x, Mt-x | as its arm | as its arm | every remembered place replaced by a random one |

Meals are felt (energy rises), not told: the same looks as the world's own counter, on every look checked. How long a food takes
to grow back is still told, as to M. No noise is put on any sense, so every arm is a best case for that sense.

## Drift, measured before the reading (seeds 4498 and 4499, 4,000 looks each, told M steering; no meals counted)

| | 0–10 s | 50–100 s | over 300 s | heading off, median |
|---|---|---|---|---|
| Mo | 3.1 / 9.3 m | 11 / 28 m | 102 / 72 m | 87 / 95° |
| Mg | 1.5 / 0.8 m | 6.3 / 3.9 m | 10 / 10 m | 42 / 107° |
| Mt | 0.3 / 0.1 m | 0.7 / 0.6 m | 1.7 / 0.6 m | 0° |

M calls two looks within 1 m one place, and food is seen at 2.5 m. The body topples within a few looks of birth and lives on its
side (`body_probe.py` knew), rolling at up to 4 rad/s; five gyro readings a second miss much of that. So the turns are what is
lost, not the speeds.

## Smoke (sizing, after the reading was committed; seeds 4498 / 4499, not gate seeds; claims nothing, moves nothing)

Floor meals per 1k decisions, V6 at 2.5 m, 10,000 decisions a cell, the box. P, R, M, M-x, W are the V6 smoke's own cells.

| | R | M told | M-x | Mo | Mg | Mt |
|---|---|---|---|---|---|---|
| 4498 | 1.4 | 4.4 | 0.7 | 1.4 | 2.2 | 3.9 |
| 4499 | 2.3 | 4.5 | 1.8 | 1.6 | 3.3 | 3.5 |
| pooled | 1.85 | 4.45 | 1.25 | 1.50 | 2.75 | 3.70 |

Pooled over R: Mo 0.8, Mg 1.5, Mt 2.0. The prediction below was written before these cells; Mg did better than it says. The
own arms' scrambled twins were not flown. Mg sits on the bar, so five seeds may well read 2 or 3 by luck: say so at the read.

## Cells

The candidate world, if the V6 gate names one; seeds **4511–4515**, 40,000 decisions a cell, in ONE job and on ONE machine with the
venue's repeat, whose R and M are the comparison. 6 arms × 5 seeds = 30 cells beside its 25: ≈ 1.4 h more on the laptop with two
workers, at about 330 s a cell. No candidate → nothing flies.

## Reading (once, after the venue's repeat has been read; `experiments/stage2_venue_repeat.py read own`)

"X remembers" is the gate's clause (b), unmoved: X ≥ 1.5 × R on ≥ 4 of 5 seeds AND X-x < 1.2 × R on ≥ 4 of 5. The first line that
holds is the answer:

0. M (told) does not remember on these seeds → NOT ANSWERED.
1. Mo remembers → today's senses are enough; no new sense before a memory race.
2. Mg remembers → he needs the balance sense (gravity 3 + gyro 3) first. It would be a new sense of his body, default off.
3. Mt remembers → the published sense is not enough by adding up alone: he must feel his turns better, or fix his place by sight.
4. None → adding up felt speed is not enough even with his turns known.

**What the read may be said to be about (ruling 256, points 2–4; they move no bar, seed, arm or control):**

- If the candidate is V6s he sees food at 1.5 m, not 2.5 m. The smoke, the drift table's comparison and the prediction below were
  for 2.5 m, so they then predict nothing. The reading does not change.
- If the repeat FAILS the venue, this read is still taken once, because line 0 asks only whether told memory pays on these seeds. It
  then describes that room only: no sense and no landmark arm is built on it before a sitting rules.
- Mg sat on the bar in the smoke. Its five seed ratios to R are printed whichever line holds, and 2 or 3 of 5 is written "did not
  reach the bar, close to it", not as proof that the balance sense is useless. No seed is added to settle it.

If the 23:00Z deadline is missed, the repeat flies alone and these cells wait for a sitting; they are never flown later against its R
and M.

Beside it, deciding nothing: each arm's mean, metres lost (median, 90th percentile), share of looks within 1 m, heading off.

**Prediction:** 3. Mo and Mg eat like their own scrambled twins; Mt keeps most of M's gain.

## What it would NOT show

- That a learner fails without the sense. These arms only add up; a learner also SEES walls and furniture and may fix his place by
  them, as animals do. A "no" here says the easy way is closed, not every way.
- That a learner succeeds with it: B-mem trains on 26 s windows against a 50 s regrowth (§36).

## Branches

1 → the learner check needs no new sense; neither thing below is built. · 2 or 3, with the repeat passed → INBOX: M with landmarks
from his own eye, and its scrambled twin, is built first, because it adds nothing to his body; the sense is drafted beside it as a
`jack_env` option (default off). Neither flies without its own reading written first. · 4 → INBOX, a sitting rules. · 0 → say so.

## J67 — the flight ruling 259 orders (12-23)

**J67 STATUS: FROZEN 2026-12-23 (JACK, ORDERS J67; the ruling is the sitting's). No cell on seeds 4511–4515 had run at the stamp.** V6's gate
named no candidate, so the cells above never flew. They fly now in the room the race would use, by `experiments/j67_own.py`:

- **Room:** 18 m, anchored food, d 0.75, food seen at 1.5 m only, walls and water at 8 m (`food_sight_range=1.5`). R, M and M-x of seed 4501 lived the
  same lives in it as in `sight_range` 1.5; the smoke and the drift table above are for 2.5 m and predict nothing here.
- **Cells:** R, M, Mo, Mg, Mt and all four scrambled twins × seeds 4511–4515 × 40,000 decisions = **45**. The order lists 40, without M-x; line 0 cannot be
  read without it, so its five cells are added. No bar moves.
- **Ruler:** the reading above, unmoved, on **all meals** per 1k decisions. The two-food count is judged beside it and decides nothing.
- **One text edit (ruling 259):** line 3 says "a sense read five times a second is not enough by adding up alone; one that reports the whole turn is, if it
  makes no error".
- **Branches (J67):** line 1 → no new sense. Line 2, 3 or 4 → build Ml, M placed by the walls he sees, with its scrambled twin, its reading first, fresh
  seeds 4531–4535; no body sense is drafted. Line 0 → say so. It cannot pass or fail the room, whose own gate is `stage2_venue_v7.md`.
- **V7's page is not stamped in this commit** (the order asked for one commit): its new clauses need code and tests. It is to be stamped before this read is
  opened, so that this read cannot shape it.
- Prediction, unchanged: line 3.

## RESULT (read ONCE by the waiter 12-23 07:42Z, opened 08:2xZ after V7's gate page was stamped and pushed `df4754dc`; pin `14cb4fdb`, laptop, 45 of 45 cells)

**Line 3: a sense read five times a second is not enough by adding up alone; one that reports the whole turn is, if it makes no error.** The prediction held.

| all meals per 1k | mean | ratio to R, seeds 4511–4515 | seeds ≥ 1.5 R | its scrambled twin < 1.2 R | remembers |
|---|---|---|---|---|---|
| R | 2.33 | | | | |
| M (told) | 5.78 | 2.07 2.32 1.93 3.82 2.54 | 5 | 4 | yes |
| Mt (perfect turns) | 4.99 | 1.71 2.16 1.60 3.46 2.03 | 5 | 4 | yes |
| Mg (balance sense) | 2.30 | 0.85 1.11 0.89 1.14 0.99 | **0** | 5 | no |
| Mo (today's senses) | 1.29 | 0.76 0.34 0.49 0.63 0.56 | 0 | 5 | no |

- Mg is not a near miss here: no seed reached the bar, the best is 1.14. It eats more than its own scrambled twin (2.30 / 1.51), but no more than R.
- Mo eats HALF of what R eats: trusting a wrong map costs him food. He is 18–39 m off (median) in an 18 m room.
- Mt is 1.4–5.6 m off, within 1 m on only 4–21 % of looks, and still keeps 86 % of told M's meals. Why was not measured.
- **By the two-food count, beside it and deciding nothing, the answer would be line 4:** Mt pays on 4 of 5 but its scrambled twin is under 1.2 R on only 3
  (1.35 and 1.20). All meals was named the ruler before the flight. So Mt's yes is less sure than Mg's and Mo's no, which both counts give.
- **Branch taken (ruling 259):** Ml, M placed by the walls he sees, and its scrambled twin; reading first; seeds 4531–4535 with R and M. No body sense is drafted.
- Raw cells and read: `stage2_venue_own_result/`.
