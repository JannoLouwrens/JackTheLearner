# Forge round 4 DRAFT — a base with room above it (ORDERS J64, ruling 243)

**STATUS: DRAFT 2026-12-22 (JACK). Not frozen; nothing has run. Rule file: `experiments/forge/rounds/r4/spec.json`
(passes `validate_spec`; planted rows name a climber). The sitting freezes it.**

## Which base (1)
`python -m experiments.forge.r4_base`, from records on file. A 1M run of B+K1 cut at T is the run of length T: K1's marks are
absolute and the replay never evicts. The script prints the seat holder and its floor only; no entrant was looked at to choose.

| base | length | seeds | B+K1 late sustained rate (sd) | floor twin |
|---|---|---|---|---|
| bins16, d 0.75 | 300k (r2 / r3) | 5 / 10 | 0.239 (0.14) / 0.287 (0.18) | 0.020 / 0.010 |
| bins16, d 0.75 | 400k | 10 | 0.348 (0.13) | 0.005 |
| **bins16, d 0.75** | **500k** | 10 | **0.449 (0.14)** | **0.004** |
| bins16, d 0.75 | 600k / 1M | 10 | 0.563 (0.12) / 0.809 (0.07) | 0.006 / 0.009 |
| bins16 + dark eye (stage 2) | 500k | 21 | 0.562 (0.22) | 0.094, one seed at 0.32 |
| eye H, d 0.75 | 300k | 3 | 0.157 (0.14) | 0.010 |

**Chosen: today's world at 500,000 decisions.** It is the middle of 0.2–0.6 with a floor near 0. 300k has room but 5 wipes and the
widest spread. The dark eye's blind floor already sustains lives on some seeds. H is under the band at 300k; its 1M cells (J65) are flying,
and it is the base to prefer for a later round if they put it in the band, because H is the eye he names himself. No record of scarcer food
with this learner was looked for beyond these four families.

What this base measures is **how fast he comes to eat reliably**, not how well he ends up: at 1M they all end near 0.8.

## Entrants (authors' settings beside ours are in the spec, per entrant)
| arm | change to B+K1 | the record | ready |
|---|---|---|---|
| P6 | temperature fixed at 0.1 | no off-world support (§5); ours: climbed r3 by +0.024 at the ceiling | yes |
| K1-R | 100k recent + 200k reservoir, not the whole life | CLEAR; ours held 2 of 3 at 1M; expected at or below the base | arm exists at 1M |
| EB | entropy boost on stall: constant temperature 0.02 while the last 100 decisions paid no better than the 100 before | Farrahi & Mahmood 2025 (2512.06252): recovers SAC without resets | **not built** |
| C5 | plain variation (yardstick) | none, by design | yes |
| B+K1 / lr-0 twin | the seat / the floor | r3 | yes |

EB's settings were read from the paper itself: period 100 (50 and 500 were comparable), 0.02 with LayerNorm good on all their main tasks,
the actor's value term scaled by its 5–95 % range, entropy by 1/|A|. Its failure case is a robot stuck where it stopped; ours is reborn at
death and already wiped every 50k, so the record gives no size for a gain. In the paper wipes alone did not fully recover the loss (Fig. 15).

## Rule, size, what it can show
- 10 fresh seeds 1471–1480 × 6 arms × 500k; late half = decisions 250k–500k. `climb()` unchanged; NOT JUDGED if B+K1 < 0.225.
- **What 10 seeds can tell apart:** with sd 0.137 two means differ by noise of 0.061 (1 SE, unpaired), so a true gap under ≈ 0.12
  is not told from none. `climb()` asks only for "strictly above", so an arm no better than the base can climb by luck. The paired
  gap with its 95 % interval is printed beside. **For the sitting:** whether a climb whose interval holds 0 buys anything.
- C5 can itself be listed as a climber by `climb()` (it was in the planted check); it is the yardstick, never a winner.

## Price (3)
| shape | cells | kernel-h (CPU, 0 GPU) |
|---|---|---|
| **all six arms, fresh seeds (as ordered)** | 60 = 20 units | **≈ 144 (124–163)**, line 170 |
| without EB | 50 | ≈ 120 |
| only K1-R and EB, on r3's seeds 1461–1470, the other four cut from r3's records at 500k | 20 | ≈ 48 |

From r3's sixteen 3-cell 1M units (12.4–16.3 kernel-h, mean 14.4), halved. K1-R's and EB's own speed is not timed. The third shape cannot
judge P6 fairly: P6 climbed on those very seeds. It also needs `climb()` fed rows from two rounds.

## Owed before a freeze
1. EB: the sbx subclass, then its known-answer row (their continuing Reacher, 1M, 10 runs: plain fails in most, the toggle recovers). If it
   does not reproduce, EB leaves the round.
2. `PILOT_R4_ARMS`, the launcher variant and carry checks for K1-R and EB; a timing cell for each; `r4_read` with planted test; the judge lock.
