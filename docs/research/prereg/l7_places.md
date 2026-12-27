# Pre-registration — L7 again with a clean control: does he use a remembered PLACE he is told? (follows `l7_learnable.md`)

**STATUS: FROZEN 2026-12-26 (JACK; ruling 270 is the freeze).** No judged cell had run. Ruling 270 lets this one check fly; what follows it stays with a sitting (269).
**Stamping it launches it:** `scripts/t4_fly.sh l7r stamped 16 e4r` waits for a pushed main whose line above says FROZEN, flies the five kernels in a row and reads once.

Plan: part His brain, stage 2, step 4 (one learner must show the task learnable before any memory race). Serves M3.

## Why
L7 could not say "told pays": its scrambled arrow helped too (1.29 ×, line 1.2). Its own records now show how unlike the two arrows were (arrow lit, of 300,000 decisions):

| | at food in sight | at a remembered place |
|---|---|---|
| BT, true | 4,100–13,500 | 64,700–73,000 |
| BTx, scrambled | **22,200–146,500** | 53,100–88,900 |

The scrambled memory cannot tell which visible food is already eaten, so its arrow stood lit at food in sight up to half the time. The two arms differed in three things: the
place, when the arrow was lit, and whether it knew what was eaten. Taking the arrow off visible food (my own advice in INBOX) mends only one of them.

## Prior
- Published (PUBLISHED_PRIORS §37): navigators told place and heading reach the goal 95 % of the time, untold ones 10 % (another task, ≤ 60M steps).
- Ours (L7, all meals per 1k decisions, 150k–300k): true arrow 3.05, scrambled 1.77, none 1.38, blind 0.28; five seeds each.

## Arms (`pilot_b2.PILOT_L7R_ARMS`, `told_place.ToldPlace`); room, body, eye, needs and learner are L7's, byte for byte
| arm | what he gets |
|---|---|
| **B** `L7-B` | his senses (the flown arm, fresh seeds) |
| **R** `L7-R` | + L7's four numbers, lit ONLY when no food worth walking to is in sight: the true remembered place |
| **Rx** `L7-Rx` | the same table, lit at the same moments, each remembered place shown as one random legal spot with no food within 1.5 m, fixed while it is remembered |

R and Rx differ in the place alone; on one shared walk they are lit at the same looks (tested). Both still tell him "something is ripe and out of sight". No blind arm: L7 has read that he eats here by his eye.
Once they learn, the two lives walk differently, so their arrows are no longer lit equally often; the counts are printed.

**Changed 12-26, before the freeze.** The first build drew the false place from every legal spot. In the timing run one of the two twins' arrows then stood at a real food on
2,843 of its 9,474 lit looks (30 %): 3.9 % of legal spots lie within 1 m of one of the three foods, and a lie is kept as long as the place is remembered. The reader refuses a twin
above 20 %, so one such seed would have blocked the whole read. Now a false place is never at food; 5.5 % of the spots are left out. This makes the twin a little weaker than L7's
(whose remembered arrows were true on 0–7 % of looks), so it can only help "places pay"; "helps him" does not use the twin.

## Seeds, size, venue
Seeds **5221–5230** (no learner has lived them; grep 12-25), 300,000 decisions, 3 × 10 = 30 cells, two seeds' six in one kernel on one Kaggle T4 (variant `l7r`, 5 units, one after another).
Timed 12-26 at that full load on seeds 978 and 979, 20,000 decisions a cell: 34.4–38.2 decisions/s, so **≈ 12.6 T4-h** in all. Moved from Kaggle CPU (≈ 45 kernel-h by
estimate) before any judged cell, because W52 had ≈ 15 T4-h with no job. All 30 cells fly on this one venue; L7's own numbers came from the laptop, so the odds below assume the venue does not matter.

## Rule (read once, `experiments/l7r_read.py`; number as L7: all meals per 1k decisions lived in 150k–300k, every life prorated)
- **places pay** ⇔ the ten differences R − Rx, summed, beat 95 % of all 1,024 sign flips, AND R's sum ≥ 1.3 × Rx's.
- **helps him** ⇔ R − B passes the same sign-flip test AND R's sum ≥ 1.3 × B's. Without it R could win only because a false arrow hurts. The size was added by ruling 270 before
  any judged cell; it can only make a pass harder (the draft asked only that the gain not be chance; L7 asked 1.5 ×).
- **TOLD PAYS** ⇔ both.
- A cell is refused if its arrow is not its arm's: ≥ 90 % of R's places hold food, ≤ 20 % of Rx's, and none lit at food in sight.

**What it can show** (recomputed with ruling 270's line, 20,000 draws from L7's own means and spreads; `/data/jack-logs/j68/l7r/odds.py`):

| if the truth is | passes |
|---|---|
| R like L7's BT, Rx like BTx, B like B | 92 % |
| half that gain over B, Rx like B | 63 % |
| a true gain of 1.2 ×, Rx like B | 6 % |
| any arrow helps, a true place no more than a false one | 3 % |
| no gain at all | 1 % |

The added line costs nothing here (92 % with it and without it, 64 → 63 % in the second row): with seeds this uneven, a gain that is sure is nearly always above 1.3 × already.

L7's kind of line (1.5 × on 4 of 5 seeds) would, by the draft's reckoning, pass the first row 21 % of the time, on ten seeds (7 of 10) also 21 %. That is why the rule is new. The spreads come from five seeds an arm, so these odds are rough.
The rule speaks of his average: it can pass with some seeds losing, so the count of seeds is printed beside.

## Branches
- **TOLD PAYS** → a memory learner has something to win here; the sitting picks which (B-mem missed its water maze), page first.
- **Places pay, does not help him (or by less than 1.3 ×)** / **an arrow helps, a true one no more** / **nothing sure and of size** → no memory learner in this room at this length; INBOX.
- Whatever it says, it launches nothing (ruling 270).
- A cell errors → ruling 197's one relaunch.

## What it would not show
That he can remember a place, or know where he is. The arrow is the simulator's answer, never a part of him. V7 also stays NOT PASSED (its headroom clause).

## RESULT
**Read ONCE 2026-12-27 00:13Z, 30 of 30 cells whole. Places pay, but they do not help him by 1.3 ×: TOLD PAYS is NOT shown.** A true place feeds him better than a false one; it is not shown to feed him
enough better than no arrow at all.

| late meals per 1k | 5221 | 5222 | 5223 | 5224 | 5225 | 5226 | 5227 | 5228 | 5229 | 5230 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B, no arrow | 2.84 | 1.97 | 2.27 | 2.67 | 1.96 | 2.17 | 2.72 | 2.40 | 1.67 | 2.57 | 2.32 |
| **R**, true place | 2.66 | 2.74 | 3.65 | 3.20 | 2.86 | 2.15 | 3.47 | 2.33 | 2.26 | 2.09 | **2.74** |
| Rx, false place | 2.80 | 1.41 | 2.15 | 1.87 | 1.89 | 1.57 | 1.93 | 1.65 | 2.47 | 2.36 | 2.01 |

| pair | size (asked 1.3 ×) | p (asked ≤ .05) | seeds | holds |
|---|---|---|---|---|
| R over Rx: places pay | 1.36 × | .009 | 7 of 10 | **yes** |
| R over B: helps him | **1.18 ×** | .026 | 6 of 10 | **no, on size** |

- The gain over no arrow is probably real and small. The size line that stopped it is ruling 270's, added before any judged cell. No line is moved.
- The arrows were what their arms promised: every remembered place of R's held food; of Rx's, none on nine seeds and 1,375 of 110,969 looks on 5225; none lit at food in sight.
- Lives by staying alive, same cells: `stay_alive.md`. It says the same: better than the false place, not shown better than none.

**A look afterwards, deciding nothing.** The gap closed mostly because plain B did better, not because the told one did worse: B 1.38 in L7 → 2.32 here, the told arm 3.05 → 2.74. L7 had five seeds, three of them
with B at or under 1.11; here no B is under 1.67. Seeds, the venue (laptop then, Kaggle T4 now) or both; these records cannot say which. L7's arrow also stood at food in sight, this one never does.
In the first half (0–150k) R has 1.82 against B's 1.30, so a told place may mostly make him learn sooner. Nobody asked that before the read.
