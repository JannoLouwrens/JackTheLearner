# Pre-registration — the V7 room asked in LIVES: does remembering places keep a creature alive there? (ORDERS J70, rulings 277 and 280)

**STATUS: FROZEN 2026-12-26 (JACK worker; ruling 277 is the freeze, once the odds below reached 80 %). Nothing has flown on its seeds.**
An instrument: hand foragers measure a WORLD. No learner runs, no brain is named.
Plan: part His world, stage 2, step 4. Serves M3 and M2; philosophy 1, 3, 4.

## Prior
- Published (PUBLISHED_PRIORS §36–38): told where food is, a forager beats a naive one 3.7–6 ×, one with eyes only ≈ 1.3–1.4 ×. A race about memory needs a task
  that a told player wins and a simple one does not. Paid per meal, an agent ate most and lived shortest (§38): meals and life can part.
- Ours, V7's ten old seeds (`stage2_venue_v7_result/`), 400,000 decisions an arm, counted after that read:

| starved | R plain | M remembers | M-x places scrambled | S stays put | W blind |
|---|---|---|---|---|---|
| V7 | 11 | **0** | 9 | 5 | 67 |
| today's room | 0 | 3 | 0 | 0 | 36 |

## Why again
V7 missed its gate in MEALS on one clause, about the best possible eater (headroom on 7 seeds of 10, 8 needed). **That miss stands and is printed beside whatever this says.**
The card asks who stays alive. The ruler was changed AFTER the miss and after the table above was seen, so the old cells count for nothing here: only fresh seeds and a stricter control may answer.

## The gate
- **Room V7** (`j67_own.ROOM`: 18 m, anchored food, food seen at 1.5 m): R, M, M-x, S, W. **Room V0** (today's): R, M. Foragers and runner are V7's own, unedited.
- Twenty seeds **4541–4560**, never lived by any forager; 40,000 decisions a cell; 7 × 20 = 140 cells, one Kaggle CPU kernel (≈ 4 h).
- Number: starvations per 100k decisions over the whole cell. A life cut by the end of the cell has not starved.
- "Keeps him alive better" is `stay_alive`'s frozen rule: exact sign flips of the paired differences p ≤ .05 AND sum ≤ 0.67 ×.

| line | holds when |
|---|---|
| 1 memory over none | M keeps him alive better than R |
| 2 true places over wrong ones | M better than M-x |
| 3 memory over staying | M better than S |
| 4 the room lets him live | R's sum ≤ 0.5 × W's |

**PASS ⇔ all four. Control: line 1 must FAIL in V0; if it holds there, the gate is broken and says nothing.**

**Births inside the stairs or the ramp (ruling 280).** `born_free` stays off in every cell, both rooms, so about 2–4 births in a hundred lie > 2 cm inside, as in the cells the odds
come from and in the learners' pages for this room. The four lines count **every** starvation. Printed per arm, deciding nothing: births inside, > 1 mm (the option's own test) and > 2 cm, and
the starvations of those lives; also deaths of any other cause, and meals by both counts.

## Odds, made before the stamp (`... stage2_venue_lives odds`, 4,000 draws; whole seeds redrawn from the ten old ones)

| if the truth is | line 1 | 2 | 3 | 4 | **all four** | all four at 80,000 |
|---|---|---|---|---|---|---|
| as the old seeds (M never starves) | 1.00 | 1.00 | .995 | 1.00 | **.995** | 1.00 |
| M starves 1 time in ten seeds | 1.00 | .99 | .79 | 1.00 | .79 | .98 |
| M starves 2 | .99 | .93 | .47 | 1.00 | .47 | .79 |
| M starves 3, as in today's room | .95 | .79 | .25 | 1.00 | .24 | .42 |
| memory worth nothing: M lives as R | .03 | .004 | 0 | 1.00 | **0** | 0 |
| M lives as M-x | .15 | .03 | 0 | 1.00 | 0 | 0 |
| M lives as S | .81 | .44 | .02 | 1.00 | .02 | .02 |

Asked: ≥ .80 if the truth is as there, ≤ .05 if memory is worth nothing. Both hold at 40,000, so 40,000 it is, by the order's rule.
**The weak spot, said before the seeds fly:** a zero in ten seeds need not be a true zero. If M really starves two or three times in ten seeds, line 3 will probably miss although memory helps. A miss on
line 3 alone then means "not shown to beat staying put", not "staying put is as good".
The control breaks by luck in 0 % of gates if V0 is as it was, 1.3 % if R and M starve alike there; it would break 62 % of the time if V0 were truly a memory room, which is its work.

**Said before the read:** PASS, about three in four. If it misses, line 3.

## Branches
- **PASS** → V7 is the venue for the memory question, judged in lives; J68 and J69 say what follows.
- **MISS** → which line. No memory learner and no A life in V7; no new room by a worker; no seed is added.
- **BROKEN** → INBOX.

## What a pass would NOT show
That a learner can learn there, that he can know where he is (these foragers are told), or that V7 passed in meals.

Runner, reader: `experiments/stage2_venue_lives.py`; seat and one read: `scripts/lives_wait.sh`. Tests: `tests/test_venue_lives.py` (each line misses alone; V0 breaks it; a cell that is missing,
short or unmeasured refuses; the door opens once; watching a birth changes no life), `scripts/test_lives_wait.sh`.

## RESULT
**Read ONCE 2026-12-27 00:16Z, 140 of 140 cells. PASS: all four lines hold in V7, and the control fails in V0, as it must.** In V7 a creature that is told and remembers places stays alive better
than one that does not, one that remembers wrong places, and one that stays put.

| starvations in 800,000 decisions (20 seeds) | R plain | M remembers | M-x scrambled | S stays put | W blind |
|---|---|---|---|---|---|
| **V7** | 22 | **3** | 20 | 19 | 127 |
| per 100k | 2.75 | 0.38 | 2.50 | 2.38 | 15.88 |
| today's room V0 | 0 | 1 | | | |

| line | ratio | p | seeds lower / higher | holds |
|---|---|---|---|---|
| 1 M over R | 0.14 × | .0001 | 14 / 0 | yes |
| 2 M over M-x | 0.15 × | .0005 | 11 / 0 | yes |
| 3 M over S | 0.16 × | .002 | 9 / 0 | yes |
| 4 R's sum against W's | 0.17 × | | | yes |
| control: M over R in V0 | none starve but one M | 1.0 | 0 / 1 | **fails, as asked** |

- M did starve 3 times in 20 seeds, so the old seeds' zero was not a true zero, as feared; the lines held all the same. PASS was the prediction.
- Beside, deciding nothing. All meals per 1k in V7: M 5.77, M-x 2.41, R 2.20, S 2.10, W 0.77; in V0: M 5.34, R 4.54. Deaths of another cause in V7: 3, 4, 3, 4, 2 (R, M, M-x, S, W).
  Births > 2 cm inside the stairs: 4 of W's 149, of which 3 starved, and none in V7's other arms; 1 each in V0, neither starved.
- **V7 still did not pass in meals** (12-23, headroom on 7 seeds of 10, 8 needed). That stands.
- These are hand foragers who are TOLD where they are. Whether a learner uses a told place there is `l7_places.md`, read the same night: not shown.

**Added 2026-12-27 by the Director (ruling 291; decides nothing).** The V0 control could not have held: the plain forager starved 0 times there on ten old and twenty new seeds, so remembering had nothing to beat. The controls that did the work are the scrambled memory (20) and staying put (19).
