# Pre-registration — the venue gate with a control for staying put (ORDERS J67 (2); drafted under J63)

**STATUS: FROZEN 2026-12-23 (JACK worker, by ruling 259, with the edits it orders). Nothing has flown on its seeds.** An instrument: hand foragers measure a WORLD.
Stamped after J67 (1) came home (07:42Z) and before anyone in this lane opened its read; this page depends on nothing in it: ruling 259 flies the gate whatever (1) says.
No learner runs, no brain is named.

## Why again

`stage2_venue_v6.md` RESULT: the bigger room with anchored food is the first world where a memory of true places pays on every seed, and no
world passed. Three faults of the GATE came out of the read, each named here before new seeds:

1. **The ruler left out food.** At d = 0.75 the room has three floor foods; meals were counted from two.
2. **The scrambled control was a coin.** A harmless one fails "< 1.2 R on ≥ 4 of 5" in 21–37 % of gates. More seeds do not help a vote:
   at ten seeds, ≥ 8, a harmless one still fails 22–46 %.
3. **No forager simply stayed where he ate**, though food grows back there.

## The gate

- World **V7** = the food-only short-sight room (`j67_own.ROOM`): 18 m, anchored food, FOOD seen at 1.5 m, walls and water at 8 m, d = 0.75,
  `bins16`, body, needs and motor as the race. These foragers read only the food bins, so they live the same lives as in V6s (section 3 below). **V0**, today's world,
  is the control: it must FAIL. `stage2_venue_sitter.md` read PLACES NEEDED at five seeds, so the world stands as it is.
- Foragers P (told), R (reactive), M (remembers places), M-x (its places scrambled), W (blind), all unedited, and **S** (R, but stays where he ate).
- Ten fresh paired seeds **4521–4530**, 40,000 decisions: 2 worlds × 6 × 10 = 120 cells, on ONE machine. J67 (1)'s 45 cells took 53 min
  on the laptop with two workers, so ≈ 2.5 h, longer when tradelab works. 0 GPU.
- Rulers: meals per 1k decisions, counted **both** ways: two foods (V6's ruler) and all meals. **A clause holds only if it holds by both.**

| clause | bar | read on | moved from V6? |
|---|---|---|---|
| (a) headroom | P ≥ 3 R | ≥ 8 of 10 seeds | no (4 of 5) |
| (b) memory pays | M ≥ 1.5 R | ≥ 8 of 10 | no |
| (b) staying does not | M ≥ 1.5 S | ≥ 8 of 10 | **new, stricter** |
| (b) true places beat wrong ones | M ≥ 1.5 M-x | ≥ 8 of 10 | **new, stricter** (ruling 259) |
| (b) wrong memories do not | M-x < 1.2 R | the ten seeds' summed meals | same bar; sum in place of a vote |
| (c) alive | R ≥ 2 W | ≥ 8 of 10 | no |

Printed beside, deciding nothing: on how many seeds M-x < 1.2 R (the old vote), and each world by each ruler alone.

**The one change that could make a pass easier, said plainly:** the sum (a harmless control passes 99–100 %, one worth 1.4 R is caught ≥ 98 %, one worth just 1.1 R passes 86–94 %;
`stage2_venue_v6_result/control_size.py`). That is why the seeds are new and none of the 65 old cells is pooled in.

Runner, reader: `experiments/stage2_venue_v7.py` (refuses while this is a DRAFT; whole cells kept, a cut run goes on; one read).
`tests/test_venue_v7.py`: each of the six clauses fails the gate alone, also when only one ruler shows the fault; V0 passing breaks it; a missing or short cell refuses.

## Branches

- **V7 passes** → INBOX first line. V7 is the venue candidate for the learner check, which a sitting freezes: B+K1, B-mem (its discount ruled
  first), blind twin, B with a clock, B-mem with its memory wiped each decision (`FIELD_WATCH.md` N1). `stage2_venue_own.md`'s question (his own
  senses lose him within a minute) is still open and comes before any seed of B-mem. ·
- **V0 passes** → the gate is broken. · **V7 fails** → which clause, on which seeds; no other sight or size by a worker.

## What a pass would NOT show

That he can learn there; that he can know where he is; that planning pays: it was measured and hardly does (a told planner eats 1.10 × P in this room,
`stage2_venue_planner.md` RESULT).

## For the sitting (text asked for by the Director, 12-23 00:53; no bar, seed or arm above is touched)

**1. What each result of a race here would mean.** By the reads this room is for ONE question: *who learns to find food and come back to it, in the fewest
decisions?* It is not for "does imagining pay": told foragers gain nothing by looking past the next meal. A remembers by his build, B does not, so
A against B alone mixes memory with everything else that differs; **B-mem must fly beside them, and every arm needs its own blind twin.**

| late meals, seeds as the race rules | may be said | may not be said |
|---|---|---|
| A > B, A ≈ B-mem | memory pays here; A has no edge of his own | that a world model or imagining helped |
| A > B-mem | A learns this room sooner | that he *plans*: predicting the next look may be the whole gain (R2D2 0.48 → 0.92 with that loss alone, PRIORS §36). B-mem + that loss is the rival to fly next |
| B-mem > A | at this length a memory on a plain learner is enough; B-mem is the cheaper build | that A is worse where thinking ahead pays, or at more decisions |
| A ≈ B ≈ B-mem, all above their blind twins | nobody learned to use memory here at this length. First suspect: he cannot tell where he is | that memory does not pay (M shows it does, for one who is told) |
| any arm ≈ its blind twin | that arm did not use its eye; its row says nothing of memory | "through his eye" |

**2. Prices, to choose from** (≈ 335 CPU-s a cell, the 65 held cells' mean; laptop, two workers, longer when tradelab works; 0 GPU).

| choice | cells | hours | what it buys |
|---|---|---|---|
| the gate as drafted | 120 | ≈ 5.6 | is the room right for a forager who is TOLD where he is |
| his own senses FIRST, all of `stage2_venue_own.md` in V7's room, with R and M | 40 | ≈ 1.9 | can he know the way back at all: today's senses, a balance sense, perfect turns, each with a scrambled twin |
| the same, only today's senses and perfect turns | 30 | ≈ 1.4 | the two ends: does he need a new sense, and would even a perfect one do |
| every clause under BOTH rulers (two foods, all meals) | 0 more | 0 | both come from the same cells; the pass must hold under each |
| the scrambled vote printed beside the sum | 0 more | 0 | the old clause stays visible, deciding nothing |

- Own senses would fly on seeds 4511–4515 (never flown), so no gate seed is seen early. That page is frozen to fly beside a *candidate's repeat*, so
  flying it first is a new ruling, not a worker's step. Its smoke was at 2.5 m sight; this room is 1.5 m.
- **My recommendation: the 40 first, both rulers, the vote printed.** If neither today's senses nor a balance sense brings him back, no learner can win by memory
  here, and the 120 cells would certify a room nobody can use yet. On V6s's held cells the two-ruler rule changes little: summed
  scrambled / plain is 1.11 by two foods and 1.03 by all meals, both under 1.2 (seen cells, so this counts for nothing).

**3. Two facts for the ruling on PRIORS §37 (JACK, 12-23 04:50; nothing above is touched).**

- **Short sight for food only is built, and it does not need the gate afresh.** `JackEnv(food_sight_range=...)`, default off (`tests/test_food_sight.py`):
  a ray passes through food farther than the limit and reports what is behind; walls, furniture and water keep 8 m. Every hand
  forager here, told or on his own senses, reads only the 16 food bins, and those are the same numbers in both rooms. So their lives are the
  same lives: R, M, M-x, S, Mg over 1,200 decisions, and again with noise in every non-food look; and three held
  V6s cells of seed 4501 flown again whole on the laptop (40,000 decisions each: R 1.975, M 7.75, M-x 2.525 meals per 1k), life for life the same. RESEARCH expected R to wander better with the walls in sight; he never looks
  at them. The 120 cells would therefore certify BOTH rooms, and the held V6s cells already describe the food-only one. What changes is what a
  LEARNER can see: in the food-only room he can tell where he is. My advice: name the food-only room as the venue. The exception is a forager that
  fixes his place by the walls (not built): his cells must be flown in the room they are about.
- **`Mt` already IS the inner ear that reports the whole turn since the last look, without error.** Three numbers a look (the turn vector in his own frame),
  added up from birth, give `Mt`'s heading exactly: largest gap 0.00° over 1,200 looks on each of seeds 4498 and 4499, turns of up to 1 rad a look. So
  "add the summed arm" needs no new cells: line 3 of `stage2_venue_own.md`'s reading, "the published sense is not enough by adding up alone",
  should read "a sense read five times a second is not enough; one that reports the whole turn is, if it makes no error". Only an arm WITH error (noise,
  a steady bias) would be new.

## RESULT

**Read ONCE 2026-12-23 11:38Z by the laptop waiter, 120 of 120 cells whole (pin `df4754dc`). V7 DOES NOT PASS, on one clause: (a) headroom.
The control V0 fails, as it must.** Records: `stage2_venue_v7_result/`. L7 did not start (its waiter read "GATE NO").

| V7, meals per 1k, mean of 10 | P | R | M | M-x | W | S | (a) P ≥ 3R | M ≥ 1.5R | M ≥ 1.5S | M ≥ 1.5 M-x | sum M-x / R | R ≥ 2W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two foods | 5.57 | 1.67 | 3.92 | 1.64 | 0.52 | 1.63 | **7/10** | 8/10 | 9/10 | 9/10 | 0.98 | 10/10 |
| all meals | 8.18 | 2.26 | 5.72 | 2.39 | 0.72 | 2.21 | **7/10** | 10/10 | 10/10 | 9/10 | 1.06 | 10/10 |

**Which seeds:** the same three by both counts, 4521, 4527, 4530: P / R = 2.99, 2.80, 2.58 (two foods), 2.90, 2.99, 2.95 (all). Eight were needed.
As registered: no other sight or size is tried by a worker, and no seed is added.

**Described after the read; decides nothing.**
- Every clause about MEMORY holds by both counts: true places pay 2.3 × (two foods) and 2.5 × (all) over none; scrambled places and staying put pay nothing.
- The clause that missed is about the best possible eater, not about memory. Over the ten seeds P eats 3.3 × R (two foods) and 3.6 × (all).
- The vote is not sharp there. With the seed-to-seed spread seen here (sd of log ratio 0.21 / 0.20), a room whose true ratio IS 3.3 passes
  "≥ 8 of 10" in ≈ 37 % of gates, one at 3.6 in ≈ 73 %, one at 4.0 in ≈ 95 %; one at exactly 3.0 in ≈ 5 %. So the miss says "headroom is near 3, not well
  above it"; it does not say the room is without headroom. That is no pass, and no reason for one: the bar stood before the seeds flew.
