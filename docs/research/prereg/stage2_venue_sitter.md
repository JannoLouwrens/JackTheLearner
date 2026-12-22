# Does he need to remember a PLACE in the V6 room, or only to stay where he ate? (ORDERS J63, after the V6 read)

**Written 2026-12-22 20:25Z (JACK worker), before any cell of S had run on any seed.** An added control on a gate that has been read. It can
take a meaning away from the V6 table; it cannot pass a venue, re-read the gate or move a bar. No learner, no new world.

**Why.** In V6 food cannot be shoved and grows back where it was, d × 66.9 s = 251 decisions after a meal. A forager that eats and then
stands still is fed again with no memory of any place: at most 4.0 floor meals per 1k from one food, against M's 4.2 in the gate.
The gate had no such forager. M-x scrambles *where* and cannot show this. Same worry, from the record: `FIELD_WATCH.md` N1 (arXiv 2610.33816:
an LSTM scores 95.0 %, a memoryless net told the time 91.7 %).

**S** (`experiments/stage2_venue_sitter.py`): R, plus a timer since his last meal. Food in sight → R, action for action. None in sight and
fed under 1.5 regrowths ago → he pushes nothing. Built from the meal count and the regrowth time alone (M is told both).

**Cells.** S in V6 and V6s on the gate's own seeds 4501–4505, 40,000 decisions, on the gate's own machine (the laptop), so R and M are the
gate's held cells: 10 cells, ≈ 25–50 min, 0 GPU.

**Reading, once, when all ten are whole** (clause (b)'s own ratio and count, 1.5 × on ≥ 4 of 5 seeds):

| S ≥ 1.5 R | M ≥ 1.5 S | line |
|---|---|---|
| yes | no | **NO PLACE NEEDED**: "memory pays" in this room can be had by staying put. Not a memory venue as built, whatever is ruled on (a) and M-x |
| no | yes | **PLACES NEEDED**: the control is beaten; the V6 table keeps its meaning |
| yes | yes | **both**: staying pays, places pay more |
| no | no | **NOT SETTLED** at five seeds |

**Added 2026-12-22 20:29Z, the job flying, no cell home or seen: two rulers.** The gate counts meals from two foods (obj0, obj1). At d = 0.75 a third
(obj2) is floor food as well, counted in `all_per_1k` of every cell. S may settle on that one and score 0 while fed. So the table is read twice:
by the gate's ruler (can clause (b) be met without a place?) and by all meals (is HE fed as well by staying?). Both lines are reported;
**if they differ, the all-meals line is the one that speaks about the room**, the other about the ruler.

**Prediction (written before the lines above; it overlooked the third food):** NO PLACE NEEDED at both sights, S ≈ 3.3 per 1k. What would make it wrong: he topples and rolls, so "pushing nothing" may
carry him off the food, or hunger may make one food too few.

**Not shown either way:** what a learner would do; whether two foods far apart, or food that returns elsewhere, would need places.
