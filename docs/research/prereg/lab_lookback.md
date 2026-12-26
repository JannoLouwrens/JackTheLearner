# LAB: finding himself by looking (`experiments/lab_lookback.py`; seat: Episodic retrieval / Body schema; no ledger row)

**STATUS: FROZEN 2026-12-25 (LAB). No cell on seeds 7521–7525 has run at the stamp.**

**What it tests.** In the V7 room (`food_sight_range=1.5`, J67's `V7F`; that room did NOT pass its own gate) the hand forager with a table (M) eats
because he is told where he stands. Here he is told nothing. A small network he taught himself says, for a look he kept earlier in this life,
where that place lies from him and how he was turned then. A cloud of poses, moved by his felt speeds and the swing of the room between two
looks, is kept by how well those answers agree. M's table and rules stand on that belief, unchanged.

**What is learned and what is by hand.** Learned: the look-to-look network (29,000 weights), from 162,000 decisions of plain R's wandering in other
worlds (seeds 7501–7509). Its lessons are his own steps summed over at most 200 decisions; no true place, heading, wall or room shape is used, and
the turn between the two looks is never labelled. By hand: the cloud, the reading of the turn between two running looks, the table and its rules.
A hand creature, no learner in the loop. It cannot pass a seat.

**Cells.** R, M, L, L-x, L-0 × seeds 7521–7525 × 40,000 decisions = 25, one Kaggle CPU kernel. L-x: L, but every remembered food lies at a false place. L-0: L
with no network, his steps alone carry the memory (a network trained on shuffled looks scatters the cloud, an unfairly weak twin: dropped before the stamp). M: told his place, the ceiling.

**Rule, on all meals per 1,000 decisions, read once.** ALIVE iff all three:
1. L ≥ 1.5 × R on ≥ 4 of 5 seeds;
2. L > L-x on ≥ 4 of 5 and L's sum ≥ 1.3 × L-x's sum (the PLACE is what pays);
3. L > L-0 on ≥ 4 of 5 and L's sum ≥ 1.3 × L-0's sum (what he LEARNED to see is what pays).

VOID if M < 1.5 × R on 2 or more seeds. 1 and 2 without 3: "his steps carry it, the network earned nothing". 1 without 2: "going somewhere pays, not
the place". Printed beside, deciding nothing: J67's clause (b), the two-food count, deaths, metres lost.

**Prior.** Kept looks joined by self-made pose labels: ViNG (arXiv 2012.09812), home vectors learned from noisy odometry (arXiv 2405.03827); titles and
summaries read, not the tables. J67's `Ml` (the room's square shape handed in): 2.0 × R, 5 of 5; its steps alone: no gain (`stage2_venue_walls.md`, `stage2_venue_own.md`).

**Seen before the stamp.** Dev seeds 7512 and 7513 only (10,000 decisions), and walks on file. Meals per 1k: R 1.9 / 1.8, M 3.4 / 6.7,
**L 2.3 / 5.2**, L-x – / 2.5. The shuffled network was crash-tested for 1,200 decisions, L-0 likewise. Four earlier builds died on the same two seeds: asking the network the way at
every look (2.9 / 3.5; false attractors, right way on 0.22–0.35 of looks), a cloud per remembered place (2.4 / –), and snapping to a known spot (1.4 / 2.1).
So the two dev numbers are the best of several tries and are expected to shrink.
Way back right to 45° on one held-out walk (6,000 decisions), by decisions ago 1–100 / 100–300 / 300–700 / 700–1500: 0.89 / 0.84 / 0.80 / 0.71; steps alone 0.68 / 0.52 / 0.30 / 0.14.
The turn between two looks, never labelled: within 22.5° on 0.83 of pairs at 1–2 m and 0.70 at 2–3.5 m (matching the two rings by hand: 0.72, 0.44).

## RESULT

**2026-12-26 16:36Z, read once: DEAD, "does not reach 1.5 x R".** Kernel `jack-cpu-1798297859`, pin `80da5f80`, 25 of 25 cells whole. All meals per 1k, seeds 7521–7525:

| arm | per seed | sum | starved in 200,000 decisions (all deaths) |
|---|---|---|---|
| R (no memory) | 2.25 2.42 2.38 2.48 2.42 | 11.95 | 2 (3) |
| M (told his place) | 5.68 5.25 6.38 7.02 5.68 | 30.00 | 0 (3) |
| **L (finds himself)** | 2.35 2.75 2.00 2.42 3.68 | 13.20 | 6 (6) |
| L-x (false place) | 2.17 1.80 2.25 2.10 2.42 | 10.75 | 7 (8) |
| L-0 (steps alone) | 1.70 2.15 2.08 1.90 1.68 | 9.50 | 10 (10) |

- Clause 1 misses: 1 seed of 5, four asked; the sum is 1.10 × R. Clause 2 misses: 4 of 5 seeds, but 1.23 × where 1.3 was asked. Clause 3 holds: 4 of 5, 1.39 ×.
- Not VOID: told his place he eats 2.5 × R, 5 of 5. The room pays a memory; this sense of place is not good enough to collect. The two-food count says the same.
- Looked at afterwards, deciding nothing: he is lost. His belief is off by 5.3–10.2 m (median by seed) and within 1 m of the truth on 0.3–6 % of decisions; steps alone,
  15–19 m. **The pilot had already shown it** (5.8 and 7.5 m, within 1 m on 5–6 %): its 5.2 meals on seed 7513 were luck, and that card should have stopped the flight.
- Clause 3 does not show a useful skill: L-0 eats LESS than R, so part of the gain is only that he walks to fewer wrong places. All three arms that walk back on a poor belief
  starve more often than R, who does not try (6, 7, 10 against 2; few events, no test was registered).
- Not shown: that a better net of this kind would fail. Any next build should first be asked on walks, with no meals: is he within about 1 m when he sets out for a kept food?
