# Pre-registration — the venue gate again, in a bigger room (ORDERS J63, V6)

**STATUS: FROZEN 2026-12-22 16:56Z (JACK worker, ruling 255). No cell of the gate had run at the stamp. The smoke below used seeds 4498 and 4499,
which are not gate seeds.** An instrument: hand foragers measure a WORLD. No learner runs, no brain is named.

## Why this world

The first gate (`stage2_venue.md`) passed nothing. PUBLISHED_PRIORS §36: blind finding time goes with the room's area, so a bigger
room lowers W without touching P's share; and memory is paid for only where food stays where it was. Two new `jack_env` options,
default today's world (`tests/test_venue_v6.py`):

- `arena_size` 9.0: a room 18 m a side, against 12. The furniture keeps its places; births and foods use the whole floor.
- `anchor_food`: he cannot shove it. In 1,500 decisions of the told planner, anchored food strayed 0.011 m at most, loose food 13.4 m.

## Smoke (sizing; read before this draft; claims nothing)

Floor meals per 1k decisions, sight 2.5 m, difficulty 0.75. 10,000 decisions a cell, W 20,000.

| | P told | R reactive | M memory | M-x scrambled | W blind |
|---|---|---|---|---|---|
| seed 4498 | 5.9 | 1.4 | 4.4 | 0.7 | 0.6 |
| seed 4499 | 4.7 | 2.3 | 4.5 | 1.8 | 0.5 |
| pooled | 5.30 | 1.85 | 4.45 | 1.25 | 0.55 |

- §36's kill (P / W < 7) did not fire: **9.6**. The first gate's worlds gave 4.1–7.8.
- (b) and (c) hold on both seeds: M / R 2.4 pooled (was 0.9–1.2), M-x below R, R / W 3.4.
- **(a) is the clause at risk at 2.5 m:** P / R 2.86 pooled, 4.2 and 2.0 by seed. Three times R (5.55) is above what P reached.
- Which of the two changes did it is not known: room and anchor were never flown apart.
- Sight 2.0 m, R only, same seeds: 1.9 and 1.7, no lower than at 2.5 m (1.8 against 1.85). So a small cut in sight does not
  settle (a). 1.5 m has not been flown in this room; §36's toy puts R about a third lower there, inside the open window
  (2 W = 1.10 to P / 3 = 1.77). The toy is a guess, not a measurement.
- Cost of the smoke: 20 CPU-min on the box, in four short jobs; 5 over the 15 the orders allow a job without a name.

## The gate (bars unmoved from `stage2_venue.md`)

- Worlds: **V6** (sight 2.5 m) and **V6s** (sight 1.5 m), otherwise identical. **V0** today's world, the control: it must FAIL.
- Foragers P, R, M, M-x, W as built, unedited. Fresh paired seeds **4501–4505**, 40,000 decisions a cell. P and W never look, so
  they fly once for both sights: 8 cells a seed + V0's 5 = **65 cells**, all on ONE machine: the owner's laptop
  (`scripts/laptop_w0cpu.sh PIN gate 2`; ≈ 2 h by one 2,000-decision timing, longer when tradelab works; every venue test passes
  there), else one free Kaggle CPU kernel, ≈ 3.4 h (J65 holds all five seats until about midnight). The machines do not give the
  same lives (seed 4498, P, 2,000 decisions: 6.5 on the laptop, 7.0 on the box), so cells are never mixed.
- Runner and reader: `experiments/stage2_venue_v6.py` (`job --pin`, `submit --pin`, `read`), the first gate's once-only door. Planted
  tests: each clause fails alone, V0 passing breaks the gate, 3 of 5 fails, a missing or short cell refuses; five mutants caught.
- Per world, each on ≥ 4 of 5 seeds: (a) P ≥ 3 R · (b) M ≥ 1.5 R and M-x < 1.2 R · (c) R ≥ 2 W.
- Read once, when all 65 are whole. No smoke seed is pooled in.
- Two sights are two tries, so a pass names a CANDIDATE venue. If both pass it is V6 (2.5 m); if one passes, that one.
- **The repeat.** P, R, M, M-x, W in the candidate on fresh seeds 4511–4515, 40,000 decisions, same bars, same reader, read once,
  25 cells. The worker launches it without asking. No learner is seeded in the world unless the repeat passes too; if it fails,
  both tables go to INBOX and a sitting rules.
- If the laptop is offline for more than 6 hours before the job is whole, all 65 fly on Kaggle CPU; partial cells are never read or mixed.

## What a pass would NOT show

- **That he can learn there.** M is told his place and heading; he feels neither (§36). So the learner check after a pass needs M on
  his own senses first, then B, B-mem and the blind twin, with a clock-only twin beside B-mem.
- That brain A's planning pays: P only walks to the nearest food.

## Branches

A world passes → INBOX first line; the repeat flies; then the learner check, frozen by a sitting. ·
V0 passes → the gate is broken. · None passes → print which clause failed where, beside P's share of
the food cap, and stop: no third sight, room size or regrowth. A miss on (a) alone is reported as that, never as "nearly".
