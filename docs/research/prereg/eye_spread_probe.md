# eye_spread_probe — the relocated world's own spread, before the eye race is frozen (J38 OPEN 5 / OPEN 2)

**STATUS: FROZEN 2026-12-04 UTC (JACK) by ORDERS J38 / ruling 164 (Director answered
05:53: freeze unchanged, launch now). No term below was changed at the freeze; nothing
in this file moves after this commit — a change is a new pre-registration. Bounds
(ruling 164): 2 Kaggle CPU seats, ≤ 14 kernel-h, one relaunch a unit, ONE read with
all 6 cells home. No seed had been lived under it at the freeze. Was: DRAFT
2026-12-04 05:30 UTC. This is a PILOT: it decides no seat and no verdict. It prices
two terms of `eye_race.md` that "nobody has": the spread (n) and whether the holder
learns the relocated world at 500k at all.**

## Why (what the race's draft cannot know without it)
- `eye_race.md` sized n = 20 a main arm from J30/J32's spread (CV 0.31 at 3
  seeds, 0.10 at 20) — measured in the PARKED world, where after a meal the
  next food lay under him. Relocated, every meal needs a sighted approach from
  ≥ 1.55 m. The spread there is unmeasured (OPEN 5).
- The race's rule line 3 makes the holder the learnability cell: if it does
  not learn the relocated task, the 110–121 kernel-h row comes home NOT
  JUDGED. The record (§28) says a bins16 forager is not published at all and
  published foragers need 1–3e6 steps; OPEN 2 asks 500k vs 1M. Nothing
  measured answers it.
- The race draft's own probe option (the 5 shared seeds read for spread) is a
  peek on judged seeds. This probe uses seeds the race never runs.

## Cells (identical arms and world to `eye_race.md`; only the seeds differ)
- `H-bins16` (the race's holder: `pilot_b2.PILOT_ER_ARMS["H-bins16"]`, J30's
  B + K1 learner on `paint="kind"`, `relocate_after_meal=True`) on seeds
  **3291, 3292, 3293, 3294, 3295**.
- `F-blind` (the race's floor) on **3291**: printed beside, deciding nothing
  alone (one seed).
- T = 500,000 decisions (`pilot_b2.ER_T`), late window ≥ 250,000; every term
  in `eye_race.md` "Everything else" unchanged; mujoco 3.17.0.
- Seeds 3291–3295 lie outside the race's 3201–3220 and outside the timing
  smoke 3299, so no race seed is lived before the freeze.
- Launch: `j24_launch --variant spread` (ersp_pack → 2 Kaggle CPU units of
  3 cells), raw under `/data/jack-logs/j38/spread/chains/`, cells by
  `--variant spread export` → `cells/er_<arm>_s<seed>.json` (the race's cell
  contract, `j24_chain.er_cell`).

## What is printed (one read, all 6 cells home; a cell not complete is printed as LOST, never filled)
1. Per seed: `late_rate` (meals / 1,000 decisions over decisions ≥ 250,000),
   meals, relocations vs `meal_steps_alive`.
2. Holder mean, SD, CV over the 5 seeds, with the CV's chi-square 90 %
   interval (4 df: SD × [0.65, 2.37]) — 5 seeds cannot pin a CV (LESSONS_CORE
   5); the interval is what the sitting sizes n from, upper end first.
3. n for the race from §8's formula, 15.7 (σ/d)², at OPEN 6's 25 % gap, from
   the CV point AND its upper bound.
4. Learnability read, in the race's own line-3 words but on these seeds:
   holder > F-blind's single value on how many of 5; holder mean vs 2 × F.

## What each outcome sends to the sitting (pre-registered here, before any byte)
- Holder > 2 × F on ≥ 4 of 5 seeds → the race at 500k is runnable as drafted;
  n = max(20, §8's n at the CV upper bound, capped by the half/full price
  table) — the sitting writes it into OPEN 5.
- Holder > 2 × F on ≤ 3 of 5 → the race at 500k would most likely be NOT
  JUDGED by its own line 3: the sitting takes OPEN 2's 1M (≈ 230–250 kernel-h
  full) or the half row at 1M, or returns the race. No race kernel-hour is
  spent at 500k.
- Any relocations ≠ `meal_steps_alive` → the world option is broken: fix
  before any race freeze (the race would VOID by line 1).
- A unit lost (Kaggle error, cut) → relaunch it once from its last whole
  carry; lost again = written LOST, the read uses what is home and says so.

## Ours beside the record
No published number exists for this cell (§26, §28). J30 (parked world, 3
seeds) 32.03 / 17.74 / 32.45 late meals a life; J32 (parked, 20 seeds)
33.20 ± 3.29. These are a different world and are printed beside, not
compared.

## Price
6 cells = 2 Kaggle CPU sessions ≈ 6.0–6.7 h wall each (J30's timing, 3 cells
a kernel at 500k), ≈ 12–14 kernel-h of free CPU; zero GPU hours.
