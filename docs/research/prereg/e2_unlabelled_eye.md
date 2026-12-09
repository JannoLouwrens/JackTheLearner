# Pre-registration — E2: brain B on an eye NOT handed kinds (ORDERS J49, ruling 199) — FROZEN

**STATUS: FROZEN 2026-12-09 15:30 UTC (JACK worker, ruling 206; rulings 127(c), 135).
Frozen as drafted, eye row128 + `paint="name"`, deviation 1b accepted. Timing
priced 14:39 (below). No seed 3101–3103 of either arm had run when this line
was written. Was: DRAFT 2026-12-09 13:35 UTC.**

## The question

S2-B ate 33.11 late meals a life on seeds 3001–3010 (10/10 over θ_late 15.77),
above the hand forager's 29.4 on the same eye. That eye is `bins16` on the kind
paint: per bearing, "how close is the nearest FOOD", already computed. Does a
plain learner still eat in the same world when the eye does NOT hand him kinds —
when he must learn for himself which look feeds him and where it is?

## What the record and our rows already say

- Published (`docs/OUTSIDER.md` @ `e08f48c3` §3 E2; PUBLISHED_PRIORS §28): 0 of
  12 published foragers were given a per-object code that is re-dealt each
  episode; every one gets a CLASS or an appearance that is the same in every
  episode. Where look→meaning is re-drawn per episode, only agents with memory
  have learned it.
- Ours: ruling 111 / `experiments/j24_class_probe.py` (23 worlds): today's
  `paint="geom"` texture is `((gid·0.37) % 0.8) + 0.1` — a hash of the geom's
  ID, which moves with the world's geom count (36–41). Foods carry 4 different
  value-sets in 23 worlds; in 23/23 worlds a value that is food elsewhere is a
  non-food geom here.

## Why NOT `paint="geom"` (the outsider's named eye)

Ruling 199 lifts the per-geom stop for E2 **only if the draft shows the paint is
the same in every world**. It is not (above, 23/23). A learner that failed on
it would fail for the reason ruling 111 already diagnosed (a world that is
re-painted every life), not because labels were missing — the probe could not
tell "perception is the open problem" from "the paint lies". So the stop stays.

## The eye (CHOSEN, built): `eye="row128"`, `eye_frame="body"`, `paint="name"`

Per ray: `[distance / 8 m, texture]`, 128 body-frame azimuths, 256 wide — the
geom paint's shape exactly. The only change: texture is keyed on the geom's
NAME, not its id: `tex = 0.1 + 0.8 · (crc32(name) mod 10⁶) / 10⁶` (unnamed geoms:
their id's value as today). The noise panel keeps its noise, draw for draw.

- **World-stable:** `obj0` and `obj1` (`jack_env.FLOOR_FOODS`, the race world's
  floor foods) look the same in every world; so do `wall0..3`, `pool_water`,
  the ramp and each stair.
- **Not kind-coded:** one number per ray, no channel per kind, no bins; food
  is three arbitrary values among ~35, as near some obstacle's as chance makes
  them. Nothing says which look feeds him; he must learn that, and learn
  where it is from 128 raw rays — what `bins16` did for him.
- Default `paint="geom"` stays byte-equal. Proof test to write:
  `test_jack_env_paint.py` — (a) `obj0`'s texture equal across ≥ 5 worlds of
  different geom count; (b) geom paint unchanged byte for byte; (c) control
  that must fail: the same check on `paint="geom"` finds `obj0` moving.
- Pre-check (READ 12-09, the test's printout, 8 worlds, ngeom 36–41): the
  pilot world's floor foods are obj0, obj1 and the dial's obj2. Name paint:
  obj0 0.7840, obj1 0.1501, obj2 0.1137 in EVERY world; nearest non-food look
  a ray can hit is 0.0212 / 0.0351 / 0.0715 away (none within 0.01). Geom
  paint, same worlds: obj0 moves 0.43 / 0.49 / 0.80 / 0.86 (the control fails
  as it must). Three foods, three different looks: no shared "food" value.

## Arms, seeds, size

- **E2-B**: S2-B exactly as raced (K1, ruling 185's settings, `ent_coef="auto"`,
  `terminal_obs="dying"`, world `s2`, VecNormalize clip 10), eye above.
- **E2-F-blind** (twin, MUST be the floor): F-blind on the same eye, same seeds.
- Seeds **3101–3103**, fresh, 1,000,000 decisions each. One seed + its twin a
  unit; 3 units, `max_segments` 4, through `j24_launch` as a new variant.
- Obs width changes (bins16 80 → row128 256): **a timing cell < 1 kernel-h
  first** (rulings 86, 99); a cap-cut cell gets ruling 197's one relaunch.

## Timing (priced 12-09 14:39, before any seed)

Timing kernel `jannolouwrens/jack-cpu-1796826274` at pin `248a263e`, one unit's
shape (E2-B + E2-F-blind, timing seed 971, 20k decisions each, 2 cells in
parallel, nproc 4): **26.04 / 26.00 decisions/s** (setup 21 s; 891 s kernel;
receipt `/data/jack-logs/e2/timing_kernel.json`). S2-B's own timing on bins16
(3 cells a kernel) was 17.82–19.20. So 1M a cell ≈ 38.5k s ≈ 10.7 h wall a
unit, plus carry overhead — about 2 of the 4 sessions `max_segments` allows;
the cap leaves ~2 sessions' slack for a slowdown late in the life (the
buffer grows). 3 units ≈ 32 kernel-h of Kaggle CPU (CPU sessions are not on
the 30 GPU-h meter).

## The bar (written before any seed)

Per run: late meals a life (lives starting ≥ 500k), S1's window.
- **"falls"**: E2-B ≤ 2 × its own blind twin's late meals a life on ≥ 2 of 3 seeds.
- **"eats"**: E2-B > 2 × its blind twin on ≥ 2 of 3 seeds.
- A run with no late life is refused by name (S21); its seed counts as neither.
- 1 of 3 each way after refusals → "neither clear"; no extension without a sitting.
- **Also printed (ruling 206; moves no bar):** the read prints E2-B's late meals
  a life per seed and mean beside θ_late 15.77 and S2-B's 33.11 (bins16/kind), and
  says "no dark eye" (deviation 1b). The sitting, not the worker, acts on "eats".

## What each branch does (ruling 199, J49)

- falls → perception is the open problem: INBOX first line; A's bins16 arm
  stays unstamped and the next sitting orders the race drafted on this eye.
- eats → the labels were not what fed him; the sitting stamps A as ruling 187.
- Pilot status: 3 seeds is a probe of a direction, not a race verdict.

## Settings that differ from S2-B as raced

1. eye `bins16`/`kind` → `row128`/`name` (the point of the probe).
1b. no `eye_blackout` (found 12-09 building the `e2` launcher variant: jack_env
   raises "eye_blackout is built for eye='bins16' only"). The race's dark-eye
   condition (ρ 1/500) is dropped for both E2 arms; the bar reads E2-B against
   its own blind twin in the same world, so the comparison stays paired.
2. Seeds 3101–3103 (fresh) instead of 3001–3021.
3. n = 3, not 21 (a probe, ruling 199).
