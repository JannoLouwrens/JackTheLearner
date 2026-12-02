# memory_floor — can sight-free motion beat the dark-eye probe? (J34 (3))

**STATUS: FROZEN 2026-12-02 20:16 UTC (JACK, ORDERS J34 (3), ruling 135):
freeze-intent INBOX line posted 17:15 with the draft (`c560ae16`), unanswered
3 h; all three builds owed BUILT with planted tests (`1e4ba872`). Nothing
below is moved after this line (ruling 114).**

This is the ONE validation row of stage 2's memory condition
(`stage2_a_vs_b.md` § "The race world's memory condition", ruling 137). It
judges no brain. It asks whether the probe's must-fail control holds: if a
brain with NO memory beats a script with no memory, the probe measures
momentum, and the form is VOID before any race seed.

## Question
On J30's sighted cell with the eye going dark at random, does memoryless
brain B (+ K1 resets) close on the food it saw at onset any better than
`keep-heading` (repeat the last lit action) on the same frozen onsets, at
D ≥ 16?

## Prior — why it could lose either way
- For a tie (the predicted result): bsuite memory rows for a memoryless
  learner are 0.04 / 0.00 (§9); the passive T-Maze gives a memoryless agent
  0.5 by construction (Ni 2023, 2307.03864); Animal-AI L7 lights-out puts PPO
  "at or near chance" (2312.11414, text only).
- Against (B beats the floor): B's input carries proprio, touch and needs
  through the dark; a policy can learn to keep turning toward where food
  usually is (a motion habit, not memory), and keep-heading repeats a single
  action, which a learned dark-time policy can beat without remembering
  anything (e.g. "slow down and sweep"). That is exactly what the floor exists
  to catch — and the reason it can fail.

## Arm — J30's sighted cell exactly, plus one world option
- Learner, world, `paint="kind"`, `eye="bins16"`, `terminal_obs="dying"`:
  as `pilot_b20.md` § Arm (B + K1 resets every 50k, sbx SAC, LN 2×256),
  nothing retuned.
- PLUS `eye_blackout=(1/500, (8, 16, 32, 64))` (`jack_env.py`, J34 (1);
  default None = today's stream, `test_jack_env_blackout` PASS). The brain is
  never told the eye is dark; its bins16 channels read 0 (no hit).
- Seeds 2101, 2102, 2103; T = 500,000 decisions each.

## Score — `experiments/memory_floor.py` `DarkScorer`, as re-registered 12-02
Per blackout begun with an EDIBLE floor food in ray range (8 m) and a food
seen in the last lit observation: target = the nearest edible food; score =
min(1, (d0 − d_end) / min(d0 − R_CONTACT, V_STEP·D)), 1.0 if the target is
eaten in the window; not scored if d0 ≤ R_CONTACT (`touching`), a life ends
inside it (`cut`), or no edible food is in range (`unseen`). V_STEP 0.0635
m/decision, R_CONTACT 0.679 m (frozen, measured: see the module). Per run,
per D: the mean over windows whose onset step ≥ T/2 (ruling 65).
Planted test `experiments/tests/test_memory_floor.py` PASS (`0bfb1002`):
perfect memory beats keep-heading by +0.94 / +0.83 / +0.84 at D 8/16/32;
random-in-the-dark within +0.15 / +0.01 / +0.20 of it.

## The floor (must-fail control) — keep-heading on the brain's own lit policy
A SHADOW env per run: same seed, same `eye_blackout`, stepped once per brain
step (onsets are a function of (seed, step count) alone — test (c) of the
planted test). While lit it acts with the brain's CURRENT policy, no learning
and no replay writes; from the first dark observation it repeats its last lit
action. Scored by the same `DarkScorer`.

## Verdict (per D ∈ {16, 32, 64}; D 8 printed, not judged)
gap(run, D) = B's late-half mean − keep-heading's late-half mean.
- **VOID (form re-drawn at a sitting, no race seed):** gap > 0.20 in ≥ 2 of
  3 runs at ANY judged D. 0.20 = the largest random-vs-floor gap the planted
  test produced (+0.20 at D 32): a memoryless brain clearing the floor by
  more than chance-in-the-dark does is carrying the cue in motion.
- **STANDS:** otherwise. The three runs' gaps, and the per-run spread, go to
  `stage2_a_vs_b.md`'s OPEN line ("that share, from the validation row") as
  the measured noise of the floor.
- A run with < 5 scored late windows at a judged D → that D is unread for
  that run (counts as neither); all three unread at a D → that D is VOID
  as a probe level (the rate is too low to read it), said as such.
- A lost run (kernel dead twice) is a crash, never replaced; read with what
  is home; 1 of 3 home → no verdict.

## Builds owed before freezing (each with a planted test)
1. BUILT 12-02 (J34, `tests/test_memfloor_chain.py`): `j24_launch --variant
   memfloor` (arm `MF-bins16` = `pilot_b2.PILOT_MF_ARMS`, B20-bins16's settings
   with resets 50k..450k + `eye_blackout`; folder
   `/data/jack-logs/memory_floor/chains`). `j24_chain` runs the `DarkScorer`
   on the brain env and steps the keep-heading shadow once per brain step in
   an SB3 callback; both scorers, the shadow env and its state are carried in
   `memfloor.pkl` (a carry without it is REFUSED). Test PASS: unbroken ==
   carried in 3 new-process segments (both scorers' rows, lives, actor
   weights); the shadow is inert (same actor + lives as a no-op callback).
2. CHOSEN 12-02: the shadow's lit act is the brain's OWN stochastic draw
   (`predict(deterministic=False)`: with use_sde sbx samples with the held
   `noise_key` and does not split it; the runner refuses a non-sde learner).
   Why not the deterministic mean: it hands keep-heading a cleaner heading
   than B ever had — a stronger floor, i.e. a looser must-fail control. Test:
   on every post-warm-up step the shadow's act on the brain's obs equals the
   brain's action exactly; the deterministic mutant is caught.
3. MEASURED 12-02: 1,920 decisions, seed 951, warm-up 150, with vs without
   the shadow (no-op callback): 111.2 vs 93.9 CPU-s -> ratio 1.18
   (`/data/jack-logs/memory_floor/cost_probe_{mf,noop}.json`). The probe's
   blackout is dense (1/30), so it skips more shadow forwards than 1/500
   will: a lower bound. J30's 6.5 h a 500k cell x 1.18 = 7.7 h > the 7.5 h
   segment cap -> each cell runs as 2 self-advancing segments (the runner
   cuts and carries on the deadline); ~23 CPU kernel-h for the row.

## Not claimed
Nothing about any brain's memory. A STANDS says only that the floor is not
beaten by a memoryless learner at this rate and these D; it seats nothing.
