# Pre-registration — stage 2 on eye H: brain A against brain B, by the two reads of 12-21 (J60, ruling 238)

**NOT FROZEN — ruling 247 (12-22): the race moves to a world that passes the venue gate (J63); this draft launches nothing.**

**STATUS: DRAFT — 2026-12-21 (JACK, J60). NOT frozen by the worker: the diff from
`stage2_a_vs_b.md` is more than the eye (see "The one open line"). Nothing below runs until a
sitting freezes it.** No race seed of any arm has lived on H when this line was written.

This page is `stage2_a_vs_b.md` (B's arms FROZEN 12-06, ruling 185; B-mem FROZEN 12-09, ruling 198)
**with only the eye moved to e2c's H**, as J60 orders. Every term not named here is that page's, by
reference, unchanged: the question, the gates, the arms table, ruling 65's late-half primary, S1 θ_late
(late meals a life against 2 × the floor), S18 looks (3001–3010, then all 21), S19 permutation at α 0.025
a look, S21 refusal of a run with no late life, ruling 138's dying observation, one relaunch a unit,
a read ONCE per look. Nothing here edits that page.

## What the two reads allow (J57, J58 — read once 12-21)

- **J57 (E3) read VOID** (`e3_teacher_labels.md` RESULT): teaches 1/5, the label-free twin E3-X did not
  fail. → part (a): **B's arm trains on plain H, not on E3-A's rig.**
- **J58 (A on H) read "A below B's 2-of-3 on H at 300k (pilot)"** (`a_pilot_h.md` RESULT): twin 1.37
  (not VOID); 4103 1.75 (does not eat late), 4104 21.82 (eats late). → part (c): **no A arm at 300k is
  written here.** In its place, the section "What A needs on a vector eye" below, for the sitting.

## The eye (the one change J60 orders)

| term | `stage2_a_vs_b.md` (frozen) | here | source |
|---|---|---|---|
| eye | `bins16` on the kind paint (S24) | **H**: `row128` on the `namebits` paint, re-read through `experiments/mouth_eye.MouthEye` (vision 1152 → 256), tables EMPTY at birth and carried across death within the life's session | `pilot_b2.PILOT_E2CM_ARMS["E2CM-H"]` byte-for-byte |
| B's arm | `S2-B` | **`S2H-B`** = `S2-B` with ONLY the keys `eye`, `paint`, `mouth_eye` set to E2CM-H's | measured diff below |
| floor | `S2-F-blind` (bins16 all zero) on 3001–3005 | **`S2H-F-blind`** = E2CM-Z's blind setting in the same world, 3001–3005 | e2c's own floor arm |
| B-mem | `S2-Bmem` on bins16 | the same GRU arm with the eye keys moved likewise — **not built** (no B-mem cell has run on H) | — |

Measured key diff, `PILOT_S2_ARMS["S2-B"]` → `PILOT_E2CM_ARMS["E2CM-H"]` (12-21, this slot):
`eye 'bins16' → 'row128'` · `paint 'kind' → 'namebits'` · `mouth_eye None → 'H'` ·
**`eye_blackout [0.002, [8, 16, 32, 64]] → None`**. The first three ARE the eye. The fourth is not.

## The late rule on B's records (J63 (1), 12-22 — read-only, decides nothing by itself)

`experiments/b_late_rate_probe.py` (J62's probe pointed at B; frozen value taken from `j24_chain.s2_cell`
itself and equal to every stored cell; tests 2/2, mutant "unfinished never in the window" red 2/2).
Share of late-window meals S1's "finished lives starting ≥ late_from" drops, every life prorated over
[late_from, T); late meals per 1k decisions beside the frozen late meals a life:

| record | late from | late meals a life (S1) | per 1k decisions | dropped |
|---|---|---|---|---|
| S2-B 1M old eye, 3001–3010 (look 1) | 500k | 26.05–36.05 | 3.33–4.26 | 1.0–2.9 % |
| S2-B 1M, 3011–3021 (beside) | 500k | 20.18–40.96 | 2.89–4.71 | 0.4–2.9 % |
| S2-F-blind 1M, 3001–3005 | 500k | 4.47–14.85 | 0.88–1.88 | 0.0–1.9 % |
| E2CM-H (B on H) 300k, 3101 / 3102 / 3103 | 150k | 9.54 / 1.24 / 10.92 | 1.565 / 0.383 / 1.839 | 2.5 / 0.8 / 1.0 % |
| E2CM-Z (blind twin on H) 300k, 3101 / 3102 / 3103 | 150k | 2.91 / 1.21 / 1.65 | 0.689 / 0.349 / 0.447 | 7.1 / 2.7 / 1.5 % |

**Every record ≤ 20 % dropped (max 7.1 %, a blind twin; max on B 2.9 %).** B steps one env, so only
its last life is unfinished and one life straddles late_from — unlike A's 4 envs (4103: 85 %). Under
J63's branch (2), θ_late keeps S1's form for the whole race; the per-1k rate is printed beside every
read and decides nothing. (A's arm, when written, inherits the same rule; A's own length bias is
J62's R2 question, not this table's.)

## Built for the freeze (J63 (2), 12-22 07:40Z) — and why B's side is NOT frozen yet

- `pilot_b2.PILOT_S2H_ARMS`: **S2H-B** = S2-B + {eye row128, paint namebits, mouth_eye H} (dark eye
  kept); **S2H-F-blind** = S2-F-blind + {eye row128, paint namebits}. Measured key diff equals this
  page's table exactly; S2's two arms byte-unchanged (golden). Obs width: S2H-B 298 (MouthEye),
  S2H-F-blind 1194 zeros — the same shapes as e2c's H and Z.
- `j24_launch --variant stage2h` (tag `s2h`): `s2_pack`'s 9 units with each arm swapped for its H twin
  (7 × 3 S2H-B on 3001–3021, then S2H-F-blind 3001–3005), 1M, late_from 500k; stamp line
  **`**STATUS-B:`** (this file's first STATUS line stays the A-and-B draft's); timing = 3 S2H-B cells on
  954–956. A job at HEAD refuses (no STATUS-B stamp).
- **Blocker found:** the dark-eye scorer (`memory_floor.DarkScorer`) opens a window only if
  `food_seen(obs) = obs[0:16].max() > 0` — bins16's food bins. On H those 16 slots are MouthEye outputs,
  so every dark window would be opened (or not) on noise and the race's memory score would be
  meaningless. `j24_chain.run_cell_carried` now REFUSES any arm with a dark eye on a non-bins16 eye
  (planted in `experiments/tests/test_s2h_arms.py`). Before STATUS-B can be stamped: an eye-aware
  `food_seen` for H (the scorer is apparatus, so it may read the world's ground truth — e.g. whether any
  ray of the raw row128 look hit a food geom), with a planted test that the bins16 gate is unchanged.

## The one open line (why this draft is not self-frozen, ruling 127(c))

**The dark-eye condition (S4, the race's memory condition, `eye_blackout` ρ 1/500, D ∈ {8,16,32,64})
does not exist on H**: `jack_env`'s `eye_blackout` is bins16-only (`experiments/jack_env.py:643` raises ValueError; E2's Deviation 2,
`pilot_b2.py` comment above `PILOT_E2_ARMS`). Moving the eye therefore also deletes the condition that
lets B-mem and A show memory (ruling 137: the battery's memory rows and B-mem break a tie). The sitting
chooses one:
- **(i)** build `eye_blackout` for row128/H (for D decisions at rate ρ the 1152 vision inputs read the
  eye's no-hit value before MouthEye — the same law), with a planted test that the bins16 path is
  byte-unchanged; then freeze; or
  **BUILT 12-21 19:40Z (JACK), not chosen — the sitting still rules (i)/(ii).** Correction to the
  wording above as first drafted ("zero the 1152"): a row128 ray that hits nothing reads distance
  **1.0** and 0 on its 8 name bits (`fast_sim._row_vision`), so zeros would hand him a hit at
  distance 0 on every ray. Built as S2's law says: dark = every ray its miss value `[1.0, 0×8]`;
  through MouthEye that is 256 zeros and no look counted. `experiments/tests/test_jack_env_blackout_h.py`
  (E2CM-H's real path, jack-std): PASS 2/2 seeds, 10/14 windows exactly D dark, onsets action-free,
  mutants "zeros-not-miss" and "never-dark" red; `test_jack_env_blackout` PASS with the bins16
  blackout stream == HEAD 5994b401's (new golden (a')). Under (i) `S2H-B` = E2CM-H +
  `eye_blackout [0.002, [8, 16, 32, 64]]` — the key diff from S2-B is then the eye alone.
- **(ii)** race on H WITHOUT the dark eye, written as a named deviation: the eating race reads; memory is
  read only from the battery (S6, S8, not yet priced).
Default if unruled: (i) — it keeps the frozen design whole and is apparatus, not a learner.

Two smaller lines, written so the sitting sees them, not chosen by the worker:
- **Seeds 3001–3021** are J60's "same seeds", but 3001–3010 have lived S2-B on bins16 (look 1, read
  12-09). They have never lived on H; S9's "never lived" was written per world. Kept as ordered.
- **B's 1M on H is unpriced.** e2c's H lives ran 300k on Kaggle CPU; S10's 15.6 kernel-h a unit was
  bins16. A timing cell on H at the race's settings is owed before the freeze (≤ 0.5 kernel-h).
  **PRICED 12-21 19:50Z (JACK) from whole lives already run, not a 20k cell** (a 20k cell
  over-read H: e2c's 12-15 timing kernel said 31.2 dec/s, the 300k lives then ran 23–24):
  | source (Kaggle CPU, 3 cells a kernel) | dec/s a cell | wall a 1M cell |
  |---|---|---|
  | e2c E2CM-H 300k, s1 / s2 / s3 (`/data/jack-logs/e2c/chains/e2c_s*.json`) | 23.97 / 14.66 / 23.15 | 11.6 / 18.9 / 12.0 h |
  | e2c E2CM-Z (H's blind floor) 300k, same kernels | 17.84 / 10.48 / 17.23 | 15.6 / 26.5 / 16.1 h |
  | S2-B bins16 1M, all 21 (`/data/jack-logs/stage2/chains/s2_s1–7.json`) | 13.9–19.7 | 14.1–20.0 h (2–3 segments) |
  The slow kernel (s2) slowed every cell on it alike (H 14.66, Z 10.48): it is the machine, not the
  arm. Per decision H cost 50.6 CPU-ms (15,169 CPU-s / 300k, s1) vs S2-B's 81.6 at 1M (bins16 +
  shadow); no H life has run past 300k, so a late slowdown on H is unmeasured (on bins16 the 12-06
  20k cell's 17.8–19.2 held to 13.9–19.7 at 1M). **The dark eye adds nothing measurable**: box
  env-only, E2CM-H vs E2CM-H + `eye_blackout [0.002, [8,16,32,64]]`, 2 seeds × 2 reps × 3000 random
  steps, 7.286 vs 7.300 CPU-ms a step (+0.014 ms ≈ 0.03 % of a decision). Price, means of the
  measured kernels: **S2H-B ≈ 14.2 kernel-h a 3-seed 1M unit × 7 units ≈ 99; S2H-F-blind ≈ 19.4 × 2
  ≈ 39; B's side ≈ 138 kernel-h** (S2's frozen ≤ 140) — about 1.2 days on 5 free CPU seats, which
  forge round 3 holds until ≈ 12-22 late. A 1M H unit needs 2 segments at the slow rate; the
  MouthEye tables carry across a cut (`j24_chain`, e2c s2 ran 2 segments; `forget_mouth` plant).
  Not a 1M H cell: if the sitting wants that confirmed before seeds are bought, the first unit IS
  the check (one relaunch rule unchanged).

## What A needs on a vector eye (part (c) — in place of an A arm at 300k)

**What the record says** (PUBLISHED_PRIORS §1, §5, §11; numbers as cited there):
- On vector inputs DreamerV3 is behind modern model-free at ≤ 1M: DMC proprio 500k, DreamerV3 530 vs
  MR.Q 835; DMC-Hard 1M IQM 0.008 vs SimbaV2 0.808 (§1). Survival at 1M (Craftax-classic): DreamerV3 47.2
  vs PPO+GRU 55.5 (§1). Nothing published supports A beating a B with memory at 1M.
- Egocentric foraging from raw sight is learned on record at ~5×10⁷ decisions (§5, "raw egocentric
  sight"); DreamerV3's DMLab runs are 25M decisions. **H is not raw sight** — a 256-wide named vector on
  which plain B eats 2 of 3 at 300k — so the 10⁷ figure bounds from above, not below.
- No published A run on a learned-name vector eye exists. The record does not answer when A is reliable
  here; ours is the only evidence: **A learns on H on 2 of 2 seeds by 100–150k** (4103 peaks 9.1, 4104
  7.0 meals a life per 50k vs twin 0.9–2.8) **and holds it on 1 of 2 at 300k** (4103 falls to 1.2 / 2.5).
  *Correction 12-22 06:35 (JACK, `a_pilot_rate_probe`):* "learned then lost" is the per-life rule's artifact — it
  counts finished lives only, and 4103's four end-of-run lives (22/46/57/48 meals) were unfinished (85 % of its
  late meals dropped). Late meals per 1k decisions, all lives prorated: twin 0.094, 4103 0.388, 4104 0.505;
  4103's last 50k is its best (0.70). *(12-23: these A rates are 4 × too small; per decision lived 0.377, 1.552, 2.021, 2.8.)* The once-read branch stands as read; the sitting weighs the rule.

**Cost at 1M, measured, not inferred** (`a_pilot_h_*.json`, 12-16 / 12-19):
| venue | rate | wall a 1M life | T4-h a 1M life |
|---|---|---|---|
| one life a T4 session (as the pilot ran) | 23.6–24.2 dec/s; billed ≈ 3.5 h a 300k life | ≈ 11.8 h — at Kaggle's 12-h cap: **2 segments** | **≈ 11.8** |
| two lives packed on a T4 (J54/J58 timing) | 13.2 dec/s a life | ≈ 21.0 h a life (3 segments) | ≈ 10.5 a life |
**A 1M life is 2+ segments, and a segment cut is NOT a pause (code-read 12-21 20:35Z, sheeprl 0.8.5 as
installed in `/data/venvs/jack-a-probe`; RESEARCH's 16:40 INBOX read v0.5.7):** on `checkpoint.resume_from`,
`dreamer_v3.py:739` calls `envs.reset(seed=cfg.seed + …)` and `:746` `player.init_states()` unconditionally,
so every segment after the first re-births him in the seed's decision-0 world with h = 0: one forced life
end per cut that no death caused. Worse for the read: our life recorder (`in_world.py:181`, `_t = 0` in
`__init__`) restarts its decision counter in the resumed process, and `read_lives` (`:240-241`) picks "late"
lives by that `start`, so segment 2's lives would be counted from 0 — late lives read as early, silently.
The 300k pilot and A-H2 (one session each) are untouched. **Owed before any A life runs past one segment:**
the recorder offset by the checkpoint's `policy_step`, a planted two-segment test whose late window must
come out the same as the single-run one (and a mutant without the offset that must fail), and the forced
re-birth written as a named deviation. Offset + planted test + mutant BUILT `aa70197f` (12-21 20:55Z).
**The world half of the re-birth is fixable (12-21 21:31Z, measured):** `experiments/brain_a/env_snapshot_probe.py`
snapshots A's E2CM-H world between decisions (cloudpickle; modules by name; the four C twins rebuilt on load —
`_native_decide` writes all C-held state back to Python each decision). Seeds 4103/4104, 2,000 decisions then
4,000 more including one death each: the resumed stream is byte-identical to the unbroken one; a re-seeded
world (what sheeprl does) differs. ≈ 3.3 MB / < 10 ms a snapshot. Mutant (no C-twin rebuild) crashes. The brain
half was still owed when this was written.
**Superseded 12-22 (ruling 246): a cut A life is no longer re-born.** With `JACK_UNBROKEN=1`
(`experiments/brain_a/unbroken_resume.py`) the world, h, z and the life log are carried across the cut. Shown on
the box (`unbroken_run_probe --learn`, `cea2ed11`): a life cut at 400 of 480 decisions and resumed equals the unbroken one
on every replay key and every tensor of nets, optimizers and moments, with training inside the window;
the plain sheeprl resume (the control) differs on most. So "re-birth at every cut" is not a deviation an A arm must name.
Shown at 480 decisions on CPU, not yet across two Kaggle sessions.
21 seeds × 11.8 ≈ 248 T4-h ≈ **8.3 Kaggle weeks** of GPU for A's arm alone (ruling 187's n 21). With
Welch t at a cut n (ruling 187), 10 seeds ≈ 118 T4-h ≈ 4 weeks.

**The cheapest pre-registered test that could still show A learning on H** (proposed; the sitting rules):
- **A-H2: two more seeds at 300k, 4105 and 4106**, everything else exactly `a_pilot_h.md` (same learner,
  world, length, venue, reader). **No new twin**: the twin was read once at 1.37 and its floor is fixed.
  Price 2 × 3.5 ≈ **7.0 T4-h** (one W52 day; zero if the sitting gives it W51's leftovers instead of J61).
- Rule, fixed now: each seed "eats late" by ruling 182 against twin 1.37 (≥ 2.74 AND ≥ 2.37, so ≥ 2.74).
  **A eats on H iff ≥ 3 of the 4 seeds (4103–4106) eat late** — B's 2 of 3 rate or better. 2 of 4 →
  "A as reliable as a coin at 300k", no arm. ≤ 1 → A is not raced on H at 300k.
- Printed beside, deciding nothing: each seed's best 50k window and its late window ("learned then lost").
- What it cannot show: anything at 1M; A against B (different seeds and venues).
- Its failure costs 7 T4-h; its success makes an A arm worth pricing at 1M. A 1M life of 4103 alone
  (≈ 11.8 T4-h) would answer "does A re-learn after losing it" — dearer, and it does not answer reliability.

## Branches

- the sitting rules (i) and prices B on H → freeze B's arm on H (and B-mem's when built); B's cells run
  through the seat queue at rank 1 (J60's branch).
- the sitting rules (ii) → freeze with the named deviation; the same.
- A-H2 accepted → its own one-page prereg (`a_pilot_h2.md`), frozen by a worker only if it differs from
  `a_pilot_h.md` in seeds alone.
- nothing ruled → nothing runs; the held GPU-h go to J61 (J58's branch, already taken).
