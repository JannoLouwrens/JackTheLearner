# eye_race — the eye's seat: bins16 (holder) against the hindsight eye

**STATUS: FROZEN 2026-12-04 13:35 UTC (ORDERS J38, ruling 166 — every OPEN
line ruled; the spread probe `eye_spread_probe.md` (FROZEN `95a440cb`) read
ONCE → RUNNABLE_500K, which per the order sets OPEN 2 and OPEN 5). No race
seed (3201–3220) has been lived. Terms below are final; nothing in the body
of this file is moved by the freeze except the "Frozen terms" block.**

**READ ONCE 2026-12-05 19:25 UTC (JACK, J38): NOT SHOWN — width, not outcome (rule line 4).** C-hind beat T-randlit on 1 of 5 shared seeds (needs ≥ 4). Lines 1–3 passed: 55/55 cells whole (unit 10's two lost cells from relaunch 110), ruler F-blind 0.535 < 0.5 × 3.400, holder learned (5/5 above blind, 6.4×). Primary not reached. **bins16 keeps the seat BY VERDICT (J30); hindsight eye NOT SHOWN at 500k.** See § READ at the end.

## Frozen terms (ruling 166 + the probe's read, 12-04)
- OPEN 1 → **additive** (C-hind = bins16 80 + 17).
- OPEN 2 → **500,000 decisions** a cell (probe outcome RUNNABLE_500K).
- OPEN 3 → primary = **late-half meal rate on the relocated world**; T5 beside.
- OPEN 4 → `T-noext` **beside, deciding nothing**.
- OPEN 5 → **n = 20 a main arm, the full 55-cell row** (2 × 20 + 3 × 5, 19
  units, ≈ 110–121 kernel-h). The probe's holder CV on the relocated world is
  0.108 (5 seeds 3291–3295, late rates 3.792 / 3.456 / 2.984 / 3.004 / 3.616,
  mean 3.370, SD 0.364), 90 % chi-square interval 0.070–0.256; §8's n at
  OPEN 6's 25 % gap = 3 at the point, **17 at the upper bound ≤ 20**, so
  n 20 powers the 25 % gap even at the CV's upper bound; at CV 0.108 it sees
  ≈ 9.6 %.
- OPEN 6 → smallest gap **25 %**.
- OPEN 7 → the reader as built: relocations vs `meal_steps_alive`; raw meals
  and `eats_on_death` beside. (Probe: relocations == meal_steps_alive on all
  6 cells; raw meals exceed by 0–2 per cell, the two-foods-one-decision case.)
- Rule line 3's "< 2 × F" duplicates line 2 and stays as written (ruling 166).
- Probe floor beside, deciding nothing: F-blind s3291 late rate 0.832
  (0.25 × holder mean; rule line 2's ruler-broken bar is 0.5).
- Read: `/data/jack-logs/j38/spread/chains/spread_read.json`.

## Question
bins16 holds the eye's seat BY VERDICT (J30: brain B + K1 on `paint="kind"`,
late meals a life 27.41 against blind 3.34 / shuffled 2.36, 3/3 seeds;
J32 held at 1M, 20/20). The lab's hindsight eye — a table of the looks that
were at his mouth when he ate, lit from empty, unlearned when a named look
stops paying (`live_eye.py`, `hindsight_eye.py`, LAB 11-21/22, ENTERED by
ruling 84) — is the only candidate that has beaten a must-fail twin on the
kind eye with a ruler that can fail (`kind_ruler.py`, rule `6e9b2155`).
**This row asks: does brain B + K1 find food faster with the hindsight eye
added than with bins16 alone, in a world where every meal is followed by a
fresh search?**

## Prior — why it could lose either way (§26, §28, LAB 12-02)
- For: an outcome-built sense is how chicks and rats label food (§26:
  one pairing → 69–71 % choice, Ackroff 2009); a reward table beats a net
  early (MFEC < 3M frames vs A3C > 40M; NEC 16.7 % vs DQN −0.7 % at 1M); the
  closest input form (a retrieved high-return state joined to SAC's input,
  2401.10516) lifted Hopper 374 → 1,677 at 100k. On our ruler, his mouth's own
  table found food again at median 805 decisions against yoked/babble
  censored on 8/8 (told 630).
- Against: the experiment itself is unpublished (§26 "no from-scratch agent
  … reads it as an observation, with a plain-agent control"); VizDoom's
  re-fed detector output was no better than baseline (1609.05521); imprints
  are ~26 % wrong and SAC guidance "could be problematic" above 0.2 error;
  on `paint="kind"` the kinds are already the same in every world (§28 A/B),
  so bins16's learner can learn "food is kind 1" once and keep it — the
  table may add nothing a learner at 500k does not already have.
- So both outcomes are live: §26 candidate 1 predicts "eats on fewer seeds,
  later" for a table-as-input; LAB's ruler predicts a faster re-find.

## The world — RELOCATED SEARCHES, non-lethal (differs from the lab's)
Ruling 134 / LAB 12-02: without relocation every arm, the must-fail twins
included, ate on the 251-decision regrow timer (T5 = 1003 for all six) —
parked on the item. So the race runs on the relocated world.
**Found while drafting — the lab's mechanism cannot be carried to a
learner.** `own_kind.cell(relocate=True)` relocates by STARVING the body
(e = 1e-4) so the next decision respawns it. For a reflex that is harmless;
for a learner under `terminal_obs="dying"` (ruling 138) every meal would
end in death — eating would be taught as lethal, and "meals a life" would be
≤ 1 by construction. The race therefore needs a NEW `jack_env.py` option
(owed, below): after every meal the body is moved ≥ 1.55 m from food and
every floor food re-laid (`random_layout`, as the lab), with NO death, NO
drive reset, NO life boundary. Default `None` = today's stream byte for byte
(planted test on r1L's lock inputs, as `eye_blackout` did).

Everything else: `PILOT_RULE` + `paint="kind"`, `eye_frame="body"`,
`motor_frame="body"`, `food_floor_only=True`, `lazy_contact_audio=True`,
`native_substep=True`, `terminal_obs="dying"`, mujoco 3.17.0 (`jack-std`).

## Arms (all brain B + K1, J30's learner exactly: sbx 0.28.0 SAC, LN 2×256, lr 3e-4, batch 256, τ 0.005, γ 0.995, warmup 5,000, train_freq/gradient_steps 32/32, gSDE, `ent_coef="auto"`, full resets every 50k with replay + temperature kept)
| arm | eye input | role |
|---|---|---|
| `H-bins16` | bins16, 5 kinds × 16 = 80 | **holder**; also the learnability cell |
| `C-hind` | bins16 80 + 16 closeness bins of the kind(s) his table currently names + 1 bit "table has an entry" = 97 | **challenger** |
| `T-randlit` | as `C-hind`, but the named kind is drawn at random at each imprint from the 5 (private stream) | **must-fail twin**: same width as the challenger, no outcome in the label |
| `T-noext` | as `C-hind`, table never unlearns | twin: does unlearning matter (beside, see Rule) |
| `F-blind` | bins16 zeroed (all 80 = 0), rest of the body's senses unchanged | floor for the ruler / learnability check |

Table pins = the lab's, unmoved: imprint the nearest ray's kind at each meal
(NEAR .13), count store, top count wins, unlearning after PATIENCE 400 unfed
decisions; the table is kept across deaths and across K1's resets (it is
his, not the network's; a reset is a network event). The table learns from
his own meals only — nothing handed, nothing pretrained (philosophy 2).
**Why additive, not a replacement:** a 16+1 replacement would also remove
water / obstacle / wall / panel bins and confound "named food" with "lost
the world"; `T-randlit` carries the same 17 extra inputs, so a challenger
win cannot be the width.
OPEN 1 (sitting): additive (default, above) vs replacement.

## Seeds, size, score
- Worlds **3201–3220** (fresh: no prereg, lab file or ledger row names them —
  grep at draft time; J30 used 941–943, the ruler 3101–3108, dev 1101–1106,
  judge 1401–1408, r1L 1431–1440, r1M 1423–1430). Same seeds in every arm.
- Main arms `H-bins16`, `C-hind`: n each (below). Twins and floor:
  `T-randlit`, `T-noext`, `F-blind` on the first 5 seeds (§8's staged design:
  floor/control arms 3–5 each; a must-fail arm is a gate, not an estimate).
- **500,000 decisions** a cell (J30's size, the one size at which a bins16
  learner is known to eat here). OPEN 2: 1M (J32's size) — see learnability.
- **Primary score (ruling 102, read by eating):** late meal rate = meals per
  1,000 decisions over decisions ≥ 250,000 (ruling 65's late half). In the
  relocated world each meal is a fresh search, so this rate IS search speed,
  below the regrow ceiling. NOT "late meals a life": with relocation a life
  may hold many searches, but life length then moves with hunger, not sight.
- Beside, deciding nothing: median decisions relocation → next meal (late),
  the lab's literal T5 (first meal to fifth) per cell, 50k window table,
  per-reset dips, table accuracy (share of imprints on food), critic rulers
  (ruling 102).
OPEN 3 (sitting): the order says "ONE primary read by eating on
T5-relocated". The lab's T5 counts the first 2,500 decisions after the first
meal — for a learner that is before learning has started (warmup 5,000,
first meal median ~950 decisions in the lab). Default here: the late-half
meal rate on the relocated world; T5 printed beside. A sitting may rule T5
itself the primary.

## Rule (proposed)
Order of reading, one command, once:
1. **VOID** if any arm's cell is not home whole after one relaunch from its
   last whole carry, or any cell's relocation count ≠ its meal count (the
   option's own print).
   OPEN 7 (sitting; found 12-03 building the counter): the world relocates
   once per DECISION in which he ate and lived — two foods in one decision are
   2 meals / 1 relocation, and a meal on his death decision is followed by
   rebirth, not a move. Read literally, this clause VOIDs the race on legal
   world behaviour. Default (reader as built): compare relocations with meal
   decisions by the living body (`meal_steps_alive`); raw meals and
   `eats_on_death` printed beside.
2. **Ruler broken → NOT JUDGED (ruler):** `F-blind`'s mean late rate ≥ 0.5 ×
   `H-bins16`'s mean on seeds 3201–3205 — the relocated world cannot tell
   sight from none.
3. **Learnability → NOT JUDGED (budget):** `H-bins16` above `F-blind` on
   fewer than 4 of 5 shared seeds, or `H-bins16` mean < 2 × `F-blind` mean
   (J24's bar carried). The holder did not learn the task at this size; no
   seat moves; 1M is the named next size.
4. **Twin gate:** `C-hind` must beat `T-randlit` on ≥ 4 of 5 shared seeds;
   else a challenger win is not credited to the table → result "NOT SHOWN —
   width, not outcome".
5. **Primary:** `C-hind` vs `H-bins16`, late rate per seed, two-sided
   permutation test on the difference of means (`scipy.stats.permutation_test`,
   exact or 100,000 resamples, seed fixed), unpaired (§8: pair only if the
   pilot correlation > 0.3 — none here), **α 0.05**, one look, no extension.
   - p < 0.05, challenger higher → **hindsight eye takes the seat BY VERDICT**
     (bins16 kept inside it — the race is additive).
   - p < 0.05, holder higher → **bins16 holds, the table hurts** (row).
   - else → **NOT DISTINGUISHED**; the holder keeps the seat on simplicity
     (§8: "not distinguished means choose on cost and simplicity").
- `T-noext`: beside, deciding nothing (OPEN 4: the order calls it a twin; the
  lab made no-unlearning a twin of the CONTROL, and with a count store "top
  wins" the food count may still win without unlearning — so it is not a
  sure loser and cannot be a must-fail gate without a prior that it fails.)
"Ruler broken" vs "no difference" is therefore settled before the primary is
read: 2 and 3 say whether the measure and the task could show a difference
at all; only after both pass does a high p mean "no difference here".

## n — §8's formula on J30's / J32's spread
Two-sample, two-sided α 0.05, power 0.8: n = 2 (1.96 + 0.84)² σ² / d² =
15.7 (σ/d)² per arm.
- Spread of B + K1 on bins16, late meals a life: J30 3 seeds 32.03 / 17.74 /
  32.45 → CV ≈ 0.31; J32 20 seeds 33.20 ± 3.29 → CV ≈ 0.10.
- For a 25 % difference: CV 0.10 → n 3 (floored at 5: a permutation test
  cannot reject below 4–5 a arm, §8); CV 0.31 → n 25. For 33 %: n 5 / 14.
- **Default n = 20 a main arm** (powers a 28 % gap at CV 0.31, a 9 % gap at
  CV 0.10). OPEN 5: the relocated world's own spread is a number nobody has —
  J30/J32 measured the parked world. A sitting may order a 5-seed spread probe
  first (the 5 shared seeds ARE that probe if read for spread only, but
  reading them before the freeze would be a peek; default: no probe, n 20).
OPEN 6: the smallest gap worth a seat change — no prior (§26 gives none at
our size). Default 25 %.

## The learnability line (what the record and J30 predict)
- Record: published foragers need 1–3e6 steps with a class in hand (§28:
  FoodCollector 2M; HIRO AntGather 10M; SwimmerGather 0.0 at 25M); a bins16
  learner is not on record at all.
- J30: B + K1 on bins16 ate at 500k (27.41 late meals a life), BUT in the
  parked world: after a meal the next food was the one under him. Relocated,
  every meal needs a sighted approach from ≥ 1.55 m — the part J24 plain SAC
  failed at. J30's blind twin's 3.34 shows parking alone fed a sightless
  learner.
- Prediction: the holder learns the relocated task at 500k on most seeds, with
  a lower late rate than parked (no number; the ratio is unmeasured); if it
  does not, the record says 1–3M. That is why the holder IS the learnability
  cell (rule 3): a non-learning holder makes the row NOT JUDGED, never a win
  for either arm.

## Price (J30's timing: 3 cells a kernel at 500k, kernels home in 6.0–6.7 h → ≈ 2.0–2.2 kernel-h a cell; the table and relocation add < 1 % by the lab's CPU-s, unmeasured in a kernel)
| size | cells | kernel-h | sessions (3 cells each) |
|---|---|---|---|
| **full**: 2 × 20 + 3 × 5 | 55 | **≈ 110–121** | 19 kernels, one segment each |
| **half**: 2 × 10 + 3 × 5 | 35 | **≈ 70–77** | 12 kernels |
| half at 3-twin seeds: 2 × 10 + 3 × 3 | 29 | ≈ 58–64 | 10 kernels |
| full at 1M (OPEN 2) | 55 | ≈ 230–250 | 2 segments each |

Full prices above 60 kernel-h, so the half row is drafted (the order's
branch). **What the half row can still see:** n 10 a arm detects
d = √(15.7/10) σ ≈ 1.25 σ — a 13 % gap at CV 0.10, a 39 % gap at CV 0.31.
It can see a table that halves search time; it cannot see a 20 % gain if the
relocated spread is J30's. On 5 Kaggle CPU sessions, full ≈ 4 days, half
≈ 2.5 days. No GPU (learner shape is J30's; J33's GPU path is the walker's).

## Owed before a freeze (build, not judge — item 1 built 12-03, see below)
1. **BUILT 12-03 (J38 slot, `test_jack_env_relocate` PASS; moves by the world's own birth rule from a private stream, needs spawn_clear).** `jack_env.py` option `relocate_after_meal` (non-lethal; default None = byte
   for byte, planted on r1L's lock inputs; a planted case that a meal moves the
   body ≥ 1.55 m with drives untouched and no `terminated`; a mutant that
   relocates by starvation is caught).
2. **BUILT 12-03 (`74303a9e`, `test_jack_env_hindsight` PASS; unfed counts on "near" alone — no reflex; forced-on-food meals imprint wall/obstacle 4/4, see ORDERS J38).** `jack_env.py` option for the hindsight channels (`hindsight=None|"live"|
   "noext"|"randlit"`), eye="bins16" only: the lab's table inside the env
   wrapper, fed from `info["meals"]` and the nearest ray at the meal; planted:
   channels all zero before the first meal; lit kind = the meal's nearest kind;
   unlearned after 400 unfed decisions (not in `noext`); `randlit` never reads
   the meal's kind.
3. **Arms dict BUILT 12-03 (`pilot_b2.PILOT_ER_ARMS`, `test_eye_race_arms` PASS: older dicts untouched, each arm = B20-bins16 + resets 50k..450k + relocation + only its named change; C-hind's first 122 numbers == H-bins16's over 13 forced meals/relocations; mutants no-relocation / wrong-hindsight caught). Reader BUILT 12-03 `5fae14ed` (`experiments/eye_race_read.py`, 13/13 incl. the paired-for-unpaired mutant now caught). Chain/launcher BUILT 12-03 (`j24_launch --variant race`: 55 cells → 19 units of 3, a seed's H/C pair in one unit on 18 of 20 seeds, 500k, refuses a draft; `export` writes the reader's cell files; `j24_chain` carries a meal/relocation counter in `racecount.json`; `tests/test_eye_race_chain.py` identity/inert/counts/contract/planted PASS, scripted counter 4 mutants caught).** Arms dict, chain/launcher (J24's chain with `--variant race`), reader
   refusing an unfrozen file, a seed outside 3201–3220, a twin outside
   3201–3205, a missing cell; planted verdicts each way per rule line.
4. **MEASURED 12-03 19:21 (`experiments/eye_race_timing.py`, pilot: smoke seed 3299, 20k, box nice 19, two cells side by side; raw `/data/jack-logs/j38/timing/`).** A box timing of one 20k cell with both options on vs off (ruling 99): C-hind (relocation + live table) 35.11 CPU-ms a decision vs B20-bins16 (J30's cell, both off) 34.43 → the two options cost **+2.0 %** (the price table assumed < 1 %; one seed, shared box — inside noise either way, the table's 110–121 / 70–77 kernel-h stand within ~2 %). Box rate → ≈ 4.9 CPU-h a 500k cell single-threaded. **His own meals name food:** of C-hind's 27 meals, the table imprinted food 24, obstacle 3, wall/water/panel/nothing 0 (89 % food) — the 18:50 forced-drop artifact (wall/obstacle 4/4) does not carry to meals he walks to, at least in his first 20k decisions; the race's `table accuracy` beside-line will say whether it holds at 500k.

## Settings that differ from the published record
One environment; 500k not 1–3e6; a relocation after each meal (no published
forager does this; the lab's ruler does it by death, ours by a move); the
outcome table is a count store with deletion (biology: graded, suppression —
§26 table); an outcome-built sense fed as input (unpublished, §26); K1 resets
every 50k (the forge's interval, not Nikishin's 2e5).

## Cannot say
Anything about a camera eye, the per-geom paint (ruling 111), a recurrent
brain, or brain A. "On this world, at this budget, as configured."

## READ — 2026-12-05 19:25 UTC, ONCE (JACK, J38)
Command: `j24_launch export --variant race` (jack-std; 55 cell files) then
`python -m experiments.eye_race_read /data/jack-logs/j38/race/chains/cells`
→ `/data/jack-logs/j38/race/read/read.json`; per-seed table `per_seed.txt` beside it.
- Line 1 (VOID): not fired — 55/55 cells `complete`, relocations = meal steps by the
  living body. Unit 10's H-bins16_s3210 + T-randlit_s3204 (0 decisions, .so build race)
  are relaunch 110's, its one relaunch (`relaunch_of` 10 in the cell files).
- Line 2 (ruler): F-blind mean late rate **0.535** < 0.5 × H-bins16 1.700 → passes.
- Line 3 (learnability): H-bins16 above F-blind 5/5 shared seeds; 3.400 ≥ 2 × 0.535 → passes.
- **Line 4 (twin gate): C-hind beat T-randlit on 1 of 5 shared seeds → NOT_SHOWN_WIDTH.**
  Shared seeds 3201–3205, C-hind / T-randlit / T-noext / H-bins16:
  3.16 / 3.43 / 3.92 / 3.54 · 3.14 / 3.86 / 3.90 / 3.32 · 3.88 / 3.42 / 3.90 / 3.60 ·
  3.30 / 3.62 / 3.39 / 4.17 · 3.67 / 3.74 / 3.53 / 3.66.
- Means (late meals / 1k decisions): H-bins16 **3.400** (20 seeds) · C-hind **3.354** (20) ·
  T-randlit 3.614 (5) · T-noext 3.730 (5, beside) · F-blind 0.535 (5).
- Line 5 (primary) is NOT read: the rule stops at line 4. No p-value was computed.
**Meaning, as the rule words it:** a challenger win could not have been credited to the
outcome table — a table that never reads what was eaten (`randlit`) and one that never
unlearns (`noext`) both did at least as well as the real one on the shared seeds. At 500k
in this world the hindsight table adds nothing the brain can use. **bins16 keeps the eye
seat BY VERDICT (J30); stage 2's B launches on bins16 (freeze sheet S24).** Not a verdict
on outcome-built senses in general: one world, 500k, the lab's count store.
