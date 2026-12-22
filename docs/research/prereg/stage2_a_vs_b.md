# Pre-registration — stage 2 (B's arms FROZEN 12-06, ruling 185; A, B-mem, battery DRAFT): brain A against brain B in his world (ORDERS Next-up 4)

**STATUS: FROZEN — B's ARMS ONLY — Director sitting 2026-12-06 06:55 UTC, ruling 185.** No stage-2 seed of any arm had run when this line was written.

**STATUS-BMEM: FROZEN — Director sitting 2026-12-09 12:35 UTC, ruling 198.** B-mem's arm (S2-Bmem): GRU, ratio 0.25, chunk 128 / burn-in 32 (S7, ruling 188), the bit-equal lean update `f8a7bec6`, seeds 3001–3021, T 1M, looks at 10 and 21, every other B-mem line the sheet's default (S12–S17, S22–S23, block (f)). No B-mem race seed had run when this line was written (only timing seeds 961–963). Brain A's arm and the battery remain unfrozen (rulings 199, 203).

**DEVIATIONS (B-mem, written 2026-12-14 under the stamp; no B-mem race number had been read):** (1) ruling 207 (12-09) — units 1/2 (3001–3006) first flew at pin `16906915`; seg 0 cut, then `run_parallel` raised KeyError 'lives' on every cut record and Kaggle refused the ERROR kernels as carry sources; their seg-0 receipts were voided UNREAD (`segments/void_16906915/`) and both units restarted whole at pin `61c69a41` (each unit's ONE relaunch; every variant's job body byte-identical between the two pins). (2) ruling 208 (12-14) — at `61c69a41` every seg-1 cell of units 1–3 died LOADING its carry (KeyError 'obj2': `drives.RESPAWN_S` is module state, not pickled; fixed `104b1482`). Units 1–3 RESUMED seg 1 from their own seg-0 carries on a later pin holding the fix (`S2M_RESUME`, `10466c49`), each carry checked against the seg-0 receipt (seed, decisions); the dead seg-1 records were moved unread to `segments/dead_seg1_61c69a41/`. Units 1–3 therefore ran on two pins (61c69a41 for seg 0, ≥ 104b1482 after). (3) ruling 209 (12-14) — units 1/2 COUNT: both losses were machine faults that killed every cell alike before any read, so no seed was chosen by its outcome; their relaunch allowance is spent (any further cut on units 1–3 → `--void` by name). `stage2_read --bmem-half` also PRINTS its statistic with 3001–3006 left out, labelled "sensitivity, decides nothing".

**What is frozen (and what a launch from this pin may run):** arm **S2-B** (brain B + K1, `ent_coef="auto"`, `terminal_obs="dying"`, world `s2`, eye `bins16` on the kind paint) on seeds **3001–3021**, 1,000,000 decisions a life-run, and the floor **S2-F-blind** on seeds **3001–3005** — nothing else. The ten lines of `stage2_freeze_sheet.md` that bind B are frozen at its defaults, as built in `j24_launch --variant stage2` and `experiments/stage2_read.py` at this commit:
- S24 eye = bins16 (BY VERDICT: J30; J38 read NOT SHOWN for the challenger). S4 dark eye ρ = 1/500, D ∈ {8, 16, 32, 64}. S9 seeds 3001–3021, never lived. S20 + S11 floor = F-blind on 3001–3005, the only floor on B's chains. S10 timing measured 12-06 (15.6 kernel-h a unit).
- S1 θ_late: late meals a life (lives starting ≥ 500k) against 2 × the F-blind mean. S18 looks: look 1 = seeds 3001–3010, look 2 = all 21. S19 test: permutation on per-run late meals a life, α 0.025 a look; Boschloo on eating counts printed beside, deciding nothing. S21 a run with no late life is refused by name. Gates 1 and 2, row 4 (K1), row 13 (the dark-eye floor), row 14 (n 21) as the sheet's "Answered".
- Lost cells: one relaunch a unit; a seed not whole after it is VOID by name and the read states its n. A read happens ONCE per look.

**What is RULED but NOT frozen (no seed of these may run from this pin):** brain A's arm — as reproduced (A2-off), n 21, T 1M, B's looks, equal n so the test above stands; if a later sitting cuts A's n the primary test is Welch t (ruling 187) — stamped by a sitting after A's pilot is read (gate 4, J37). B-mem — B-7d's shape (GRU, ratio 0.25, chunk 128 / burn-in 32) and the sheet's defaults S12–S17, S22 (ruling 188) — stamped after one timing kernel in his world (J45). The battery (S6, S8) — after it is priced (J46). Until those stamps, every `OPEN:` and DRAFT heading below that concerns A, B-mem or the battery stays a draft; every line below that concerns B is superseded by this block wherever they differ.

**What B's half can and cannot say alone:** whether B clears its own bar (S1) in the race world, and B's per-run numbers for the A-against-B test. It names no brain. NOT_DISTINGUISHED is a possible verdict of the pair and the record predicts B ≥ A on visible food at 1M (§8); the battery and memory rows break a tie (ruling 137).

**History (the draft this freeze stamps): DRAFT, text only, bound nothing until 12-06.** Written 2026-11-20 by a JACK slot
(Kaggle 5/5, no order could launch). Revised 2026-11-28 13:15 (J31 (2)+(5): the race world's memory condition — a dark-eye probe with a keep-heading floor memoryless B must not beat; every OPEN listed with its one row). Revised 2026-11-28 (J31 (1)+(3): ruling 137's verdict clause written into the decision table — no seat on the visible-food race alone, the battery's memory and delayed-reward rows and B-mem read beside it; ruling 138's death observation written into the arms). Revised 2026-11-26 (J27: B = forge keep setting, B-mem arm, free-cloud cost table, OPEN rows; the Mac struck). Revised 2026-11-21 12:45 (ORDERS Next-up 1):
ruling 65 written in (mark, gate, futility and decision table read the LATE
half; "reached then lost" beside), ruling 68 written in (B's gate lists row 5
as a named miss), E2c's reading and ruling 64 put into gate 1. No seed of any arm below exists. The
Director freezes it; every `OPEN:` line is a choice left to that sitting.
Sources: `docs/research/STAGE2_PREDICTION.md` (the prediction, §n = its
sections), PUBLISHED_PRIORS §8 (test method) and §9 (battery), PLAN stage 2,
`docs/research/PILOT_B2.md` §4 (pilot 2's reading). Nothing new was read or run.

## The question (PLAN stage 2)

In his own world, at 1,000,000 decisions, which brain learns to live — A
(Dreamer-style world model, `experiments/brain_a/`) or B (the forge's keep setting on the reproduced
replay learner, J27 (1); B-mem, the same with memory, beside it) — and does each show the advantage the record predicts for it?
A home-made arm enters only if it passed both rows with one setting (J3,
ruling 59); none has today.

## Gate — this rule does not run until ALL hold (each a ready-list line)

1. **B eats somewhere in his world — in the LATE half of its run (ruling
   65).** Pilot 2 (16 rays, fixed α 0.1, 300k): every learner arm SLIDES /
   NEAR RANDOM, 0 sustained lives, late meals/life 0.08–0.16 vs
   never-learning K-lr0 0.82. E2c (25/25 read, ORDERS 11-21): handed the
   direction to food, B reaches whole sustained lives (4/5 fixed α, 3/5
   `auto`; a sense carrying nothing 0/5) — **and in 10 of 10 food runs has
   stopped eating by the end.** Under ruling 65 that is "reached then lost",
   NOT "eats": **gate 1 is unmet today.** STAGE2_PREDICTION §2: "If J11
   finds no setup where B eats, … stage 2 is premature." It waits on:
   - **the eye** (J17, `row128_vs_rays16.md`): a setup where B reaches food
     without being handed the direction, read on the late half; and
   - **keeping** (forge round 1, J18): a B setting whose late-half lives
     stay sustained on E-food.
   Both met → stage 2's world = that eye + that setting, B at
   `ent_coef="auto"` (ruling 64) unless round 1 seats another keep setting.
   Either missing → stage 2 does NOT start: a 1M race where no brain is seen
   still eating at the end compares two floors (and two forgettings).
2. **A reproduced** its three rows (J14: A1–A3 in band) and smoke-passed in
   his world (`in_world.py` DONE clauses (1)–(4) at ≥ 20k on the GPU). A
   miss on any row → fix A; stage 2 does not run with an unreproduced A.
   Today (11-21): A1 PASS, A3 PASS, A2 a named MISS at 100K (393.3 vs
   438–518, in band at 200K) — open until J14 (b)'s A2-v1S (size S) reads.
2b. **B reproduced (ruling 68).** Rows 1b, 2b, 3, 3b stand. **Row 5 is a
   named miss** (rule `0bf84989`: library arm 833.8 vs 841.7–864.3 at
   k = 15, one seed of 15 at 643.6; ours 862.6, not counted). Nothing of ours
   is in the library arm, so it orders no fix and does not block this gate;
   it is printed beside B's rows in every stage-2 report. **Row 6 has read
   (11-22): 6a swingup_sparse a named MISS (library 541.1 vs 726.9–826.1),
   6c reacher-hard a named MISS (824.9 vs 905.7–1000), 6b reacher-easy
   REPRODUCES (library 953.7, ours 958.1).** **Row B-6c-2 (11-25, ruling 70's
   one re-registration, fresh s5–9, stream-100): lib REPRODUCES reacher-hard,
   933.8 in 905.7–1000, ctrl ≤ 7.6** — 6c stays a named miss beside it.
   Rows 5, 6a, 6c are listed here
   as named misses and their extensions are not run (ruling 81). With three
   of the library recipe's last four rows missing on our apparatus, **B does
   not enter stage 2 until J19's reading is written** (`KNOWN_ANSWERS.md`
   B-6, addendum 11-22 07:25: OUR EVAL / AN EXPLORATION DRAW / WIN-THEN-LOSE
   / UNCLASSIFIED, per task, from the cause twin's saved models).
   **Gates 2 and 2b, one line a row (11-25, from `KNOWN_ANSWERS.md` § "Where
   each brain stands"; that table is the source — this block copies it, rules nothing):**
   - A1 cartpole_balance 1m — in band (782.3 / 984.1) → holds
   - A2 cartpole_swingup 1m — named miss at 100K (393.3 vs 438–518) → OPEN
   - A2-v1S size S — named miss ABOVE (610.0 / 835.3) → does not close A2
   - A2-v1S-enc matched size S — frozen, not run (5.0 T4-h a seed; Kaggle GPU from 11-28) → gate 2's open line
   - A3 ball_in_cup_catch 1m — in band (956.1) → holds
   - A smoke in his world — (1)–(4) hold → holds (not a record row)
   - B 1b Pendulum — in band (lib −309.3, ours −302.0) → holds
   - B 3 / 3b MountainCarContinuous — in band (lib 5/5, ours 5/5) → holds
   - B B-5 cartpole-swingup — named miss (lib 833.8) → listed, not blocking (ruling 68)
   - B B-6a swingup_sparse — named miss, the learner's (lib 541.1) → listed, not blocking
   - B B-6b reacher-easy — in band (lib 953.7, ours 958.1) → holds
   - B B-6c reacher-hard 10-ep — named miss (824.9) → listed beside B-6c-2
   - B B-6c-2 reacher-hard, re-registered — in band (lib 933.8) → holds
   **Gate 2 today: OPEN on A2 at the published size (A2-v1S-enc). Gate 2b: the reproduction rows
   hold; B's stage-2 entry still waits on gate 1 (J22 closed B on the wide eye for stage 1, 11-24).**
3. **The harness's thirteen self-checks** (PRIORS §8 "Reproduce first"
   #1–#13) pass through the real pipeline, each with its named test.
4. **The 20-run pilot** (PLAN: "the number is set by a 20-run pilot") is home
   and has frozen: T, θ, W, between-arm correlation (pair or not), and n.

## Arms

| arm | role | runs |
|---|---|---|
| `A` | candidate | n (pilot sets it; ≥ 20 unless the pilot proves fewer suffice — "fewer runs is not" a shortcut, PLAN) |
| `B` | candidate — **the forge's KEEP setting once round 1-L is read** (J27 (1); the BRO / SimBa / MR.Q class, PRIORS §1 "B+"), never plain SAC: on 40 tasks plain SAC reads IQM 0.007 / 0.316 at 100k / 1M vs BRO 0.254 / 0.945 (§1, 2405.16158), and at rung M plain was the ~6% floor vs resets 84% / TQC 82%. `OPEN:` which keep setting, until 1-L's read | n, same world seeds |
| `B-mem` | candidate — **B's keep setting + a recurrent core** (J27 (2)): A has a GRU and B has none, so A vs B alone confounds memory with the world model. The record's form: recurrent SAC/TD3 (Ni 2021, 2110.05038: LSTM-128, separate actor/critic encoders, whole-episode sequences; PRIORS §5 row 7, §28 "smallest: recurrent TD3/SAC, 64 units"); on Craftax-classic a GRU added +8.1 points at no extra time and beat a 201M DreamerV3 at 1M (55.5 vs 47.2, §1, 2502.01591). Replay stores the recurrent state, burn-in, never crosses a death (§6, R2D2/R2I). **Its known-answer row, named now: `B-7` velocity-only Pendulum, recurrent SAC, Ni's configuration, 51,000 steps** — band from the figure (separate arm ≈ −170 at 50k; the "−168.6 ± 3.5" is UNVERIFIED, §5 row 7 correction), shared-encoder arm the must-be-worse comparison. Row `B-7` in `KNOWN_ANSWERS.md` **REPRODUCES** (11-28: arm −172.6, twin −1490.2) — the recurrent core is `experiments/brain_b_mem.py`. **The race's memory control is the CHUNKED form** (`--chunk 64,32`: stored LSTM state at each 64-step window's start, 32 steps burn-in; ruling 157) — row **B-7c REPRODUCES** 12-03 (J39: arm −175.3, seeds −174.5/−172.2/−196.4/−158.2, twin −1490.2), because a 1M-decision life cannot be replayed as one window | n, same world seeds |
| `B@A-ratio` | B at A's update ratio — the matched-update control (§8 "World model vs model-free") | 5, reserve, only if A wins |
| `random`, `statue` (noop), `A-lr0`, `B-lr0`, `B-mem-lr0` (never-trains twins) | floors — **must fail**: ≤ 1 success in total across them, else VOID | 3 each |
| `B-shuffled` | shuffled-input learner — must fail (content, not width) | 5 |
| `forager-f4` (hand forager, body eye + body motor; WORLD_CARD J12 (2′) 20/20, 7.53 meals/life at d 0.75 — on the row128 eye; on the row128 eye. bins16 row, J31 (b) 12-05 `j31_bins_ceiling` (pilot, box): the bins forager in S2-B's world, seeds 4201–4203 × 3 lives, 29.4 floor meals a life / 3.27 per 1k decisions, 9/9 lives to the cap; shuffled-bins twin 1.0 a life, 3/3 starve. ANSWERED — see freeze sheet S3) | ceiling — **must pass**, else VOID | 3 |

**Death observation, every arm (ruling 138).** Every arm's world passes
`terminal_obs="dying"`: the death step carries the dying body's needs and
proprio, not the reborn body's (`tests/test_death_interface.py`; the control
`reborn` fails). Where the world hands a sense (`pilot_b2`'s `handed`
cells), `HandedSense(death_extra="dying")` too (`tests/test_handed_death.py`).
J30 and round 1-L ran `reborn` (harmless to SAC's terminal-masked target, not
to a world model that learns from the death step); no arm here does.

Fresh seeds, never used in pilot or tuning (§8 Selection: 4–5× worse on
fresh seeds). No seed replaced; NaN and crashes are outcomes. Runs analysed
= runs launched.

## Primary outcome and test (ruling 65 over PRIORS §8)

- **Primary (ruling 65): the LATE half.** Per run, the share of lives
  STARTING at decision ≥ T/2 (= 500,000) that are SUSTAINED (ruling 22's
  mark, as J17 and forge round 1 read it); tiebreak late meals/life. A run
  "eats" iff that share clears θ_late, set by the pilot with the floor
  arms' late-half rate computed BEFORE (as pilot_b2 `rule-inputs` did).
  `OPEN:` θ_late, and whether θ is §8's 5 meals/life or SUSTAINED.
- **Reported beside, NOT read ("reached then lost"):** decisions until W
  consecutive SUSTAINED lives (§8's time-to-event, censored at T =
  1,000,000), first and last capped life, and the drop from the run's best
  window to its late half. A brain that eats at 50k and starves at 1M does
  not win on this column.
- Test: A vs B on the per-run late-half share, two looks (n/2 and n per
  arm), each at α 0.025; `OPEN:` permutation test on the share or Boschloo
  on runs that eat (§8 copies log-rank for time-to-event, which ruling 65
  demotes to the beside column; its permutation log-rank is still printed).
  Futility at look 1: ≤ 1 run eating in its late half in both arms → "not
  learnable to the end at this budget" (said so, no brain seated on
  eating). Floors: late-half eating only (≤ 1 across all floor runs).
- "Not distinguished" is written now to mean: **the eating race does not
  choose; the battery and the added sense do** (PLAN), then cost.

## The battery (STAGE2_PREDICTION §3; each with a must-fail control)

Run by both brains at the published budget, with the published random arm
as the control that must fail. Predicted ordering written now:

| task | prediction | counts toward A's advantage? |
|---|---|---|
| bsuite catch / cartpole | tie; random 0.00/0.04 must fail | harness only |
| deep_sea | both fail | no — no separation expected |
| mountain_car | tie | no |
| umbrella_length / discounting_chain | A ahead (0.78/0.40 vs 0.39/0.25) | **yes** |
| memory_len / memory_size | A ahead (0.65/0.59 vs 0.04/0.00) | **yes** |
| umbrella_distract | A ahead (0.74 vs 0.30) | yes |
| DMC swingup @100k | B ahead (835 vs 478) | B's advantage |
| an added sense (mid-life) | no published number — inference only | the tie-breaker; `OPEN:` its task and must-fail control (needs the eye, PLAN ready-list last line) |

"Shows its predicted advantage" = beats the other brain on the bsuite score
of that task with the seed count §8's power table needs for the published gap.
`OPEN:` seeds per battery task (the memory gap 0.65 vs 0.04 is large; the
distraction gap needs more).

## The race world's memory condition (ruling 137 (b), J31 (2) — DRAFT; nothing built or run)

**Three forms weighed against the record (PRIORS §6, §9; long form
`$N/capability_battery.md` §3, `$N/memory_sleep_continual.md`):**
- *Food that goes behind a wall* — REJECTED: on POPGym "the MLP received
  the highest score on almost all navigation tasks, beating all memory
  models", because wall-following covers a maze without memory (2303.01859);
  the memoryless arm is expected to PASS by search, so no control would fail.
  It also needs new walls in the locked world files.
- *A remembered place across a life* — REJECTED: with places fixed, weights
  trained from replay carry "where the tree was" and a recurrent agent with no
  store reaches human level (Mirowski 2017, 1611.03673) — a memoryless arm
  passes by weights; with `random_layout=True` (every race run) the layout is
  re-drawn every life, so nothing across lives is rememberable, and with 16
  rays and no heading re-localising after rebirth has no published example.
- *A cue, a delay, then the meal* — CHOSEN, in the in-world form the record
  names: Animal-AI's level 7, "acting through lights-out periods"
  (2312.11414: Dreamer-v3 above chance on it, PPO "at or near to chance",
  25M pixel steps, text only, no number), built on the passive T-Maze's
  single axis (memory length D with credit length 1; best memoryless return
  0.5 by construction, Ni 2023, 2307.03864).

**The form.** During the race's own training and evaluation, at random
decisions (rate ρ a decision, `OPEN:` ρ; inference 1/500) the eye reads
DARK — every eye channel set to its no-hit value — for D decisions;
needs, proprio, touch and the mouth stay on. The cue is the food seen at
onset. D is a difficulty axis, never one pass mark (the battery rule,
`$N/capability_battery.md` l.705/726): D ∈ {8, 16, 32, 64}, drawn per
blackout. World option, NAMED NOT BUILT: `jack_env.py`
`eye_blackout: Optional[tuple[float, tuple[int, ...]]] = None` (ρ, D set);
`None` = today's world byte for byte (the option rule; a planted test that
the default equals today's stream comes with it).

**Score (per blackout begun with a floor food inside ray range).** Distance
closed to THAT food over the dark window, divided by its onset distance
(1 = reached it in the dark; ≤ 0 = moved away). Per run, the mean over
blackouts in the LATE half (ruling 65), by D.
RE-REGISTERED 12-02 (J34 (2), before any brain was scored; the planted
perfect-memory script FAILED to clear the floor on the text above BY
CONSTRUCTION, `2edd12bb`): (i) the target is the nearest floor food
EDIBLE at onset — an eaten food stays put on its 66.9 s cooldown, so the
old text counted a food the body was touching and could not eat; (ii)
score = min(1, (d0 − d_end) / min(d0 − R_CONTACT, V_STEP·D)) — the share
of the distance the body COULD close in D decisions, not of d0 (the body
closes ~0.06 m a decision; keep-heading's windows open ~5 m out, so the
raw share caps a perfect memory near 0.1–0.4). d0 ≤ R_CONTACT is not
scored. V_STEP 0.0635 m and R_CONTACT 0.679 m are measured medians on
J30's sighted cell (seeds 2101–2103, `experiments/memory_floor.py`),
FROZEN; the raw share is kept on every row beside it.

**The floor that must not be beaten by sight-free motion (the must-fail
control).** `keep-heading`: a script with no memory that, from the dark
step on, repeats the last lit action. Memoryless `B` must NOT beat it at
D ≥ 16 (per-run means, B's late half vs the script on the same frozen
onsets): if it does, motion state carries the cue and the condition is
VOID — it then measures momentum, not memory. A second floor: each brain's
`-lr0` twin.

**Published number for each class (memory length it should hold):**
| arm | record | predicted here |
|---|---|---|
| `A` (GRU-RSSM, 64-step training chunks) | bsuite memory_len 0.65 = success to ~25 steps; R2I: DreamerV3 learns dependencies "up to 30 environment steps"; chunks shorter than the dependency give zero (R2I, 2403.04253) | beats keep-heading at D 8–32, not at 64 |
| `B` (no core) | memory_len 0.04, memory_size 0.00 | ties keep-heading at every D ≥ 16 (that tie IS the control) |
| `B-mem` (LSTM-128, Ni) | recurrent A2C memory_len 0.70 (30-step window); LSTM falters at T-Maze 250; recurrent SAC Key-to-Door 0.996 at 4M (2110.05038); ours B-7 REPRODUCES | as A at D ≤ 32, IF its replay chunk ≥ D — `OPEN:` B-mem's port trains on whole 200-step Pendulum episodes; his lives run 10^3–10^4 decisions, so chunked stored-state replay with burn-in (§6, R2D2 40 of 80) must be built and pass B-7 again first |

Read beside the battery's memory rows, in the same verdict (ruling 137):
an arm "holds the dark" at D iff its late-half score beats keep-heading's
in ≥ the share §8's power table needs for the gap the pilot measures
(`OPEN:` that share, from the validation row below).

**Cost.** The probe rides the race's own runs: no extra training run; the
eye is dark ≈ ρ·E[D] ≈ 6% of decisions at ρ 1/500 (inference), which lowers
every arm's eating alike. Before the race, ONE validation row that can
fail: J30's sighted cell + `eye_blackout`, memoryless B vs keep-heading, 3
seeds × 500k ≈ 3 kernels × 6.5 h ≈ 20 kernel-h (J30's timing), and
B-mem the same 3 seeds once its chunked replay passes B-7 (timing cell
first, ruling 86). If memoryless B beats keep-heading there, the form is
re-drawn before any race seed (VOID before evidence, not after).

## Decision table (PLAN, verbatim in effect)

**Ruling 137 (owner, 11-28) — binds every line below.** No brain takes the
seat on the visible-food race alone. The verdict reads, in the SAME report
and the same sitting: the eating race (primary above), the battery's memory
rows (memory_len / memory_size) and delayed-reward rows (umbrella_length /
discounting_chain), and the race world's own memory condition (§ "The
race world's memory condition" above — the dark-eye probe, with its
must-fail floor). `B-mem` is read beside `B` on every one of them, so a win by A
on memory is not credited to the world model when a recurrent B matches it.
A brain that wins the eating race and loses every memory row is NOT seated
on eating; the line below that applies is the one the memory rows select.

"Eats" below = eats in the late half (ruling 65) everywhere.

- A passes known answers + eats within budget + shows memory/delayed-reward
  advantage; B does not eat → **A**.
- B eats, A does not, or A shows no predicted advantage → **B** until
  evidence says otherwise.
- Both eat, eating race not distinguished → battery + added sense decide;
  still tied → cost and simplicity (B).
- Neither eats by T → no seat moves; "on this world, at this budget, as
  configured".
- Any floor arm succeeds more than once, or forager-f4 fails → VOID.
- Either brain reaches and loses (beside column crosses, late half does
  not) → it does NOT eat; the loss is named in the report as the forge's
  KEEP problem, not hidden in a mean.

## Settings that differ from the published recipes (to be filled at freeze)

- A: `size1m`-class net, 10–100× below any published Dreamer score (§2);
  replay ratio as J14's rows ran it (512, `rows.py:42`); compute `32-true`
  where the official is float16. B: the forge's keep setting (1-L), fixed
  0.1 entropy has no published precedent (§19). B-mem: Ni's LSTM-128 vs
  Craftax's GRU-256 — `OPEN:` which, raced on `B-7` first. World: movement
  drain 2–3× basal, no published eater lived under it (§13). Each is a
  reason a miss is weak.

## Cost — FREE CLOUD ONLY (J27 (3), ruling 113: the Mac is parked; every Mac hour struck)

Free compute = Kaggle GPU, **30 T4-h a week, expiring weekly**, one
session ≤ 12 h (a longer seed is a carried chain, `save_life`). B and
B-mem run on Kaggle CPU kernels and the box (forge rung M: 300k × 5 seeds
inside round 1's 720 core-h; 1M ≈ 3.3× a seed (inf)) — they spend no GPU
quota. A's per-seed hours are §1's table, inference from two of our
timings (5.0 T4-h per 100k at size S; `rows.py:46` size1m 25.9 steps/s):
**1M decisions ≈ 50 T4-h a seed at size S, ≈ 11 T4-h at `size1m`.**

| A arm, 1M decisions | runs | T4-h a run | T4-h total | weeks of the 30 h quota |
|---|---|---|---|---|
| size S, ratio 512 — the race (n = 20) | 20 | 50 | 1,000 | **33.3** |
| size S — `A-lr0` floor (no updates; full cost an upper bound) | 3 | ≤ 50 | ≤ 150 | ≤ 5.0 |
| size S — A's half of the 20-run pilot | 10 | 50 | 500 | 16.7 |
| **`size1m`, ratio 512 — the race (n = 20)** | 20 | 11 | 220 | **7.3** |
| `size1m` — `A-lr0` floor | 3 | ≤ 11 | ≤ 33 | ≤ 1.1 |
| `size1m` — A's half of the pilot | 10 | 11 | 110 | 3.7 |
| ~~`size1m` at ratio 64~~ STRUCK — OPEN 1 MISSED 11-28 (only if OPEN 1 holds; ~8× fewer updates, inference) | 20 | ~2–3 | ~40–60 | ~1.5–2 |

**What the quota affords:** size S does NOT — pilot + race + floor ≈ 55
weeks of the whole quota, and one seed (50 h) is more than a Kaggle week.
**`size1m` does, barely:** pilot + race + floor ≈ 12 weeks if A takes the
whole quota and nothing else (ear, A2 rows, forge) spends a GPU hour; at
half the quota ≈ 24 weeks. The catch: `size1m` has NO published score
anywhere (§1 "does not answer" 3) — our A1–A3 are the only rows, and A2 at
the published size S is still open (gate 2). The affordable A is the
unreproduced A. PLAN's shortenings that survive without the Mac: shorter T
for all arms, a lower A update ratio (OPEN 1), a free-running learner —
never fewer runs (§8).

**A's arm PRICED — MEASURED 12-05 (J37 (1); kernel `jack-ladder-1796466596`,
pin `c6d0de5a`, `in_world(world="s2", preset="a2off")`, seed 0, Kaggle T4;
`/data/jack-logs/brain_a/in_world/a_timing_s2_a2off.json`).** 20,000
decisions in 1,314.6 s wall, rc 0, clauses steps/learns/no_nan all true
(world-model loss 22.1 @2k → 4.10 @20k); meter charge 1,580.6 s (≈ 266 s
session overhead); **peak GPU memory 1,071 MiB** (132 nvidia-smi polls).
Rate 15.21 decisions/s over the whole cell; 13.69 if the 2k warm-up cost
nothing (the conservative steady rate) → **65.7–73.0 s per 1k decisions.**
The table above (11 T4-h at `size1m`, inference) is superseded for the
A that REPRODUCED:

| A2-off in his world (s2) | T4-h a run | runs | T4-h total | weeks of the 30 h quota |
|---|---|---|---|---|
| 1M life (a 2-session carried chain: > 12 h) | 18.3–20.3 | 21 | 383–426 | **12.8–14.2** |
| 300k pilot life (J37 (2)), one session | 5.6–6.2 | 3 | 16.7–18.5 | 0.6 |

Not measured, so not priced: two lives on one 2 × T4 session (1.07 GiB
each fits; the Kaggle session's 4 CPUs would be shared by two worlds —
an untested halving of the meter). No published A number at this size.

## OPEN — each with the one cheap row that answers it (J27 (4); nothing run)

1. **Does ratio 64 hold A's score on proprio?** No ablation exists (§1
   "does not answer" 2; Crafter 64 → 16 ≈ −20%, read off a figure). Row:
   one A2 (cartpole_swingup) row at ratio 64, ~1 T4-h a seed (inf), 5
   seeds vs the A2-v1S-enc band. Prediction (§1): in band at 500k, a miss
   at 100k. If it holds, A's race cost falls ~5–8× (table's last line).
   **READ 11-28 (J28, `prereg/a2_ratio64.md` § READ, frozen judge): MISSES.**
   A1 cartpole at ratio 64, 200K: s20/21/22 282.3 / 275.9 / 316.1 vs band 932;
   never-trains twin 288.2 — no measurable learning in ≈ 6k updates. The cost
   table stays at ratio 512; its `size1m` ratio-64 line is struck (its
   condition failed).
2. **Mixed precision for A on a T4.** sheeprl's maintainers read 114 → 32
   ms a gradient step on an A100 (issue 336); fp16 on a T4 is unmeasured.
   Row: a 20-minute timing cell — `rows.py` size S `16-mixed` vs `32-true`,
   same seed, steps/s and the first 5k losses side by side.
   **READ 11-28 (J28 cell 2, Kaggle `jack-ladder-1795836553`, raw
   `/data/jack-logs/brain_a/rows/fp16_timing.json`):** `32-true` A2-v1S-enc
   s10 = **165.3 s per 1k decisions** (sps_train 3.04; 4.55 h a seed
   projected). `16-mixed` **crashed at the first update**: Lightning
   `amp.py unscale_gradients` → `NotImplementedError: Gradient clipping is
   not implemented for optimizers handling the unscaling` (sheeprl's
   world-model `clip_gradients`). fp16 is unmeasured, not slower; the table
   stays at fp32. Billed 0.66 h vs 0.5 declared.
3. **B-mem reproduces** (`B-7` above): one Kaggle CPU kernel, 5 seeds ×
   51k steps, before `B-mem` is a candidate.
   **DONE 11-28 (J29):** B-7 REPRODUCES — `experiments/brain_b_mem.py`
   (port of `pomdp-baselines@e7c19c32`, separate LSTM-128 SAC), 4 seeds,
   arm −172.6 in −190.9…−154.5; memoryless twin −1490.2. `B-mem`'s
   recurrent core is that file; it enters as a candidate (draft — a sitting
   freezes this page).
4. **Which B keep setting** — round 1-L's read (J18), not this page.

### Every `OPEN:` still on this page, with the one row that answers it (J31 (5), 11-28)

| # | open line (where) | the one cheap row | cost | waits on |
|---|---|---|---|---|
| 4 | B's keep setting (Arms `B`) | round 1-L look 1, the frozen keep rule (J18) | 0 new (running) | g1-5/6/7, ≈ 11-29 |
| 5 | gate 2: A at the published size (Gate 2) | A2-v1S-enc seeds 10–12, scored once (J14) | 0 new (seed 12 queued) | seed 12 |
| 6 | the ceiling on the race's own eye (Arms `forager-f4`) | the hand forager on `bins16`/kind paint, body frames, 3 seeds × 1 life-set — a box row, no learner | < 15 CPU-min (inf) | nothing |
| 7 | θ_late, and SUSTAINED vs 5 meals/life (Primary) | `pilot_b20` (J32) gives the late-meal spread and the blind-twin floor; floors' late-half rate computed BEFORE, as `pilot_b2 rule-inputs` did | in J32 | J32's freeze + run |
| 8 | permutation on the share vs Boschloo on runs that eat (Test) | none to run: a choice for the sitting; `pilot_b20_read` already carries an exact Boschloo equal to SciPy's | text | sitting |
| 9 | the added sense: task and must-fail control (Battery) | none on record (PRIORS §9 "last 10%" design is inference): one draft row, the switch-on design with a same-shape noise channel as the must-fail twin | text | the eye's stage-1 seat (J30, held) |
| 10 | seeds per battery task (Battery) | §8's power table on each published gap (memory 0.65 vs 0.04 large; distraction 0.74 vs 0.30) — arithmetic, no run | text | nothing |
| 11 | B-mem core: Ni's LSTM-128 vs GRU-256 (Settings) | race both on `B-7` (velocity-only Pendulum, 4 seeds, 51k) — the GRU arm only; LSTM is home | 1 Kaggle CPU kernel | a free session |
| 12 | B-mem in his world: chunked stored-state replay + burn-in (Memory condition) | build it, re-pass `B-7` with chunk 64 / burn-in 32 on the same frozen band | **BUILT 12-02 (J34 (4))**: `c["chunk"]=(64, 32)` in `brain_b_mem.py`, `tests/test_brain_b_mem_chunk.py` PASS; default path bit-equal to HEAD. **Priced on the box:** 0.351 CPU-s an update vs 1.578 whole-episode → **5.0 CPU-h a seed** (whole: 22.4) → 5 seeds ≈ 25 CPU-h = 5 Kaggle CPU kernels × ~5 h at 1 thread, 1 segment each. Risk said now: 32 trained steps a sequence vs 200 (6× fewer TD targets an update) — a miss is possible and would be the setting's, not the band's | a launch order (not launched) |
| 13 | ρ and the "holds the dark" share (Memory condition) | the validation row: J30's cell + `eye_blackout`, memoryless B vs keep-heading, 3 seeds × 500k | ≈ 20 kernel-h | `eye_blackout` built + its default test |
|  | **13 READ 12-03 (J34, ONCE, frozen `memory_floor.md` `a6750e5f`): FLOOR STANDS.** | late-half gap B − keep-heading per run (s2101/2102/2103): D16 +0.071 / +0.102 / −0.006; D32 +0.139 / −0.266 / −0.289; D64 −0.107 / −0.685 / −0.489 (D8 +0.047 / −0.097 / −0.015, not judged); 0 of 3 over 0.20 at any D; every cell n ≥ 59 late windows. Keep-heading's own late means sit −0.14…+0.06, so the floor is near zero; spread of the gap at D16 0.11, D32 0.43 — that is the measured noise. Memoryless B falls BELOW the floor as D grows (B D64 −0.14 / −0.68 / −0.49). Read: `/data/jack-logs/memory_floor/read.txt` | 3 Kaggle CPU kernels, 1 segment each (19.9 ks) | — |
| 14 | n a arm for the B side (Seeds) | **ANSWERED by J32 12-02 (HOLDS, 20/20, share 1.00, CI 0.83–1.00):** 80 % power, exact Boschloo 0.05 — worse arm 0.7 → 21, 0.6 → 13, 0.5 → 10 a arm, computed from the point 1.00 (larger from the CI floor 0.83 — the sitting picks which); B arm at 1M ≈ 4.4–5 Kaggle CPU kernel-h a run (pilot_b20 § Compute: 25 runs ≈ 110–125 kernel-h) → 10 / 13 / 21 runs ≈ 45–50 / 57–65 / 92–105 kernel-h | read | sitting |

Rows 1–3 above are closed (1 MISSES, 2 unmeasured — fp16 crashed, fp32
stands; 3 DONE). Cheapest first: 10, 8 (text), 6 (box), then 11, 12, 13.

## J31 (1), 12-04 — the OPEN lines a read now answers, and what is left (DRAFT; ruling 168: built before the freeze, moves no term)

Every line below cites the read that answers it; nothing was run for this
block. The freeze stays a sitting's (ruling 168).

**Answered by a read (the sitting copies these into the frozen text):**
- **Gate 1 — B eats in the late half: MET.** J32 (`pilot_b20.md`, read once
  12-02 at pin `01d1857a`): B + K1 resets on J30's sighted cell (`eye="bins16"`,
  `paint="kind"`, body frames, `terminal_obs="dying"`), 1M decisions, late
  meals a life (lives starting ≥ 500k) **33.20 ± 3.29** (25.89–39.10) vs blind
  twin 9.09 → bar 18.17; **20/20 above**, share CI 0.83–1.00 (`KNOWN_ANSWERS.md`
  l.1221, `WORLD_CARD.md` l.836). Stage 2's world = that cell (the eye seat
  held BY VERDICT, J30; J38's race may move it — the race freezes on the eye
  that holds the seat on the day of the freeze).
- **Gate 4 — the 20-run pilot: HOME for B's side** (J32 = the PLAN pilot for B;
  A's half has no pilot and none is affordable before A clears gate 2 — see
  OPEN S2 below).
- **n a arm (row 14): 21** (ruling 155; from J32's point 1.00 against a worse
  arm at 0.7, §8's formula, 80 % power, exact Boschloo 0.05). Large
  differences only — stated in PLAN's honest limits.
- **Row 12 / B-mem in his world: BUILT AND RE-EARNED.** `--chunk 64,32` (stored
  LSTM state at each 64-step window, 32 burn-in) — row **B-7c REPRODUCES**
  12-03 (J39, ruling 157): arm −175.3 in −190.9…−154.5, twin −1490.2. The
  race's `B-mem` arm is `brain_b_mem.py` with `chunk=(64, 32)`.
- **Row 13 / the dark-eye floor: STANDS** (J34, `memory_floor.md` `a6750e5f`):
  memoryless B beats keep-heading by > 0.20 in 0 of 3 runs at any D; it falls
  below the floor as D grows. The memory condition is not VOID by momentum;
  measured noise of the gap: sd 0.11 at D16, 0.43 at D32.
- **Row 8 — the test: Boschloo exact on runs that eat** is what every frozen
  read of this lane now uses (J32's sizing, round 1-L's Test A, ruling 153),
  and n 21 was computed for it. Proposed for the freeze (a sitting's to stamp).

**Still waiting on a read (no default needed — the read decides):**
- **Row 4 — B's keep setting: ANSWERED 12-04 12:45 — B's keep: K1, BY
  VERDICT.** J18 read once (`r1L_late_read`, all 20 runs): log-rank look 2
  NOT_DISTINGUISHED (p2 0.5912), Test A A_DIFFERS_LATE — K1 keeps eating late
  on 10/10 seeds (0.86–0.97), plain B on 0/10 (0.00), Boschloo p < 0.0001.
  The race's `B` = K1 (FORGE.md 12-04; KNOWN_ANSWERS r1L look 2 row).
- **Gate 2 — A reproduced: ANSWERED 12-05 02:25Z — MET.** J37 (A2-off,
  `a2_official.md` FROZEN `530e8aa3`) scored ONCE: 3-seed mean @200K **851.8**
  in 752.6–870.2 (s30 853.3 / s31 844.7 / s32 857.3), lr-0 twin 34.3 → 
  **REPRODUCES** (KNOWN_ANSWERS A2-off row). A is cleared for stage 2 at the
  current preset; A's arm is priced from its 45-min timing cell in his world (J37's next slot).

**Still OPEN — each with the default this lane proposes and its reason:**

| # | open line | proposed default | reason |
|---|---|---|---|
| S1 | θ_late: SUSTAINED share vs late meals a life | **late meals a life vs 2 × the blind twin's mean** (J32's bar shape: 18.17 today), a run "eats" iff above | the only form any read has fired on (J32 20/20, twin 0/5 above); the SUSTAINED mark has never been read at 1M on this cell; floors computed BEFORE, as J32 did |
| S2 | A's side: n, T and pilot | **A at `size1m`, n 21, T 1M** (≈ 231 T4-h = 7.7 quota-weeks) — or A plays the battery and the memory condition only | size S = 1,050 T4-h, out of reach; `size1m` has no published score — the affordable A is the unreproduced A (§ Cost). A cost choice no measurement answers → the sitting |
| S3 | ceiling on the race's own eye (row 6) | **the J30/J32 sighted B itself as the must-pass ceiling** (20/20 eat), forager-f4 struck | f4 lives on the row128 eye, not bins16; a learner that has already passed on this cell 20/20 is a ceiling that can fail; the box row (< 15 CPU-min) stays available if the sitting wants a script |
| S4 | ρ (blackout rate) | **1/500**, D ∈ {8, 16, 32, 64} as J34 ran it **B-7d (12-05 16:40) REPRODUCES at chunk 128 / burn-in 32: B-mem's gradient spans 96 steps > D 64, so D {8..64} stays measurable for the memory arm.** | the floor was measured at exactly this ρ/D set; moving it unmeasures the floor |
| S5 | "holds the dark" share | an arm holds at D iff its late-half gap over keep-heading > **0.20 in ≥ 15 of 21 runs** at D ≤ 32 | 0.20 is J34's judged gap; 15/21 mirrors J32's ≥ 15/20 rule; at D32 the gap sd is 0.43, so D32 is expected to read noisy — said now |
| S6 | seeds per battery task (row 10) | **memory_len / memory_size 5 seeds; umbrella_distract and the delayed rows 10** | §8's two-proportion arithmetic on the published gaps: 0.65 vs 0.04 is ~3 sd at n 5; 0.74 vs 0.30 needs ~10 (arithmetic, unrun — the sitting may re-derive) |
| S7 | B-mem core: LSTM-128 vs GRU-256 (row 11) | **LSTM-128** (the core that re-earned B-7 and B-7c) | the GRU arm has no row; racing it costs 1 Kaggle CPU kernel and is not on stage 2's path |
| S8 | the added sense (row 9) | **out of stage 2's verdict**; the tie-breaker becomes cost (B) | no published number, no built design; ruling 137's three rows (eating, battery memory, dark-eye) carry the verdict without it |
| S9 | race seeds | **3001–3021**, never lived by any pilot or tuning run | fresh seeds (§8 Selection); `stage2_launch` refuses any other list |

**OPEN lines left for the sitting: 9 (S1–S9), plus the two reads (row 4, gate 2).**

### J31 (2), 12-04 13:40 — B's launcher BUILT (DRAFT; ruling 168: nothing launches until a sitting freezes)

- `j24_launch --variant stage2`: arm **`S2-B`** = J32's cell `B20-bins16` byte for
  byte (K1 resets 50k…950k, `terminal_obs="dying"`, bins16/kind paint, body
  frames, 1M) **plus** the race world's dark eye at J34's measured
  `eye_blackout` (1/500, D {8,16,32,64}; S4's default) — the DarkScorer and
  keep-heading shadow ride the MF carry path. Seeds **3001–3021** (S9's
  default), 3 a kernel → **7 units**; refuses any other seed, and any pin whose
  prereg lacks a line beginning `**STATUS: FROZEN` (this page today says
  `**Status: DRAFT`) — **the freeze must write that exact line**.
  `tests/test_j24_launch.py` stage2 test; mutant (seeds onto J32's 2001–2021) caught.
- **Price (measured, J32's own units, same cell, 3 a kernel, 1M):** 11.2–14.9
  kernel-h a unit (mean 13.2, 2–3 sessions chained) → B ≈ **92 kernel-h ≈ 3.8
  seat-days**; on 5 Kaggle CPU seats ≈ 2 waves ≈ 1.2 days wall. The dark eye's
  shadow env cost nothing measurable at 500k (J34: 5.5 h a single cell vs J30's
  6.5 h estimate), but it has never run 3 a kernel — **OPEN S10: one timing
  kernel (rulings 86/99) before the first S2-B unit**, default: run it the day
  of the freeze, < 1 kernel-h.
  **S10 MEASURED 12-06 06:30Z** (`jack-cpu-1796537418`, 3 × S2-B shadow on, 951–953): 17.82–19.20 decisions/s a cell → 15.6 kernel-h a 1M unit → B ≈ ≤ 140 kernel-h (freeze sheet §(c)).
- **Not yet packed:** the floors (`B-lr0` ×3, `B-shuffled` ×5) and `B-mem`
  (needs the in-world carried runner, J31 (2) finding). OPEN S11: which floors
  ride stage 2's B chains (default: both, packed after S2-B's 7 units).

### J31 (2), 12-04 14:45 — B-mem's in-world runner: its settings off the published recipe (DRAFT; ruling 168)

`experiments/s2_mem.run_mem_cell` (`23a3d424`) lives B-mem (LSTM-128, chunk 64,32,
B-7c's reproduced build) in S2-B's own world, carried bit for bit across cuts.
Every setting that differs from pomdp-baselines' train loop (what B-7/B-7c reproduced):

| # | open line | proposed default | reason |
|---|---|---|---|
| S12 | observation normaliser: S2-B runs VecNormalize (clip 10); the recipe and `run_mem_cell` have none | **each arm its own recipe** (B-mem un-normalised) | the reproduced B-7c build has none; adding one is an unreproduced change. Same-normaliser is the other reading — a sitting's choice, it moves an arm's terms |
| S13 | update cadence: recipe = 1.0 update a step, in a block after each episode; ours = 1 a decision after warmup | **per decision** (S2-B's sbx train_freq 1) | a life is 10^3–10^4 decisions, not a 200-step episode; a block after each life would starve early learning |
| S14 | warmup in decisions (recipe: init_eps random episodes) | **5,000 random decisions** (S2-B's `learning_starts` class) | a life has no fixed length; counted in decisions as B's are |
| S15 | lives shorter than the window L = 64 (first 32 burn-in) are skipped, counted (`skipped_lives`) | **skip + count, reported beside the read** | a window never pads (B-7c's build); the count makes the loss visible |
| S16 | K1 for B-mem: actor, critic, target + their Adams re-init at S2-B's reset decisions; replay (stale LSTM states, burn-in refreshes) and temperature kept | **as written** — B's keep is K1 BY VERDICT (J18) | sbx's `param_resets` keeps replay and temperature; B-mem takes B's keep so the race tests memory, not reset policy |

The per-cell price of B-mem (box timing, below) is the next line of this section.

**B-mem's price, measured (J31 (2), 12-04 15:30; `/data/jack-logs/j31/memtime/{t.py,out.json}`).**
`run_mem_cell` on this box, 1 thread, nice 19, lives capped at 400 so updates
fire (non-race seeds 9001/9002): 1,300 decisions with no updates 15.7 s
(0.012 s a decision); 1,300 decisions with 901 updates 361.7 s →
**0.384 s a decision-with-update** → **≈ 107 box-core-h a 1M cell, ≈ 2,240 for
21 seeds** (B's whole arm, measured on Kaggle: ≈ 4.4 kernel-h a cell, 92 for 21
— B-mem is ≈ 24× B). The box→Kaggle-CPU speed ratio has never been measured,
so the kernel-h figure is this box's, not Kaggle's. Either way B-mem as built
does not fit free CPU at stage 2's size (Kaggle CPU at ~5 seats ≈ 2,240 h ≈ 19
days wall before any floor).

| # | open line | proposed default | reason |
|---|---|---|---|
| S17 | B-mem's size: the update (≈ 97 % of its cost) is a 64-step LSTM-128 chunk batch — (a) Kaggle T4 GPU; (b) update ratio < 1 (e.g. 1 every 4 decisions, ≈ 27 h a cell); (c) fewer seeds than 21; (d) shorter life than 1M; (e) TEXT OPTION, no run (ruling 169; RESEARCH 12-04 16:25 (b), PRIORS §5 'Memory cost (S17)' + M1): a GRU or diagonal-linear core at **0.25 updates a decision** — Ni 2023 ([2307.03864](https://arxiv.org/abs/2307.03864) App. C.4) trains every memory task at 0.25 and says time ∝ ratio; POPGym ([2303.01859](https://arxiv.org/abs/2303.01859) §6) finds GRU more efficient and better than LSTM; est. ≈ 9 core-h a 1M cell, ≈ 190 for 21 (LSTM-128 at 0.25 ≈ 28 / 590) — inferred, NOT measured end to end. **MEASURED 12-04 19:30 (`c02b7780`, box, 1 thread, his shape od 122/ad 8, chunk 64/32, batch 32, 40 updates): GRU 0.303 s vs LSTM 0.342 s an update (×0.89) — the core saves ~11 %, not the ~3× the ≈ 9 assumed. With the non-update cost of a decision ≈ 0.05 s (0.384 world-run − 0.330 synthetic update, both box), GRU at 0.25 ≈ 33 core-h a 1M cell, ≈ 700 for 21 (from measured parts; the ≈ 9 was ~3.6× optimistic). Both settings built opt-in (`core`, `ratio`; default byte-equal), UNREPRODUCED until a B-7c re-earn row reads them.** **T4 TIMING: NO PRICE (12-04 20:16:35Z).** The one kernel ruling 169 allowed (`jack-ladder-1796415392`, `f3dfe203`, measures T4 cuda 2,000 + Kaggle CPU 150 updates in one job) was refused at push by Kaggle, 3 s, charge 0: "Maximum weekly GPU quota of 30.00 hours reached" — main's meter said 2.32 h left; the gap matches S28's 5.85 h of W48 charges stranded in worktrees. Not relaunched (ruling 169). So (a)'s GPU speed and the Kaggle-CPU speed both stay UNMEASURED; the only prices are the box's above. It moves two terms (the core, S7, and the update ratio), so it would have to re-earn B-7c's band (−190.9…−154.5) on velocity-only Pendulum first (≤ 5 core-h, PRIORS M1) **B-7d RATE (12-05, J42, ruling 179; box, 1 thread, GRU / ratio 0.25 / chunk 128,32 on velocity-only Pendulum, 51k steps; scores not read): 2.566 / 2.512 / 2.401 core-h a seed = 0.169–0.181 core-s a step (B-7c, LSTM / 1.0 / chunk 64,32, 4 threads: 4.97–5.84). His 1M life at this shape INFERRED ≈ 49–64 core-h (Pendulum rate + 0.05 s world = 61–64; his-shape bench 0.303 s scaled 96→160 steps = 49), ≈ 1,030–1,340 for 21 — the chunk-128 window that can hold D 64 costs ≈ 1.5–1.9× the ≈ 33 above. b7d.md's branch 'est > 8 core-h after the first seed' was missed at 10:10Z and waived (ruling 179); total ≈ 10 core-h vs est 5.** **S17 KAGGLE TIMING HOME 12-05 21:13Z** (`jack-ladder-1796504938`, COMPLETE; `f3dfe203` `t.py`, seed 9101, shape as built LSTM-128 chunk 64,32 batch 32, ratio 1.0; raw `/data/jack-logs/j31/memtime/s2memtime.kaggle.json`): **T4 0.01855 s an update** (2,000 timed) vs **Kaggle CPU 0.06765** (150, 1 thread) vs box 0.330–0.384; + act 0.0026/0.0014 + box world 0.0121 s → **as built 9.22 T4-h / 22.5 Kaggle-CPU-h a 1M life (×21: 194 / 473)**. At B-7d's shape, INFERRED (update × 160/96 steps × 0.25 ratio, GRU ×0.89–1.0 from the box bench): **≈ 6.0–6.2 T4-h / 10.7–11.6 Kaggle-CPU-h a life; ×21 ≈ 126–130 T4-h (≈ 4.2–4.3 quota-weeks) or ≈ 225–243 Kaggle-CPU kernel-h** — the box's 49–64 core-h is ~5× the Kaggle-CPU price. World step is the box's, not Kaggle's (conservative). Measured on the as-built shape only; B-7d's shape on Kaggle is unmeasured. | **measure before choosing: one ≤ 1 h timing kernel each on Kaggle T4 and Kaggle CPU (non-race seed, same `t.py`), then the sitting sizes it** **B-7d READ 12-05 16:40: REPRODUCES −171.69 (twin −1490.2) → B-mem's proposed shape = GRU / 0.25 / chunk 128,32, priced ≈ 49–64 core-h a 1M life (inferred), ≈ 1,030–1,340 for 21.** | (a) keeps the reproduced recipe's ratio 1.0 and the race's n; (b)/(c)/(d) each move a term of the race (recipe, power, or the 1M life B was judged on) — a sitting's, not the lane's. No published number for this learner's GPU speed at our shape. (e) is listed so the sitting sees the record's cheaper form beside (a)–(d); no size is chosen here |

### J31 (3), 12-04 15:45 — the eating race's reader BUILT (`experiments/stage2_read.py`; DRAFT, ruling 168)

One command per look (`python -m experiments.stage2_read RAW_DIR LOOK`), refusing
an unfrozen rule, a look already read, a seed outside 3001–3021, a missing or
cut run, and an absent A. Order: floor VOID (> 1 floor run eats) → bar θ = 2 ×
F-blind mean (S1 default, from the floor before any main arm) → look-1
futility → A vs B permutation at α 0.025 a look. B-mem vs B, Boschloo on eating
counts and reached-and-lost runs are printed beside; `seat` is always empty
(ruling 137: the battery and dark-eye rows read in the same report, not here).
Synthetic cells only: planted cases each way, 4 mutants caught (bar 1×, α 0.05,
look 1 widened, a seat set) — `tests/test_stage2_read.py` ALL PASS. Terms the
reader needed that the rule does not yet state:

| # | open line | proposed default | reason |
|---|---|---|---|
| S18 | look sizes for n 21 | **look 1 = seeds 3001–3010 (floor of n/2), look 2 = all 21** | the rule says "n/2 and n"; 21 is odd — the lower half keeps look 1 conservative |
| S19 | the test (draft OPEN: permutation on the share, or Boschloo on runs that eat) | **permutation on per-run late meals a life; Boschloo on eating counts beside** | the per-run value carries more than an eat/not bit; J32's 20/20 means Boschloo would sit at its ceiling on B |
| S20 | the floor arm and its seeds | **F-blind (B, eye blind) on 3001–3005** — 5 runs, J32's twin count | S1's bar needs a blind mean; the launcher (`--variant stage2`) does not yet pack an F-blind arm, nor a per-run file — both are build steps, not terms |

**OPEN lines left for the sitting: S1–S20 (S10–S20 added 12-04), plus gate 2 (J37).**

### J31 (2)+(3), 12-04 16:30 — S20's floor PACKED and the per-run file BUILT (DRAFT; ruling 168)

- `j24_launch --variant stage2` now packs **`S2-F-blind`** = J32's blind twin
  `B20-bins16-blind` byte for byte + S2-B's own dark eye, on **3001–3005**
  (S20's default), AFTER the 21 B runs: 26 cells, 3 a kernel → **9 units**
  (8 × 3 + 1 × 2). Price at J32's 13.2 kernel-h a 3-cell unit ≈ **114 kernel-h**
  (was 92 for B alone). The floor world builds and darkens like S2-B's (box smoke,
  3,000 steps: 184 dark steps each).
- `j24_launch --variant stage2 export` → `OUT/cells/s2_<B|F-blind>_s<seed>.json`
  (`j24_chain.s2_cell`): late meals a life over finished lives STARTING ≥ 500,000;
  best 50k window (a life in the window it ENDS in, J32's table); `complete` only
  for uncut, error-free runs whose lives sum to 1M. `stage2_read.load` reads them
  (test round-trip). Planted: a life starting at 499,999 is not late; mutant
  late-from-0 caught; a unit missing a cell refuses.
- **S21 (new)** — a run with no finished life starting ≥ 500k has no late value.
  Proposed default: **the reader REFUSES it by name** (never a NaN into the
  test). Reason: on this cell it cannot happen — lives are capped at 9,000
  decisions (J32: 25/25 runs, 134–174 lives each); the refusal is a guard, and
  a sitting that lifts the cap must rule how such a run reads.

**OPEN lines left for the sitting: S1–S21, plus gate 2 (J37). S20 is now built at its default.**

### J31 (2), 12-04 17:30 — B-mem made a chain cell `c7aa1034` (DRAFT; ruling 168)

- `S2-Bmem` runs through the same chain as S2-B (`j24_chain.run_cell_carried` →
  `s2_mem.run_mem_cell_carried`): same world builder (S2-B's, dark eye included —
  `eye_blackout` is in JackEnv), same seeds, K1 resets at S2-B's decisions; saves
  before the kernel deadline, resumes bit for bit from the prior segment's carry;
  `s2_cell` writes it as the reader's `B-mem`. NOT packed into any unit — its size
  is S17's. Synthetic seed 7 only (test_s2_mem 4/4).
- **S22 (new)** — S2-B's runs also carry J34's dark-eye SCORE (`memfloor` record:
  brain vs keep-heading shadow on the dark stretches, via an SB3 callback); B-mem's
  runner has no such record. Proposed default: **B-mem goes without it**; the race
  reads late meals a life only, and the battery's memory rows test memory. Reason:
  the shadow is built on SB3's callback and normaliser, B-mem has neither; porting
  it is build work, worth it only if a sitting wants B-mem's dark-eye score beside.
- **S23 (new)** — S2-B observes through VecNormalize (clip 10); B-mem, as its
  recipe (pomdp-baselines) and B-7c, observes raw. Proposed default: **each arm its
  own recipe** (B-mem raw). Reason: B-mem reproduced its published band raw (B-7c);
  a normaliser it never ran with is an untested setting inside a race arm. The
  alternative (both normalised) is one flag but needs B-7c re-run first.

**OPEN lines left for the sitting: S1–S23, plus gate 2 (J37).**

## B's HALF — READ ONCE, look 1, 2026-12-09 11:55 UTC (J31; `stage2_read --b-half … 1`)

All 9 units home, every one of the 26 cells (B 3001–3021, F-blind 3001–3005)
`complete: true` at T 1,000,000; exported by `j24_launch export --variant
stage2` into `/data/jack-logs/stage2/chains/cells/`; no void, no relaunch.
Read record: `/data/jack-logs/stage2/reads_b_half.jsonl` (look 1, once).
- **S1 gate MET.** F-blind late meals a life 14.85 / 7.36 / 5.95 / 4.47 /
  6.80 (mean 7.89) → θ_late 15.77. **B at look 1 (3001–3010): 10/10 runs over
  θ_late, mean 33.11** (per run 35.07 26.05 35.18 33.21 31.03 36.05 30.62
  35.68 32.47 35.78); none reached-and-lost.
- Exported beside, NOT read (look 2 is the A-vs-B look's): B 3011–3021
  20.18–40.96 (export prints only).
- Names no brain: the A-vs-B verdict needs A's arm (J37, unstamped).

## B-mem's HALF — READ ONCE, look 1, 2026-12-15 15:30 UTC (J48; `stage2_read --bmem-half … 1`)

Units 1–4 home whole (seeds 3001–3012, every cell 1,000,000 decisions, rc 0,
uncut, pin `10466c49`; units 1/2 counted by ruling 209); exported by
`j24_launch export --variant stage2mem` into `/data/jack-logs/stage2mem/chains/cells/`.
Read record: `/data/jack-logs/stage2mem/reads_bmem_half.jsonl` (look 1, once);
stdout `/data/jack-logs/stage2mem/bmem_half_look1_once.txt`. No void.
- Same floor bar as B's half: θ_late 15.77, floor eats 0. **B-mem 10/10 runs
  over θ_late, mean 25.54** (per run 28.15 17.08 27.85 29.85 24.52 29.17 28.25
  25.66 25.52 19.33); none reached-and-lost. B on the same seeds 10/10, mean 33.11.
- **Primary test (perm, α 0.025 at look 1): B-mem − B = −7.57 late meals a
  life, p 0.00014 → B_AHEAD.** B-mem is below B on all 10 paired seeds.
  Boschloo on eating counts (beside, decides nothing): 1.0 (both 10/10).
- Sensitivity (ruling 209; decides nothing): without 3001–3006, n 4,
  −8.95, p 0.029, eats 4/4 vs 4/4.
- **Look 1 stops** (a decision at α 0.025): no look 2, no units 6–7
  (J48 branch "look 1 stops → the seats go to k1b"). Unit 5 (3013–3015),
  already flying under ruling 211, is exported when home and printed only.
- What it says, and does not: on visible food, the GRU memory at the frozen
  S7 settings costs B ≈ 23 % of its late eating; it does not stop it from
  eating. Seats nothing (ruling 137). Not "memory is useless": this task
  needs none (E1: near ceiling), so the cost of carrying it is what was
  measured. The prior said "expect a tie"; it was not a tie.

**Added 12-22 (JACK, J63), the read itself unchanged:** every B-mem cell here ran at discount **0.9**, B-7's Pendulum value left in
`s2_mem.mem_cfg()`, and B at **0.995**. S12–S16 do not list it. The −7.57 is therefore not shown to be the cost of a memory: the arms
also differ in how far ahead they value a meal (≈ 2 s against ≈ 40 s). No run separates the two.
