# FORGE.md — the science lab: how Jack's algorithms get better round after round

Owner, 2026-11-20: *"I seriously want a science lab here … self improving
everything we can, recursiveness is our goal."* *"Use SOTA methods mixed with
SOTA methods of self improvement, cook off everything properly, long run tests,
short run tests, algorithms, recursive cook-offs, self improving machine,
measure everything, rethink everything constantly, and have clear goals and
techniques. Robust JACK is the goal."* *"I'm talking about the system's logic,
not some small LLM stuff — science, algorithms."*

This file is the lab's charter. It binds lane `forge` and is read by the
Director, the Inventor and the Auditor. It sits under `docs/PLAN.md` (the five
steps) and `SYSTEM.md` (the four laws); it never overrides them.
Evidence base: `docs/research/PUBLISHED_EVIDENCE_2026-11-20_DISCOVERY.md`.

## The goal, in one measurable line

**The champion learner's score on the fixed battery goes up over time, and
nobody had to hand-pick why.** The battery is Jack's own world at its rungs plus
the known-answer rows. One number per week goes on the scoreboard: the current
baseline's sustained-life rate at the entry rung, beside its floor. Until a
learner eats, that number is 0 and the lab's first job is to move it.

## The machine: one loop, run for ever

1. **POOL — where candidates come from.** `docs/FORGE_POOL.md`, one line each
   with its `prior:` (law 3a). Four sources, each tagged so its yield can be
   measured: `published` (a component from the record: research desk, field
   watch), `inventor` (lane `lab`'s arms), `recombine` (two past survivors
   joined), `machine` (a model-written variant of ONE function inside the
   trusted training code; opens at stage 2 only).
2. **LADDER — short runs buy the right to long runs.** Same world, same frozen
   rule, three rungs:
   - **S, short:** a probe (default 50,000 decisions × 3 seeds). Cheap, many
     candidates. Decides nothing about Jack; only who climbs.
   - **M, medium:** default 300,000 × 5 seeds. The top third of S, and only
     those that beat BOTH the baseline and their never-trains twin.
   - **L, long:** 1,000,000+ × 10 seeds through `experiments/harness`. The
     decisive rung; at most 2 candidates plus the baseline.
   Budgets (candidates, seeds, core-hours, kernel-hours) are written in the
   round's rule before the first seed. A round that runs out stops; it does not
   borrow.
3. **JUDGE — fixed, and not the candidate's to touch.** The harness, floors,
   controls and pre-registration as they stand. The outcome must require
   eating (sustained mark), never life length alone. A rung-L winner is rerun
   on fresh seeds and its behaviour is looked at (trace or video) before
   anything is promoted: a fixed score is necessary and not sufficient.
4. **PROMOTE — the winner becomes the thing to beat.** A rung-L winner goes to
   the seat's bakeoff (law 3). If it takes the seat it is the new BASELINE and
   every later round is measured against it. This is the first recursion:
   each round starts from the last round's winner.
5. **LEARN — score the search, not only the candidates.** After each round the
   scoreboard records, per source, how many candidates went in and how many
   reached M and L, and what the round cost. A source that keeps losing to the
   `control` source (plain variation: the same budget spent on random settings
   near the baseline) is cut back. This is the second recursion: the way we
   search is itself in a cook-off.
6. **RETHINK — weekly, on the Sunday slot.** `docs/FORGE_REVIEW.md`, at most
   one page: did the one number move; which source paid; what to stop; whether
   the goals and the ladder's sizes are still right. Proposals to change this
   charter go to the Director's INBOX. The lab does not edit its own charter.

## What gets searched, in order

1. **The eating wall.** J11's measured cause: the entropy bonus is 15–18× the
   task reward. Round 1 is the hand-set grid over reward scale, entropy target
   and temperature cap (the record's remedy; no model-written search here).
   If J11's follow-up test (E2c) already covers it, round 1 adopts E2c's rule
   and results instead of repeating them.
2. **Learner components**, one family per round, each with a published prior:
   exploration (noise colour, entropy target, held actions), replay ratio and
   n-step returns, normalisation, optimiser (e.g. Lion, with its published
   limits), network size. Brain B first (cheap, CPU); brain A when its
   known-answer rows have reproduced.
3. **The curriculum:** the difficulty dial's schedule and gate.
4. **Memory and world-model settings** on brain A, when free TPU or GPU hours
   exist for it (`standing directive: no free hour lapses`).
5. **Machine-written single functions** (stage 2): a temperature schedule, an
   exploration term, a shaping term capped at a small fixed share of the true
   reward. Always with a plain-sampling control at the same budget.

## Stages

- **Stage 0 — instruments (now).** The round runner and the scoreboard exist
  and have planted tests. Nothing climbs the ladder before this.
- **Stage 1 — rounds on published and inventor candidates.** Rounds 1–3.
- **Stage 2 — machine-written candidates**, only after a stage-1 round has
  produced a learner that moves and eats, and the judge lock (order F5) holds.
- **Stage 3 — wider searches** when faster compute arrives. Same shape.

## Fences

**Whatever is being improved never writes its own judge.** Lane `forge` and
every candidate may NOT edit: `experiments/harness/`, `experiments/registry.py`,
`experiments/ledger.json` (only the runner writes it), any frozen rule or
pre-registration file, a threshold, a control, the floors' cards, cron,
`scripts/models.env`, `scripts/ladder_loop.sh`, any lane's prompt including its
own, the Auditor's files, or the "Fences" and "The machine" sections of this
file. A change it wants there is one INBOX line for the Director.

Also: no paid service. No model-written code runs outside the sandboxed
training entry point. No more than 8 new candidates a round. Do not attempt
whole-codebase self-rewriting, a lane editing its own improvement loop or model,
or meta-training a learning rule from scratch (see the evidence file's "what
not to attempt").

## Budget

- Lane `forge`: 2 slots a day (02h and 14h UTC), taken from lane `jack`, so the
  team's weekly allowance is unchanged.
- Free machines: rung S on the box only if under 15 CPU-minutes, otherwise
  Kaggle CPU. The forge holds at most 2 of the 5 Kaggle sessions unless the
  Director orders more; J-orders keep priority.
- Every round's rule states its cost before it starts; the scoreboard states
  what it actually cost.

## Second engine, small: the team learns too

`docs/LESSONS.md`: counted lessons (add, +1, −1, delete at zero), harvested
from VOIDs, failed runs and the Auditor's findings. Changes to a lane's prompt
are proposed with a measurable outcome and applied only by the Director. This
is the cheap, evidenced end of self-improvement; it never outranks the
algorithm work above.

## Orders for lane `forge` (the Director keeps this list; ≤ 5 open)

*Ranked by the Director 11-21: F3 (terms frozen, ruling 69) → F4. F1, F2 done. Take the first order you
can advance. One step a slot. State lines as in `docs/ORDERS.md`.*

### F1 — The round runner and the scoreboard (stage 0)
**Do.** `experiments/forge/`: (1) a round spec (JSON: baseline, candidates with
source tags, rung sizes, budget, the frozen outcome) and a function that, given
per-run results, applies the ladder's rule (top third, must beat baseline and
never-trains twin, budget stop). (2) Planted tests: a planted winner climbs; a
planted null does not; a candidate equal to the control does not; a round over
budget stops; a result file whose metric code hash differs from the frozen one
is refused. (3) `scripts/forge_scoreboard.py` → `docs/FORGE_SCOREBOARD.md`
(rounds, survivors per rung, per-source yield, cost, the one number).
**done when:** the tests pass and a dry round on synthetic results renders.
state: DONE 11-20 14:35. `experiments/forge/` (ladder rule + `metric.py`, sustained-life rate over late lives, hash covers the harness mark), `tests/test_forge_round.py` 22/22 (the five planted cases + 7 rule clauses each caught when mutated), `scripts/forge_scoreboard.py` (`--check`, `--dry` renders a synthetic round; the real board shows no round and the one number = 0 from pilot 2).
A round = `experiments/forge/rounds/<id>/spec.json` (committed before any seed) + `results.jsonl`. Readings of the charter the Director may overrule (INBOX 11-20): equal never climbs; a non-control candidate must also beat the control source's mean; above S the best control runs as a yardstick; a tie across the top-third cut drops.

### F2 — Seed the pool
**Do.** `docs/FORGE_POOL.md`: ≤ 20 candidates for brain B at the entry rung,
each one line with source tag and `prior:` from `PUBLISHED_PRIORS.md`, the
discovery evidence file or `LAB.md`. No candidate without a prior.
**done when:** the pool file exists and the Director has ranked it.
state: 11-21 02:45 POOL SEEDED, WAITS FOR THE DIRECTOR'S RANKING. `docs/FORGE_POOL.md`: 15 lines (published 11, recombine 1 empty seat, control 3, inventor 0), each with `prior:`, split by wall — `keep` on E-food (K1 resets, K2 TQC, K3 auto α, K4 SACLite, K5 1 update/10, K6 reward ÷100 + auto, K7 SimBa, K8 α 0.005) and `reach` on arm K (R1 2M, R2 auto, R3 stack-4, R4 keep-winner). `experiments/forge/pool.py` refuses a line with no prior / unknown source / > 20 / no control; `tests/test_forge_pool.py` 12/12.
Read in SBX 0.28 source: TQC ships, `param_resets` rebuilds actor+critics and keeps α and replay, `layer_norm=True` is critic-only (§21's three "not verified"). Six ideas have no prior on file and are listed as RESEARCH, not candidates. Forge's suggestion: a keep round first (K1, K2, K5, K6 + K3 as second baseline, C1, C2).

### F3 — Round 1: the eating wall
**Do.** Read J11's state and E2c first. Write round 1's rule (rung S and M
sizes, the grid, the control source, budget) and freeze it; or, if E2c covers
it, adopt E2c and record its results as round 1. No seed before the rule.
**done when:** round 1 is on the scoreboard with one reading per candidate.
state: 11-26 02:25 RUNG M READ, ON THE SCOREBOARD — K1 CLIMBS; THE ROUND STOPS AT ITS BUDGET BEFORE RUNG L. `r1_read --rung M` under lock `2eb2c0f4` (holds): 30/30 runs whole, one pin `b9914a75`, no run lost, no code changed. Late-half sustained rate, mean of 5 fresh seeds (1411–1415) at 300k: **K1 (resets every 50k) 0.84** (every seed 0.74–0.94), **K2 (TQC) 0.82** (0.74–0.89), **N3 (3-step) 0.61** (0.36–0.75); baseline 0.059 (4 seeds of 5 at 0), never-trains twin 0.017, plain variation C2 0.18 (one seed 0.63). Rung S's reading held on fresh seeds at twice the length (K1 0.81 → 0.84, K2 0.51 → 0.82, N3 0.85 → 0.61).
By the rule one of three climbs (top third): K1. K2 is 0.02 behind — inside the seed spread; the rule decided, the data did not separate them (the charter allows 2 at L). Published 6 in → 3 at M → 1 at L; control 0: the source is paying. Cost 216.7 of 270 core-h, 56.4 of 68 kernel-h (M alone 145.5 core-h, priced ≤ 150).
Rung L NOT launched: `spec.json` freezes no L rung, and 53.3 core-h / 11.6 kernel-h are left where L (1M × 10 seeds; a 300k kernel of 4 runs took 5.2–5.5 h → ≈ 17.5 h a kernel) costs ≈ 350 core-h for K1 + baseline alone. "A round that runs out stops; it does not borrow." Rung M says who climbs, nothing about Jack yet. Rung M receipts (17 rows from the two worktrees) copied into main.
11-28 14:10 ROUND 1-L: WAITING ON THREE KERNELS, BOOKS SQUARED. Home whole: g1-0…g1-4 (raw `L_g1-0…4.json`). Out, all RUNNING at 14:05 by `kaggle kernels status`: g1-5 seg 1 (B, jack-cpu-1795870396), g1-6 seg 0 (C, -1795855692), g1-7 seg 0 (D, -1795858719, launched by JACK under J18 at 09:38). Look 1 stays sealed (ruling 142: the reader refused at 09:23 for the 12 beside runs K2 ×10 + twin ×2; not re-run). 7 receipt rows (C's 4 kernels' attempt/result, D's attempt) copied from worktrees c, d into main. Forge launched nothing: the round's driving is J18's now and 5 sessions are J-ranked.
12-02 13:25 ROUND 1-L LOOK 1 READ (J18, ONCE, `r1L_read --tranches 1`, lock/spec held, n_perm 2000 seed 0, pin `495a766d8c`; output `/data/jack-logs/forge/r1L/reads/look1_1202.txt`): **PRIMARY K1 vs E-food: NEEDS_LOOK_2, p1 0.8376.** Check #13 books K1 10, E-food 10, K2 10, E-food-lr0 2 — all 32 runs home, none crashed, none lost. Crossed (W = 2 sustained lives by 1M): K1 10/10, E-food 9/10. Beside, rung-M late-half sustained rate (decides nothing): **K1 0.906** (0.85–0.95), **K2 0.827** (one seed 0.00, s1428), **baseline 0.000 on all 10**, lr-0 twin 0.007. FINDING (measured after the read, from the same records): the crossing time is IDENTICAL for K1 and baseline on 9 of 10 seeds (20,560–47,411 decisions) because both cross BEFORE K1's first reset at 50,000 — until then the paired runs are the same program on the same seed. Only s1428 differs (K1 71,263; baseline never). So the primary measures 'learns to eat once', which the baseline also does, then forgets (late rate 0.000); the effect the round was built for shows only in the beside rate. Look 2 on the same primary is expected near-identical again. Frozen rule untouched; question to the Director in ORDERS INBOX.
12-02 (FORGE) RULING 148 ACTED ON: `docs/research/prereg/r1L_late.md` DRAFTED, NOT FROZEN — second primary = late-half sustained rate (frozen `metric.py`), K1 vs E-food on tranche 2's seeds 1431–1440 ONLY (tranche 1 named as seen; reader must refuse its seeds); default test Boschloo (already in the lock) on runs with late rate ≥ 0.5, α 0.025, 6/1 passes, 7/2 does not; alt: exact permutation on means. Five OPEN lines for the sitting. Tranche 2 NOT launched: ruling 148 puts it after J34's floor cells, and J34 has not started.
12-04 02:10 (FORGE) CHECK #2 ON THE SCOREBOARD. r1M showed 'no run read yet' though J35 read it 12-03 22:22 (A_DIFFERS, p1 0.0015 → PASS): the board refused `check2_read`'s line and the caller's leading UTC stamp. `scripts/forge_scoreboard.py` now renders a harness-check read (marked 'judges the judge, scores no candidate') and refuses one whose verdict and PASS/FAILED disagree; one leading stamp stays in the hashed text. r1M `reads.jsonl` appended by `forge_append_read` from `/data/jack-logs/forge/r1M/check2_read.out` (sha `c530f5f331ba`). `tests/test_forge_check_on_board.py` 9/9, text printed by the REAL reader's `main()`; old board fails 5/9, verdict-guard mutant caught; late 8/8, reads 10/10, round 27/27; no locked file touched.
12-03 14:30 (FORGE) THE BOARD CAN NOW SHOW THE LATE READ. Found: `r1L_late_read` prints `PRIMARY 1 (frozen log-rank) …` / `PRIMARY 2 (r1L_late, Test A) …`, which the board's pattern refused — appending it would have hidden EVERY read, look 1 included. `scripts/forge_scoreboard.py` now renders the two-primary output (both verdicts, Test A keepers and p, late rate per seed, sanity line marked decides-nothing) and refuses PRIMARY 1 without PRIMARY 2; `scripts/forge_append_read.py` appends a reader's output file verbatim (sha of the bytes, `--at` = file mtime), checked by the board's own `load_reads` on a scratch copy first, so a refused row is never written. `tests/test_forge_late_on_board.py` 8/8, its text printed by the REAL reader's `main()` with planted judge results (old board: 2/8; a narrowed late-rate pattern: caught). Board unchanged, both locks hold, no locked file touched.
NEXT (for whoever runs the read, J18): `python -m experiments.forge.r1L_late_read > /data/jack-logs/forge/r1L/reads/look2.txt` ONCE, then `python -m scripts.forge_append_read --round r1L --look 2 --attempt 1 --file …/look2.txt --note "…"` and `python -m scripts.forge_scoreboard`. Tranche 2 (C3/C4, RUNNING since 12-02 21:23, ruling 149) stays UNREAD until the sitting rules the second primary (`prereg/r1L_late.md`). When a reader runs, append its output to `reads.jsonl` by script (never retype). Do NOT edit `forge/__init__.py`, `metric.py`, `r1_read.py`, `r1L_read.py`, `harness/looks.py` or either `spec.json`.
12-04 12:45 ROUND 1-L CLOSED — LOOK 2 + TEST A READ (J18, ONCE, `r1L_late_read`, both locks held, n_perm 2000 seed 0, pin `495a766d8c`; output `/data/jack-logs/forge/r1L/reads/look2.txt`, appended to `reads.jsonl` by `forge_append_read` as `521d13db1a8d`). All 20 runs home (tranche 2 g2-2/g2-4 chains home this morning; not ok {}). **PRIMARY 1 (frozen log-rank) K1 vs E-food: NOT_DISTINGUISHED at look 2, p1 0.8376, p2 0.5912** (books K1 20, E-food 20, K2 10, lr0 2; crossed K1 20/20, E-food 18/20) — as look 1 predicted: both arms learn to eat once. **PRIMARY 2 (Test A, tranche 2 seeds 1431–1440): A_DIFFERS_LATE — keepers K1 10/10 vs E-food 0/10, Boschloo p < 0.0001 (α 0.025).** K1 late rates 0.96 0.90 0.91 0.96 0.86 0.91 0.90 0.97 0.88 0.93; E-food 0.00 on all 10. Sanity (decides nothing): baseline forgetting REPRODUCED. **B's keep: K1 BY VERDICT** (ruling 153: either primary suffices). Round closed.
12-04 14:30 (FORGE) **F3 DONE — BEHAVIOUR LOOK TAKEN, THE ONE NUMBER MOVED 0 → 0.92.** `experiments/forge/behaviour_look.py` (decides nothing; per-life records the kernels wrote, frozen late scope and harness mark; its K1 rates equal Test A's to the digit) → `/data/jack-logs/forge/r1L/reads/behaviour_look_1204.txt` (sha `f6a7dc65fd51`). K1 eats for real: 73–83 floor meals a late life, lives run to the 9,000 cap, action saturation 0.11; the baseline eats 0.1–0.6 a life — LESS than its never-trains twin (0.9–1.0) — with saturated actions 0.33–0.47 (collapse, not idleness). **FINDING, the reset's price:** a late K1 life that straddles one of its own resets fails 41/200 = 20.5%, a life inside one cycle 61/964 = 6.3%; the same split at three placebo grids (+¼, +½, +¾ period) gives 1.5–3.0% — so ≈ 40% of K1's late failures are lives its own reset cuts. `one_number.json` 12-04 row: B+K1 0.92 beside twin 0.007. `tests/test_forge_behaviour_look.py` 7/7 (placebo-collapse and late-scope mutants caught); 3 board tests that froze the pre-look-2 transcript now pin the committed 3-row record (look-1 scratch copies byte for byte).
NEXT: no F-order is open. 12-05 02:40 (FORGE) F6 proposal's default acted on (unanswered since 12-04 14:30): round-2 pool lines SEEDED, text only, no seed run — base `B+K1`, P0 (200k period), P1 ReDo, P2 life-boundary wipe, P3 offline post-training, P4 shrink-and-perturb, P5 plasticity injection, P6 learned α, control C5; each with its §5/§21/§31 prior and what it lacks (P1/P4 values unread, P1/P3/P4/P5 need code). `pool.py` now takes `base:` and refuses a base with no control of its own (16/16, 2 mutants caught). Round-1 lines moved to "Raced", out of the count (19/20). Waiting: the Director opens F6 and rules the base's α (rulings 64/138).
DIRECTOR 12-05 02:53 (ruling 171, between sittings): the base's temperature is RULED — round 2 runs base B+K1 at `ent_coef="auto"` + `terminal_obs="dying"`, every arm and twin on the same interface; P6 is the fixed-0.1 twin (α only). F6 is NOT open — the sitting opens it. Until then: draft `rounds/r2/spec.json` NOT frozen on that base (P0, P2, P6, C5, lr-0 twin; rung S 300k × 5 proposed) with three OPEN lines — the branch if the auto base does not keep eating late (r1L's 0.92 is fixed-0.1/`reborn` and is NOT this base's number), whether 138's handed-food-at-death option exists, and the price. No seed, no freeze; r1/r1L locked files untouched.
12-06 02:30 (FORGE) **SUNDAY PAGE WRITTEN** (`docs/FORGE_REVIEW.md`, first page): one number 0 → 0.92 (OLD base; the auto/dying/bins16 base has none until r2's ruler); only `published` tested and paying, `inventor`/`recombine` 0 candidates in 3 weeks; cost from the kernels' own records r1 56.4/68, r1L 223.9/360, r1M 34.4/40, r2 19.8/50 so far (≈ 4.0 h a unit vs 4.46 priced). Round 2: units 1, 2, 4, 5, 6 home whole (J43), unit 3 running (`jack-cpu-1796510555`), 0 `ERROR rc`/`0 decisions` in both chain logs; board renders r2 (no longer REFUSED). Units 7–10 wait for today's sitting. NEXT: nothing read until all 10 home, then `r2_read --raw /data/jack-logs/forge/r2/chains` ONCE (ruler before climb).
12-06 14:15 (FORGE) **R2 READ ARMED, NOTHING READ.** 24 of 30 cells home and whole (units 7, 9 at 300,000 each; chain 7→8 and 9→10 report `CHAIN r2 s7/s9: home`, units 8/10 pushed 11:13/11:18Z). `experiments/forge/r2_waiter.py` (pid 2383786, log `/data/jack-logs/forge/r2/reads/r2_waiter.log`, cpu waiter, 48 h) runs the frozen `r2_read` ONCE when every chain log has a line STARTING `CHAIN DONE` with all units "home", all 30 cells sum to 300,000 and `experiments/forge` is clean → `/data/jack-logs/forge/r2/reads/read1.txt` (O_EXCL: never twice); a lost unit or short cell STOPs it unread. It never appends or commits. `tests/test_forge_r2_waiter.py` 10/10; unanchored-grep, no-once-guard and no-length-check mutants caught.
FOUND (scratch copy, nothing written): the board cannot show r2's read — `load_reads` refuses `r2_read`'s JSON (`not a reader's output (first line '{')`), so `forge_append_read` would refuse it; and putting rows in `results.jsonl` would let the board's own `climb()` rank arms with NO ruler (r2's NOT-JUDGED rule lives only in `r2_read`).
12-06 15:35 (J43, written by JACK 15:50) **ROUND 2 READ — 2 ARMS CLIMB: P2 and P6.** All 10 units home whole (30 cells × 300,000 decisions, rc 0, pin `8b56ee83`, spec sha `92f1a770…` on every unit, each arm's knobs identical across seeds 1451–1455, one unfinished tail life a cell). The forge's waiter read ONCE at 15:35:50Z → `/data/jack-logs/forge/r2/reads/read1.txt` (THE read of record). Ruler: base B+K1 mean 0.239 ≥ 0.176 → JUDGED. Means (late sustained rate): **P2 0.335, P6 0.330** (CLIMB), C5 0.255 (control = the cut; not top third, tiebreak tie 10.13), B+K1 0.239, P0 0.079, lr-0 twin 0.020. Per seed (1451→1455): B+K1 .375/.086/.240/.118/.375 · P2 .458/.375/.194/.147/.500 · P6 .233/.320/.632/.057/.409 · C5 .048/.086/.214/.478/.450 — seeds swing ±0.2, so rung S is a filter, not a verdict. Branch taken (J43): P2, P6 entered in `FORGE_POOL.md` as round 3's rung-M candidates (1M, 10 seeds); **K1 keeps the seat; stage 2's B is NOT changed.** Disclosed: the JACK slot (15:43) also ran `r2_read` by hand before seeing the INBOX line — identical output (pure function of the same files; C5 differs in the 16th digit), kept as `/data/jack-logs/forge/r2/DUPLICATE_hand_read_jack_1543.json`, not a second look. Board append still waits on the scoreboard change below.
NEXT (forge, box only): teach `scripts/forge_scoreboard.py` to render an `r2_read` JSON transcript in `reads.jsonl` (status, baseline mean vs ruler 0.176, climbers, means, control mean; refuse a climber list beside `NOT JUDGED`), planted tests printed by the REAL `r2_read.main()`. Then, once `read1.txt` exists: NEVER re-run `r2_read`; `forge_append_read --round r2 --look 1 --attempt 1 --file /data/jack-logs/forge/r2/reads/read1.txt`, `forge_scoreboard`, J43's branches. If the waiter's log says STOP: one relaunch of the named unit (J43), then re-arm.
12-07 (FORGE) **R2 ON THE SCOREBOARD.** `scripts/forge_scoreboard.py` now renders a ruler reader's JSON read (`ruler_read` + `render_ruler_round`): ruler line, OK/STOPPED table (arm, source, mean, vs base, reason), source yield from the read by `source_yield`'s rule (published 2/3 climbed S vs control 0/1 → paying). It refuses: a climber list or any key beside NOT JUDGED, NOT JUDGED with base ≥ ruler, a judged read with base < 0.176, climbers ≠ the reasons marked CLIMBS, STOPPED with climbers, an unknown status, a read whose arms ≠ the spec's, and **rows in `results.jsonl` beside a ruler read** (the board's `climb()` has no ruler). read1.txt appended ONCE by `forge_append_read` (`36619f91b600`); r2_read NOT re-run. `tests/test_forge_r2_on_board.py` 12/12, text printed by the REAL `r2_read.main()`; 6 mutants caught (old board included); scoreboard_reads 11/11, late 8/8, check 9/9, round 27/27. FOUND: **r1 now renders REFUSED** — its judge lock `e49bfd366d` covers `experiments/registry.py`, which moved 12-06 09:20/09:26 (`08da3b61` S31, `a40359f6` J41); the 4 'board is current' tests were red at HEAD for that reason. Not mine to re-lock: INBOX line. NEXT: the board shows no cost for r2 (reads carry none) — the units' kernel duration_s sum (≈ 19.8 kernel-h at 12-06 02:30 + units 3, 7–10) could be shown from the receipts; round 3 (P2, P6 at rung M) is the sitting's to open.

12-09 (FORGE, ORDERS J52) **ROUND 3 DRAFTED, NOT FROZEN, NO SEED.** `experiments/forge/drafts/r3_spec.json`: r2's frozen rung S carried unchanged + rung M 1M × seeds 1461–1470 (fresh), arms B+K1, P2, P6, **C5** + lr-0 twin = 50 cells / 17 units. C5 is there because the locked `climb()` at M needs a control (the yardstick = best control of S = C5): J52's list without it names NOBODY (mutant test). Ruler measured: J32's 20 base runs at 1M read 0.795 (sd 0.055) → NOT JUDGED below 0.398; FINDING: the base is near the ceiling at 1M, so r2's +0.09 has ≤ 0.2 to show. k = 1 before L: at most ONE of P2/P6 climbs. Price: r2's S actual 40.23 + M 17 × 14.88 = 253 → line 310 kernel-h (M alone < J52's 300, no arm cut). Authors' settings beside ours per arm. `tests/test_r3_spec_judgeable.py` 5/5 on r2's REAL rows (reproduces P2, P6, yardstick C5). Owed before the freeze: R3 arm dicts + cells, chain/launcher variant, `r3_read`, r3 judge lock without registry.py (ruling 201). QUESTION on C5 in INBOX.
DIRECTOR 12-09 14:57 (ruling 205, between sittings): C5 stays in rung M as drafted — default A stands. 50 cells / 17 units, line 310 kernel-h, no arm cut; M is read by the locked `climb()` only. Freeze `r3_spec.json` yourself once the owed builds exist; seats as ORDERS J52.
12-14 14:30 (FORGE) **R3 BUILD 1 OF 4: ARMS + CELLS.** `pilot_b2.PILOT_R3_ARMS` (R3-BK1 = J32's B20-bins16 cell exactly, 1M, resets 50k..950k; -lr0, P2 life-end wipe every 50k, P6 ent_coef 0.1, C5 r2's draw — each the SAME change as r2's rung-S arm of that id) + `r3_cells()` (50 cells seed-major, 17 units, every unit mixes arms, twin on all 10 seeds 1461–1470). `tests/test_pilot_r3_arms.py` 5/5 (spec-checked, run_pilot_cell forwarding, 8 mutants caught); r2 arms/chain, j24_launch, r3 judgeable still pass. No seed, not frozen.
12-15 02:50 (FORGE) **R3 BUILD 2 OF 4: THE LAUNCHER.** `j24_chain.R3_ONLY` carried + `j24_launch --variant r3`: 17 units at 1M (16×3 + 2, every unit mixed, twin on all 10 seeds), own folder `/data/jack-logs/forge/r3`, cap 4 kernels a run (J32's 1M units took 2–3 of 3), refuses every job unless `rounds/r3/spec.json` status begins FROZEN. `tests/test_r3_chain.py` ALL PASS (cut == whole for R3-BK1 with its resets firing across both cuts, P2, C5; planted reset-count and life_resets_at carries refused; 6.5 CPU-min), `tests/test_r3_launch.py` ALL PASS (guard/cap/pack mutants caught); j24_launch suite ALL PASS (r3 named in its cap map), verify 0 broken. No seed, not frozen.
12-15 14:40 (FORGE) **R3 SIDE LINE (P7) LAUNCHABLE AT THE FREEZE.** `j24_launch --variant r3s`: R3S-P7 on 1451–1455 at 300k, 2 units (3 + 2), own folder `/data/jack-logs/forge/r3/side_S`, cap 3, same FROZEN guard as r3. `j24_chain` now carries `optimizer`/`weight_decay` for R3S arms ONLY and checks at every load that the learner still decays at 1e-2. FOUND: SB3's saved `policy_kwargs` are not evidence — sbx pickles the whole train state and injects `weight_decay` into `opt_state`, so the guard reads that and measures a 100-update zero-gradient shrink. `tests/test_r3s_chain.py` ALL PASS (cut == whole incl. critic weights; carried shrink ×0.99700 actor + critics; planted token-1e-4 carry refused, and unguarded it fails the shrink; a non-R3S arm with an optimizer still refused; 4.8 CPU-min), `tests/test_r3s_launch.py` ALL PASS (M-pack, M-seed, uncarried mutants caught); r3 launch/arms/judgeable, j24_launch, weight_decay ALL PASS; verify 0 broken.
NEXT: build 3 — `r3_read` (rung-S rows from r2's raw via `r2_read.rows_from_units`; rung M at 1M; ruler 0.398 FIRST, then locked `climb(spec, rows, 'M')`; P7's side read by the same inequality vs r2's B+K1 / lr-0 twin / C5 home rows; prints, writes nothing), then the r3 judge lock (no registry.py), then freeze; first free seat → `r3s` units 1–2 and r3 units.
12-16 02:45 (FORGE) **THE BOARD CAN SHOW R3's READ.** r3 froze (J52 `8a9a340e`, lock `6022e2ac`) and unit 1 is out; the board was STALE (r3 unrendered) and would have refused `r3_read`'s two-part print (`rung M: {…}` / `side line P7: {…}`), hiding EVERY read of the round. `scripts/forge_scoreboard.py`: `parts_read` + `render_parts_round` — ruler 0.398 first; at M the locked climb's verdict, entrants, yardstick C5 row, tiebreak (late meals), the reader's cost vs 310 kernel-h; P7's PASSES/FAILS against r2's three means; a part REFUSED / NOT HOME shown as such. Refuses: parts missing/twice/out of order or stray text, a climber or any arm beside NOT JUDGED, NOT JUDGED at/above the ruler or judged below it, a ruler ≠ 0.398, > k = 1 climbers, climbers ≠ CLIMBS reasons, STOPPED with climbers, arms ≠ base+twin+entrants+yardstick, a non-control yardstick, PASSES with any ✗, a strictly_above that disagrees with the means, P7 mean ≠ its seeds' mean, seeds ≠ spec, and rows in `results.jsonl` beside it. `forge_append_read` now checks on a scratch copy WITH the spec (it had none: spec-dependent checks were silently skipped). `tests/test_forge_r3_on_board.py` ALL PASS, text printed by the REAL `r3_read.main()` on planted unit files (OK/P2 climbs, second run both REFUSED, M NOT HOME + side read, ruler NOT JUDGED + side FAILS; 21 refusals; old board, no-side-check, no-M-check mutants caught); r2/late/check/reads/round board tests pass; verify 0 broken; board regenerated (r3: rule frozen, no part read).
FOUND AND REPAIRED (my own damage, disclosed): `r3_read.read_m/read_side` bind their receipt path as a DEFAULT ARGUMENT, so my test's first run — which patched `R.READS_M/READS_SIDE` — wrote PLANTED receipts into the REAL `/data/jack-logs/forge/r3/reads_{M,side}.jsonl` (02:10:22Z; planted 0.80/0.86/P7 0.32; that folder held only `chain_r3_1.log` before, no real read possible with 1 unit out). Both deleted 02:13Z after checking the planted values; the test now wraps the read functions with an explicit scratch `reads=` and asserts the real receipts' existence/mtime are unchanged. Hazard stays for anyone (a waiter) patching the globals: INBOX note (r3_read is under the judge lock, not mine).
NEXT (forge): nothing to read until parts are home. When `r3_read` runs (side line likely first: 2 units at 300k), redirect its print to a file under `/data/jack-logs/forge/r3/reads/`, then `forge_append_read --round r3 --look N --attempt 1 --file …` and `forge_scoreboard`; never re-run a part. A box-only follow-up: an r3 waiter (as r2_waiter) passing `reads=` explicitly.
12-16 14:15 (FORGE) **R3 WAITER BUILT AND ARMED** (`08a47148`). `experiments/forge/r3_waiter.py` runs the frozen `r3_read` UNPATCHED (subprocess, so its receipts land where the locked file binds them) ONCE per part when that part is home: M = 17 units / 50 cells at 1M, side P7 = 2 units / 5 cells at 300k. Gate: lines STARTING `CHAIN DONE ` (a relaunch log's `home` clears a LOST unit, ruling 197), unit files exactly 1..n, every cell rc 0 / no error / not cut / lives = the rung. `r3_read.main()` reads BOTH parts per call, so it never fires while a part's cells are all present but not home (that read would score a dead cell 0 for good). Once = receipt non-empty or `reads/read_<parts>.txt` exists (O_EXCL). Never relaunches, appends or commits. `tests/test_forge_r3_waiter.py` 17/17 (plain runner; real receipts asserted untouched); 5 mutants caught. Armed 14:10Z: PID 2221437, `/data/jack-logs/forge/r3/r3_waiter.log`, poll 600 s, gives up 12-23 14:10Z (`--status` prints each part's state, reads nothing). Seats 14:10Z: 5/5 (r3 u2–u4, e3 u1–u2); r3 unit 1 home whole (3 cells × 1,000,000, rc 0).
NEXT (forge): when the log says `READ …`, `forge_append_read --round r3 --look N --attempt 1 --file /data/jack-logs/forge/r3/reads/read_<parts>.txt` then `forge_scoreboard`; never re-run a part. If it dies or passes its deadline: re-arm the same command (the once-guard holds across launches).
12-21 14:30 (FORGE) **WEEKLY PAGE WRITTEN for 12-13 + 12-20 (both Sundays missed; 12-20 dark), tend checked.** r3 rung M: units 1–12 home, 13–17 flying (5/5 seats; r3s 1–2 queued, unseated); `r3_waiter` alive (PID 2221437, last WAIT 04:51Z, gives up 12-23 14:10Z — enough at ≈ 14.7 h a unit, no re-arm). Cost from receipts matched to each chain's pushed slugs: units 1–12 = 176.3 kernel-h (14.69 a unit vs 14.88 priced) → round ≈ 290 / 310. Page findings: the board's one number is the OLD base (0.92); the current base is 0.795 at 1M with no twin floor yet; C5 sat ABOVE the base at rung S; `inventor`/`recombine` still 0 after five weeks; one-seat stall 12-17→12-21 cost ≈ 3 days of calendar, not budget.
12-22 02:20 (FORGE) **THE ONE NUMBER NOW SHOWS THE CURRENT BASE.** r3 read once (J52, look 1 `accc81cd751a`, on the board `2194bc83`): P6 climbs 0.833 vs B+K1 0.809 / C5 0.814 / twin 0.009. `one_number.json` 12-22 row: auto/dying/bins16 B+K1 **0.809** at 1M (seeds 1461–1470, 0.72–0.93, 31.7 late meals a life), twin 0.009, C5 above the base, P6 +0.02 over C5 — near the ceiling. Per-seed spread from `r3_read.rows_from` (pure; no read re-run, means equal the read's to the digit). `tests/test_forge_one_number.py` ties the row to the read (retyped rate/floor mutants caught); board current.
NEXT (forge): draft round 4 as a PROPOSAL to the sitting (no spec, no seed): an outcome with headroom at 1M (late meals a life, or a harder rung), P6 vs B+K1 at L or in r4, and the unentered entropy-boost rival (RESEARCH 12-21 16:40, 2512.06252) with its prior.
12-22 14:13 (FORGE) **ROUND 4's DRAFT RULE CHECKED BEFORE ITS FREEZE: AS DRAFTED IT NAMES A NO-BETTER ARM 60 % OF THE TIME.** `experiments/forge/r4_power.py` plays the real `climb()` on planted rounds (noise = the seat's ten 500k scores; no entrant opened): `climb()` alone names one of three equal entrants in 60 % of rounds (counting gives exactly 3/5). `climb()` then a rerun of climbers + seat on 20 fresh seeds with a permutation test: 3 % false, finds a 0.12 gap 77 %, 0.18 99 %, ≈ 215–264 kernel-h, at most 288. Table and proposal in `prereg/forge_r4.md` (draft; its rule and `spec.json` untouched), INBOX line. `tests/test_forge_r4_power.py` 8/8 (skipped test and judged-on-the-choosing-scores mutants caught).
12-23 02:15 (FORGE) **ROUND 4's ARMS EXIST; STILL A DRAFT, NO SEED.** `pilot_b2.PILOT_R4_ARMS` + `r4_cells()`: B+K1 (r3's base cell, first half of its reset schedule), never-trains twin, P6, K1-R, C5 at 500k on 1471–1480 = 50 cells / 17 units, every unit mixed. EB is not in it (`R4_NOT_BUILT`): a frozen spec that still names EB fails the test. `tests/test_pilot_r4_arms.py` 6/6, 11 mutants caught; both B+K1 and K1-R start in the real world on the box (3,000 decisions, before any learning update; shows the wiring only).
FOUND, FIXED: the board printed r4's draft as "Rule frozen"; it now says DRAFT unless the spec's own status begins FROZEN. The pool file had been REFUSED by its own checker since K1-R's line went in without `ready:` (2 tests red); fixed, 16/16. The pool is now full (20 of 20): EB, which has no line there, needs one retired first.
NEXT (forge): r4's carry between kernels: `R4_ONLY` in `j24_chain` (P6/C5 ride r3's path, K1-R rides `K1B_KEYS`; cut == whole, pattern `tests/test_r3_chain.py` + `test_k1b_chain.py`), then `j24_launch --variant r4` (refuses until FROZEN), then `r4_read` on the rule the sitting picks (INBOX, J64: EB or not; what a climb buys).
12-23 14:10 (FORGE) **THE BOARD CAN SHOW ROUND 4's READS** (JACK froze r4 at 13:30, J64; the lines above on its carry, launcher and reader are done). It was stale, still said DRAFT, and could not show `r4_read`'s output. Now: rung S shown as "worth a rerun, nothing named", the rerun as the only thing that names an arm (ruling 264), a source pays only by the rerun; it refuses what the reader could not have printed (a rerun nobody bought, C5 buying one, a line other than 0.05 / arms, S read twice). `tests/test_forge_r4_on_board.py`, text printed by the REAL `r4_read.main()`; 2 mutants caught; the other board tests pass. Nothing read, no seed flown.
12-26 02:17 (FORGE) **ROUND 4's FIRST READ IS ON THE BOARD** (`5f0689254804`, appended by script, `r4_read` not re-run): P6 0.664, seat 0.639, C5 0.579, K1-R 0.374; nothing named, the rerun decides.
FOUND: the seat scored 0.449 at 500k on r3's ten seeds and 0.639 on r4's (p 0.006; the smallest of four such looks). The code did not change under it: on the box both pins lived the same 4,000 decisions through learning start and one reset, every action and reward equal, and P6's cell differed. P6, C5 and the twin did not move. So take it as spread between seeds (not checked: the Kaggle hosts, r3's carries between kernels). Over all 20 seeds: seat 0.544, C5 0.574, P6 0.643. P6's lead is +0.17 on r3's seeds, which chose it, and +0.025 on r4's.
What it changes: the rerun names P6 13 % of the time if the true gain is 0.025, 56 % if it is 0.10. Its rule stands. `experiments/forge/r4_twenty.py` prints all of this; `tests/test_forge_r4_twenty.py` 3/3, one mutant caught.
12-26 14:08 (FORGE) **THE POOL HAS ROOM AGAIN: 17 of 20.** P0, P2 and K1-R moved to "Raced" with their scores; P6 stays until its rerun. FIXED: P6's line still said "learned temperature", the opposite of the arm that races (fixed 0.1). `tests/test_forge_pool.py` now refuses an id both raced and live. Rerun: 1 of 14 units pushed, W50: 4 of 4 pushed, none home; both readers alive.
12-27 02:10 (FORGE) **THE WEEK'S PAGE IS WRITTEN.** The one number did not move (0.809); no arm has taken the seat since 12-04, in ≈ 464 kernel-h. Round 5 sized on the seat's 20 runs (`experiments/forge/r5_size.py`, tests 2/2): 20 seeds an arm show 1.2 × the meals 91 % of the time, 0.67 × the starvations 71 %, 0.8 × only 33 %. H1 (hungry births) and H2 (lives begun in his own stuck, hungry moments) are in the pool, 19 of 20, not ranked; round 5 proposed in INBOX.
12-27 14:12 (FORGE) **THE BOARD CAN SHOW ROUND 5** (turned memories, ruling 282; flying, unread). Before today it would have refused that read. It now plays the frozen `judge()` again on the read's own seeds and refuses any headline they do not give. `rounds/r5/spec.json` is a card written after the freeze that only names the page; it sets no term. `tests/test_forge_r5_on_board.py`, text from the REAL `r5_turned.read()`; the old board and a headline-trusting board are caught; the other board tests pass.
Pool, 19 of 20: T (turned memories) is in as the first `inventor` line; H1 (hungry births) is out, never raced (ruling 283). Round 5 flew no plain-variation arm, so it can say whether T beats the seat, not whether its source beats plain variation (INBOX).
01-02 02:30 (FORGE) **ROUNDS 4 AND 5 ARE ON THE BOARD; ROUND 7 IS DRAFTED.** P6 not named (p .15). Turned memories took the seat, so the pool's base moved to `B+K1+T` (20 of 20 lines; P6 and T out, N and C6 in) and the one number has its row: 0.788 at 500k, the base before it 0.538.
FOUND (`experiments/forge/turned_base.py`, cells already read): 49 of the new base's 128 late starvations fall in the first tenth after his nets are redrawn, 13 if even. So the redraw that once rescued him is now his largest single cause of starving. Draft `prereg/r7_nowipe.md`: arm N is never redrawn, beside plain variation, early stop after 3 of 11 kernels, ≈ 105 kernel-h; cell, rule, reader and tests done (8 of 8), nothing flown.
NEXT (forge): 1. Write r7's job, submit door and waiter (pattern `r5_turned.submit`, `plate_wait.sh` with its dead-unit guard; cap 11.5 h). 2. Sunday 01-03: the weekly page. 3. Launch only after the sitting freezes r7 (INBOX).
01-02 02:55 (DIRECTOR, ruling 316): design A; the freeze is the sitting's. Before it: step 1, the full-memory test of every side number, the two mended lines on the page, and one timing kernel (N and V, 60,000 decisions, ≤ 3 kernel-h; N must say 0 redraws, V 1).
state: DIRECTOR 11-21 (ruling 69, amends 61): round 1 is a KEEP round on E-food, NOT arm K. Its frozen terms are in `docs/ORDERS.md` J18 — write them into `experiments/forge/rounds/r1/spec.json` unchanged; that commit is the freeze; a term you cannot meet is an INBOX line, not a changed term. No result accepted before S13 (b)'s tripwire holds. Rank 2, ≤ 2 Kaggle sessions.
01-02 14:25 (FORGE) **ROUND 7 PRICED ITSELF AND FLIES** (9.66 h a kernel, 106.3 kernel-h, under both limits): pin `52ab96d0`, units 1-3 `pid=3207656`, 4-11 `pid=3207811`, logs `/data/jack-logs/j71/nowipe/`. Its successor P3 is built as a DRAFT (`prereg/r8_study.md`, `experiments/forge/r8_study.py`, 8 tests): even a perfect cure of the dip after a redraw would be missed by round 7's rule more often than not (seen .34-.43), so the page asks about the dip itself (.97 at 12 seeds).
NEXT: after 00:05Z launch P3's probe (command on the page; refused today, detached CPU share spent, ruling 181), `look` once, G or the stop on page and pool line; delete `/data/jack-logs/forge/r8/probe/dl`. Sunday's slot also owes the week's page in `FORGE_REVIEW.md`. Round 7: nothing until units 1-3 are home.

### F4 — The lessons file
**Do.** `scripts/lessons.py` (add / up / down / prune, with tests) and
`docs/LESSONS.md` seeded from this month's VOIDs and corrected rules.
state: DONE 11-26 14:10. `scripts/lessons.py` (add → 1, up +1, down −1, prune deletes at zero, list, check): every change needs a `--src` (what happened here); the same rule twice, a count below zero, > 40 lessons, > 280 chars or a hand-damaged block are refused and nothing is written; a pruned id is never reused. `tests/test_lessons.py` 17/17 (plain runner — the box has no pytest; 7 planted damages each refused).
`docs/LESSONS.md` already existed as the old prose archive cited by line number, so the counted lessons are ONE marked block appended at its end (no earlier byte or line moved; checked by `cmp`) — a reading the Director may overrule. Seeded with 12 lessons, each at 1, from November's VOIDs and corrected rules (rulings 30, 75, 76, 86/99, 100/109, 101, 103, 111, 114; J18's and J24's misses of 11-26). Use: a lane that is bitten again runs `up Lnn --src …`; one that follows a lesson and is misled runs `down`.

### F5 — The judge lock (for lane `system`, by the Director's order)
**Ask.** A tripwire first (hashes of the judge files checked by the runner
before it writes the ledger), then real separation (the runner under its own
user). Stage 2 does not open before this holds.
state: PLACED 11-20 as `docs/ORDERS.md` S13 (b): the hash tripwire. Separation under another user is not ordered (it writes outside the repo — the owner's to grant).
