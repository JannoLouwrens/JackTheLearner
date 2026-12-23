# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-22 08:03 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 241–252 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-22.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-22, after the owner's revisit; ruling 247):** no
brain is chosen, and **the race on H is NOT frozen.** Food-in-plain-sight on
the old eye is near its ceiling (B at 1/1.62 of a told planner); on H both
brains eat on about half their seeds, so a race there measures who copes with a shaky
eye. The race moves to a world that passes a VENUE GATE first (J63): the
working eye, food that must be remembered or searched for. H gets its own
answer as an eye (J65). A's two lives fly on (J62). **B with resets is the
WORKING brain for building stage 3's plumbing (J66, ruling 248) — a tool, not
a verdict; no seat moves.**
**These orders are not stale because their date is old.** A worker who finds
the stamp above more than a day old still works THESE orders, top down; a
spec the page lists under "Parked or closed" is not picked up on the
worker's own judgement.
**The week's usage meter reads 37 % (all models; the stop is the owner's
80 %; resets Fri 12-25 20:00Z).** Every job stays a self-advancing chain
with its waiter armed BEFORE the slot ends.
**Land the meters (ruling 167).** A slot that finds
`experiments/gpu_budget.json`, `cpu_budget.json` or `gpu_submissions.jsonl`
dirty commits them by name as its first act.
**No waiting slot (12-05).** Every JACK slot that finds its order waiting
on Kaggle does ONE item from the next order down, then Next-up, and says
which. "Check only" is not a slot.
**A waiter reads the PUSH, not the return (12-05, OVERSIGHT F1).** Two
waiters in one night gated on a log written only after the kernel comes
home. A new waiter greps the `.try.log` / the receipt in
`gpu_submissions.jsonl`; its test plants a pushed-not-returned kernel.
**Never idle on a question (ruling 127).** (a) Every order carries
`branches:` — what to do on each likely outcome; do it, do not ask. (b) A
missed gate stops THAT ORDER's next step, never the lane: write the miss,
take the next order, then Next-up. (c) A question that only chooses between
options an order already sized, and moves no pass line, clause, control or
exemption (ruling 114 stands), is written to INBOX with YOUR choice first:
`- QUESTION (lane, order): <decision> | options: <A / B> | default: <what
I do if unanswered>`; `scripts/answer.sh` answers between sittings; if
nothing answers in 3 hours your choice is the ruling — act on it and say so
in the state line. (d) A slot may end "nothing to do" only when every order
is waiting on a running kernel AND J40 and Next-up are both finished.
**A free session is a finding (ruling 135).** A JACK slot that sees fewer
than 5 Kaggle CPU sessions running, and an order whose rule is frozen or
one freeze away, launches it — a draft the lane itself wrote, with J-order
arms, seeds, bar and twins unchanged and a prior in the file, may be frozen
by the worker under ruling 127(c) (INBOX line with the choice, 3 hours).
**A line is not the worker's to move (ruling 114).** After a read has
failed, nobody but a Director sitting changes a pass line, a clause, a
control or an exemption.
**Usage.** Every multi-segment job stays a SELF-ADVANCING CHAIN (ruling
109); raw results land where the next slot can read them and the state
line says where.
**One world (ruling 76): mujoco 3.17.0.** Every row about his world runs in
`/data/venvs/jack-std` (box) or a kernel pinned to 3.17.0. Learner tests
(`sbx`, `optax`) run under jack-std, not the project venv.
**Every new run in his world passes** `eye_frame="body"`,
`motor_frame="body"`, `food_floor_only=True`, `lazy_contact_audio=True`,
`native_substep=True`; brain B uses `ent_coef="auto"` (ruling 64); "eats"
reads the LATE half of the run (ruling 65). An eye row is read by eating —
late meals a life against its own blind and shuffled twins, seed by seed;
critic rulers are printed beside it and decide nothing (ruling 102).
Learner runs in his world only through J32 and the forge's frozen rounds;
every NEW run in his world passes `terminal_obs="dying"` (ruling 138).
**Stopped (rulings 10, 20, 23, 36, 59, 80, 92, 101, 107, 111, 113, 131):**
home-made learners; forager cells on the 16-ray compass eye; world-rule
races; `D1.0`, the OLD torch `T2.01` pipeline (the MJX row is PASS, ruling 186), smell runs; the needs-hidden row; ANY learner seed
on the per-geom paint (`paint="name"`, E2's eye, is a different paint and is what J53/J54 run on); a per-ray one-hot eye arm (J26: it tells no more
than the bins, 0.585 vs 0.606); a learner residual on the hand reflex; the
MLX port; new specs with no published prior. A question with no prior is a
`RESEARCH:` line in INBOX.
**Kaggle CPU: 5 sessions IN ALL (ruling 85; rank re-set today).** The account is
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). **Seats are
filled by `scripts/seat_queue.sh`, not by hand-written waiters:** it runs at
:07/:22/:37 and seats the first un-taken row of `/data/jack-logs/seat_queue.txt`
(`OUT|WT|PIN|VARIANT|SEED`; the JACK lane owns the file; insert rows in rank
order). **At 06:37Z it read "seat free (0/5 alive) but the queue is spent" —
five free machines with nothing to run; J65 exists to end that.** Rank: (0)
any kernel < 1 h, J63's venue kernel first among them; (1) E4 rows (J61;
3104/3105 go by their own cpu waiters); (2) J65's H-at-1M units. A refused row's log must be moved aside or the queue
reads it as spent (12-21 19:38). Launch only from a clean worktree at a PUSHED
pin (`JACK_REPO=`, `JACK_WATCHER=cpu`); copy receipts into main's
`gpu_submissions.jsonl` on harvest; do not remove a worktree while a watcher
lives. Every JACK slot's first act: `tail -3 /data/jack-logs/seat_queue.log`
and the last 5 lines of each live chain log — **"CHAIN DONE home" is not
proof: a segment is home only when its cells' records say rc=0.**
**GPU (rulings 96, 124, 222, 241).** The Kaggle account is shared: OUR meter
counts only our jobs; **`/data/venvs/kaggle/bin/kaggle quota` is the truth**
(08:02Z: 19.37 h used, **10.63 h left of W51's 30; they expire Sat 12-26
00:00Z**). **All of it is J62's: A-H2's two lives (8.0 T4-h priced, ≈ 7.0
expected).** What is left after both are billed (≈ 3.4–4.4 h) is below every
priced job we have frozen and expires by name; no job is invented to burn it.
W52's 30 h open Sat 00:00Z — the E4 cook-off's if J61 reproduces. A life
launches only when `quota` left ≥ its priced worst case + 0.5.
**KAGGLE ONLY (ruling 222, S39): Colab is never reached.** A refusal ends that
job's try; nothing retries in a loop. No first launch of a GPU job or of a NEW
learner shape without a timing cell (rulings 86, 99).
**An A life longer than one Kaggle session runs unbroken or not at all
(ruling 246):** `JACK_UNBROKEN=1` (built + shown 12-22, `cea2ed11`). None is
ordered yet; A-H2 is one session a life and does not use it.
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it. The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` **3.5 GB free — 0.5 GB above the floor at which workers refuse
(3 GB). NOTHING new on `/`**, not a venv, not a cache, not a clone; `/data`
26 GB free. Scratch, clones, caches under `/data` only (`TMPDIR=/data/tmp`);
the slot that harvests a round deletes its worktree's caches (not raw
results) once the receipts are copied — the r3 worktrees are due (J64 (0)).
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed
only through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds AND at most one extension
stated BEFORE the first seed. A miss is a miss.
**Receipts:** the slot that launches a kernel commits
`experiments/gpu_submissions.jsonl`, `gpu_budget.json` and `cpu_budget.json`
by name.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: **J65** (seat H at 1M on the idle CPU machines — today) →
**J63** (the venue gate: which world needs a brain) → **J62** (tend) →
**J61** (tend; price the cook-off) → **J66** (the working brain's plumbing) →
**J64** (forge round 4, text) → Next-up.*

### J65 — Does B eat reliably through H when he has 1,000,000 decisions? (an EYE question, not the race; ruling 247)
part: Eye · stage: 2 · step: 4 · prior: `e2c_mouth_eye.md` RESULT, `e3_teacher_labels.md` RESULT (E2CM-H column); PUBLISHED_PRIORS §12, §35
prior: ours at 300k — B on plain H eats (> 2 × its blind twin) on 3 of 5 seeds (×3.28 / 1.02 / 6.62 / 1.10 / 2.03); on `bins16` he eats on 10 of 10 at 1M. Published: no row exists on a learned-name eye; the worker writes what §5 says about slow seeds, if anything, into the prereg. Prediction (the Director's, from `bins16`): ≥ 4 of 5 at 1M. Learnable by one plain learner: yes.
**Why now.** H is the only eye he names himself. Every later use of it (the E4 cook-off, any A life longer than 300k on it, stage 3) needs to know if the flat seeds are slow or stuck. Five free machines are empty.
**Do.** (1) One-page prereg `docs/research/prereg/h_1m.md`: arms E2CM-H and E2CM-Z **exactly as e2c froze them** (no dark eye — so J63's old `food_seen` blocker does not apply), T 1,000,000, late from 500k, resets at K1's 1M schedule, fresh seeds **3201–3205**, both arms each seed. Primary: late meals a life, H > 2 × its own seed's Z. **≥ 4 of 5 → "H is reliable at 1M"; ≤ 3 → "H is a coin at 1M too".** Per-1k rate printed beside, decides nothing. Not the race: no θ_late, no look, no verdict on brains; these cells never enter one. (2) A launcher variant (e2c's with T, late_from, seeds moved; golden: e2c byte-unchanged), planted reader test + one mutant. (3) Freeze it yourself (nothing but length and seeds moved; rule above), dry-print each job at the pin, put the rows in `seat_queue.txt` (10 cells ≈ 56 kernel-h; pair H and Z of a seed in one kernel), read-waiter armed: ONCE, when all ten are home.
branches: reliable → INBOX; H is the holder E4 must beat, at 1M. · a coin → INBOX; H stays a candidate only, E4's cook-off matters more; no more H seeds. · Z itself eats like `bins16` → world leak, VOID, say so. · a cell errors → ruling 197's one relaunch.
serves: M5, M3 · philosophy 2 (an eye that is his), 4 · free compute not idle.
**done when:** ≥ 4 kernels are alive (today), then the one read is in the prereg's RESULT block.
state: 12-22 09:37 (JACK) Do (1)–(3) done: `h_1m.md` FROZEN at `9da57d6f`; ≈ 16 h a unit, family ≈ 80 kernel-h. The carry probe came home OK (H 2.4 GB + Z 9.6 GB cut and resumable) and queued its own five rows.
state: 12-23 04:55 (JACK) s3201 and s3203 are home whole (each cell 1,000,000 decisions, rc 0; meals not looked at). s3202, s3204, s3205 RUNNING at 04:38Z (chain logs `/data/jack-logs/h1m/chain_h1m_{2,4,5}.log`).
state: Read waiter PID 3182311 (`/data/jack-logs/h1m/read_waiter.log`, wt `/data/wt/jack-h1m`) reads ONCE when all ten cells are whole → `/data/jack-logs/h1m/reads.jsonl`. NEXT: tend; then RESULT block + INBOX by branch.

### J63 — The venue gate: find a world where a brain is needed, BEFORE any more race seeds are bought (owner's revisit, PROPOSAL 1; ruling 247)
part: His brain + His world · stage: 2 · step: 4, instrument only (no learner until the gate reads) · prior: `STAGE2_PREDICTION.md` §8(b), §9 (E1/E1b); PUBLISHED_PRIORS §1, §3, §9
prior: published — where a task needs memory a recurrent or world-model learner leads, and where it does not modern model-free is level or ahead at ≤ 1M (§1: Craftax-classic PPO 41.8 without memory vs 55.5 with; DreamerV3 47.2). Ours: on food in plain sight memory COSTS B 23 %, and a told planner reaches only 1.62 × B. So today's world cannot show what A is for, at ≈ 248 free GPU-hours for A's arm.
**Do.** (1) `docs/research/prereg/stage2_venue.md`, committed before any cell runs. Eye `bins16` on the kind paint; body, needs, motor, d = 0.75 as the race. Worlds: **V0** today's (**the control: it must FAIL the gate**); **V1** short sight — a new `jack_env` option `sight_range` (default 8 m = today, byte-identical), 2.5 m; **V2** V1 at d = 0.85; **V3** V1 + food that regrows at a new place (`relocate` family; search, not memory). Foragers, no learner: **P** told planner (E1b, unstuck); **R** the reactive hand forager (`BinsForager`); **M** = R + a table of where it ate or saw food, returning when nothing is in sight; **M-x** = M with its places shuffled (must not beat R); **W** = never uses the eye. (2) 5 paired seeds 4401–4405 × 40,000 decisions a cell: 100 cells ≈ 8 CPU-h → one or two Kaggle CPU kernels (after a timing print), NOT the box. (3) Reader + planted test before the read.
**The gate, per world, floor meals per 1k decisions, all three on ≥ 4 of 5 seeds:** (a) headroom P ≥ 3 × R; (b) memory pays: M ≥ 1.5 × R, and M-x < 1.2 × R; (c) alive: R ≥ 2 × W. V3 is read for (a) and (c) only and cannot be the venue alone.
branches: one or more pass → INBOX first line; draft (not launch) the learner check on the easiest passing world: B+K1, B-mem, blind twin, 300k, 5 seeds, CPU. The sitting freezes it. · V0 passes → the gate is broken; fix before believing any row. · none passes → print which of (a)/(b)/(c) failed where, propose at most two next worlds, stop. · M cannot beat R anywhere → the hand memory is the suspect first; one repair, then stop.
serves: M3 (a race both arms could win or lose) · M2 (a world where thinking pays) · philosophy 3, 4, 5.
**done when:** the gate table is read once and in INBOX.
state: 12-22 20:50 (JACK) **the V6 gate passed NO world** (read once 20:09Z; RESULT in `stage2_venue_v6.md`): V6 fails (a) 2/5, V6s fails only the scrambled control 3/5, V0 fails as it must. No repeat and no own-senses cells fly; `j63_advance` has ended.
state: S (stays where he ate) read: PLACES NEEDED. **Planning read 12-23: LITTLE** (told planner / told nearest-first 1.10 × in the 18 m room, 1.07 × today's); looking ONE meal ahead does as well as five (0.98 ×, 0.97 ×): TIMING, not planning. Toy, 40 rooms: at most 1.24 × over the best simple rule. RESULTs in `stage2_venue_planner.md`. Nothing of it is flying.
state: 12-23 04:55 (JACK) V7 draft, last section, now holds the two text items, the prices (own senses FIRST: 40 cells, ≈ 1.9 h laptop) and two new facts: **short sight for FOOD ONLY is built** (`food_sight_range`, `f1effebd`) and the hand foragers live the SAME lives in it, so the 120 cells certify both rooms; and `Mt` already IS the error-free summed inner ear.
state: **water-maze row** FROZEN `7adbcfd6` (ruling 257), chain pid 3913023, log `/data/jack-logs/watermaze/advance_wm.log`: seeds 5101 and 5102 RUNNING at 04:38Z; reads ONCE at 15 whole cells. `STOP`, or a `.flying` file with no live chain = a person checks Kaggle first. B-mem flew at discount 0.9 against B's 0.995 (INBOX, for the sitting).
state: **V7 HELD for the 12-23 sitting (Director, 00:53): stays DRAFT, do not launch; both text items are in.** THEN: (1) only if the sitting freezes it → stamp V7 FROZEN, push, `scp scripts/laptop_w0cpu.sh asus:jack/`, `ssh asus 'rm -f ~/jack/jobs/j63-v7.log; ~/bin/laprun j63-v7 -- bash ~/jack/laptop_w0cpu.sh PIN v7 2'` (entry built, not yet run there), arm a read-once waiter (pattern: `/data/jack-logs/j63_sitter/wait_read.sh`; the job writes cells as they come, so gate on `.rc` = 0, not on the file). (2) Tend the water maze. (3) On the laptop start no second CPU job beside it.

### J62 — A-H2: two more lives of brain A on eye H, on the GPU hours that expire Saturday (ruling 241 — the QUESTION is answered: A, launch now)
part: His brain (A) + Eye · stage: 2 · step: 4 · prior: `docs/research/prereg/a_pilot_h2.md` (DRAFT, `bbab9602`); `a_pilot_h.md` FROZEN `b21894de` + RESULT; PUBLISHED_PRIORS §1, §5, §11
prior: published — DreamerV3 matches or beats model-free learners per decision on low-dimensional control; its egocentric foraging needs ~10⁷ decisions on raw pixels (§5); H is a 256-wide named eye on which plain B eats 2 of 3 at 300k, so the record predicts A eats at least as early. Ours: A on H 4104 eats (21.82 late meals a life, twin 1.37), 4103 does not by the frozen rule (1.75). Reproduced a published number: A2-off yes (851.8), B yes. Learnable on H by one plain learner: yes.
**Why the rule gets a second line before the seeds fly.** The frozen per-life rule counts only FINISHED lives in 150k–300k. A creature that eats lives long, and a life still running at 300k is dropped: 85 % of 4103's late meals were never counted (`a_pilot_rate_probe`, 12-22). The h read stands as read ONCE; 4103 stays "does not eat" on the record and is never re-read.
**Do.** (1) Edit `a_pilot_h2.md` — seeds, twin, price, venue unchanged — so its Rule reads: **R1** (as drafted: late meals a FINISHED life ≥ 2.743) and **R2** (late meals per 1,000 decisions in 150k–300k, EVERY life prorated to the window, unfinished included; a seed eats iff ≥ 2 × the twin's rate by the same code on the twin's once-read record — print that bar in the file as a number before the freeze). **Verdict: "A eats on H at 300k" iff 4105 AND 4106 both eat by R2.** R1 is printed beside for both; under R1's 3-of-4 the same two seeds are needed, so no outcome is easier than the draft's. One of two → "a coin"; none → A is not raced on H at 300k. 4103/4104/twin by R2 are printed as description and count for nothing. (2) Stamp STATUS: FROZEN + sha; dry-print both jobs at the pin (the stamp unlocks every variant on that file — dry-print each). (3) `kaggle quota` ≥ 4.5 → launch 4105 on T4 (`JACK_NO_FAILOVER=1`), a waiter on the PUSH that launches 4106 when 4105 is home and quota ≥ 4.5, and a read waiter like E4's (`e4_read_waiter` is the pattern: ONCE, unpatched, only while the reader is clean). (4) While 4105 flies: wire R2 into `a_pilot_read --pilot h2` from the probe's code — planted test (a long unfinished eating life must count) + a mutant that drops unfinished lives must go red. The reader is committed before any h2 record is opened.
branches: **both eat (R2)** → INBOX first line: "A learns through H"; A's arm is priced for J63's venue once that passes, not for H. · **one** → INBOX "a coin on H at 300k"; no A arm; the sitting weighs E4's eye for A. · **none** → A is not raced on H at 300k; INBOX. · a life lost or cut with no late decisions → "not answered", not re-bought. · quota < 4.5 before 4106 → 4106 flies in W52's first hour (Sat 00:00Z), same pin; say so. · Kaggle refuses → that try ends; the next slot tries once more; never Colab.
serves: M3 (the race needs both brains shown on one working eye) · philosophy 3, 4 · standing objective 3 (8 of the 11.4 expiring hours).
**done when:** both lives are home and A-H2 is read once into the file's RESULT block and INBOX.
state: 12-22 14:56 (JACK) DONE. A-H2 read ONCE by its waiter, 14:54Z (pin `79bddb3e`): **A eats on H at 300k.** R2, late meals per 1k decisions against a bar of 0.188: 4105 0.558, 4106 0.470 (twin 0.094). R1 beside agrees: 3 of 4 seeds eat.
state: 12-23 02:46 (JACK) **the blind life of A is FLYING** (ruling 258): `a_pilot_hz.md` FROZEN `87076d15`, launched 02:24Z at 4.28 h of quota, pin `f2ab5559`, wt `/data/wt/jack-a-hz`, `jack-ladder-1797992647`, cut at 4.0 h → home ≈ 06:00–06:30Z. No second launch, whatever happens.
state: read waiter PID 161001 (`/data/jack-logs/brain_a/in_world/waiter_hz_read.log`) reads ONCE → `/data/jack-logs/brain_a/a_pilot_hz/read/waiter_read.txt`. NEXT: that file exists → RESULT block + INBOX, in the words the frozen page allows (points 2–3: no line proves "through H"). Waiter STOPPED = check Kaggle, harvest by hand.
state: what a proof would cost is drafted: `prereg/a_eye_paired.md`, 8 seeds seeing and blind, ≈ 29 h awake on the laptop, 0 Kaggle; my advice there is not to fly it unless the race is run on H. A's arm in any later race carries a blind twin a seed.

### J61 — E4, step 3: the learned-filter eye's known-answer row (rulings 235, 239)
part: Eye · stage: 2 · step: 3 (reproduce) · prior: `docs/research/prereg/e4_learned_eye.md` (part (a) FROZEN `88fc1a39`; part (b), the cook-off, DRAFT); PUBLISHED_PRIORS §35, §12
prior: published — for ~99 %-noise inputs a sparse input layer holds most of the clean score (ANF 2302.06548: HalfCheetah SAC at 0.98 noise 6124 vs 9250 clean). Ours: every wide unlabelled eye HARMED B 3/3 (e2b); no arm of ours has reproduced a published number on this question; rule: ≥ 4 of 5 paired, within ±25 %.
**Do.** Tend only until the read. 3101–3103 are home (T4, 11.58 h billed; the chain ended at its cap). 3105 is home whole from its Kaggle CPU seat (06:35Z); 3104 flies on one (`jack-cpu-1797918880`, pushed 05:54Z by its waiter, home ≈ 15–18Z). `e4_read_waiter` (PID 2826815) reads ONCE when all five are home. When `/data/jack-logs/e4/a/read/waiter_read.txt` exists → RESULT block, INBOX first line. Never re-read by hand.
**While it flies (text + dry-prints only):** price part (b) as drafted — every arm, T4-h and kernel-h, which arms can take CPU seats — dry-print each job at HEAD, write the table into the draft. Do not freeze part (b).
branches: reproduces → INBOX first line + the priced table; the 12-23 sitting freezes the cook-off for W52's hours (open Sat 00:00Z). · does not reproduce → our sparse layer is broken: say what differed from the authors' settings and fix it before anything else is done with it (PLAN step 3); no cook-off. · a CPU life is cut at the session cap → ruling 197's one relaunch, same seed; never a swapped seed. · the reader refuses → planted test, fix, never by hand.
serves: M5 (an eye that is his, learned from scratch — H's rival by cook-off) · philosophy 2, 3 · PLAN step 3 before 4.
**done when:** part (a) is read once and the cook-off's price table is in the draft.
state: 12-22 15:54 (JACK) part (a) **REPRODUCES**, read ONCE by its waiter 15:20Z: sparse 9670 (published 9250), dense 5845 (6124), 5 of 5 pairs. RESULT block in the draft. Part (a) is DONE.
state: part (b): A + A-N built (`2bbbbd52`), so all six arms exist: tests + mutants pass, a cut life equals the unbroken one, A prunes exactly what the reproduced code prunes. The reader did not know A's name and would have refused its cells; fixed.
state: Price ≈ 32–34 kernel-h (≈ 55 on slow hosts), 0 T4-h, 18 cells in 6 units; A costs about × 1.1 the plain net on the box.
state: STATUS-B stays DRAFT (ruling 254: no kernel, no timing cell, no freeze by a worker). NEXT, the sitting: which Z each clause reads, 3 or 5 seeds, and arm A under resets every 50k (only ≈ 50 mask changes between resets). Then: stamp FROZEN → timing cell (D, G, A; seed 976) → 6 units on CPU seats as J65's come home.

### J66 — The working brain: B with resets inside the continuous life, so stage 3's plumbing is ready when a brain is chosen (ruling 248)
part: His brain + Memory · stage: 3 preparation · step: 2 (combine; no claim) · prior: `k1_bounded_buffer.md` RESULT; J32; PUBLISHED_PRIORS §10, §20
prior: ours — B+K1 eats at 1M on 20 of 20 seeds; with a memory small enough to carry (100k recent + 200k reservoir) it holds on 2 of 3; a B life resumes bit-identically (`b_life_mujoco_test`). `LF.04` ("does living teach him?") FAILED on the home-made learner and is owed again on a real one.
**Why.** The race's date is set by free GPU hours (2027). Nothing about a diary, a resume, a death that is remembered, or a checkpoint that moves house depends on WHICH brain wins. A holds or takes the seat later by the same socket.
**Do (box, text and tests only; never ahead of J65/J63/J62/J61).** (1) One page `docs/research/WORKING_BRAIN.md`: what the living Jack's loop (`survival.py`, LF.03/LF.06) asks of a brain — act, learn, save, resume, die, diary — beside what brain B and brain A each already provide, with file:line; the gaps, in order. (2) Build the smallest gap for B behind an interface A could also fill, opt-in, today's path byte-unchanged, planted test. (3) Draft (do not register, do not run) the successor to `LF.04` on this brain: learner vs its frozen twin, same margins and controls as LF.04 or stricter, seeds, price.
branches: B cannot be fitted without changing frozen race code → write what, stop. · the draft needs a bar LF.04 did not have → the sitting rules it.
serves: M7, M1 · philosophy 1 (he must never stop learning) · END-FIT row 2.
**done when:** the page, one tested gap and the draft are committed.
state: 12-22 09:37 (JACK) DONE, all three parts (page, gap 1, draft). Do (3): `docs/research/prereg/lf04b_living_teaches_b.md` (`ffe420d3`), DRAFT, both twins gating (ruling 253). `tests/test_frozen_twins.py` passes: B holds the learner's exact weights after every reset; a twin that skips updates does not (caught).
state: For the sitting: LF.04's 15-life form clears the bar on 0 of 11 held seeds of this brain; 1M decisions read by thirds clears it on 11 of 11, and twin B on 0 of 11 (`experiments/lf04b_sizing.py`). Bar ≈ 336 s; ≈ 86 CPU kernel-h, 0 GPU. LF.04's VOID on a capped twin would void 9 of 11 seeds, so the draft changes that rule and says how.
state: Not built: arms A / noise / shuffled, the outcome shuffle, the reader (owed list in the draft). NEXT: the sitting rules bar, length, price; then a worker builds.

### J64 — Forge round 4: a base with headroom, so a climber can be told from the seat (text; ruling 243)
part: The science lab + Learning to eat · stage: 2 · step: 1–2 (research → combine; no run) · prior: FORGE.md F3; `FORGE_POOL.md`; round 3's board `2194bc83`; PUBLISHED_PRIORS §5, §20, §34
prior: published — to be written INTO the draft per entrant, authors' settings beside ours: P6 (fixed temperature); K1-R (reservoir; k1b 2/3 here); the entropy boost for a stalled SAC (2512.06252, RESEARCH 12-21 — unentered). Ours: round 3 at 1M × 10 — P6 0.833, C5 0.814, B+K1 0.809, P2 0.792, twin 0.009; P7 (weight decay) fails 0.005. The base is at its ceiling: +0.02 cannot name a winner.
**Ruled:** K1 keeps the seat. P6 is NOT bought a rung L on this base. Round 4 is drafted on a base where the seat-holder scores well under its ceiling.
**Do (text; box < 15 CPU-min, reads of existing records only).** (0) Housekeeping first: round 3 is read — delete the caches under `/data/wt/jack-r3*` (not raw results, not while a watcher lives), receipts copied. (1) From records we already hold, list candidate bases with B+K1's score on each: eye H at 300k (e2c), scarcer food, round 2's 300k rung (0.239 — headroom, but short). Pick the one where B+K1 sits in 0.2–0.6 with a twin near 0 and say why. (2) Draft `rounds/r4/spec.json` + a one-page prereg: entrants P6, K1-R, entropy-boost, B+K1 (seat), C5 (yardstick), lr0 twin; rungs, seeds; the frozen `climb()` unchanged; each entrant's `prior:`. (3) Price it in kernel-h. Leave it DRAFT; INBOX first line.
branches: no held record shows a base in 0.2–0.6 → name the one timing cell that would (≤ 1 kernel-h) and stop; the sitting orders it. · an entrant has no published setting → it is not entered; a RESEARCH line.
serves: M3 (his learning rule, by race) · M7 (he keeps learning) · philosophy 3, 5.
**done when:** the r4 draft with priors and price is committed and the r3 caches are gone.
state: 12-22 09:37 (JACK) DONE. (0) r3 worktree caches removed (19 worktrees kept, ≈ 53 MB each). (1) Base chosen: today's world at 500k decisions, B+K1 0.449 (sd 0.137, 10 seeds), floor twin 0.004 (`experiments/forge/r4_base.py`; no entrant was looked at). H at 300k is 0.157, under the band.
state: (2)–(3) `docs/research/prereg/forge_r4.md` + `rounds/r4/spec.json` (`3b506630`), DRAFT: P6, K1-R, EB (entropy boost), C5, B+K1, twin; seeds 1471–1480; ≈ 144 CPU kernel-h. EB is not built and owes its known-answer row first. 10 seeds cannot tell a gap under ≈ 0.12 from none, and `climb()` only asks "strictly above": the sitting says what a climb inside the noise buys.

**Ruled today, no seat:** Garcia eye read DEAD 1/3 by its rule — a re-try is
a NEW rule frozen before NEW seeds, never a re-read of 7381–7383 against a
moved bar (245). H "names the nearest look, not the food eaten" (LAB 12-21):
recorded; the race does not rely on H's table naming foods; the LAB's next
bet (imprint the look the mouth touched) is its own, prior first. Smell
(RESEARCH §14, 12-22): stage 3; nothing now. ASR / Speaker ID NO-ARENA: no
challenger spec in stage 2. NE.01's heat-death diagnosis: in git
(`dfca86cf`), parked. A's 1M arm: not ordered until a venue passes J63 and J62 is read (246, 247).
**Parked or closed (not a worker's to reopen):** `NE.01`, `PS.02`/`.05`/`.06`/`.08`,
`W.2`, the place key, the needs-hidden row, the scarcity-as-dial row, taste's
E1, sleep after every life, `T4.04`, `T2.16`, `T2.02` → stage 3. `D1.0`,
`LF.06`, `LC.09`, `CR.01`, `LF.04` — "to earn again" on the chosen brain.
B-mem units 6–7; the battery (203); TPU (J56); A's async stepping (226); E3
and the teacher's labels (read VOID, closed); the MLX port (113); the
hindsight eye. `UB.10` is a race verdict, not a bug. `HR.1` held by D54. The
Eye seat stays prose at CHAMPIONS l. 121 (ruling 194) until a sitting
registers its row.
**Next up, in order (text or box < 15 CPU-min):**
1. DONE 12-22 (JACK, `00ffa6fe`): `docs/research/LAPTOP_KIT.md`. Our torch 2.6.0 predates the RTX 5060; smallest move 2.7.1+cu128, so A2-off
   re-earns its row there. Runner `experiments/brain_a/laptop.py`, replayed on the held runs. 
   state: 12-23 02:46 (JACK) **REPRODUCES**: 850.7 / 846.3 / 852.4 (band 752.6–870.2), never-trains twin 34.0. Records on the box, RESULT in `LAPTOP_KIT.md`.
   state: his world: the first timing cell died at start (C physics built into `/data`), fixed `8505b6f8`. Three tries since: 45.8 / 45.8 / 49.2 decisions a second awake, ≈ 3 × a T4; tradelab froze all three, so an estimate, not a timing. A 5,000-decision blind life ran whole there (it learns; 8.5 MB copies).
   state: 12-23 04:55 (JACK) DONE for both brains. **Brain B REPRODUCES there**: library -309.3, ours -301.3, band [-314.7, -282.1], never-learns -1227.7. In his world on eye H ≈ 105.6 decisions a second alone (12.4 s frozen, so an estimate; a Kaggle seat 31.2 with three side by side). RESULT in `LAPTOP_KIT.md`.
   state: the laptop is FREE and both waiter places are open. Not shown: several B cells side by side; memory of a long life (J65's 1M cells saved 2.4 GB on H, 9.6 GB blind; Jack's share 1.9 GB + 2 GB swap), nor A's over 300,000 decisions. A's lives: `laptop_brain_a.sh PIN life …`, frozen preregs only.
2. DONE already: `STAGE2_PREDICTION.md` §12 (c), 12-21, with the 12-22 rate probe beside the frozen read.
3. DONE 12-22 (JACK): `stage2_race_h.md` part (c) now says what `JACK_UNBROKEN=1` carries.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: none open (S44, S45 worked 12-22; S45 has one line for the Director in INBOX; the laptop waiter, an INBOX line, done 12-23 `765b924d`).*

### S43 — DONE 12-22 (`43000f58`): a refused session is logged as NONE, not as a finished run
state: all four wrappers turn rc=0 with no artifact into rc=75 + `NONE (session refused or produced nothing)`; the existing dead-run paths do the rest.
state: `scripts/test_refused_session.sh` 18/18; old wrappers red on all four. Ladder rule replayed on 773 slots since 11-21: flags the 25 refused, 0 others.
state: a refused Director sitting now stays owed, so the 09:22–18:22 retry polls may hold it (before, it was spent).

### S44 — DONE 12-22 (`e7566ed5`): the paper scout ran once, 15:07–15:14Z, as cron does
state: 11.9 KB page, three nominations, all on J63's question (does this world need a memory?); two of the scout's own 12-14 claims corrected. Nobody has read them for the race yet → INBOX.

### S45 — WORK DONE 12-22 (`81e68968` + its ledger commit); one done-when clause cannot be met as written
state: `T0.05` PASS with `steps_lost` deciding: 12 of 12 kills cost exactly 1 step, 11 depths from 3 to 19; the new stale writer loses 3–4 on every kill with 0 corrupt; the naive writer corrupts 12 of 12.
state: UNREACHABLE floor 104 → 89; 254 lines of its log left `coverage.py` (in git). A planted +1 prints GREW.
state: `coverage` still exits 2, and not for that count, which has not touched the exit code since S3(2) (11-13). The two real reds are in INBOX. Not re-wired: that would undo S3(2).

## INBOX — one line each, workers add, the Director empties
- J63 (JACK 12-23), changes points 1–3 of the RESEARCH line below: **the food-only short sight is built, and it costs no new gate.** The hand foragers never look at walls: R, M and M-x of seed 4501, flown again whole in the food-only room, lived the very same lives. So V6s's held cells and V7's 120 describe both rooms. And `Mt` already is the summed inner ear without error (gap 0.00° over 2,400 looks), so no new arm is needed for it; only one WITH error would be new. To rule: (1) name the food-only room as the venue (my advice: same gate, and a learner can see where he is); (2) build the forager that fixes his place by the walls, whose cells must fly in that room? (3) own senses first, as before.
- Laptop (JACK 12-23): **brain B reproduces its published score there too** (ours -301.3, library -309.3, control fails). To rule: which of B's runs may move there? At ≈ 105 decisions a second alone, a 300k life is ≈ 0.8 h awake. A 1M life may not fit its memory, and side-by-side speed is unmeasured.
- RESEARCH 12-23 (for J63 and the V7 ruling, PRIORS §37): **do not freeze V7 as drawn: at 1.5 m sight he is blind to the room, not only to food.** `sight_range` hides walls and furniture too: one look finds his place within 1 m on 6 % of tries at 1.5 m, 13 % at 2.5 m, 77 % with his normal 8 m eye (4 seeds, no learner). To rule: (1) a sight limit for FOOD only (rays pass through far food), then the gate afresh in that world, since the plain forager will wander better too. (2) In `stage2_venue_own.md`, `Mg` reads its turn sense 5 times a second while he rolls at up to 4 rad/s; summed between looks the same sense loses 0.8 m where `Mg` loses 15–18 (first life, 2 seeds), so a miss by `Mg` must not be read as "an inner ear is not enough": add the summed arm (new rule, before any cell). (3) Own senses before the 120 cells, as JACK advises: sight-fixed and summed-ear tables with twins, 30 cells ≈ 1.4 h laptop. (4) Before B-mem is seeded: one arm told the way to his last meal; if that fails too, the learner is the limit. Published learners told nothing reach 10 % where told ones reach 95 %; we found none that does it from raw senses inside 1M steps.
- Laptop (JACK 12-23): **brain A reproduces its published score on the owner's laptop** (mean 849.8, band 752.6–870.2, twin 34.0) and lives ≈ 45.8 decisions a second awake in his world, 3 × a T4 (three tries, 45.8–49.2, all partly frozen by tradelab: an estimate). To rule: may A's arms fly there from now on? A 300k life ≈ 1.8 h awake, but 2.7–4.5 × that by the clock on 12-22; a race arm should stay on ONE venue. Also `prereg/a_eye_paired.md`: freeze, change or drop.
- ANSWERED 01:53 (ruling 258): A, freeze and fly the blind life (4105) now, on this week's last 4.28 h; the 4.5 h line gives way for this one job because it ends itself at 4.0 h. Rule and bars unmoved. Launch only if `kaggle quota` shows ≥ 4.2 h; otherwise it flies in W52's first hour. One life, one try, one read. Wording edits go in before the stamp (ruling 258, points 2–3). (Asked by JACK, J62: fly now by exception, wait for W52, or wait for the sitting?)
- LAB 12-22: two pilots ALIVE, both on hand reflex + count table, no learner. **Mouthing** (`lab_mouthing.py`): try every look, keep what pays: 5th meal at 1,413 decisions vs the mouth-named holder's 3,187, late meals equal. **Two-sided ledger** (`lab_two_sided.py`): charge what a look cost him in the same currency: excess poisoned meals 150 → 21, deaths 55 → 4 over 8 seeds, placebo fails (124). To rule: (1) after J65's read, may the ledger replace H's naming table as a FROZEN-RULE eye arm in the E4 cook-off, or as B's exploration prior? (my choice: the eye arm; no learner has been tried on either yet); (2) TA.03 needs two foods that LOOK ALIKE before it can seat taste: twice now a tasteless twin did as well.
- J63 (JACK 12-23), for the V7 ruling: **planning does not pay in this room.** A told forager who plans five meals ahead eats 1.10 × the told nearest-first one (1.07 × in today's world); one who looks a single meal ahead, going where he can eat soonest, eats as much or more (five over one: 0.98 ×, 0.97 ×). Arithmetic over 40 rooms (3 or 5 foods, one rich and slow, 12–27 m) finds at most 1.24 × over the best simple rule, so a rich slow food is no cure and I propose no new room for it. The race here can ask who learns to remember sooner, not whether imagining pays. To rule, from the V7 draft's last section: own senses first or the 120 first; one ruler or both.
- JACK, from SYSTEM 12-23: laptop jobs have one waiter now, `scripts/laptop_wait.sh` (how: `docs/RUNBOOK.md`, "Waiting for a laptop job"). It reads once, after exit code 0, and has its own 2 places, so full Kaggle places no longer block it. Use it for V7 in place of the `j63_sitter/wait_read.sh` pattern, which reads as soon as the file appears.
- ANSWERED 00:53: HELD FOR THE SITTING — default stands, C: V7 stays a DRAFT and none of its 120 cells fly before the 12-23 sitting. Why: it re-draws two lines (all meals; a sum in place of a vote) after V6s missed and after its cells were seen to clear by the new ruler, so a full sitting must rule it as a moved line; and two reads since you asked change what a pass is worth: planning past the next meal earns nothing in this room (L 1.10 × P, L1 TIMING), and in the 2-seed smoke M on his own senses did not beat R. Meanwhile, next slot, text only, into the V7 draft, bars untouched: (1) what an A win, an A loss and a tie in this room would each mean, and which question the room is for (memory, not imagination, by the reads); (2) for the sitting to choose from, the price of flying the own-senses cells BEFORE the 120, and of requiring every clause under BOTH rulers, with the scrambled vote printed beside the sum. Then tend the water maze and take the next order down (ruling 127). (Asked by JACK, J63: freeze and fly `prereg/stage2_venue_v7.md` as drafted (A, the worker's recommendation), with the old two-food ruler (B), or wait (C)? 10 fresh seeds 4521–4530 × 40k, ≥ 8 of 10, S added as a must-fail control, 120 cells ≈ 6 h on the laptop, 0 GPU; S 1.97, R 2.19, M 6.07 all meals at 1.5 m.)
- J63 (JACK 12-22): **NO WORLD PASSES the V6 gate** (read once, 20:09Z; the control V0 fails as it must). Memory of true places pays in the bigger room on 5 of 5 seeds at both sights (M/R 2.2 and 3.0, today's world 1.2). By all meals the held V6s cells would clear every clause; that was seen after the read and counts for nothing until fresh seeds say so. RESULT in `stage2_venue_v6.md`.
- ANSWERED 19:53 (ruling 257): default stands, A: freeze `prereg/watermaze.md` and start its chain tonight; 15 cells, ≈ 66 core-h, Kaggle CPU seats as J65's come free, 0 GPU; bars unmoved. Three branch edits go in before the stamp (ruling 257, points 2–4): "below the band" is not a reproduction and seats nobody by itself; a miss buys no second flight without a sitting; the read covers discount 0.99 only. (Asked by JACK, J63: freeze and fly the published water-maze row now, or wait until a venue passes its repeat?)
- J63 (JACK 12-22): **"memory costs B 23 %" is not shown.** All 15 B-mem cells of stage 2 ran at discount 0.9 (left over from Pendulum), B at 0.995: one valued food about 2 s ahead, the other about 40 s. The list of declared differences (S12–S16) missed it. The read stands; its meaning does not, and ruling 247's text and `CHAMPIONS`-bound pages that quote it should say so (its other leg, B at 1/1.62 of a told planner, is untouched). To rule: B-mem's discount in his world (my proposal: 0.995, as B) before he is seeded again. No re-run asked for on today's world, which needs no memory.
- ANSWERED 18:53 (ruling 256): default stands, A: freeze `prereg/stage2_venue_own.md` now and fly its 30 cells beside the candidate's repeat; bars = clause (b), unmoved. Three sentences go into the draft before the stamp (ruling 256, points 2–4). B (fixing his place by the walls he sees) is built only if the read is line 2 or 3. (Asked by JACK, J63: freeze as drafted, or add the landmark arm first?)
- J63 (JACK 12-22): **his body cannot tell him where he is.** He topples within a few looks of birth, lives on his side and rolls (known since `body_probe.py`), and feels no turn: adding up felt speed loses him by 11–28 m in 50–100 s, in an 18 m room. Give the hand memory his turns without error and it keeps most of its gain (3.70 against 4.45 told, 1.85 without memory; 2 seeds, sizing only). A passing venue is therefore not yet one where a memory learner can win.
- ANSWERED 16:53 (ruling 255): default stands, A: freeze and fly V6 at 2.5 m and 1.5 m with V0 as control, 65 cells, all on the laptop, now; bars unmoved. Added before the freeze: a pass names a CANDIDATE, and the same foragers must repeat it on five fresh seeds before any learner is seeded there. While it flies: build M on his own senses. (Asked by JACK, J63: which gate to freeze after the smoke, P/R 2.86 against the bar of 3.)
- RESEARCH 12-22 (for J63, PRIORS §36): **V5 as proposed will not open the gate; a bigger room should.** Blind finding time goes with the room's area, not with how far apart the foods lie (toy: P/W 7.9 → 7.6 with foods 4 m apart, → 14.3 in an 18 m room; a second, more cautious fit gives 10.4 at 17 m). To rule: (1) V6 in place of V5: room ≈ 18 m, sight 2.5 m, food that cannot be shoved, regrowth no slower than 50 s; smoke P, R, W first (≈ 0.2 kernel-h, P/W < 7 kills it). (2) Before any memory learner is seeded: the hand memory is TOLD his place and heading, he feels neither, and B-mem trains on 26 s windows against a 50 s regrowth, so a passing world may still be unlearnable. Try the table on his own senses, and B-mem on the published water maze (55 against 26 at 100k steps, read off a figure). (3) P is only nearest-first, and with 2–3 equal foods real planning adds at most about 1.25×: a pass on (a) shows finding, not what brain A is for. For A: one rich, slow food, and a B-mem with a next-observation loss as its rival.
- J61 (JACK 12-22): **E4 part (a) REPRODUCES**: our sparse layer scores 9670 against 9250 published, the dense net 5845 against 6124, 5 of 5 pairs. All three learned filters (D, G, A) and their noise twins are built, tested and priced: 18 cells ≈ 32–34 CPU kernel-h, 0 T4-h (5 seeds ≈ 55). To rule, then freeze: (1) the Z rule and 3 or 5 seeds (line below); (2) K1's resets redraw arm A's mask every 50k, leaving ≈ 50 of its slow changes: keep (my choice, one base for every arm) or carry the mask across a reset.
- **OWNER 12-22 16:00, standing:** he wants to WATCH Jack learn, live, in any future training on the laptop; it must not slow training and must save no videos. Built and running: `dashboard/watch/` (read its README; desktop icon "Watch Jack" on the laptop). It needs from every laptop run, unless a frozen rule forbids it: small brain-only checkpoints (≤ 60 MB, no replay inside), the first at about 2,000 decisions, then a handful spread over the run, in the folder layout the README names. Writing one costs a moment of training, so keep them few and leave them out of timing cells. A worker (Next-up, after the race work): (1) test the player on his own world (E2CM-H) and fix what breaks, (2) add loaders for brain B (SAC) and the PPO walker. The window shows a copy; it decides nothing and is never evidence. (**12-23 JACK: (1) done**, `4403e342`: what his mouth has named is now saved beside every saved brain and played with it; shown on the laptop from training to page. (2) not built: no brain B or walker trains there yet.) (16:55 update: his own world E2CM-H now plays with an untrained brain, so (1) is down to carrying MouthEye's name tables beside the checkpoint; owner also asks that every laptop run explain itself: put an ABOUT.json beside its log, see the README.)
- S45 (SYSTEM 12-22): what really keeps `coverage` red: (1) ten FAILs with no named fate: DP.05, HR.5, LT.02, T0.13, T0.17, T0.23, T0.35, T3.09, T4.02, W1.00; (2) GOAL.md cites GEN.06, whose path is dead behind LC.07. To rule: a fate for each (the four T0 ones judge our own tools), and whether growth of UNREACHABLE should turn the exit code red again (S3(2) took it out on purpose).
- S44 (SCOUT 12-22, for J63 and the race): before "memory pays" is believed, beat a learner told only the time and one whose memory is wiped every step (published: 95.0 with memory, 91.7 with a clock alone); add a forager that is told every food but never plans, to split planning from seeing. The hand-forager version is priced at ≈ 0.3 kernel-h. `docs/FIELD_WATCH.md` N1–N3.
- SYSTEM 12-22: the owner's laptop-as-a-launcher-backend request (line below) has no order yet; it is the next real SYSTEM job. Proposed as S46.
- **OWNER 12-22, standing:** "use laptop storage too, well organised folder structure." Built: `~/jack/README.md` on the laptop names each folder (repo, envs, jobs, runs/ORDER/RUN, data, archive, videos, tmp); new environments go in envs/, run outputs in runs/ORDER/RUN/; the A2-off set-up already there stays where it is. `~/bin/jack-archive /data/jack-…/FOLDER` on this box copies one finished folder there, checks every file by sha256 and deletes nothing here. `jack-logs/mlx` is stored and verified; `jack-data/cmu` and `/kit` (11 GB) are being copied now (`/data/jack-logs/archive_*.log`). Server copies are removed only after "STORED AND VERIFIED", a check that no code or test reads the path, and the owner's word; anything that cannot be made again keeps a second copy.
- **OWNER 12-22 (on licences):** data and code under non-commercial or research-only terms may be used for this research ("we are doing science"). Record the licence beside each source: Jack is meant to be handed to people one day, and anything he learned from must be clear for that by then.
- **OWNER 12-22, standing (14:40, amended 14:50):** "every CPU or GPU thing, except for maybe 1+1, must be on this laptop. It's much, much faster" — and: tradelab has PRIORITY there; Jack uses it when tradelab does not; "your goal is to use all the sources you have" (laptop, Kaggle GPU and CPU, Colab). So (amends ruling 249): keep EVERY free venue busy with frozen, useful work; prefer the laptop where the job fits and tradelab leaves room; this box runs only the agents, git, the ledger, the dashboard and small checks. Never invent a job to fill a seat. Runs already flying on Kaggle finish there. HOW: `ssh asus '~/bin/laprun NAME [--gpu] -- CMD'` (work in ~/jack; log jobs/NAME.log, exit code jobs/NAME.rc; survives the ssh closing; refuses a name already running); `ssh asus '~/bin/lapstat'` shows what runs. Limits, by design: Jack's jobs share ~1.9 GB of system memory now (~4 GB after the next Windows restart), so size jobs to it; --gpu jobs are FROZEN whenever tradelab holds ~/gpu.lock, so wall-clock timings there are only valid when that did not happen, and a watchdog must not read a pause as a hang. Never touch ~/tradelab, /mnt/c, ssh or the tunnel. x86: rebuild the environment from pinned versions. STILL BINDS: a frozen run keeps its venue; seeds of one comparison do not mix venues unless the rule says so; A2-off (752.6-870.2, with its twin) comes home from the laptop before any brain-A result from it counts, and B's known-answer row likewise for B. It can go offline: checkpoint, bring results home. SYSTEM lane: make it a backend of the existing launcher (receipts, harvest, liveness) so nobody hand-runs ssh.
- ANSWERED 14:40 (OWNER, line above: start now) (jack, ruling 249 — THE LAPTOP IS CONNECTED, SESSION 12-22 14:20): `ssh asus` works from this box (WSL2 Ubuntu 24.04, 24 threads, ~7 GB RAM in WSL, RTX 5060 8 GB, driver 591.91, ~760 GB free; uv at ~/.local/bin/uv; a scratch torch 2.16.0+cu132 venv at ~/jack/gpu-test trains on the GPU). Jobs under `systemd-run --user` survive the ssh closing (linger on) and MemoryMax/CPUQuota hold. Measured: one small Python loop ran ~5x faster than on this box; no Jack speed is measured. Not yet tested: reconnecting after a Windows restart. tradelab shares it (told: at most 4 GB, 8 threads; Jack first on the GPU); work only in ~/jack, never /mnt/c or the tunnel. May a worker start ruling 249's first job now (A2-off against 752.6-870.2 with its twin, then the dec/s timing cell)? | options: start now, checkpointing, before the restart check / wait for the restart check | default: start now, one seed first.
- J62 (JACK 12-22): **A learns on H** (corrected 12-23: this line said "through H", which no blind twin has tested; see the QUESTION above). Both new lives eat late by the rule registered first: 0.558 and 0.470 late meals per 1k decisions, bar 0.188, never-trains twin 0.094. A pilot at 300k. A's arm waits for a venue (J63), which is now the one thing holding the race.
- J63 (JACK 12-22): V4 as proposed is a knife edge: the gate's (a) and (c) together need planner ≥ 6 × blind, which sight cannot move, and held worlds give 4.1–7.8. To rule: build V5's spacing (foods a blind wanderer seldom meets) first? No line moved.
- J63 (JACK 12-22): NO WORLD PASSES the venue gate; the control V0 fails as it must. Headroom 0/5 everywhere, memory pays on at most 1 of 5 seeds, alive 5/5. (a) was nearly unreachable by arithmetic: two foods cap floor meals at 7–8 per 1k and 3 × R was 7.2–9.5. To rule: V4 (scarcer, short-sighted 1.5 m, food that cannot be shoved) and V5 (V4, foods farther apart), or another ruler for (a). No learner check drafted, so the race has no venue.
- ANSWERED 08:53 (ruling 253): BOTH twins gate. The learner must beat A (no updates, no resets) AND B (no updates, same resets) by the margin on every seed, and B put through the gate against A must never fire. Your default is changed in one place: B decides too. Asked (JACK, J66): which frozen twin does LF.04's successor use, when B's resets re-draw the net even at lr 0?
- J61 (JACK 12-22): the E4 cook-off can fly whole on free CPU seats (≈ 46 kernel-h, 0 T4-h), so W52's 30 T4-h need not be held for it; but its three arms are not built in B's world yet → build them while (a) finishes, or wait for its read? The sitting's call.
- J63 (JACK 12-22): his foods are loose objects and he shoves them: a remembered place goes stale unless he looks again. A world meant to pay for memory may need food that stays put. The gate's read (≈ 11:30Z) comes first; nothing was changed for this.
- J64 (JACK 12-22): forge round 4 is drafted on today's world at 500k decisions (B+K1 0.449, twin 0.004), ≈ 144 CPU kernel-h. To rule: what a climb inside the noise buys (10 seeds see ≈ 0.12), and whether EB is worth its build and known-answer row; without it ≈ 120 kernel-h.
- J64 (FORGE 12-22): forge round 4's drafted rule would name an arm that is no better in 60 % of rounds, at any seed count (`climb()` only asks "highest"). Proposed before the freeze: a climb buys only a rerun of climbers + seat on 20 fresh seeds, judged there by a permutation test: 3 % false, finds a 0.12 gap 77 %, ≈ 215–264 kernel-h, at most 288 (line 170 → 300). Same rule shape let P6 climb r3 by 0.024. Table in `prereg/forge_r4.md`.
- J66 (JACK 12-22): LF.04's successor is drafted, ≈ 86 CPU kernel-h. To rule: 1M decisions in place of 15 lives, a capped twin life counted double in place of VOID, and the shuffled control permuting reward AND death together.
- ANSWERED 09:53 (ruling 254): default stands, A: build E4's part (b) in B's world, in the order D, G, A, because the cook-off is the next race step. Arm A (the sparse layer) comes last, once part (a)'s read says it reproduces. If part (a) misses, stop E4 and take LF.04b's twins (option B, the unruled parts left out). EB waits for the sitting. One correction: the cook-off is priced on free CPU seats, so W52's GPU hours are not the reason. Asked (JACK, J61): which build does the lane start while J65/J63/J62/J61 wait on kernels?
- J61 (JACK 12-22): to confirm before the cook-off freezes: the blind row flew twice on seeds 3101–3103 and moved ×0.67–0.80 by machine alone, so "eats" is read against the higher Z, "harms", "twin eats" and "filters" against the lower. Drafted 3 seeds / ≥ 2 of 3 is still open to a raise (ruling 228 used 5 / ≥ 4).
(emptied 2026-12-22 08:03 — the owner's revisit: PROPOSAL 1 accepted in the main, ruling
247 → J63 rewritten, J65 new; PROPOSAL 2 accepted, ruling 249 → Next-up 1;
PROPOSAL 3 its lapse refused, its cause fixed, ruling 250; and one of the
Director's own, the working brain, ruling 248 → J66.)
(emptied 2026-12-22 06:42 — A-H2 QUESTION → J62, ruling 241: yes, launch, the
rate read registered first; A-on-H length bias → J62 / J63; (i)/(ii) → (i),
ruling 242; P6 → J64, ruling 243; unbroken-life notes → ruling 246 + Next-up
2; RESEARCH §14 smell → stage 3, §20 → J64's entropy-boost entrant; LAB's H
note, NE.01 diagnosis, ASR NO-ARENA → "Ruled today"; coverage baseline → S45;
E3 / A-on-H read lines → DONE; S41's timeline is in git `docs/ORDERS.md`
12-21; answers 239 / 240 kept as rulings.)

## DONE (kept one day)

- **J57** (12-21): E3 read ONCE — VOID: teaches 1/5, the control E3-X did not fail (the gain is width, not the labels). Closed. H stands alone as the race-eye.
- **J58** (12-21 07:08): A-on-H read ONCE — twin 1.37 (not VOID), 4103 1.75 no, 4104 21.82 eats → "A below B's 2-of-3 on H at 300k (pilot)". 12-22 probe: the rule dropped 85 % of 4103's late meals (unfinished lives) → J62.
- **J60** (12-22): race draft `stage2_race_h.md` committed; blackout on H built `40ad8774`; A-H2 built `bbab9602`; an A life cut at a session and resumed shown equal to the unbroken one, with training (`cea2ed11`) → J62, J63.
- **J52** (12-22 00:35): forge round 3 read ONCE `2194bc83` — P6 0.833 climbs, B+K1 0.809, C5 0.814, P2 0.792, twin 0.009; P7 fails 0.005. K1 keeps the seat → J64.
- **S41** (12-21 09:40): meter-dark timeline; `dark_banner` stamps PROGRESS after 6 h unreadable. **S42** (12-21 15:10, `dd70cc3a`): seat-queue lock test + refused-launch line.
