# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-22 06:42 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 241–246 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-22 06:42.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-22):** no brain is chosen. H (the mouth-named
eye) is the one candidate race-eye. E3 read VOID (a teacher's labels are not
what helped; closed). Brain A on H read "1 of 2 seeds eats" by a rule that
cannot see a life still running at the cut — so **two more A seeds fly TODAY
on the GPU hours that expire Saturday (J62)**, B's side of the race on H is
frozen and seated on the idle CPU seats (J63), and the learned eye's
known-answer row reads itself tonight (J61).
**These orders are not stale because their date is old.** A worker who finds
the stamp above more than a day old still works THESE orders, top down; a
spec the page lists under "Parked or closed" is not picked up on the
worker's own judgement.
**The week's usage meter reads 35 % (all models; the stop is the owner's
95 %; resets Fri 12-25 20:00Z).** Every job stays a self-advancing chain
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
five free machines with nothing to run; J63 exists to end that.** Rank: (0)
any kernel < 1 h; (1) E4 rows (J61; 3104/3105 go by their own cpu waiters);
(2) J63's B-on-H units. A refused row's log must be moved aside or the queue
reads it as spent (12-21 19:38). Launch only from a clean worktree at a PUSHED
pin (`JACK_REPO=`, `JACK_WATCHER=cpu`); copy receipts into main's
`gpu_submissions.jsonl` on harvest; do not remove a worktree while a watcher
lives. Every JACK slot's first act: `tail -3 /data/jack-logs/seat_queue.log`
and the last 5 lines of each live chain log — **"CHAIN DONE home" is not
proof: a segment is home only when its cells' records say rc=0.**
**GPU (rulings 96, 124, 222, 241).** The Kaggle account is shared: OUR meter
counts only our jobs; **`/data/venvs/kaggle/bin/kaggle quota` is the truth**
(06:38Z: 18.62 h used, **11.38 h left of W51's 30; they expire Sat 12-26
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

*Order of work: **J62** (freeze A-H2 with its two reads, launch 4105 — the
GPU hours expire Saturday) → **J63** (measure the late rule's blind spot,
freeze B's side of the race on H, seat it on the five idle CPU machines) →
**J61** (tend; the read fires by itself; write it up; price the cook-off) →
**J64** (text: forge round 4 on a base with headroom) → Next-up.*

### J62 — A-H2: two more lives of brain A on eye H, on the GPU hours that expire Saturday (ruling 241 — the QUESTION is answered: A, launch now)
part: His brain (A) + Eye · stage: 2 · step: 4 · prior: `docs/research/prereg/a_pilot_h2.md` (DRAFT, `bbab9602`); `a_pilot_h.md` FROZEN `b21894de` + RESULT; PUBLISHED_PRIORS §1, §5, §11
prior: published — DreamerV3 matches or beats model-free learners per decision on low-dimensional control; its egocentric foraging needs ~10⁷ decisions on raw pixels (§5); H is a 256-wide named eye on which plain B eats 2 of 3 at 300k, so the record predicts A eats at least as early. Ours: A on H 4104 eats (21.82 late meals a life, twin 1.37), 4103 does not by the frozen rule (1.75). Reproduced a published number: A2-off yes (851.8), B yes. Learnable on H by one plain learner: yes.
**Why the rule gets a second line before the seeds fly.** The frozen per-life rule counts only FINISHED lives in 150k–300k. A creature that eats lives long, and a life still running at 300k is dropped: 85 % of 4103's late meals were never counted (`a_pilot_rate_probe`, 12-22). The h read stands as read ONCE; 4103 stays "does not eat" on the record and is never re-read.
**Do.** (1) Edit `a_pilot_h2.md` — seeds, twin, price, venue unchanged — so its Rule reads: **R1** (as drafted: late meals a FINISHED life ≥ 2.743) and **R2** (late meals per 1,000 decisions in 150k–300k, EVERY life prorated to the window, unfinished included; a seed eats iff ≥ 2 × the twin's rate by the same code on the twin's once-read record — print that bar in the file as a number before the freeze). **Verdict: "A eats on H at 300k" iff 4105 AND 4106 both eat by R2.** R1 is printed beside for both; under R1's 3-of-4 the same two seeds are needed, so no outcome is easier than the draft's. One of two → "a coin"; none → A is not raced on H at 300k. 4103/4104/twin by R2 are printed as description and count for nothing. (2) Stamp STATUS: FROZEN + sha; dry-print both jobs at the pin (the stamp unlocks every variant on that file — dry-print each). (3) `kaggle quota` ≥ 4.5 → launch 4105 on T4 (`JACK_NO_FAILOVER=1`), a waiter on the PUSH that launches 4106 when 4105 is home and quota ≥ 4.5, and a read waiter like E4's (`e4_read_waiter` is the pattern: ONCE, unpatched, only while the reader is clean). (4) While 4105 flies: wire R2 into `a_pilot_read --pilot h2` from the probe's code — planted test (a long unfinished eating life must count) + a mutant that drops unfinished lives must go red. The reader is committed before any h2 record is opened.
branches: **both eat (R2)** → INBOX first line; next slot writes A's arm into `stage2_race_h.md` as a priced table only (seeds, T4-h a life at 300k and at 1M unbroken, Kaggle weeks) — the sitting chooses the length. · **one** → INBOX "a coin on H at 300k"; no A arm; the sitting weighs E4's eye for A. · **none** → A is not raced on H at 300k; INBOX. · a life lost or cut with no late decisions → "not answered", not re-bought. · quota < 4.5 before 4106 → 4106 flies in W52's first hour (Sat 00:00Z), same pin; say so. · Kaggle refuses → that try ends; the next slot tries once more; never Colab.
serves: M3 (the race needs both brains shown on one working eye) · philosophy 3, 4 · standing objective 3 (8 of the 11.4 expiring hours).
**done when:** both lives are home and A-H2 is read once into the file's RESULT block and INBOX.
state: 12-22 07:15 (JACK) Do (1)–(4) done. R2 in text + reader `00b5686b` (twin 0.094216 → bar 0.18843 per 1k decisions, recomputed and refused if moved; tests 46/46, mutants drop-unfinished + no-proration red); FROZEN `79bddb3e`, both jobs dry-printed there (wt `/data/wt/jack-a-h2`, clean @pin).
state: 4105 LAUNCHED 07:10Z `jack-ladder-1797923437` (T4, NO_FAILOVER; quota 11.38 h) → home ≈ 11–12Z. Waiter PID 3120166 (wrap 3120155, `/data/jack-logs/brain_a/in_world/wait_then_a_h2_rest.sh`, log `waiter_a_h2_rest.log`): 4105 home whole → 4106 iff quota ≥ 4.5 (else W52 Sat 00Z, same pin) → reads ONCE from the pinned wt into `/data/jack-logs/brain_a/a_pilot_h2/read/waiter_read.txt`. Gates dry-run (h 4104 open/whole; h2 shut).
state: NEXT: tend only. When `waiter_read.txt` exists → RESULT block in `a_pilot_h2.md` + INBOX first line by its branch. A cut/failed life stops the chain (log says so) → a worker looks; never re-read by hand.

**HOLD (Director sitting in progress, 12-22 08:05): do not stamp STATUS-B and seat no S2H unit until this line is gone; the food_seen fix may be built.**
### J63 — The race on H, B's side: keep the dark eye, check the late rule, freeze, and fill the five idle CPU seats (ruling 242)
part: His brain · stage: 2 · step: 4 · prior: `docs/research/prereg/stage2_race_h.md` (DRAFT 12-21); `stage2_a_vs_b.md` (B's arms FROZEN, ruling 185; S1 θ_late, S21); e2c's RESULT; PUBLISHED_PRIORS §1, §5
prior: published — SAC with `ent_coef="auto"`, authors' settings beside ours on the freeze sheet; B has reproduced its published number (B-7c/d). Ours: B through H at 300k eats 2 of 3 (9.54 / 1.24 / 10.92 vs blind 2.91 / 1.21 / 1.65); B on the old eye at 1M eats 10 of 10 (mean 33.11). The record predicts B on H at 1M eats at least as often as at 300k; whether a seed like the middle one ever starts eating is what these lives show. Learnable by one plain learner: yes.
**Ruled: open line (i).** The dark-eye condition is kept: `eye_blackout` on H as built (`40ad8774`, dark = every ray's miss value). Under (i) S2H-B differs from S2-B by the eye alone.
**Do.** (1) Read-only probe, box, < 15 CPU-min (J62's probe code pointed at other records): for B's ten 1M lives on the old eye (look 1, 3001–3010) and B's three 300k lives on H, print the share of late-window meals that "finished lives only" drops, and late meals per 1k decisions beside late meals a life. Write the table into `stage2_race_h.md`. (2) **Every record ≤ 20 % dropped** → θ_late keeps S1's form (one rule for the whole race); the rate is printed beside every read and decides nothing; freeze B's side yourself (STATUS-B: FROZEN + sha; A's arm stays an open section), dry-print every unit at the pin, insert its rows in `/data/jack-logs/seat_queue.txt` at rank 2 (the same units, seeds, floor and looks as `stage2_a_vs_b.md`; ≈ 138 kernel-h, priced 12-21), arm the read waiter per look. (3) **Any record > 20 %** → do NOT freeze: write into the draft that the race's late measure on H is the R2 rate for BOTH arms, θ_late = 2 × the blind floor's rate; leave it DRAFT, INBOX first line with the table; the 12-23 sitting freezes it. Seat nothing; go to J61 / J64.
branches: frozen and seated → tend; look 1 is read ONCE by its waiter. · a unit's cell errors → ruling 197's one relaunch (row at the top). · the box-load guard refuses a seat → the queue retries; never by hand around it. · the probe cannot read a record → say which; it is left out of the table, not guessed.
serves: M3 (choose the brain by a race both arms could lose; B's half is needed whichever way J62 reads) · philosophy 3, 4, 5 · free compute not left idle.
**done when:** the table is in the draft AND (B's side is frozen with ≥ 4 chains alive, or the draft names the rate rule for the sitting).
state: 12-22 07:50 (JACK) Do (1) DONE `82b283d7`: `b_late_rate_probe` (frozen = `s2_cell`, equal to every stored cell; tests 2/2, mutant red). Dropped share: S2-B 1M look 1 1.0–2.9 %, B on H 2.5/0.8/1.0 %, blind twin on H ≤ 7.1 % — all ≤ 20 % → branch (2): θ_late keeps S1's form; table in `stage2_race_h.md`.
state: 12-22 07:45 (JACK) Built: `PILOT_S2H_ARMS` (S2H-B / S2H-F-blind, diff from S2 = eye keys only; S2 golden unchanged), chain carries + reads them (B / F-blind, late 500k), `j24_launch --variant stage2h` (9 units = s2_pack's shape, stamp `**STATUS-B:`, timing 954–956); all 17 variants load; a job at HEAD refuses (draft). `test_s2h_arms` PASS, 2 mutants red.
state: BLOCKER found + guarded: the dark-eye scorer's `food_seen` reads obs[0:16] = bins16's food bins; on H those are MouthEye outputs → memory score would be noise. `run_cell_carried` now REFUSES a dark eye on a non-bins16 eye (planted). NOT frozen, nothing seated.
state: NEXT: eye-aware `food_seen` for row128/H in `memory_floor` (apparatus may read world truth: did any raw ray hit a food geom), planted test that bins16's gate is byte-unchanged + an H case that must see food; lift the guard for H only; THEN STATUS-B: FROZEN + dry-print each of 9 units at the pin + seat_queue rows at rank 2.

### J61 — E4, step 3: the learned-filter eye's known-answer row (rulings 235, 239)
part: Eye · stage: 2 · step: 3 (reproduce) · prior: `docs/research/prereg/e4_learned_eye.md` (part (a) FROZEN `88fc1a39`; part (b), the cook-off, DRAFT); PUBLISHED_PRIORS §35, §12
prior: published — for ~99 %-noise inputs a sparse input layer holds most of the clean score (ANF 2302.06548: HalfCheetah SAC at 0.98 noise 6124 vs 9250 clean). Ours: every wide unlabelled eye HARMED B 3/3 (e2b); no arm of ours has reproduced a published number on this question; rule: ≥ 4 of 5 paired, within ±25 %.
**Do.** Tend only until the read. 3101–3103 are home (T4, 11.58 h billed; the chain ended at its cap). 3105 is home whole from its Kaggle CPU seat (06:35Z); 3104 flies on one (`jack-cpu-1797918880`, pushed 05:54Z by its waiter, home ≈ 15–18Z). `e4_read_waiter` (PID 2826815) reads ONCE when all five are home. When `/data/jack-logs/e4/a/read/waiter_read.txt` exists → RESULT block, INBOX first line. Never re-read by hand.
**While it flies (text + dry-prints only):** price part (b) as drafted — every arm, T4-h and kernel-h, which arms can take CPU seats — dry-print each job at HEAD, write the table into the draft. Do not freeze part (b).
branches: reproduces → INBOX first line + the priced table; the 12-23 sitting freezes the cook-off for W52's hours (open Sat 00:00Z). · does not reproduce → our sparse layer is broken: say what differed from the authors' settings and fix it before anything else is done with it (PLAN step 3); no cook-off. · a CPU life is cut at the session cap → ruling 197's one relaunch, same seed; never a swapped seed. · the reader refuses → planted test, fix, never by hand.
serves: M5 (an eye that is his, learned from scratch — H's rival by cook-off) · philosophy 2, 3 · PLAN step 3 before 4.
**done when:** part (a) is read once and the cook-off's price table is in the draft.
state: 12-22 06:42 (DIRECTOR) chain log: `HOME 3103 billed 3.78`, `ROW CAP … left for a CPU seat whole: [3104, 3105]`, CHAIN END. (JACK 06:45) 4 of 5 home — 3105 CPU COMPLETE 06:35Z whole; 3104 CPU `jack-cpu-1797918880` RUNNING. NEXT: tend; price part (b).
state: 12-22 01:10 (JACK) `e4_read_waiter` `649986be` armed PID 2826815 (wrap 2826804), poll 10 min, gives up 12-29 06Z, log `/data/jack-logs/e4/a_read_waiter.log`; runs `e4_anf_read` UNPATCHED ONCE, only while the reader is clean at rev `0e317ca6`.
state: 12-21 22:40 (JACK) rate probe flat (last/first 1.04) → 3101's 0.74× is a T4 venue effect; CPU route `0e317ca6` (`e4_anf_chain cpu`, cap 11 h; the reader demands the cpu backend for a cpu-venue summary).

### J64 — Forge round 4: a base with headroom, so a climber can be told from the seat (text; ruling 243)
part: The science lab + Learning to eat · stage: 2 · step: 1–2 (research → combine; no run) · prior: FORGE.md F3; `FORGE_POOL.md`; round 3's board `2194bc83`; PUBLISHED_PRIORS §5, §20, §34
prior: published — to be written INTO the draft per entrant, authors' settings beside ours: P6 (fixed temperature); K1-R (reservoir; k1b 2/3 here); the entropy boost for a stalled SAC (2512.06252, RESEARCH 12-21 — unentered). Ours: round 3 at 1M × 10 — P6 0.833, C5 0.814, B+K1 0.809, P2 0.792, twin 0.009; P7 (weight decay) fails 0.005. The base is at its ceiling: +0.02 cannot name a winner.
**Ruled:** K1 keeps the seat. P6 is NOT bought a rung L on this base. Round 4 is drafted on a base where the seat-holder scores well under its ceiling.
**Do (text; box < 15 CPU-min, reads of existing records only).** (0) Housekeeping first: round 3 is read — delete the caches under `/data/wt/jack-r3*` (not raw results, not while a watcher lives), receipts copied. (1) From records we already hold, list candidate bases with B+K1's score on each: eye H at 300k (e2c), scarcer food, round 2's 300k rung (0.239 — headroom, but short). Pick the one where B+K1 sits in 0.2–0.6 with a twin near 0 and say why. (2) Draft `rounds/r4/spec.json` + a one-page prereg: entrants P6, K1-R, entropy-boost, B+K1 (seat), C5 (yardstick), lr0 twin; rungs, seeds; the frozen `climb()` unchanged; each entrant's `prior:`. (3) Price it in kernel-h. Leave it DRAFT; INBOX first line.
branches: no held record shows a base in 0.2–0.6 → name the one timing cell that would (≤ 1 kernel-h) and stop; the sitting orders it. · an entrant has no published setting → it is not entered; a RESEARCH line.
serves: M3 (his learning rule, by race) · M7 (he keeps learning) · philosophy 3, 5.
**done when:** the r4 draft with priors and price is committed and the r3 caches are gone.
state: 12-22 06:42 (DIRECTOR) round 3 on the board `2194bc83`; cost 281.6 of 310 kernel-h. NEXT: (0), then (1).

**Ruled today, no seat:** Garcia eye read DEAD 1/3 by its rule — a re-try is
a NEW rule frozen before NEW seeds, never a re-read of 7381–7383 against a
moved bar (245). H "names the nearest look, not the food eaten" (LAB 12-21):
recorded; the race does not rely on H's table naming foods; the LAB's next
bet (imprint the look the mouth touched) is its own, prior first. Smell
(RESEARCH §14, 12-22): stage 3; nothing now. ASR / Speaker ID NO-ARENA: no
challenger spec in stage 2. NE.01's heat-death diagnosis: in git
(`dfca86cf`), parked. A's 1M arm: not ordered until J62 is read (246).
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
1. `STAGE2_PREDICTION.md` §12: one paragraph "what E3's and A-on-H's reads
   say together about the race on H", with the 12-22 rate probe beside the
   frozen read — text from the RESULT blocks, no run.
2. `stage2_race_h.md` part (c): replace "sheeprl re-births him at a cut" with
   what was built and shown 12-22 (`JACK_UNBROKEN=1`, cut == unbroken with
   training, control differs) — text, no arm added.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S43** → **S44** → **S45**.*

### S43 — A refused session must not be logged as a finished run (OVERSIGHT 12-22 finding 1; ruling 244)
What and why: on 12-17 a usage hook from another project refused all four organs' sessions in ~20 s; each exited rc=0 and its wrapper logged success — the overseer logged "verdict: ON TRACK" for an audit that never ran (`scripts/overseer.sh:244-245` greps the previous page when rc=0). One refused run between healthy ones would read as a healthy day.
**Do.** No new checker, no new cron line, net lines ≤ 0 where possible. In each of `overseer.sh`, `field_watch.sh`, `review.sh`, `ladder_loop.sh`: on rc=0, log a verdict / count / "wrote" line ONLY if the run produced its artifact at or after its own start (overseer: `docs/OVERSIGHT.md` committed ≥ RUN_START — the check the rc≠0 branch already has; field_watch: `docs/FIELD_WATCH.md` or its sweep stamp changed; review: the `Director sitting:` line of `docs/ORDERS.md` changed; ladder: a commit or a state line). Otherwise log `NONE (session refused or produced nothing)` and do NOT reset the no-op / dead-man state. One test with a planted refused transcript (rc=0, 20 s, no artifact) per wrapper; mutant: the old grep → red.
serves: the loop tells the truth about itself while the owner is away · philosophy 4, 5.
**done when:** the four wrappers pass the planted test and each mutant is red.

### S44 — Run the paper scout once today (ruling 244)
What and why: its last real sweep was 12-16 (12-17's took 23 s — refused); its next slot is Thu 12-24. A race is being drafted against a field nobody has read for a week (card line 3).
**Do.** `pgrep -af field_watch` (nothing running) → run `scripts/field_watch.sh` once, exactly as cron does (its own gates decide; do not edit its cadence or the crontab). Confirm `docs/FIELD_WATCH.md` changed in a commit after the start; if the script refuses, write its refusal line to INBOX and stop.
serves: philosophy 3 (the field is read continuously).
**done when:** a sweep commit dated 12-22 exists, or the refusal is in INBOX.

### S45 — Bring the coverage baseline down to today's count (a ratchet: tighten only)
What and why: `coverage` exits 2 only because UNREACHABLE fell 104 → 89 and the stored baseline still says 104; a red that means "better" hides the next real red.
**Do.** Lower the baseline to the printed count by the tool's own update path (never raise any number); show `coverage` exits 0 and that a planted +1 UNREACHABLE turns it red again.
serves: instruments that mean what they print · philosophy 4.
**done when:** `coverage` exits 0 at HEAD and the planted +1 is red.

## INBOX — one line each, workers add, the Director empties
- 12-22 08:05 SESSION — OWNER 12-22: "Please revisit the whole project with opus5.6 and use that model for everything." Done for the models (`79f55b82`: every desk, lane and the Director pinned to claude-opus-5-6; this ends the 11-28 Director exception). This sitting is the revisit: question the plan itself, not only the open reads. The three lines below are proposals from the session's own read, not rulings; accept, change or refuse each with a reason.
- PROPOSAL 1 (stage 2, the race's venue): is the race's difficulty in the right place? `bins16` was withdrawn (ruling 210) because the task is near its ceiling: B eats 33.11 late meals a life on 10/10, above the hand forager's 29.4, and a planner told where food is reaches only 1.62x B. The fix so far changes the EYE (H), so the race on H also measures who copes with a shaky eye (B 2/3 seeds, A 1/2 by the frozen rule; LAB: H names the nearest look, not the food eaten), not only who is the better brain. Alternative to price beside it, on the eye that works: keep `bins16`, make the WORLD demand what a brain is for (food out of sight, remembered places, scarcer or moving food), and accept a rung only where the told-planner beats B by a wide margin and B scores mid-range. That is the headroom test ruling 243 already demands of forge round 4. Suggest settling this BEFORE B's ~138 kernel-h on H are bought (J63 is not frozen yet). Stage 3 still needs his own eye either way.
- PROPOSAL 2 (compute): the owner bought a laptop (told the session 12-21): ASUS TUF F16, i7-14650HX (16 cores), RTX 5060 laptop (115 W, 8 GB), 16 GB RAM, Windows 11; may keep it on 24/7. NOT connected yet; nothing about its speed is measured. PLAN's stage 2 says "free cloud compute alone" and prices A's 1M arm at ~231 T4-h (~7-8 weeks of quota). Plan for it as a possible venue: name the first job (reproduce A2-off there against 752.6-870.2 before trusting it, then a dec/s timing cell in his world), and do not promise dates on it until it is on the tunnel.
- PROPOSAL 3 (effort): 153 commits since 12-08 begin "regate" (certificates re-bought), more than any single line of work on Jack, while the ladder moved 111 -> 113. Is every one of those certificates still protecting a claim stage 2 uses? If not, let them lapse until stage 3 re-earns them on the chosen brain. No threshold, control or test is loosened by this: a lapsed row reads as not demonstrated.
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
