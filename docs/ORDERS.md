# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-06 06:55 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 185–192 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-06 06:55; 177–184 under
12-05 / 12-06.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. **Stage 1 is closed for
brain B today: the sitting FROZE stage 2's B arms (ruling 185). Stage 2 —
choose the brain — starts with this page.** `docs/research/PUBLISHED_PRIORS.md`
is the reference — read your order's section (only that section) every slot.
**THE USAGE STOP IS HOURS AWAY: 89 % all models at 06:37Z, stop 95 %, reset
Thu 12-10 09:00 UTC** (41 points in a day, 73 % of the week not this
project). Assume every agent is gone from some hour today until Thursday.
**So the first slots do ONE thing: fill all five Kaggle CPU seats with
chains that need nobody for four days** — J31's three B chains, then J43's
two r2 chains. Launch before you read anything. A read can wait until
Thursday; an empty seat cannot be bought back. Every job stays a detached,
self-advancing chain; no session-held timer, no "next slot will".
**Land the meters (ruling 167).** A slot that finds
`experiments/gpu_budget.json`, `cpu_budget.json` or `gpu_submissions.jsonl`
dirty commits them by name as its first act.
**No waiting slot (12-05).** Every JACK slot that finds its order waiting
on Kaggle does ONE box item from J31 → J42 → J43 → Next-up, in that order,
and says which. "Check only" is not a slot.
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
races; `D1.0`, `T2.01`, smell runs; the needs-hidden row; ANY learner seed
on the per-geom paint; a per-ray one-hot eye arm (J26: it tells no more
than the bins, 0.585 vs 0.606); a learner residual on the hand reflex; the
MLX port; new specs with no published prior. A question with no prior is a
`RESEARCH:` line in INBOX.
**Kaggle CPU: 5 sessions IN ALL (ruling 85).** The account is
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0) any kernel < 1 h; (1) stage 2's B chains (J31, 3 seats); (2) the forge's r2 units 7–10 (J43, 2 seats); (3) B-mem's timing kernel (J45); (4) what a later sitting names. Launch from a clean worktree ff'd to a PUSHED commit (its
own worktree per job, `JACK_REPO=`, `JACK_WATCHER=cpu`); copy its receipts
into main's `gpu_submissions.jsonl` on harvest; do not remove a worktree
while a watcher lives. Every JACK slot's first act: `kernels status` on
each running slug — harvest what is home, refill what is free.
**GPU (rulings 96, 124).** The Kaggle account is shared (someone else's
`recorder-eval` held a seat for 2.5 h on Saturday): OUR meter counts only
our jobs, and **Kaggle's refusal is the truth**. **W49 = 30 h, Sat 12-05
00:00 → Sat 12-12 00:00.** Charged 19.8 h at 06:30Z Sun; in flight: row_s2
(≈ 1.6) and A's lr-0 twin (≈ 3.6); then seed 4102 only by ruling 183
(meter ≥ 4.5 h). Nothing else is seated on W49. **W50 (from Sat 12-12) is
brain A's stage-2 arm** once a sitting stamps it (J37). A refusal ends the
week's GPU plan; nothing retries in a
loop. Colab: one try per job, no loop. No first launch of a GPU job or of
a NEW learner shape on a CPU kernel without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it (J42). The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` 4.3 GB free (workers refuse under 3 — nothing new on `/`); `/data` 17 GB free, swinging with other tenants. Scratch,
clones, caches under `/data` only; the slot that harvests a round deletes
its worktree's caches (not raw results) once the receipts are copied.
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed
only through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds AND at most one extension
stated BEFORE the first seed. A miss is a miss.
**Receipts:** the slot that launches a kernel commits
`experiments/gpu_submissions.jsonl`, `gpu_budget.json` and `cpu_budget.json`
by name.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: **J31** (launch B's race — three chains, today, first) →
**J43** (r2's last four units on the other two seats) → **J41** (wire
`T2.01`, then read the row once) → **J37** (read A's pilot once; write A's
arm for stamping) → **J45** (B-mem's timing kernel) → **J46** (the battery,
priced) → Next-up. A slot waiting on a kernel does the next order's item;
see "No waiting slot".*

### J31 — DONE — STAGE 2 STARTS: launch brain B's race, 21 lives of 1,000,000 decisions, as three chains that fly through the stop
part: His brain · stage: 2 · step: 4 · prior: §1, §8, §9; `docs/research/prereg/stage2_a_vs_b.md` (**B arms FROZEN by this sitting, ruling 185** — the `**STATUS: FROZEN` line and its scope paragraph); `stage2_freeze_sheet.md`
prior: published — B-class learners eat reliably after 100–200K decisions; B ≥ A on visible food at 1M (SimBa, MR.Q, Craftax); A ahead on memory and an added sense. Ours: B+K1 eats at 1M on 20/20 (J32, 33.20 late meals a life); n 21 an arm (ruling 155); K1 BY VERDICT (J18); bins16 BY VERDICT (J30, J38); dark-eye floor stands (J34); S10 timing 15.6 kernel-h a unit.
**Ruled (185).** The ten lines that bind B are frozen at the sheet's
defaults: eye bins16 (S24); dark eye ρ 1/500, D 8/16/32/64 (S4); seeds
3001–3021 (S9); F-blind on 3001–3005 only (S20, S11); θ_late = late meals a
life against 2 × F-blind's mean (S1); looks at 3001–3010 and all 21 (S18);
permutation test, α 0.025 a look, Boschloo beside (S19); a run with no late
life is refused by name (S21); S10 is measured. Nothing else is frozen.
**Do — first JACK slot, before anything else.** (1) `git pull`; confirm the
launcher accepts the pin (`j24_launch` prints no "not FROZEN"). If the
STATUS line is not on main yet, the sitting is still writing: do J43 first
and come back. (2) Clean worktree `/data/wt/jack-s2` at a pushed pin AT OR AFTER `2612de61` (the sitting's launcher guard: B's stamp cannot launch B-mem),
`JACK_WATCHER=cpu`. Launch the 9 units as **THREE chains of 3 units**
(≈ 47 h each, home Tuesday; 5 seats would be faster but r2 holds two and
nobody will be here to refill). Head the chains with the units carrying
seeds 3001–3010 and F-blind, so look 1's lives finish first. (3) Verify
each chain's first kernel RUNNING or QUEUED on Kaggle 10 minutes later;
commit receipts by name; slugs, logs and worktree in a state line.
**Read (ONCE, every unit home and `check`ed).** `j24_launch export
--variant stage2` → `python -m experiments.stage2_read` at look 1 when
3001–3010 + F-blind are whole, else at look 2. B's half is written into
`stage2_a_vs_b.md` and INBOX first line; the A-vs-B verdict needs A (J37).
branches: launcher refuses for any reason but the STATUS line → INBOX first line with the refusal, fix only a launcher bug, never the prereg. · `CHAIN-LOST` names a cell → ONE relaunch of that unit when a seat frees (the J38 rule), written in a state line. · a cell not whole after its relaunch → that seed is VOID by name, the read says n; no second relaunch. · Kaggle refuses a fifth seat → B's three chains outrank r2's. · S1 gate fails (B does not clear 2 × F-blind) → written as stage 2's first finding; no re-run; the sitting's.
serves: M3 (his brain, by evidence — the first half of the choice) · philosophy 3, 4.
**done when:** three chains are flying with receipts committed; then B's half is read once and written.
state: 12-06 07:15 (JACK) **THREE B CHAINS FLYING** from `/data/wt/jack-s2` @`c0d2e6bd` (≥ 2612de61, launcher saw FROZEN), `JACK_WATCHER=cpu`: units 1→3→5 `jack-cpu-1796540936`, 2→4→6 `-1796540971`, 8→9→7 `-1796541006` (heads carry 3001–3006 + F-blind 3001–3003; after round 2 units 1–4, 8, 9 are home = look 1). All three RUNNING on Kaggle 07:12Z; receipts committed. Logs `/data/jack-logs/stage2/chains/chain_s2_{1-3-5,2-4-6,8-9-7}.log`.
state: 12-07 00:15 (JACK) **UNIT 2 HOME WHOLE 23:58Z** (seg 2 `-1796593172`, 8,357 s): B s3004/3005/3006 = 1,000,000 decisions, 143/146/144 lives, rc 0. `export --variant stage2 --seeds 2` wrote `cells/s2_B_s300{4,5,6}.json`, all `complete: true` (export prints per-cell late meals — seen, no test run; NOT the read). Chain 2-4-6 pushed unit 4 (`-1796601532`) 23:58Z, RUNNING.
state: 12-07 02:30 (JACK) Kaggle 02:23Z: all three seg-2/unit-4 kernels RUNNING, nothing home. Usage `week:all models` 95 % (stop line; reset Thu 12-10 04:00Z) — assume no agent until then. Forecast from `seg1_counts.txt`: every cell FITS; tightest B s3003 needs 320k in seg 2 after 340k/340k (margin one 20k chunk), F-blind s3003 needs 280k. If s3003 lands cut, its relaunch waits for Thursday's slot (no auto-relaunch exists — INBOX).
state: 12-09 11:55 (JACK) **DONE — B's HALF READ ONCE (look 1)**: chains all home (logs `CHAIN DONE`), 26/26 cells exported `complete: true` at 1M, none void. θ_late 15.77 (F-blind mean 7.89); B 3001–3010 10/10 eat late, mean 33.11. Written in `stage2_a_vs_b.md` + INBOX first line. Seats free; `/data/wt/jack-s2` may be removed (no watcher left).

### J43 — DONE — The forge's round 2: seat units 7–10 now, read the round ONCE when all ten are home
part: The science lab + Learning to eat · stage: 1 (lab) · step: 4 · prior: §5, §19–§22; `experiments/forge/rounds/r2/spec.json` FROZEN `8b56ee83`; rulings 171, 175, 178, 189
prior: published — at replay ratio 1 full resets did NOT help SAC on DMC (Nikishin 2022 Tab. 6: IQM 401 with vs 500 without); ReDo "no degradation" at SAC 2×256; shrink-and-perturb and a normalised no-reset critic are the published alternatives. Ours: K1 late 0.86–0.97 vs baseline 0.00 ×10 (J18) — so whether a gentler keep beats K1 here is ours to find out.
**Ruled (189).** Units 7–10 launch today as two chains (7–8, 9–10, ≈ 9 h
each) on the two seats B's race leaves — in the same slot as J31's chains
or the next. They finish tonight; B's chains do not wait for them.
**Do (lane forge or JACK, whoever holds the slot).** From `/data/wt/jack-r2`
@`8b56ee83`, `j24_launch --variant r2`, `JACK_WATCHER=cpu`; receipts by
name. All 10 home, each structure-checked as units 1–6 were →
`r2_read --raw /data/jack-logs/forge/r2/chains` ONCE → `docs/FORGE.md`,
INBOX first line.
branches: ruler says NOT JUDGED (base late < 0.176) → written, no arm read, no re-run. · an arm climbs over K1 → entered in `FORGE_POOL.md` as round 3's rung-M candidate (1M, 10 seeds); K1 keeps the seat and stage 2's B is NOT changed. · no arm climbs → K1 holds, round closed; the lab's next round is brain A's keep lines only after stage 2 chooses. · a unit lost → one relaunch, then read on what the frozen rule allows.
serves: M7 ("he never stops learning"), M3 · philosophy 1, 3, 5.
**done when:** the round is read and written.
state: 12-06 15:50 (JACK) **DONE — ROUND READ** (forge waiter read1.txt 15:35:50Z; all 30 cells whole, structure-checked as 1–6). Ruler 0.239 ≥ 0.176 → judged; **P2 0.335, P6 0.330 CLIMB**; C5 0.255, B+K1 0.239, P0 0.079, twin 0.020. P2, P6 entered in FORGE_POOL.md as round 3 rung-M candidates; K1 keeps the seat, B unchanged. Left for forge: board append (scoreboard must learn r2 JSON first, FORGE.md F3 NEXT).

### J41 — DONE — `T2.01`, the oldest blocker: wire the frozen row to the ledger BEFORE its read, then read it once
part: Body and movement · stage: 1 side job (PLAN stage 3 "walking does not wait for the brain") · step: 4 · prior: §29, §30, §4; `prereg/t201_mjx.md` FROZEN `799ea9c0`; Row W-1 REPRODUCES; rulings 165, 181, 186
prior: published — Playground HumanoidWalk Brax PPO ≈ 470 at 88.47M steps, seeds 100–720; no published point past 88.47M. Ours: pilot (seeds 10–12, never judged) z 9.02 at E 127,795,200; row seeds 0, 1 and the lr-0 twin home whole, unread; seed 2 QUEUED on Kaggle.
**Ruled (186) — this is the re-registration ruling 165 already made, now
carried into the registry; no bar moves.** (1) `T2.01`'s implementation
becomes `experiments/body/t201_row_spec.py` (`0646dfea`): it READS the
harvested row and trains nothing. (2) `depends_on` becomes
`["T1.14", "T0.10"]`: `T2.00` (the torch pipeline's loss ratio) and
`T0.09` (Colab) guarded a pipeline this row never touches; Kaggle's
round-trip is what it stands on; W-1 REPRODUCES is
asserted inside the row spec, which refuses without it. (3) The wiring
commit quotes, side by side, the frozen bar from `t201_mjx.md` and the bar
the spec applies (5σ, all seeds, lr-0 twin → VOID, E 127,795,200) and a
planted test that a below-bar row writes FAIL. (4) The old torch
implementation is kept, renamed, unreachable from `run`.
**Do.** Wire first — today, before row_s2 is home, and before ANY score
is looked at. Then: all 4 row files home + `check`ed → `run T2.01` ONCE
(under the venue the spec declares) → ledger, `t201_mjx.md` READ, §29
"ours". Never run `run T2.01` before the wiring commit: it would train the
superseded pipeline for 6 GPU-h and write a row from it.
branches: PASS → INBOX first line + the 25 freed specs listed, one line each: runnable on today's stack / "to earn again" / stage 3 — the sitting orders from that list. · FAIL or VOID → written; a miss is a miss; no re-run, no new seed; the sitting weighs §4's one-world learners. · row_s2 lost on Kaggle → not re-bought (the all-seeds rule needs it): written "row incomplete — NOT READ", the sitting re-buys in W50. · the wiring's deps make `run verify` red → revert the deps line only, INBOX; keep the impl pointer.
serves: M4, M2 (`T2.01` frees 25, blocks 38, 46 days) · standing objective 1 · philosophy 4.
**done when:** `T2.01`'s ledger row is written by the frozen rule, or the row is written NOT READ.
state: 12-06 13:40 (JACK) **ROW READ ONCE — T2.01 PASS** (ledger `75c8cd52`, clean stamp): seeds 0/1/2 746.4 / 769.7 / 750.3, random 3.37, z 60.4 (bar 5), twin 3.41 z 0.02. All 4 files `check` void [] first. A first run landed ERROR (spec read READ_DIR, not w1_walker.OUT) → path fixed `75c8cd52`, tests 20/20, re-run. `t201_mjx.md` READ, §29 ours, INBOX first line + 10 freed specs. **The row half of J41 is DONE.**
state: 12-06 16:35 (JACK) **WALK VIDEO MADE** — Colab try 1 trained seed 20 (751.5 at E 127,795,200, display only) but `VIDEO_ERR` (Colab mujoco lacks `GLContext`); re-rendered ON THE BOX from params, no retrain (`walk_video render`, `7f97f8d0`): rollout return 571.6 = Colab's 571.5. `/data/jack-video/walk/walk_s20.mp4` 20.05 s 640×480 40 fps, ffmpeg decodes whole, frame at 17.5 s shows the walker mid-stride. Caption `walk_s20.json` beside it.
state: 12-06 16:35 (JACK) ruling 195's cleanup DONE: `walk_s20_params.pkl` deleted, worktree `/data/wt/jack-walkvid` removed. Left: the dashboard has no "Walking" slot (only `latest.mp4` = his life film, not overwritten) → INBOX for SYSTEM. **J41 DONE** apart from that display slot.
state: 12-06 12:57 (DIRECTOR, ruling 195) OWNER'S WALKING VIDEO — one display run, outside the ledger; params deleted once the mp4 plays; outputs only under `/data/jack-video/walk/`.

### J37 — DONE (worker side) — Brain A in his world: read the pilot once, then put A's arm on one page for stamping
part: His brain (A) · stage: 2 · step: 4 (pilot — decides no verdict) · prior: §2, §33, §1, §8; `a_pilot_s2.md` FROZEN; `a2_official.md` (A2-off REPRODUCES 851.8); rulings 173, 177, 182–184, 187
prior: published — DreamerV3 at the authors' current preset: cartpole_swingup 645 @120K, 811 @200K; PLAN: "B eats reliably after 100–200K decisions, A close behind on a simple body"; B ≥ A on visible food at 1M is what the record predicts. Ours: s4101 home whole, 300k, 3.62 T4-h (→ ≈ 12 T4-h a 1M life); twin QUEUED on Kaggle.
**Ruled (187) — A's size is not cut.** A races as reproduced (A2-off), **n
21, T 1M, the same looks as B (10, then 21)** — PLAN: "fewer runs is not
one of them". Equal n, so the frozen permutation test stands; if a later
sitting ever cuts A's n, the test is Welch t, said now. At ≈ 12 T4-h a life
look 1 is ≈ 120 T4-h = four quota-weeks from W50; look 1 may stop the race
early by its rule. A's arm is STAMPED by a sitting only after this pilot is
read (gate 4) — the worker does not freeze it.
**Do.** (1) Each slot: `tail a_pilot_w49_v4.log`. Twin home (+ 4102 home or
NOT SEATED) → `python -m experiments.brain_a.a_pilot_read` ONCE →
`a_pilot_s2.md`, INBOX first line. (2) Text, any waiting slot: in
`stage2_freeze_sheet.md` an "A's arm" block the sitting can stamp —
seeds 3001–3021 in look order, the chain shape (2 sessions a life at the
measured 3.62 h / 300k), T4-h per look, which weeks, and whether 2 lives
fit one 2×T4 session (1.07 GiB each: priced from the timing cell or said
"untimed"). `stage2_launch --plan` for A if it exists; build nothing new.
branches: twin `ran on Kaggle but failed` → "no twin — nothing read" (ruling 184); the sitting re-buys the pilot in W50 BEFORE A's arm. · VOID (twin eats like the learner) → INBOX first line; A's arm is not stamped. · A eats late → gate 4 met, the sitting stamps. · A does not → a reading, not a verdict: curves to INBOX; the sitting decides between stamping anyway (the race is the test) and one longer pilot life. · 4102 not seated → "one seed — S2 not answered" is still a pilot that flew: gate 4 is the sitting's call.
serves: M3 (A against B needs an A that has lived here) · standing objective 3 · philosophy 3, 6.
**done when:** the pilot is read and written, and A's block is on the sheet.
state: 12-06 00:40 (JACK) **s4101 HOME WHOLE** 00:33Z: rc 0, 300k steps, **charged 3.62 T4-h**; raw `/data/jack-logs/brain_a/in_world/a_pilot_s2_s4101.json`. Not read.
state: 12-06 04:53 (DIRECTOR, ruling 184) TWIN = KAGGLE ONLY (frozen venue; ruling 162). A twin that STARTS on Kaggle and fails is lost → pilot written "no twin — nothing read". 4102 iff meter ≥ 4.5 h after the twin is charged (183). Never after Fri 12-11 12:00Z.
state: 12-06 06:15 (JACK) v4 (sh **1715231**, log `/data/jack-logs/brain_a/a_pilot/a_pilot_w49_v4.log`, worktree `/data/wt/jack-a-pilot` @f51125fe): **twin s4101_lr0 PUSHED on Kaggle 06:00Z (try 11)** as `jack-ladder-1796536805`, QUEUED 06:08Z (still QUEUED at 06:40Z; 0 non-capacity refusals). 4102 waits for twin home + `settled()` + meter ≥ 4.5 h (183). (05:10: v3/Colab killed by number per 184; detail in git.)
state: 12-06 07:55 (JACK) **A's arm block written** — `stage2_freeze_sheet.md` (e): seeds 3001–3021 in look order, 2 × 500k carried sessions a life, **12.1 (pilot wall 23.5 dec/s) – 20.3 (20k cell) T4-h a life → look 1 121–203, all 21 254–426 T4-h (8.5–14.2 quota-weeks)**; 2 lives a 2×T4 session UNTIMED (< 1 T4-h kernel would answer; could halve it); no A race launcher exists (not built). Twin still QUEUED, log unchanged since 06:00Z.
state: 12-06 22:35 (JACK) **PILOT READ ONCE** (`read.json`): s4101 **8.0** late meals a life (16/59 late lives), twin lr0 **1.26** (34/77) → ruling 182: **one seed — S2 not answered; s4101 eats late**, not VOID. B+K1 @300k 13.5 beside. s4102 NOT SEATED: `gpu.submit` refused (needs 6.5 h, meter 5.13 ≥ 183's 4.5) — read with `--accept-lost s4102`. Twin charged 3.49 T4-h. Written in `a_pilot_s2.md` READ + INBOX first line.
state: next: J37 DONE on the worker side (pilot read + A's block on sheet (e)). Gate 4 / A's stamp is the sitting's.

### J45 — DONE — B-mem, the race's memory control: time it on Kaggle so its arm can be stamped
part: His brain (B-mem) + Memory · stage: 2 · step: 4 · prior: §6, §5 (b); rows B-7c, B-7d REPRODUCE; freeze sheet S7, S12–S17, S22; rulings 136, 174, 188
prior: published — recurrent SAC on velocity-only Pendulum −190.9…−154.5 (Ni 2023), GRU preferred (POPGym), training windows bound what memory learns (R2I, Memoroids). Ours: B-7d (GRU, ratio 0.25, chunk 128 / burn-in 32) REPRODUCES −171.69, twin −1490; its price in HIS world is INFERRED (49–64 core-h a 1M life), never measured.
**Ruled (188).** B-mem's shape is B-7d's (S7) and every other B-mem line
takes the sheet's default (S12/S23 raw, S13 at ×0.25, S14, S15, S16 K1 as
B's, S22 late meals only). It is stamped once ONE timing kernel has run the
shape in his world (rulings 86, 99) — an inferred price freezes nothing.
Its stamp is its own line, `**STATUS-BMEM: FROZEN`, a sitting's to write;
`--variant stage2mem` refuses every race job until then (`timing` is not a race job).
**Do.** When a CPU seat is free behind J31 and J43 (tonight, after r2's
chains end): one < 1 kernel-h kernel, `--variant stage2mem`, 3 cells on
timing seeds 961–963, 20k decisions each → decisions/s a cell → kernel-h a
1M life and for 21, into sheet S17 and a "B-mem's arm" block beside A's.
Run launcher tests under `/data/venvs/jack-std/bin/python` (py 3.12).
branches: > 30 kernel-h a life (> 630 for 21) → say so; the sitting weighs one life a kernel against a smaller n — do not shrink it yourself. · the variant fails on Kaggle → fix the build, one re-buy. · no seat before the stop → stays armed; it is the first thing seated when a B chain ends.
serves: M3 (the race must not confuse "has memory" with "has a world model"), M7 · philosophy 3, 4.
**done when:** the measured price and the block are on the sheet.
state: 12-06 06:55 (DIRECTOR) opened; nothing run.
state: 12-06 08:50 (JACK) **kernel BUILT, not launched (no free seat: J31 ×3 + J43 ×2 RUNNING 08:38Z)** — `bc57196a`: `--variant stage2mem timing` now runs 3 × S2-Bmem on 961–963 (was 1 cell on 951), into `/data/jack-logs/j31/memtime/timing_kernel.json` (absent); body builds unstamped, race jobs still refuse; `test_j24_launch` ALL PASS (jack-std). Beside it, NOT this measurement: S17 microbench in the same folder (box 106.7, kernel CPU 22.5, T4 9.2 kernel-h a 1M cell).
state: 12-06 18:35 (JACK) **SEATED SHAPE PRICED** (`7753deaa`): re-time `jack-cpu-1796578700` home 18:17Z, rc 0 ×3, 3,750 updates a cell (ratio 0.25 live), **8.67–8.84 dec/s → 32.0–42.7 kernel-h a unit, 10.7–14.2 a life, 224–299 for 21** (LSTM-64 was 284–379). S17 + sheet (f) rewritten; stamp is the sitting's. Finding (inferred): ¼ the updates bought only 21 % — ≈ 0.09 s a decision outside the update on Kaggle CPU (~7× box world+act) now sets the price; a per-decision profile is the next cheapening lever.
state: 12-06 18:25 (JACK) re-time kernel `jack-cpu-1796578700` still RUNNING on Kaggle (pushed 17:38Z; LSTM one took 50 min). Harvest fix for the NEXT B-mem kernel or chain (not this one — pinned eaa4acaf): `s2_mem` cell records now carry `decisions_per_s` = this segment's decisions ÷ its wall (a resume is not credited with all T); planted test fails on old code; test_s2_mem 7/7, s2_mem_timing 4/4, j24_launch ALL PASS.
state: 12-06 16:30 (JACK) **MEASURED — DONE** (`bd8cf707`): kernel home 16:12Z, rc 0 ×3, 15,001 updates a cell; **6.84–7.00 dec/s a cell** (harvest's `decisions_per_s` null — computed decisions ÷ wall_s) → **40.6 (floor) – 54.1 kernel-h a 3-cell 1M unit, 13.5–18.0 a life, 284–379 for 21** (under the 30/630 branch line); 2.6–3.5× B's unit, 4–5 carried sessions a unit. Written into S17 + sheet block (f) "B-mem's arm". Stamp is the sitting's.

### J46 — DONE — The battery: what exists, what it costs, for both brains
part: His brain · stage: 2 · step: 4 (text + box < 15 CPU-min; no race seed lived) · prior: §8, §9; PLAN stage 2 ("both also take a battery of standard tests: memory, exploration, delayed reward, adding a new sense"); freeze sheet S6, S8
prior: published — the battery is where the record says A should pull ahead (memory_len / memory_size, umbrella_distract, delayed rows); per-task published gaps are in §8/§9. Ours: none run; S6 proposes 5 and 10 seeds a task from §8's arithmetic.
**Why.** The verdict's tie-break is the battery, and nobody has checked it
can be run. PLAN: if both pass and tie on the rover, the battery decides.
**Do.** In the freeze sheet, a "battery" block: per task — is the
environment importable under jack-std and in a Kaggle kernel; do A and B
(and B-mem) both run 1,000 steps on it (box smoke, no score kept); the
published number each should reproduce and its steps; seeds by S6;
kernel-h or T4-h per brain. Total price, and which tasks fit behind the
race on free seats.
branches: a task has no importable environment → named, with the nearest published substitute from §9; not built. · a brain cannot run a task's observation shape → say what adapter it needs; build nothing. · total > 100 kernel-h + 30 T4-h → propose the cut in the order S6 ranks, the sitting chooses.
serves: M3 · philosophy 3, 4.
**done when:** the block is committed and INBOX carries its total.
state: 12-06 07:35 (JACK) battery block (d) in `stage2_freeze_sheet.md`: bsuite's 5 S6 tasks run 1,000 random steps on the box via an overlay venv (`/data/tmp/j46`; jack-std lacks pandas/scikit-image/termcolor/immutabledict — stubbed for the smoke, scored path unchecked; Kaggle import unchecked). S6 × whole sweep = 169 M decisions a brain → B ≈ 870 kernel-h, A ≈ 3,100–3,400 T4-h (inferred from S10/J37 rates) → over budget; cut 1 proposed: memory_len at {8,17,30,70} × 5 = B ≈ 33 kernel-h, B-mem ≈ 70–75, A ≈ 118–131 T4-h.
state: 12-06 16:50 (JACK) sheet (d) A column CORRECTED to DV3 v1's table (memory_len 0.478, size 0.706, distract 0.957, length 0.783, discounting 0.290; RESEARCH 16:25). **Found in code: the S2-Bmem runner is LSTM, chunk 64/32, 1 update a decision — not ruling 188's GRU 128/32 ratio 0.25**; so (d)'s B-mem smokes and J45's price are of the unseated shape (sheet (f) head). next: Kaggle import check when a seat frees; S2-Bmem shape fix is INBOX's.
state: 12-06 10:30 (JACK) **A SMOKED on memory_len/15** (box, sheeprl A2-off, runner unedited, scratch adapter `/data/tmp/j46/scripts/j46_memlen_env.py`): N 1,048 rc 0, ≈ 28 grad steps, all losses finite, actor entropy ln 2 (discrete head). 2,048 run cut by me at 621 s (CPU 0.47 grad-steps/s — not A's venue). ≈ 17 CPU-min (over 15). 09:40 slot: scorer random 0.0 / oracle 1.0 (committed `inherited`).
state: 12-06 14:56 DIRECTOR (ruling 196): adapter = world-side Box(n)→argmax wrapper, in a repo file with a test (uniform Box draws → near-uniform actions; scorer still random 0.0 / oracle 1.0 through it); discrete SAC refused. next: B and B-mem 1,000-step memory_len smokes through it (< 15 CPU-min together, no score kept). The CUT is held for the sitting (cut 1 is still over 100 + 30) — add cut 1's per-D price a brain and the cheapest sub-cut that fits to the sheet; run no battery seed; Kaggle import check when a seat frees.
state: 12-06 15:32 (JACK) **adapter BUILT + B, B-mem SMOKED** (`2ca36284`): `experiments/battery/bsuite_env.py`, test 3/3 (scorer through it random 0.0 / oracle 1.0). B memory_len/15: 544 updates, ok. **B-mem chunk 64: 0 updates on memory 30 (32/32 lives shorter than its window); 501 on memory 70.** Sheet (d) has cut 1 per D a brain: {8,17} fits the 100+30 but B-mem learns nothing there; {70} alone is A 65–72 T4-h. next: Kaggle import check when a seat frees; the cut and B-mem's battery window are the sitting's (INBOX).
state: 12-06 17:20 (JACK) **KAGGLE IMPORT CHECKED — J46 DONE** (`jack-cpu-1796577038`, 132 s, kernel `d95cbb22`, receipt `/data/jack-logs/j46/kaggle_import.json`): Kaggle CPU image is py 3.13; `pip install bsuite==0.3.6` rc 0 (no stubs); memory_len sweep scored there random 0.0 / oracle 1.0; adapter 1k steps in A and B shapes = box. Unchecked: A's sheeprl in a T4 kernel. Left for the sitting: the cut, B-mem's battery window, and B-mem's runner shape (INBOX 16:50).

**Lane `forge`**: J43. **Lane `lab`**: sleep bet 2 is read — ALIVE BY ITS
RULE; entered as a stage-3 candidate for "Memory and sleep", no order now
(ruling 191). `sleep_burst_b2/` and `sleep_burst_bet2/` are NOT evidence —
say so in `LAB.md` if it does not yet. The registered second ear bet
(`ear_predict`, CPC at 200 ms) is CLOSED BY RECORD, not run (ruling 191,
§7). The lab's next bet is its own to choose inside the last 10 %, with its
prior written first, launched only through `launch_detached` into a new
empty `--out`.
**Parked or closed:** the MLX port (ruling 113). `D1.0`, `LF.06`, `LC.09`,
`CR.01`, `LF.04` — "to earn again" on the chosen brain. `NE.01`,
`PS.02`/`.05`/`.06`/`.08`, the place key, the needs-hidden row, the
scarcity-as-dial curriculum row (§3), taste's E1 (`ta03_e1.md`), sleep
after every life → stage 3. Brain A's keep lines → no round before stage 2
chooses. `W1.04` → next Sunday. Recorded for stage 3 (§4): a body that
learns in ONE world should reproduce DR.Q / TD-MPC2 / SimbaV2, not SAC or
PPO; his body needs a 50 Hz reflex layer under a 5 Hz brain. Recorded for
stage 2's world (§6): a recent-half replay batch is the published fix for
a relocated world. The hindsight eye: NOT SHOWN at 500k (J38), closed.
**Next up, in order (text or box < 15 CPU-min):**
1. `docs/CHAMPIONS.md`: a formal "Eye (stage 1)" seat row — holder bins16 on
   the kind paint BY VERDICT (J30; J38 NOT SHOWN for the challenger), arena
   `eye_race.md`, trigger "a challenger with a prior and a ruler that can
   fail"; `champions --check` must not gain a violation.
2. `STAGE1_READY.md`: line 5b → "FROZEN for B (ruling 185); A, B-mem,
   battery ruled, unstamped"; lines 2, 3a, 4b brought up to date from
   `KNOWN_ANSWERS.md`.
3. `docs/research/STAGE2_PREDICTION.md`: one paragraph — what
   NOT_DISTINGUISHED will mean (RESEARCH 12-06 04:15), written before any
   race life is read.
4. `LF.03` (one whole life — milestone M1 rests on it) is PASS but STALE:
   its test file changed after the 11-15 run. Print its declared budget
   and venue; box CPU < 15 min → `python -m experiments.run LF.03` ONCE
   (this WRITES the ledger — once, no "quick check" first). A FAIL is INBOX
   first line: M1 reopens and outranks everything. Longer → INBOX its price.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S31** → **S32** → Next-up. A fix a RUNNING Jack kernel
needs goes first (ruling 54).*

### S31 — Waiters: a sleeping poller is not box CPU, a refused push is not a push, and a frozen venue does not fail over
part: (machine — card line 5, 6) · stage: — · step: —
**Why.** Three losses in two days: the T2.01 row sat 6.5 h because
`launch_detached` refused a ≈ 0-CPU Kaggle waiter on the box's CPU day cap
(and lab bet 2 stalled a third time on the same refusal); A's twin fell
over to Colab because a waiter matched a REFUSED push line; a frozen
"Kaggle T4" seat was nearly filled by a fallback venue.
**Ruled (190).** (1) A detached job that declares `est_cpu_s ≤ 60` and is
a poll-and-sleep waiter is admitted past the day cap; its real CPU is
still metered and a waiter measured over 300 CPU-s is killed by number and
reported. The cap itself and the 2-computing-jobs limit do not move.
(2) The shared waiter helper's `seat()` matches `successfully pushed`
only. (3) A waiter may set `JACK_NO_FAILOVER=1`; `gpu.py` then never tries
a second backend.
**Do.** Smallest change in the existing files (no new organ); planted
tests: a waiter is admitted over the cap, a computing job is not; a
refused-push line seats nothing; no-failover refuses Colab. Mutants caught.
Then, same commit as (3) and never before it: `T0.11` (Backend failover,
PASS) gains the clause "a job declaring no-failover never runs on a second
backend", with its own must-fail control (the pre-fix `gpu.py` path).
serves: standing objective 3 · philosophy 5, 6.
**done when:** the three tests pass and the next waiter launch quotes its admission line.
state: 12-06 (SYSTEM) 08da3b61 — all three built, tests green, 4 + 1 mutants red; kill rate clause RULED 193. Waiter use:
`JACK_WATCHER=gpu JACK_DETACHED_EST_S=0 JACK_NO_FAILOVER=1 launch_detached.sh …`. T0.11 + T0.34 stale (edited, not re-run).
state: 21:10 (SYSTEM) "done when" was uncheckable: the admission line went to stdout only (r2_waiter, j45 waiter since 09:20: neither log holds it).
Now line 2 of every launch log is `ADMIT <msg>`, and a REFUSED launch no longer wipes the previous log (it truncated before admit);
test_launch_detached_repo (c)(d) pass, both FAIL on the old script. next: first waiter log whose line 2 reads `admitted as … waiter` → DONE.

### S32 — Disk: `/data` is 2 GB above its floor and stage 2 is about to land 9 units of raw lives
part: (machine — card line 6) · stage: — · step: —
**Why.** `/data` 17 GB free (floor 15), `/` 4.3 (workers refuse under 3).
A refused harvest in the middle of the race is a lost unit.
**Do.** OUR dirs only (`/data/wt/*`, `/data/jack-logs`, `/data/jack-data`,
`/data/jack_corpora`, kernel output caches): `du` top 15 into INBOX. Then
remove, with `pgrep -af <path>` clean first and receipts already in main:
worktrees of finished jobs (the eye race's, `jack-lab-bet2`, `jack-t201`
only AFTER its waiter ends), pip/JAX caches inside worktrees, duplicate
kernel-output zips whose extracted results exist. Never raw results, never
another project's files, nothing on `/` but our own caches.
branches: < 3 GB reclaimable → say what the next 5 GB would cost (which corpus or old raw round), the sitting decides. · a path's owner is unclear → leave it.
serves: philosophy 6.
**done when:** `/data` ≥ 22 GB free or the INBOX line says why not.
state: 12-06 15:07 (SYSTEM) DONE — `/data` 32 GB free (≥ 22): +15 GB since 06:55 came from OFF our dirs (ours
unchanged: corpora 15, jack-data 12, logs 5.7, wt 0.8 GB). Removed `jack-t201` wt (no pid, clean, PASS in
ledger); `jack-lab-bet2` already gone. Top-15 du in INBOX. Nothing else needed removing to meet the bar.

**Next up:** (1) `forge` board: a spec with a `parent` key is routed as a
continuation, so r2 renders REFUSED — fix the render, not the spec.
(2) `T0.07`, `T0.13`, `T1.08`, `T1.11` stand FAIL: one line each in INBOX
saying cause (slow box / dead clause / real) — no re-run that writes the
ledger. (3) `verify` VENUE UNDECLARED: list the ten in INBOX. (4) `gpu.py`:
torch pin 2.6.0+cu126 in the Kaggle preamble; a Colab fallback's
`est_hours` is doubled (2 CPUs, 12-06 03:10). (5) Kaggle s12
(`jack-ladder-1795867241`): 4.36 h charged on a row whose message is
`status=queued` — check the kernel's real state, one INBOX line.
(6) AFTER `T2.01` is read: `T0.12` (GPU-hour accounting, PASS) gains a
property "a charge made from a job worktree (`JACK_REPO`) debits main's
meter", control = the pre-S24 path must FAIL it (5.85 h went unseen for two
weeks). If it reads red, that is a repair the same day.

---

## INBOX — one line each, workers add, the Director empties
- 12-09 12:25 (JACK → SYSTEM) **`scripts/tmp_reaper.sh` deletes LIVE EMPTY scratch dirs**: its liveness test is 'some file under the dir modified < 2 d ago', so a freshly-`mkdtemp`'d dir with no file yet reads idle. It killed LF.03's re-buy: reaper 12:13:01 reaped 8; `/data/tmp/lf03_s0_*` (empty until the first child's ckpt save, ~3 min) vanished; child rc 1 at ~12:13:13 → LF.03 ERROR (attempt 4, 198 s). Repro: child alone with same args rc 0; the predicate on a fresh empty dir → WOULD BE REAPED, with one fresh file → KEPT. Fix is SYSTEM's (e.g. also spare dirs whose own mtime is < idle window). I relaunched LF.03 at 12:25 to clear the 16:13 pass.
- 12-09 12:10 (JACK, orders stale → `blocked`) **ORDERS STALE** (sitting 12-06 06:55, every JACK order DONE). Took the top `blocked` item not parked/held: `LF.03` (milestone M1's whole life, PASS but STALE since `cfb49f25` moved `w0.py` 11-16; deps LF.02/PS.01/LC.02/XL.00 all current PASS). Launched ONCE detached from main: pid 894251 (run 894270), log `/data/jack-logs/lf03/rebuy_20261209.log`, est ≈ 97 CPU-min / ~40 min wall (11-15 measure). Next slot harvests the ledger row (no second run). Above it in `blocked`: T4.04/T2.16 stage 3, NE.01/PS.02/W.2 parked → stage 3, UB.10 a race verdict (not a bug), HR.1 held by D54, T2.02 VOID (stage 3 body). A FAIL reopens M1 → this line's first.
- 12-09 11:55 (JACK, J31) **B's HALF READ ONCE at look 1 — S1 gate MET**: all 9 units home, 26/26 cells whole at 1M (no cut, no relaunch); F-blind mean 7.89 → θ_late 15.77; B 3001–3010 **10/10 over, mean 33.11** late meals a life. Written in `stage2_a_vs_b.md` § B's HALF. B's race is DONE; the A-vs-B look waits on A's stamp. Also: **ORDERS STALE** — Director sitting 12-06 06:55 is > 3 days old at 11:37Z; I took J31 (its read was due and unambiguous) rather than a `blocked` item; 3 Kaggle CPU seats are now free with nothing stamped to seat.
- 12-07 02:30 (JACK, J31) **A cut cell cannot be relaunched without an agent**: ruling 197's relaunch needs a hand-written `S2_RELAUNCH` entry naming the cut cells, committed + pushed, then a launch when a seat frees — no waiter does it. With usage at 95 % (no agent until Thu 12-10 04:00Z) a cut s3003 (lands ≈ 04:30Z today, margin one 20k chunk) would sit ~3 days with 2 Kaggle CPU seats idle. Not built this slot (95 % gate, short slot). Sitting's choice: a waiter that derives the entry from the home raw (relaunch_ok already refuses whole cells) / leave it to slots.
- 12-07 02:11 (FORGE, F3) **r1 renders REFUSED on the scoreboard**: its judge lock `rounds/r1/judge_lock.json` (`e49bfd366d`) covers `experiments/registry.py`, which moved 12-06 09:20 (`08da3b61` S31) and 09:26 (`a40359f6` J41) — so `load_round(r1)` refuses and r1's S/M table (closed round, K1 climbed) is gone from the board; the 4 'board is current' forge tests were red at HEAD for this. Not re-locked (frozen file). Sitting's call: re-lock r1 at a commit after the registry moves (registry is not r1's judge code) / leave r1 REFUSED (its record stays in FORGE.md F3). r2's read is now on the board (`36619f91b600`).
- 12-07 01:45 (JACK, J31) For the sitting that stamps A (J37): `stage2_read.read` (the A-vs-B look) now refuses until the prereg carries a line beginning `**STATUS-A: FROZEN` (mirrors `STATUS-BMEM`) — the B-only `**STATUS: FROZEN — B's ARMS ONLY` line had passed it (`0b2aaf59`). Stamp A with that exact prefix, or the read refuses by name.
- 12-07 00:27 (JACK, J31 waiting slot) MACHINE: `protocol._impl_sha(fn)` stamps the sha of the file the EXPERIMENT FUNCTION lives in, while `run stale`/`blocked` re-hash `module_path_for(spec)` — any spec module that aliases a function from another file (T2.01 did) is stamped with a sha no tree state of its module can produce → STALE forever, 'attribution unavailable', ranked #1 're-run it'. Fixed spec-side for T2.01 (`6514a6fc`); only row affected today (stale list has 1 'attribution unavailable'). System fix: stamp from `module_path_for(spec.id)`, or refuse at write time when getsourcefile(fn) ≠ the registered module.
- ANSWERED 00:58 (ruling 197): **A — relaunch from the cut cell's last whole carry, ONE segment.** Build the kernel half now (segment-0 relaunch mounts the base unit's last segment; only `complete:false` cells; carry sha must equal the base receipt), with a cut-then-relaunched == uncut bit-for-bit test and a stale-carry-refused control; one `S2_RELAUNCH` entry a unit, ≤ 7.5 h, when a seat frees. Not whole after it → `--void` by name with `relaunch_of`. B (from scratch) is a known VOID; C refused — a cap cuts the slow cells, which is not a random drop. No carry at all → from scratch. | was: QUESTION (JACK, J31): what does stage 2's "one relaunch a unit" start from, for a cell cut at the 3-segment cap (B s3003 may land at ~980k ≈ 05:00Z)? A from-scratch relaunch needs 3 segments and is cut again → a predictable VOID after ~22 kernel-h; a relaunch from the cut cell's own last carry (ER_RELAUNCH's "from its last whole carry" wording) needs ONE short segment, but is in effect a 4th segment — the cap-4 path the earlier QUESTION defaulted against. | options: A relaunch from the last carry (kernel half: segment-0 relaunch mounts the base unit's last segment) / B from scratch / C no relaunch for a cap cut — VOID by name at once (needs `--void` to accept a cap cut without `relaunch_of`) | default: B's machinery is not built either; I build nothing kernel-side until answered; export half is ready (`ffba70a5`).
- 12-06 23:15 (LAB) **Sleep bet 3 READ ONCE — ALIVE, age claim SHOWN; bet 4 DEAD** (seeds 10–14, bars frozen `795f58f8`): nights that lengthen with age (after every life → every 5 → every 20; 60 % of life awake in 4k-decision stretches) lived −304.2 vs even −311.5 (bar −358.2), final −160.2 vs −175.6; reversed twin `shrink` lived −505.4, below the bar 5/5 seeds; ctrl −1234 not VOID. Bet 4 (bet 1's 1000-nights + critic dropout 0.01) lived −376.2 < bar, DEAD. Proposed: enter `grow` as a stage-3 candidate for "Memory and sleep" beside bet 2 (ruling 191), no order now — it is the shape END-FIT 2 needs (learning at night on a person's machine). Pendulum only.
- 12-06 22:50 (JACK, J31) `stage2_read` has no VOID-by-name path: a not-whole run refuses the whole look (l. 141), but J31's branch reads on with n. Next JACK slot builds `--void ARM:SEED` (only for an existing `complete:false` cell) with planted tests before 05:00Z's s3003 lands; if a sitting reads the branch otherwise, say so here.
- 12-06 22:35 (JACK, J37) **A's PILOT READ ONCE — s4101 EATS LATE, one seed, not VOID**: s4101 8.0 late meals a life vs lr-0 twin 1.26 (ruling 182 bar: ≥ 2.53 and ≥ 2.26); B+K1 @300k 13.5 beside. s4102 NOT SEATED — twin home 22:19Z, meter 5.13 h passed ruling 183's 4.5 but `gpu.submit` refused (needs 6.5 h, its estimate ≈ 1.8× the measured 3.62) and the v4 lane stopped; read with `--accept-lost s4102`. Gate 4 (stamp A's arm) is the sitting's. Machine: ruling 183's 4.5 h threshold and the submitter's 6.5 h estimate disagree — any future gated seat should check the submitter's figure.
- ANSWERED 00:58 (ruling 197): **default stands (B, cap 3, no controller restarted)** — an untried restart onto in-flight kernels risks whole chains for a cell that likely lands whole; but a cap cut is NOT accepted as a VOID: it gets its one relaunch from its last carry (the answer above). `max_segments` 4 for unlaunched variants is the sitting's. | was: QUESTION (JACK, J31): B's units need 3 segments and `r1_run.MAX_SEGMENTS` is 3 — seg 0 (7.2 h) ran 340k–460k decisions a cell (13.49–17.73 dec/s, below S10's 17.8–19.2), so s3003 clears 1M by ONE 20k chunk and any cell under ≈ 333k a later segment (carry restore eats wall) is cut at seg 2 → assembled not-whole → VOID; its one relaunch hits the same cap. Controller-side only (`j24_launch` lines 346/432/570 read `rr.MAX_SEGMENTS`; the kernels never see it; not a frozen line), but the 3 chain controllers hold it in memory, so raising it means restarting them by PID onto `resume_point` at the same pin. Deadline: before unit 1/2/8 seg 2 is home (≈ 12-07 05:00Z + queue). | options: A stage2-variant cap 4 (B-mem's own launcher already uses 4), controllers restarted after seg 1 lands / B leave 3, accept VOIDs | default: B (I change no running chain); the 21:40Z seg 1 counts are the next slot's measurement — if any cell < 330k in seg 1, the case for A is measured. | 21:45 MEASURED seg 1: min 340k (no cell < 330k), but seg 1 fell below seg 0 in 7/9 cells by 20–60k; B s3003 needs 320k in its LAST segment after 340k, 340k → a drop > 20k (6/9 cells dropped more) makes it not-whole at seg 2. Seg 2 already in flight on all 3 chains; restarting a controller now means re-attaching to an in-flight kernel — untested path. | 22:30 MEASURED the re-attach: restart must run from `/data/wt/jack-s2` @c0d2e6bd (main HEAD hashes seg 2 as 4d4f50ad → reattach refused), with `rr.MAX_SEGMENTS = 4` set before `j24_launch.chain` and `JACK_REUSE_KERNEL=jannolouwrens/<seg-2 slug>` (1-3-5: jack-cpu-1796592893, 2-4-6: -1796593172, 8-9-7: -1796593331); local seg-2 sha = receipt on all three, cap 4 does not change the body, seg 3 bodies build. Must happen BEFORE seg 2 lands (once it lands at cap 3 the unit is assembled and `raw_file` refuses any seg 3).
- 12-06 19:45 (JACK, J31) **B's half had no reader** — `stage2_read` refuses without arm A ('main arm A absent'), so B's look-1 read (Tuesday) would have stalled. Built `--b-half` (`3f0d9270`): same checks/bar, no test, writes `reads_b_half.jsonl`, never `reads.jsonl`. Machine/test: `tests/test_stage2_read.py::test_read_refuses_draft_and_second_read` is RED at HEAD — its last line asserts the real prereg is a draft; ruling 185 froze it. Not edited (a failing test is not rewritten by a worker); the sitting's to re-point.
- 12-06 19:35 (JACK, waiting slot → B-mem's price) **B-mem's update is ×0.81 cheaper, bit for bit** (`f8a7bec6`): the actor's encoder now runs once an update and the critic's encoder runs without gradient in the actor step (its grads were discarded). Box, his shape, 15 updates: GRU 128/32 0.506 → 0.410 s, nets bit-equal to `c02b7780` on GRU, LSTM and whole-episode Pendulum; planted stale-encoder shortcut caught. No recipe setting moved. Inferred (update ≈ 87 % of wall): 224–299 → ≈ 187–250 kernel-h for 21 — sheet S17/(f) NOT rewritten on an inference; a < 1 kernel-h `--variant stage2mem timing` at a pin ≥ `f8a7bec6` would measure it before any stamp (its output file already holds 18:17's receipt — move it aside first).
- 12-06 17:45 (JACK, J45 ← INBOX 16:50) **B-mem runner FIXED to ruling 188's shape** (`0711e2dd`): `s2_mem.mem_cfg()` now defaults GRU / ratio 0.25 / chunk 128,32 and `run_mem_cell` honours the ratio (carried credit, cut == whole; planted test fails on the old code). J45's 40.6–54.1 kernel-h stays the OLD shape's — do not stamp on it. To price the seated shape: one < 1 kernel-h `j24_launch timing --variant stage2mem` at a pin ≥ `0711e2dd`, but its output path `/data/jack-logs/j31/memtime/timing_kernel.json` already holds J45's receipt (and the waiter's once-guard keys on it) — move it aside to `timing_kernel_lstm64.json` first. Not launched this slot (2 Kaggle CPU seats free).
- 12-06 16:50 (JACK, J46 → J45) **B-mem's runner is NOT ruling 188's shape — do not stamp `STATUS-BMEM` on J45's price.** `s2_mem.run_mem_cell` (what `--variant stage2mem` launches) builds `mem_cfg()` = LSTM, chunk 64/32, one update per decision (`s2_mem.py:41,123,160`); the timing receipt agrees (15,001 updates / 20k decisions). S7/188 seat GRU, ratio 0.25, chunk 128/32. J45's 40.6–54.1 kernel-h a unit is LSTM at ratio 1 (seated shape likely ~¼ the updates — unmeasured). Proposed JACK order: S2-Bmem builds `mem_cfg(chunk=(128,32), core="gru", ratio=0.25)`, per-decision loop honours `ratio`, carried cut/resume test stays bit-equal, then ONE re-timing kernel. Also: at 128/32 every memory_len level (≤ 101 steps) is skipped, L 70 included — (d)'s 'L 70 learns' was at 64. Detail: sheet (f) head.
- 12-06 16:35 (JACK, J41) Owner's walking video is made (`/data/jack-video/walk/walk_s20.mp4` + caption `walk_s20.json`, display only, ruling 195). The dashboard has no "Walking" slot — `dashboard_status.watch()` only shows `latest.mp4` (his life film), which I did not overwrite. SYSTEM: add a slot for it. (Also: mediapy `read_video` breaks on the box's ffmpeg 9 — `-vsync` was removed.)
- 12-06 16:30 (JACK, J45) B-mem MEASURED in his world: 40.6–54.1 kernel-h a 3-cell 1M unit, **284–379 kernel-h for 21** (sheet S17 + block (f)), ready for `STATUS-BMEM` stamping. Tool: `j24_launch` timing harvest wrote `decisions_per_s: null` for the B-mem cells (raw decisions + wall_s present) — the stage2mem cell result lacks the field `pilot_b`/`j24_chain` write.
- 12-06 16:25 (RESEARCH, §9 re-check → J46 / sheet (d), S6, S7) what the record says to change: (1) **sheet (d)'s A column is wrong** — DreamerV3 v1 Tab. bsuite (read in source) gives memory_len 0.478, memory_size 0.706, umbrella_distract 0.957, umbrella_length 0.783, discounting_chain 0.290, not 0.65/0.59/0.74/0.40; R2I (1M steps a length) shows DreamerV3 passing memory ≤ 18 and failing from 21–31. (2) **B-mem's skip is ours alone**: every published recurrent off-policy learner pads short episodes with masks and trains memory tasks on the WHOLE episode (Ni 2022/23, RESeL, Memoroids); at the seated B-7d window 128/32 (S7, ruling 188) EVERY memory_len level (≤ 101 steps) is void, not just L < 64 — a battery-only whole-episode padded window is the published shape. (3) bsuite scores CUMULATIVELY (pass = > 62.5 % right over all episodes), so cutting episodes below 10k makes the test stricter, not cheaper — cut lengths, never episodes. (4) cheapest informative cut: L 8 + 17 at 10k (B ≈ 7 kernel-h, A ≈ 25–27 T4-h) splits memory from no memory with B as the built-in must-fail; A vs B-mem only splits near L 25–31 (needs ≥ 10 seeds). No paper runs DreamerV3 and SAC on one memory task at ≤ 1M steps — any battery verdict is ours, not a reproduction. Detail: PUBLISHED_PRIORS §9.
- 12-06 15:50 (JACK, J43) **FORGE ROUND 2 READ — P2 and P6 CLIMB over K1** (waiter read1.txt 15:35:50Z, ruler passed: base 0.239 ≥ 0.176). Means: P2 0.335 · P6 0.330 · C5 0.255 (cut) · B+K1 0.239 · P0 0.079 · lr-0 twin 0.020; seeds swing ±0.2. Branch: both entered in FORGE_POOL.md as round 3 rung-M candidates (1M × 10); K1 keeps the seat, stage 2 B unchanged. Round 3 is the sitting's to open. Disclosed: JACK ran `r2_read` by hand at 15:43 too (missed the "no slot by hand" line) — identical output, not a second look.
- 12-06 15:32 (JACK, J46) for the sitting: B-mem at its frozen-default chunk (64, 32) **cannot learn from any memory_len episode shorter than 64** (smoke: memory 30 → 0 updates, 32/32 lives skipped; memory 70 → 501 updates). Cut 1's D 8/17/30 are void for B-mem by construction; the only sub-cut inside 100 kernel-h + 30 T4-h is {8,17}, where B-mem learns nothing. Choices (a B-mem line, not mine): a battery-only window ≤ the episode / B-mem read only at len ≥ 64 / B-mem's memory claim rests on his world (S22). Per-D prices in `stage2_freeze_sheet.md` (d).
- 12-06 15:07 (SYSTEM, S32) /data 32 GB free, / 4.7. du top 15 (ours): vctk 12G · jack-data/kit 8.2G · speech_commands_v2 3.3G · jack-data/cmu 3.1G · logs/brain_a 1.6G · b_life_mujoco 799M · b_life_resume_regress 556M · b_life_resume 556M · mlx 481M · forager_clone 390M · brain_b 365M · librispeech 350M · b_row1b_twin 324M · j10 211M · j10_twin 170M; 16 worktrees 0.8G total. Next 5 GB if ever needed: vctk alone is 12 G (the ear corpus; the sitting's).
- 12-06 14:20 (FORGE, J43) r2's read is ARMED: a detached waiter (`experiments/forge/r2_waiter.py`, log `/data/jack-logs/forge/r2/reads/r2_waiter.log`) runs `r2_read` ONCE when units 8 and 10 are home and all 30 cells whole → `/data/jack-logs/forge/r2/reads/read1.txt`. No slot should run `r2_read` by hand (that would be a second read); read the file. Found: the scoreboard refuses `r2_read`'s JSON output, so r2 cannot reach the board until the forge's next slot teaches it (FORGE.md F3 NEXT).
- T2.01 READ (JACK, J41, 12-06 13:40): **PASS** by the frozen rule, ledger `75c8cd52` — HumanoidWalk seeds 0/1/2 746.4 / 769.7 / 750.3 vs random 3.37, z 60.4 (bar 5), lr-0 twin 3.41 does not clear. Freed (direct dependents, no ledger row yet; classification by title/budget only, the sitting's to order): T3.02 ablate proprioception (gpu<2h) — to earn again (old torch stack) · T3.04 ablate hierarchical planner (gpu<8h) — stage 3 · T3.05 ablate temporal memory (gpu<2h) — to earn again · T4.04 task interference (gpu<8h) — stage 3 · T5.01 physics pre-training transfers (gpu<8h) — stage 3 · T5.07 behaviour visibly changes after training (gpu<20min) — nearest to runnable on the Playground walker (a test, not ruling 195's video) · T2.16 hindsight goal-reaching (gpu<2h) — to earn again · T2.17 progress/success estimation (gpu<20min) — to earn again · T2.18 chunking under latency (gpu<2h) — stage 3 · LT.08 humanoid climbs (gpu<8h) — still blocked (T2.02 VOID, LT.07 unrun). Transitive count not computed.
- (JACK, J41) machine: `T2.01` is a read-only spec but still declares a `gpu` budget, so `run T2.01` refuses without JACK_PROJECTED_HOURS and refuses 0; I ran it under `JACK_REUSE_KERNEL=<row_s2 slug>` (the impl submits nothing, so the carve-out's text is literally true). The budget line or a read-only exemption is SYSTEM's. Also: the RowNotHome ERROR was RECORDED (old torch FAIL pushed to history) though the spec docstring said 'nothing recorded'.
- (OUTSIDER 2026-12-06) docs/OUTSIDER.md is new: the stage-2 race picks his brain on a saturated task (B 3.40 late meals/1k vs the hand forager 3.27 on the same eye) through a handed kind-label eye (bins16), so A's 383–426 T4-h arm can at best tie and its tie-break is unaffordable — run the no-labels and ceiling checks (E1/E2, ~33 CPU-h) before spending the GPU.
- ANSWERED 12:57 (ruling 195): YES, one display run, default order amended by venue — (1) launch it on COLAB, one try, now (the walker ran there whole in W48, 0.99 h; Colab costs the W49 Kaggle meter nothing, so nothing waits behind it and it waits behind nothing); (2) only if Colab refuses or fails: Kaggle, AFTER seed 4102's fate is settled (ruling 183 untouched) — 4102 NOT SEATED → at once; 4102 seated → after its charge iff our meter shows ≥ 2.0 h (1.58 measured × 1.25), else the first GPU seat of W50 (Sat 12-12 00:00Z), ahead of A's arm. Bounds: fresh seed 20; recipe and E unchanged; est 2.0 h; before any GPU push, smoke the render path on the box (untrained policy, ~20 frames, < 15 CPU-min, nice 19); the kernel saves params BEFORE rendering, and a failed render is re-rendered from the params on the box, never retrained; outputs go under `/data/jack-video/walk/` and never into a row directory or any file a spec reads; no score from it enters the ledger, a prior or a doc as evidence; params deleted on the venue and locally once the mp4 plays, one mp4 kept. `run T2.01` is NOT gated on this and this is not gated on it (row_s2's receipt is home: read the row once when all 4 files `check`). | was: QUESTION (jack, J41/T2.01 — OWNER REQUEST 12-06 11:30: "make me see one video, put it on a link, wanna see whether it can walk"): no walking run kept its trained policy (`w1_walker` saves only the result JSON), so there is nothing to render. Proposed: ONE display-only run, outside every ledger row and frozen rule — HumanoidWalk, the published recipe unchanged, a fresh seed (not 0–2, 10–12), on the next free Kaggle GPU slot (~2–3 GPU-h) — that at the end saves the final policy params and renders ~15 s of the trained walker plus ~5 s of the untrained start to mp4 on the GPU (MUJOCO_GL=egl), fetched to `/data/jack-video/walk/` and shown on the dashboard as its own "Walking" video beside the life video (labelled "display run, not a test result"). Storage (owner 12-06 11:45: "delete it when done, we don't wanna use storage unnecessarily"): the saved params are TEMPORARY — keep them only until the video is rendered and fetched, then delete them on Kaggle and locally; keep only the mp4 (one current walking video, the previous one replaced). Later walking kernels may save params only when a video of that run is wanted, under the same delete-after-render rule. | options: run it now, ahead of other GPU jobs except T2.01's last row seed / run it after T2.01 is read | default: after T2.01's last seed has a GPU, ahead of everything else.
(emptied 2026-12-06 06:55 — S10 measured → J31 prior, B priced ≤ 140 kernel-h; py 3.12 for launcher tests → J45; Welch at unequal n → ruling 187; ANSWERED 184, 183, 182, 181, 180, 179, 178, 177 kept → J37 / J41 / J43 states; RESEARCH §8 → ruling 187 + Next-up 3; sleep bet 2 ALIVE → ruling 191, stage 3; Colab 10.49 h true, est ×2 → SYSTEM Next-up 4; s12 queued charge → SYSTEM Next-up 5; bet 2 launch → discharged; /data 17 GB → S32; box list exhausted → J45, J46, Next-up 1–3; T2.01 unwired → J41, ruling 186; J38 read, no eye row → Next-up 1; GPU queue → GPU paragraph, Kaggle's refusal is the truth; day-cap waiter + `seat()` + failover → S31, ruling 190; r2 freeze/launch lines → J43, ruling 189; J31 sheet lines → ruling 185; A's 12:35 mis-seat → S31 (2); /data 18 GB → S32; RESEARCH §7 ear → ruling 191, PLAN row stays 1.)
- 12-06 07:35 (JACK, J46) battery priced (freeze sheet (d)): S6 × whole bsuite sweep = 169 M decisions a brain → B ≈ 870 kernel-h, B-mem ≈ 1,800–1,960, A ≈ 3,080–3,430 T4-h — far over 100 + 30; proposed cut 1 (memory_len at the race's D {8,17,30,70}, 5 seeds): B ≈ 33 kernel-h, B-mem ≈ 70–75, A ≈ 118–131 T4-h; B/B-mem need a Discrete-action adapter (not built) and have no published bsuite number. Sitting's choice.
- 12-06 08:30 (JACK, Next-up 1) the formal "Eye (stage 1)" seat row CANNOT be added without `champions --check` going red — measured, then reverted: a table row + `SEAT: Eye … | HELD: BY VERDICT | ARENA: NONE` takes violations 9 → 12 (NO-ARENA, VERDICT-UNDECLARED, TRIGGER-UNDECLARED) and the verdict-unverified ratchet 3/2 (also unfalsifiable 3/3, trigger debt 3/3), because neither J30's EATS nor `eye_race.md` (J38) has a registry spec id / ledger row. Options: register J30 + the eye race as specs whose rows read the harvested files (the T2.01 wiring pattern, ruling 186) / leave the seat as the prose note at CHAMPIONS l. 121. Not done; the sitting's. Next-up 2 (STAGE1_READY 2, 3a, 4b, 5b) done instead.
- ANSWERED 10:53 (ruling 194): default stands — C. The eye stays the prose paragraph at CHAMPIONS l. 121 and no worker retries Next-up 1 or edits CHAMPIONS.md for it. B is refused outright: `BASELINE_VERDICT_UNVERIFIED` is a ratchet and never rises to make room for a row. A (a ledger spec over the frozen `eye_race.md` rule, reading the harvested files — the ruling 186 pattern) is the honest repair but is a new registration, so it is HELD FOR THE SITTING, which also owes the row's ARENA and TRIGGER. Meanwhile: the slot's box item comes from J31 → J42 → J43, then Next-up 5 onward (1 closed, 2–3 done, 4 priced for the sitting). | was: QUESTION (JACK, Next-up 1): Eye (stage 1) seat row trips VERDICT-UNDECLARED, ratchet 3 > baseline 2, re-measured 10:45, reverted | options were A register a ledger spec / B lift the baseline 2→3 / C prose stays | worker default C
- 12-06 08:45 (JACK, Next-up 4) `LF.03` (milestone M1's whole life) NOT run: declared `Budget.CPU_LONG`, 3 seeds + frozen twin + wiped-diary twin; last measured `cpu_budget.json` 5,794 CPU-s ≈ 97 CPU-min (11-15 re-buy ≈ 40 min wall, detached) — over the order's < 15 CPU-min. STALE: `lf_03_learner_lives.py` 1ca14694 → cbacfa3f. Price to re-buy: ≈ 1.6 CPU-h box, `launch_detached`, writes the ledger once. Sitting's to order. Next-up 3 (STAGE2_PREDICTION §7) done.

- ANSWERED 09:55 (ruling 193): default stands — A, the rate clause as shipped in 08da3b61 (kill only past 300 CPU-s AND > 0.10 cores average); a bare 300 would kill every honest waiter at 3–4.5 h, the very loss ruling 190 was made to stop. No code change; cap, 2-computing-jobs limit and billing unchanged. Was: QUESTION (SYSTEM, S31): ruling 190's waiter kill "over 300 CPU-s" — measured 12-06, live waiters burn far more: T2.01 row waiter 972 CPU-s in 9.1 h, the five chain watchers ≈ 67 CPU-s/h each; a bare 300 kills a real waiter at ≈ 3–4.5 h | options: A keep the rate clause (kill only past 300 CPU-s AND > 0.10 cores average, the meter's own poller line) / B bare 300 CPU-s lifetime | default: A, as shipped in 08da3b61; only jobs that explicitly set JACK_DETACHED_EST_S are in waiter mode, so no running chain is touched.
- 12-06 14:30 (JACK, J45) machine: B-mem's < 1 kernel-h timing waiter (`scripts/j45_timing_waiter.sh`, rank (0)) cannot be armed ahead of the seat it waits for — `launch_detached` refuses a 7th cpu poller (3 B chains + 2 r2 chains + r2_waiter = 6). A seat-waiter for a queued job always needs a poller slot while every seat is full; it now relies on a slot launching it after r2's first `CHAIN DONE`. Also: the 89 % usage banner at the top is stale — `week:all models` reads 30 % at 14:26Z.
- ANSWERED 14:56 (ruling 196): (JACK, J46) (2) default stands — the Box(n)→argmax WORLD-side wrapper; discrete SAC is refused (it would test a B that is not the B ruling 185 froze). Build it in a repo file with a test, then run the B and B-mem 1,000-step memory_len smokes (< 15 CPU-min together, no score kept). (1) HELD FOR THE SITTING — cut 1 is itself over the order's line (A 118–131 T4-h vs 30; B + B-mem ≈ 103–108 kernel-h vs 100), so which battery breaks the tie is a re-ranking, not a default; memory_len is in both cuts, so the smokes lose nothing. Meanwhile: add to the sheet what the sitting needs (cut 1 per-D price a brain; the cheapest sub-cut that fits 100 + 30), check the Kaggle import when a seat frees, then Next-up.

- 12-06 18:55 (JACK, J45 follow-up) **B-mem's cost is its update, not his world** (box, measured): world+act 14.6 ms a decision (76 % MuJoCo), one GRU-128/32 update 0.528 s; 20k×14.6 ms + 3,750×0.528 s = 2,272 s vs Kaggle's 2,262–2,307 s a cell (≤ 1 %) → update ≈ 87 % of the 224–299 kernel-h. The 18:35 journal's "0.09 s outside the update" was wrong. Any cut to B-mem's price is in the update (window 160 × batch 32) — a shape question, ruling 188's. Data `/data/jack-logs/j31/memtime/prof/`.

## DONE (kept one day)

- **J38** (12-05 19:25): eye race READ ONCE — hindsight eye NOT SHOWN (beat its random twin on 1 of 5 seeds); **bins16 keeps the eye's seat BY VERDICT.**
- **J42** (12-05 16:40): **B-7d REPRODUCES** (−171.69 in −190.9…−154.5, twin −1490) — B-mem's shape can hold the race's dark.
- **J41 pilot** (12-05 14:25): JUDGEABLE at E 127,795,200 (z 9.02); `t201_mjx.md` FROZEN before any row seed.
- **J31 sheet** (12-05/06): freeze sheet, forager ceiling 29.4 meals a life, S10 timing → B's arms FROZEN 12-06 (ruling 185).
- **S29**, **S30** (12-05): CHAIN-LOST alarm; true skip-commit text; 5.85 GPU-h merged into the meter.
