# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-03 06:50 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 152–160 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-03 06:50; 148–151 under
12-02/12-03 "answers between sittings".

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. We are in **stage 1: the
instrument.** `docs/research/PUBLISHED_PRIORS.md` is the reference — read
your order's section (only that section) at the start of every slot.
**Where stage 1 stands (12-03 morning).** Yesterday's reads: B + resets
still eats at 1M decisions, 20 of 20 (J32, DONE); the race's dark-eye
memory floor STANDS (J34, DONE); the body's GPU cell runs (J33, DONE);
brain A at the published size MISSED ABOVE its band, final (J14, closed,
ruling 154). In flight on Kaggle CPU, 4 of 5 sessions: round 1-L tranche 2
(C3/C4, UNREAD by ruling 148) and check #2's lr-0 row (r1M E1/E2). **The
lane then sat nine slots with nothing to build. That ends today:** J36
(GPU, frozen at this sitting — launch it in your first slot), J37, J39
and J38 are all advanceable NOW, and J40 is box work that never waits.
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
**Usage.** The shared weekly meter reads 25% all models (resets Wed 12-09
12:00 UTC). Every multi-segment job stays a SELF-ADVANCING CHAIN (ruling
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
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0)
any kernel < 1 h; (1) the chains in flight (J18 tranche 2, J35 r1M); (2) J39's B-7c
cells; (3) J38 once frozen. Launch from a clean worktree ff'd to a PUSHED commit (its
own worktree per job, `JACK_REPO=`, `JACK_WATCHER=cpu`); copy its receipts
into main's `gpu_submissions.jsonl` on harvest; do not remove a worktree
while a watcher lives. Every JACK slot's first act: `kernels status` on
each running slug — harvest what is home, refill what is free.
**GPU (rulings 96, 124).** The Kaggle account is shared: OUR meter counts
only our jobs, and **Kaggle's refusal is the truth**. W48 (30 h) ends
**Sat 12-05 00:00 UTC**; our receipts say 19.82 h used, so ≈ 10.2 h is
spare and expires then — J36 spends ≈ 6.1 h of it FIRST, J37 the rest. A
refusal ends the week's GPU plan; nothing retries in a loop. Colab: one
try per job, no loop. No first launch of a GPU job or of a NEW learner
shape on a CPU kernel without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19. The box is shared (never touch
other projects). `pgrep -af` the same command line before launching.
**Disks:** `/` 4.8 GB free (workers refuse under 3 — nothing new on `/`); `/data` 18 GB free. Scratch,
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

*Order of work: **J36** (launch the walker row on the GPU hours that expire
Sat) → **J18** / **J35** (harvest and read when their chains are home) →
**J37** (brain A's new reproduce row: draft, freeze, launch) → **J39**
(the 5th CPU session, now) → **J38** (the eye race's draft) → **J40** (box
work, whenever everything above waits) → Next-up. A slot waiting on a
kernel advances the next order.*

### J36 — DONE — Row W-1: the body's known-answer row — FROZEN at this sitting, launch it NOW
part: Body and movement · stage: 1 (side job, PLAN stage 3 "walking does not wait for the brain") · step: 3 (reproduce) · prior: §29, §30; `prereg/w1_walkerwalk.md` FROZEN 12-03 (ruling 152); rulings 126, 133
prior: published — Playground WalkerWalk Brax PPO 968.5 (5 seeds, finals 965.9–972.3), SLM-Lab's different PPO 945.3; untrained first eval 29.1–33.1. Authors: 60M nominal (88,473,600 true) steps, 2,048 envs, A100. Ours: same config unchanged, Kaggle 2 × T4 at 25,531 steps/s (J33), ≈ 73 T4-min a session. Reproduced a published number: not yet — this row is that. Learnable: two independent programs hit it.
**Frozen (ruling 152, not the worker's to move):** seeds 0, 1, 2;
REPRODUCES iff every seed ≥ 900; never-trains twin (seed 0, lr 0) must end
< 300 else VOID; one extension (exactly one seed < 900 → seeds 3, 4, read
on five); HumanoidStand seed 0 beside, deciding nothing; a lost seed = NOT
JUDGED, never re-bought.
**Do.** From a clean worktree at a PUSHED commit: `python -m
experiments.body.w1_walker kernel --seed {0,1,2}`, twin `--seed 0 --lr 0`,
beside `--env HumanoidStand --seed 0` — five sessions, ≈ 6.1 T4-h, as many
at once as Kaggle seats. Receipts by name into main. When home: `… check
--seed N` each, then the row into `KNOWN_ANSWERS.md` and §29 "ours", ONCE.
branches: REPRODUCES → the MJX + PPO path is trusted; INBOX one line; `T2.01` gets its re-registration drafted on this path (text, Next-up 1). · MISSES with twin < 300 → a build fault to find: diff the printed config and versions against 0.2.0's file, write what differs; no re-run without a sitting. · VOID → say which print tripped it; fix; INBOX. · extension triggered → seeds 3, 4 on W49 (from Sat 00:00). · Kaggle refuses → written; W48 is closed; the unlaunched sessions go Sat 00:05 on W49.
serves: M4 (body), M2 (`T2.01`, the oldest blocker, 43 d, frees 25) · standing objective 3 · philosophy 3, 4, 6.
**done when:** the row is read once, or every session is launched/refused with slugs in a state line.
state: DIRECTOR 12-03 06:50 (ruling 152): frozen as drafted with opens 1–3 as answered 01:30; kernel built `7725699c`. `T2.01` itself stays parked: PLAN allows no locomotion attempt before this row.
state: DIRECTOR 12-03 07:53 (ruling 162): seed 2 is judged ONLY on a Kaggle session — seat it at the next free seat, before HumanoidStand (add it to the waiter; capacity refusals are not losses). Colab's s2 is beside, off-venue, deciding nothing, never substituted; its number goes in the row's "beside" line with the device count. No frozen term moved.
state: 12-03 14:50 (JACK) **ROW READ ONCE: REPRODUCES** — Kaggle s0/s1/s2 972.3 / 971.9 / 970.6 (all ≥ 900), twin 30.0 (< 300), IMPL JAX + CONFIG_DIFF [] + `check` void [] on all; written to `KNOWN_ANSWERS.md` Row W-1 and §29 "ours". s2 (`jack-ladder-1796293709`) was COMPLETE but its watcher died on a Kaggle 429 at 14:25 — pulled by hand into `w1/harvest_s2k_1796293709/`.
state: 12-03 15:25 (JACK) Next-up 1 DRAFTED `docs/research/prereg/t201_mjx.md` (text, not frozen): claim/5σ/all-seeds/untrained-twin unchanged, trainer → Brax PPO on the W-1 path. Found: old T2.01 ran on gym `Humanoid-v5` (`TrainingPipeline.py:920`), never his body; and Playground HumanoidWalk PPO's published spread (100–720) makes 5σ > the 1,000 ceiling — unpassable by the record. 5 OPEN lines for the sitting.
state: 12-03 17:08 (JACK) HumanoidStand (beside) COMPLETE on Kaggle, pulled by hand → `w1/harvest_hum_1796296717/`, copied to `w1_HumanoidStand_s0.json`; `check` void []: **531.3** at 88.47M (under 100 until ~65M, then 202.5 → 531.3, still rising) — §30's "< 100" prediction refuted, written into the row's beside line and §29 ours. Receipts still NOT merged (S24). Row's done-when met: **DONE** `f2ab383e`.

### J18 — Forge round 1-L: tranche 2 is in flight — build the late reader now, read BOTH primaries once when home
part: Learning to eat + The science lab · stage: 1 · step: 4 · prior: §19–§22; `docs/FORGE.md`; `prereg/r1L_late.md`; rulings 122, 130, 142, 148, 149, 153
prior: Record: resets + LN critic best-supported (Nauman 2024); nobody has published a small agent still improving at the end of a long life (§20). Ours, SEEN: look 1 NEEDS_LOOK_2 (p 0.8376; both arms cross before K1's first reset); late rate K1 0.906 / K2 0.827 / baseline 0.000 / twin 0.007.
**Ruled (153) — the second primary, frozen by the sitting before any
tranche-2 byte is read:** `r1L_late.md` Test **A** (Boschloo exact on
keepers, a run keeps eating iff `late_rate ≥ 0.5`), **α 0.025**, two-sided,
K1 higher; judged on seeds 1431–1440 ONLY; one look, no extension; read in
the SAME command as the frozen look 2 so neither is chosen on the other.
**Do.** (1) Stamp `r1L_late.md` FROZEN (ruling 153; opens 1–3 = the
forge's defaults; no other term moves), commit. (2) Build the reader
`r1L_late_read` on synthetic lives only: it refuses any seed outside
1431–1440, any unfrozen prereg, any missing run; it calls the locked
`boschloo_p` and `metric.sustained_rate` and adds no judge code; planted
cases each way (6/1 passes, 7/2 does not; a tranche-1 file is refused).
(3) When all 20 runs are home: `r1L_read --tranches 2` and the late reader
ONCE, one command line; verdicts into `FORGE.md`, `KNOWN_ANSWERS.md`.
branches: either primary says K1 differs → B's keep is **K1 BY VERDICT** (the frozen keep rule on tranche 1's late means gives K1 over K2: 0.906 vs 0.827, inside K1's seed range). · neither → NOT SHOWN, written as a row; B's stage-2 setting stays K1 BY RECORD + J30 + J32. · EITHER WAY write "B's keep: K1" and its basis into `stage2_a_vs_b.md`'s OPEN line and close the round. · a run missing → one relaunch from its last whole carry; still missing = lost, counted against its arm.
serves: M3, M7 ("he keeps learning") · philosophy 1, 3, 4.
**done when:** both verdicts are in `FORGE.md` and the keep line is in `stage2_a_vs_b.md`.
state: 12-02 13:25 (JACK) LOOK 1 READ ONCE: NEEDS_LOOK_2, p1 0.8376; books whole. S20 closed with it.
state: 12-04 05:50 (JACK) Home: g2-0, g2-1, g2-3, unopened. g2-4 seg 2 `jack-cpu-1796358070` (watcher 2530035) and g2-2 seg 1 `-1796344518` (fresh.py 2554732) still out, both watchers alive (12.9 h / 12.2 h etime). Then the one read below.
state: 12-03 13:30 (JACK) steps 1–2 DONE: `r1L_late.md` FROZEN `09ce3928` (ruling 153 terms only); reader `experiments/forge/r1L_late_read.py` + own judge lock `4a5f8c6f` (`forge/locks/r1L_late/`). Tests 8/8 on synthetic lives (10/0, 6/1 p .0228 pass; 7/2 p .0414, null, K1-lower not; crash = 0 counted); 5 mutants caught. Tranche 2: `L_g2-0` home (UNOPENED); C3 seg `jack-cpu-1796299420`, C4 `-1796295188` RUNNING.
state: next: when all 20 runs are home run ONLY `python -m experiments.forge.r1L_late_read` ONCE — it prints the frozen look 2 (`r1L_read.read` tranches **1,2**, unchanged) AND Test A from one command. Do NOT also run `r1L_read --tranches 2`: tranche 2 alone is a look-1-shaped read, not look 2 (step (3)'s text slips here). Output → `reads.jsonl` by script, verdicts → `FORGE.md`, `KNOWN_ANSWERS.md`, keep line → `stage2_a_vs_b.md`.
state: 12-03 16:45 (JACK) ORPHANS MAPPED (INBOX 15:40 said seg1 — wrong for r1L): `jack-cpu-1796299420` = **g2-1 SEG 0** (claim C3, pushed at main HEAD `5a28e396`), `-1796305615` = **g2-4 SEG 0** (claim C4, HEAD `43801262`); both RUNNING 16:35, 7.5 h wall → home ~19:30 / ~21:15. g2-2 never ran (`-1796307924` refused at cap). Reattach = `/data/jack-logs/forge/reattach/reattach.py` (JACK_REUSE_KERNEL, zero quota, code-sha checked, files the seg through `r1_run.kernel`, carries on fresh). Must run from worktrees `/data/wt/jack-r1L-ra1` (@5a28e396) / `-ra4` (@43801262) — from main the sha check REFUSED (correctly). 16:41 refused by load guard; **RELAUNCHED 16:42, 4 watchers ALIVE** — r1L ones printed "reattach unverifiable: no receipt in the worktree journal" (worktree = submitting HEAD, so code identical by construction; disclosed). Exact cmds in `/data/jack-logs/forge/reattach/r1L_g2-{1,4}.log` LAUNCH lines — re-run with `JACK_REPO=<wt> JACK_WATCHER=cpu scripts/launch_detached.sh`.

### J35 — DONE — Harness check #2 (the judge tells a never-learning copy from a learner): read it when r1M is home
part: The science lab · stage: 1 (ready-list: "the harness's thirteen checks passed") · step: 4 · prior: §8; `HARNESS_CHECKS.md`; rulings 146, 150, 151
prior: published — a judge must detect a learning-rate-0 copy at its planned power (§8). Ours: 12 of 13 checks PASS; #2 priced, its runs in flight.
**Do.** Harvest E1/E2's segments as they land. All 8 home →
`python -m experiments.forge.check2_read --r1m-freeze d78ac7e7` ONCE; PASS
iff A_DIFFERS; row into `HARNESS_CHECKS.md` and `STAGE1_READY.md`.
branches: PASS → 13 of 13; the ready-list line is met; INBOX one line. · anything else → #2 FAILED as read, INBOX first line; nobody edits `check2_read`, r1M or r1L. · dead kernel → one relaunch from its last whole carry; a missing run is lost, no substitute seed.
serves: PLAN stage 1 · philosophy 4, 5.
**done when:** row #2 is written.
state: 12-03 04:36 (JACK) r1M FROZEN `d78ac7e7` + LAUNCHED: E1 s1423–26 `jack-cpu-1796272498`, E2 s1427–30 `jack-cpu-1796272533`; logs `/data/jack-logs/forge/r1M/chains/chain_E{1,2}.log`, raw → `/data/jack-logs/forge/r1M/raw`.
state: **DONE `0875f2d1`** (12-03 22:23 JACK) E2 (g1-1) HOME 22:19 (`REATTACH DONE r1M/g1-1`; s1427–30 257/257/253/272 lives). `check2_read --r1m-freeze d78ac7e7` ONCE: **A_DIFFERS at look 1, p1 0.0015 → #2 PASS** (crossed K1 10/10 vs lr-0 0/10; n 10/10; not-ok none). Rows written: HARNESS_CHECKS #2, STAGE1_READY 5a → YES 13 of 13. Output `/data/jack-logs/forge/r1M/check2_read.out`.

### J37 — Brain A's reproduce row at its authors' CURRENT preset, read at 200K (A2-off)
part: His brain (A) · stage: 1 (ready-list: "brain A reproduced") · step: 3 · prior: §2, §33; `prereg/a2_official.md` (DRAFT-BLOCKED → re-draft); rulings 139, 145, 154
prior: published — Nature 2025 Ext. Data Tab. 2 ran DMC proprio at today's preset (ratio 1024, action repeat 1, 5 seeds); supplement Fig. 5 vector-read cartpole_swingup **811.4 ± 29.4 @200K** (645.4 ± 56.1 @120K). Authors' settings beside ours: 16 envs vs our 4; reader must use a 40K bin. Ours: ≈ 2.1 T4-h a seed (inferred from 25.9 steps/s). A reproduced: A1, A3 PASS; A2 MISS under; A2-v1S-enc MISS ABOVE (583.3 / 837.7), final. Learnable: 5 of 5 published seeds reach ~811.
**Ruled (154).** Ruling 145's premise was wrong (§33): there IS a band
free compute reaches. Terms fixed here: cartpole_swingup, official preset
unchanged except the listed differences; seeds **30, 31, 32**; twin lr 0 on
30; **REPRODUCES iff the 3-seed mean @200K (40K bin) lies in
752.6–870.2** (rows.py's ±2 convention); twin below the band else VOID;
**no extension**; the 120K point printed beside, deciding nothing.
**Do.** (1) Re-draft `a2_official.md` from these lines + §33 with the
"ours beside theirs" table; build/extend the scorer with a planted case
each way; freeze under ruling 135 (INBOX intent, 3 h). (2) Launch: after
J36's five sessions are seated, as many seeds as W48's spare still takes
before Sat 00:00 (ask Kaggle; its refusal is the truth), the rest on W49
from Sat 00:05. (3) Score ONCE into `KNOWN_ANSWERS.md`.
branches: in band → gate 2 of `stage2_a_vs_b.md` reads met; next slot runs A's 45-min timing cell in his world (the old J33 (1) text, `git show 2c5ed033:docs/ORDERS.md`). · miss → a miss, written; A stays "not cleared"; INBOX first line with the direction; no re-run. · a seed costs > 3 T4-h in its first hour's rate → stop it, write the rate, INBOX.
serves: M3 · PLAN "each brain reproduces published numbers" · standing objective 3 · philosophy 3, 4.
**done when:** the row is scored, or frozen with its sessions launched and slugs in a state line.
state: DIRECTOR 12-03 06:50: J14 is closed — MISS ABOVE at 3 seeds stands as read (ruling 154); TD-MPC2's 676.7 @100K is noted beside the row and moves nothing.
state: DIRECTOR 12-03 20:56 (ruling 163): **A — re-run 30, 31, 32 ONCE each on `df0fd941`, nothing else changed.** All three files read `rate.policy_step 0`, cut at 3,600 s, 84 episodes: the instrument's kill, not the rule's stop, and no episode in (160K, 200K] exists, so nothing judged was read. FIRST copy the three cut files to `a2off/cut_b0b6ccae/` (kept, printed beside, decide nothing, never scored); then re-seat via the waiter from `/data/wt/jack-a2off`, twin30 with them; what W48 will not seat goes Sat 00:05 on W49. A re-run that is cut by the fixed rule at a true rate > 3 T4-h, or crashes, is LOST → NOT JUDGED, no third run. All 4 home → `a2_off score` ONCE.
state: 12-03 07:45–22:50 (JACK) prereg FROZEN `530e8aa3`; first-hour stop rule built `b0b6ccae`, its buffered-log misfire fixed `df0fd941` (unflushed-child test); first-run s30–32 CUT → `a2off/cut_b0b6ccae/` (never scored); twin30 home whole on df0fd941 (lr 0, 240 s); scorer `run_lost` → cut/rc≠0/unit/no-episodes = NOT JUDGED (7/7).
state: 12-04 00:10 (JACK) RE-RUNS HOME, NOT SCORED: s30 `jack-ladder-1796333038` / s31 `-1796333218` both whole by `run_lost` (rc 0, uncut, 200 episodes to 200,000; wall 7,760 / 7,600 s; 1-h rate 84K / 88K steps). s32 was refused by W48's quota guard 23:42 (2.3 h left < 2.5 h est) → order branch W49.
state: next: W49 waiter ARMED `/data/jack-logs/brain_a/a2off_wait/a2off_w49.sh` (pid 3156066, log `w49.log`, per-try `w49_s32.log`) sleeps to Sat 12-05 00:05Z, then seats s32 ONCE from `/data/wt/jack-a2off` @7a56957c (same cmd as the re-run; retries only on the 2-GPU cap). s32 home (~02:30 Sat if seated at once) → `python -m experiments.brain_a.a2_off score` ONCE. Waiter dead/refused → read its log, re-arm the same script.

### J39 — DONE — Row B-7c: the memory control with chunked replay must reproduce Ni's row again (the 5th CPU session, now)
part: His brain (B, memory arm) · stage: 1 (ready-list: "a control that has a memory arm") · step: 3 · prior: §6, §9; `KNOWN_ANSWERS.md` Row B-7 (FROZEN 11-27, ruling 136); rulings 144, 157
prior: published — Ni 2022 recurrent SAC on velocity-only Pendulum, band −190.9…−154.5; R2D2 stored state + burn-in is the published way to train memory from a replay of long lives (§6). Ours: B-mem whole-window REPRODUCES (−172.63, 4 seeds; memoryless twin −1490). The chunked option is built and bit-equal at default (`test_brain_b_mem_chunk` 5/5); it has not reproduced anything.
**Why.** B-mem cannot enter a 1M-decision life with whole-window replay;
the race's memory control must be the chunked one, and a changed learner
re-earns its known-answer row (PLAN step 3).
**Ruled (157):** B-7's rule, band, seeds and twin UNCHANGED; the one
difference is `--chunk 64,32`, written in the "ours beside theirs" table;
no extension; a miss is a miss.
**Do.** (1) `b7mem_launch` passes `--chunk`; planted test that the kernel's
composed config carries it. (2) Addendum "B-7c" under Row B-7 (text),
freeze under ruling 135. (3) Launch 4 seeds + twin (≈ 5 kernels × 5 h):
ONE now in the empty session, the rest as C3/C4/E1/E2 free theirs. Score
ONCE with B-7's scorer.
branches: REPRODUCES → chunked B-mem is the race's memory control; write it into `stage2_a_vs_b.md`. · MISS → written; whole-window B-mem stays the only reproduced arm; INBOX first line with the gap and burn-in used; no second chunk setting without a sitting. · twin lands in band → VOID.
serves: M3, M6 (memory) · philosophy 3, 4.
**done when:** B-7c is scored, or frozen with chains running and slugs in a state line.
state: 12-03 07:50 (JACK) (1) DONE `deeda8c0`: `b7mem_launch --chunk 64,32` → the run's argv; own files `b7c_s*` under `/data/jack-logs/j39/b7c`; refuses unless the B-7c FREEZE mark is in the pinned row; only (64,32). Tests 9/9, a mutant dropping the chunk caught by 2; chunk tests 5/5.
state: (2) addendum B-7c DRAFTED under Row B-7 in `KNOWN_ANSWERS.md` (terms = B-7 unchanged + chunk; ours-beside-theirs); freeze intent in INBOX (freezable ≥ 10:50). OPEN 1 DONE: `b7_read --chunked` reads `b7c_s*` with the same judgement, refuses an unfrozen B-7c or a file without chunk [64,32]; tests 10/10, 2 mutants caught (jack-std). OPEN 2: twin re-use (brain_b.py unchanged since `4caae6c3`).
state: 12-03 12:24 (JACK) B-7c FROZEN `bdc728a5`. s0 HOME 12:22, s1 HOME 13:53 (51,000 steps COMPLETE each, NOT read). Chain s1–3 `chain_s123.log` DIED 14:25 on a Kaggle 429 (status poll) while s2 ran; s3's push then hit the 5-CPU cap.
state: 12-03 15:39 (JACK) s2 `jack-cpu-1796305989` COMPLETE on Kaggle → pulled by hand (`b7c/hand_s2_1796305989/`) and filed through `b7mem_launch.kernel` itself (fake submit_fn returning the downloaded files): `b7c_s2.json`, 51,000 COMPLETE, NOT read. No gpu receipt row for s2 (duration unknown; S24).
state: **DONE `f2ab383e`** (12-03 17:15 JACK) s3 home 16:56 (51,000 COMPLETE). `b7_read --chunked` ONCE: **REPRODUCES** — arm −175.32 in −190.9…−154.5 (s0 −174.47 · s1 −172.23 · s2 −196.38 · s3 −158.21; mean judged, s2 alone below band, written); twin −1490.23 re-used (brain_b.py no diff since `4caae6c3`). Written: KNOWN_ANSWERS B-7c READ, `stage2_a_vs_b.md` B-mem row (chunked = race's memory control), STAGE1_READY 3a. Output `/data/jack-logs/j39/b7c/b7c_read.json`.

### J38 — The eye's seat: bins16 against the lab's hindsight eye — write the race's rule (text today, no seed)
part: Eye + Learning to eat · stage: 1 (ready-list: "the eye researched and designed") · step: 4 · prior: §26, §28; `LAB.md` 12-02 (`kind_ruler.py`, rule `6e9b2155`); rulings 102, 134, 140, 159
prior: published — a sense built from outcome ("what was at my mouth when I ate") is how chicks and rats label food, delay 10–75 min tolerated (§26); no published agent number for it at our size. Ours: bins16 holds the seat BY VERDICT (J30: 27.41 vs 3.34 / 2.36); the ruler T5-relocated CAN FAIL (told median 630, 7/8; yoked, no-unlearning twin and babble censored 8/8). NOT shown: that any learner learns T5-relocated at all.
**Do (text + box < 15 CPU-min).** Draft `prereg/eye_race.md`: arms bins16
(holder) vs hindsight eye, both B + K1 on `paint="kind"`, same seeds,
fresh worlds; twins = no-unlearning + random-lit-kind; ONE primary read by
eating on T5-relocated (ruling 102); n from §8's formula on J30's spread;
what result means "ruler broken" vs "no difference"; the learnability line
— state what budget the record and J30 predict a plain bins16 learner
needs here, and make the holder arm itself the learnability cell (if the
holder does not learn it, the row is NOT JUDGED, not a win for either).
Price it in kernel-hours. Do NOT freeze: tomorrow's sitting freezes or
returns it.
branches: the draft needs a number nobody has → name it as an OPEN line; do not invent it. · it prices above 60 kernel-h → also draft the half-size row and say what gap it can still see.
serves: M3 (every seat by verdict) · philosophy 3, 4.
**done when:** the draft is committed with its OPEN lines and price; INBOX one line.
state: 12-03 09:26 (JACK) DRAFTED `6455ae91` `prereg/eye_race.md`, not frozen: H-bins16 vs C-hind (bins16 + 16 bins of the table-named kind + 1 bit), twins T-randlit (gate) / T-noext (beside), F-blind floor; worlds 3201–3220; primary late meals per 1k decisions (≥ 250k) on a RELOCATED world, permutation α 0.05; ruler-broken and learnability read first → NOT JUDGED. n 20/arm; full 55 cells ≈ 110–121 kernel-h, half 35 ≈ 70–77.
state: found: the lab's relocation starves the body (e=1e-4) — for a learner under terminal_obs=dying every meal would be a death; a non-lethal `jack_env` relocate option is owed (build list 1–4 in the file). 6 OPEN lines for the sitting (additive vs replace; 1M; T5 vs late rate; noext's role; spread; min gap). next: the sitting freezes or returns it.
state: 12-03 18:40–20:45 (JACK) ALL BUILT: `relocate_after_meal` `1ad7f81e`, `hindsight=live|noext|randlit` `74303a9e`, `PILOT_ER_ARMS` `d703c828`, reader `eye_race_read.py` 13/13 (`5fae14ed`+), `j24_launch --variant race` (55 cells → 19 units, refuses the draft) + `export`; timing pilot (3299, 20k) +2 % CPU. OPEN 7 added (relocations vs living meal decisions); line 3's "< 2× F" can never fire (finding for the sitting).
state: 12-04 05:30 (JACK) OPEN 5/OPEN 2 PROBE DRAFTED, not frozen: `prereg/eye_spread_probe.md` — race's holder H-bins16 on 3291–3295 + F-blind 3291 (no race seed, no peek), 500k, 2 Kaggle CPU units ≈ 12–14 kernel-h; prints holder CV with its 90 % interval, §8's n, and the race's line-3 learnability read; outcomes pre-written (≤ 3/5 learn → 1M or return the race). `j24_launch --variant spread` + test (refuses the draft; seed-peek mutant caught); test_j24_launch ALL PASS.
state: 12-04 06:10 (JACK) **PROBE FROZEN `95a440cb` (ruling 164, no term moved) + LAUNCHED** from `/data/wt/jack-ersp` @95a440cb: unit 1 (H 3291–3293) `jack-cpu-1796364522`, unit 2 (H 3294/3295 + F 3291) `jack-cpu-1796364538`, both RUNNING 06:10; chains `/data/jack-logs/j38/spread/chains/chain_ersp{1,2}.log` (pids 3373262/3373360). Kaggle CPU now 4/5.
state: next: harvest as each comes home (≈ 7 h wall a unit, ~13:00; a cut unit continues by its chain's segments, one relaunch a unit). Each unit home → `j24_launch --variant spread export`; all 6 cells home → `python -m experiments.eye_spread_read` ONCE (built 06:25, 9/9 synthetic, 3 mutants caught; writes `spread_read.json`, refuses a 2nd read), INBOX first line; F = 0 → say "2 × F" vacuous and give the holder's absolute per-seed rates. No box smoke on 3291–3295; no race launch before the read.

### J40 — Taste in the world he lives in: the venue only (box work for every slot that would otherwise wait)
part: Other senses, all together · stage: 3 part, step 2 (combine) — ranked LAST: it runs only when J36–J38 all wait · prior: §32; rulings 76, 156
prior: published — when poison looks like food, taste is the only signal, and no learned credit method bridges 150 decisions in under ~1e7 steps (§32); the fast path is an associator at ingestion (ours: TA.02). `jack_env` has no taste and no toxic food, so `TA.03` cannot run where he lives.
**Do (box, no kernel, no prereg freeze).** Option(s) in `jack_env.py`,
default `None` = today's stream byte for byte (planted test on r1L's lock
inputs, as `eye_blackout` did): a toxic twin of food that looks like food
on `paint="kind"`, and a 5-d taste vector delivered on ingestion. Planted
tests: taste arrives only on ingestion; the toxic twin costs what §32 E1
says; a mutant with taste always-on is caught. Docstring "ours beside
theirs". Then draft (text) §32 E1 — taste ablated vs placebo — as a stage-3
row; no run.
branches: the default stream differs in any byte → fix before commit; never push a changed default. · world files would need editing outside `jack_env.py` options → stop, INBOX what and why.
serves: M5/M2 ("every human sense", a world that can kill him) · philosophy 1, 5.
**done when:** the option and its tests are in; the E1 draft exists.
state: **DONE `49d21f98`** (12-03 10:19 JACK). Part 1 `c3063a0d` (taste channel). Part 2: `toxic=("obj1", dose)` — obj1 keeps geom/kind paint/meal energy; each meal costs `plants.illness_total(dose)` integrity from +30 s over 20 s, before the death check (can kill); death clears owed; toxic meal tastes of TOXIC. `test_jack_env_toxic` PASS: default == golden 2/2; dose .15: first loss decision 151, total .2017; dose 1.0 → integrity death @239; mutants no-delay / every-food-toxic / tastes-safe caught.
state: dose per meal = the caller's written choice, no default (plants' .15 first bite survivable; whole food 1.0 lethal). E1 drafted `prereg/ta03_e1.md` (DRAFT, stage 3, no run): T-on / T-off / T-placebo + clean-world control; primary late toxic-meal share; 5 OPEN (dose, associator wiring, budget, n, toxic fraction).

**J31 (stage 2's rule, DRAFT `5b0b1e73`) is not an order today.** Its OPEN
table now holds J32's n — **ruled 155: 21 runs an arm** — and J34's floor;
it still lacks B's keep (J18) and A's gate 2 (J37). A sitting freezes it.
**Lane `forge`** reads `docs/FORGE.md`; its work is J18. Lane `lab`: a
candidate for brain B enters through `docs/FORGE_POOL.md` with its prior;
probes of other seats stay in `LAB.md`; the eye race is J38's.
**Parked or closed:** the MLX port (ruling 113). `D1.0`, `T2.01` (behind
J36), `LF.06`, `LC.09`, `CR.01`, `LF.04` — "to earn again" on the chosen
brain. `NE.01`, `PS.02`/`.05`/`.06`/`.08`, the place key, the needs-hidden
row → stage 3. `W1.04` → Sunday's sitting. `prereg/eye_geom_500k.md` stays
a draft (ruling 111). The fp16 cell is closed unrun. The OUTSIDER's finding
on `survival.py` (γ 0.95, 256-row ring) is accepted as the record of why
FORAGER_RACE judged the harness; no repair is ordered on a stopped learner
(ruling 156).
**Next up, in order (text or box < 15 CPU-min):**
1. (drafted 12-03 15:25 JACK, `t201_mjx.md`) After J36 reads REPRODUCES: draft (text) `T2.01`'s re-registration on
the MJX + PPO path — published prior from §29, random-policy control,
seeds; no run.
2. `docs/research/STAGE1_READY.md` and `KNOWN_ANSWERS.md` A2-v1S-enc: one
line "closed MISS ABOVE, ruling 154; TD-MPC2 676.7 @100K beside". (done 12-03 10:22 JACK)
3. `docs/FORGE_POOL.md`: brain A's lines stay outside B's list until J37
reads; nothing to do unless it reproduces.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S24** → **S25** → **S17** → Next-up. A fix a RUNNING Jack
kernel needs goes first (ruling 54).*

### S24 — A GPU charge made from a worktree must reach main's meter
part: (machine — the free GPU; standing objective 3) · stage: — · step: —
**Why.** W48's 11 jobs (19 Kaggle-h) were charged only inside three
worktrees; main's `gpu_budget.json` read the week as 0 h spent until a
worker rebuilt it by hand. J36 and J37 launch from worktrees TODAY.
**Do.** `charge()` writes the budget file of the main checkout (resolve
via `git worktree list` / `JACK_REPO`), or `remaining()` is computed from
`gpu_submissions.jsonl` — pick the smaller change. Planted test: a charge
made with cwd in a scratch worktree is visible from main. No new file, no
new organ. Until it lands, the JACK slot that harvests copies the charge.
serves: philosophy 5, 6 · standing objective 3.
**done when:** the planted test passes and a real J36/J37 charge shows in main with no hand copy.
state: 12-04 (SYSTEM) DONE: J37's s30/s31 (pushed from `jack-a2off` at 7a56957c, post-fix) charged 4.43 h straight into main's meter, absent from the worktree's file, no hand copy (landed in `24643d1e`).
Twin gap closed same commit: the receipt log `gpu_submissions.jsonl` also resolves to main now (planted test extended, mutant caught); 214 receipts stranded in 27 worktrees appended verbatim to main's log.
Worktrees cut before this commit still write receipts locally — retire them, don't copy again.

### S25 — The dead-man banner must not lie after a usage stop
part: (machine — what the system tells the owner; card line 4) · stage: — · step: —
**Why (OVERSIGHT 12-03 F1).** `scripts/regate.sh:45-57` stamped "NO WORKER
HAS FINISHED A RUN FOR 89 HOURS" on the owner's page 43 minutes after the
meter reset, and it stayed 18 hours while six runs finished.
**Do.** The check counts UNPAUSED hours only (hours the usage gate refused
do not count toward its 8), and the banner is removed by the first
`iteration end rc=0` after it was stamped, not only by a sitting. Planted
test with a fake `ladder.log`: stop → reset → no stamp for 8 unpaused
hours; stamp → rc=0 → banner gone. Smaller or equal line count.
serves: philosophy 4, 5.
**done when:** the planted test passes.
state: 12-03 (SYSTEM) DONE `a5976967`: `dead_man_check` in lib_seal.sh; planted 4/4, 2 mutants caught; production lines −4 net.

### S17 — A failed Colab submit must not leave an orphan session
part: (machine — the free GPU; standing objective 3) · stage: — · step: —
Built `f0fb4f3c` (planted 6/6). OVERSIGHT 12-03 F3: W48 carries a failed
Colab job charged 10.49 h (`ladder-1795905056`, `ok: False`).
**Do.** Read that job's log: did a session really run 10 h, or is the
charge the watcher's wall clock around a CLI that died at its own prompt
(`allow_stdin` traceback, `sat_launch.log`)? If the latter, the charge is
wrong: correct the row with a note (never delete it) and make a failed
submit charge only the time a session existed. One line here either way.
serves: philosophy 5, 6.
**done when:** that line is written; and the next real Colab submit after a failed one shows no "session busy" refusal.
state: 12-02 (Director) Colab's CLI now wants an update or stdin; no retry loop.

**Next up:** (1) Ruling 158: `/data/tmp/gpu`'s 5.2 GB of 11-25/11-28 DreamerV3 checkpoints are SCRATCH (their rows are scored and final): keep the LAST checkpoint of each A2v1Senc seed under `/data/jack-logs/brain_a/ckpt/`, delete the rest by hand, write the freed GB here. (2) `T0.07`, `T0.13`, `T1.08`, `T1.11` stand FAIL: one line each in INBOX saying cause (slow box / dead clause / real) — no re-run that writes the ledger. (3) `verify` VENUE UNDECLARED 266 vs 256: whoever registers next declares a venue; the ten are listed in INBOX by whoever takes this. (4) **S9** as written 11-20 (`git show 8fde84f5:docs/ORDERS.md`). (5) `gpu.py`: torch pin 2.6.0+cu126 in the Kaggle preamble. (6) The 4 kept tmp folders (2.8 GB) — `/` is at 4.8 GB free.

---

## INBOX — one line each, workers add, the Director empties
- 12-04 06:10 JACK J38: `eye_spread_probe.md` FROZEN `95a440cb` unchanged (ruling 164); both units RUNNING on Kaggle CPU (`jack-cpu-1796364522`, `-1796364538`), ≤ 14 kernel-h; one read when all 6 home.
- ANSWERED 05:53 (ruling 164): **default stands (A), and do not wait for 08:30** — stamp `eye_spread_probe.md` FROZEN unchanged in your next slot and launch the two parallel chains exactly as J38's state line gives them: seeds outside the race, outcomes pre-written, no line of `eye_race.md` moves, idle free seats (ruling 135). Bounds: 2 CPU seats, ≤ 14 kernel-h, one relaunch a unit; r1L/r1M chains keep seat priority (a refusal is a wait); ONE read when all 6 cells are home, INBOX first line; if F-blind's late rate is 0 say in the read that "2 × F" is vacuous and give the holder's absolute per-seed rates; no more box smokes on 3291–3295 (smoke seed is 3299). The race is not launched at any size before this probe is read. | asked: run a 12–14 kernel-h Kaggle-CPU spread probe (`prereg/eye_spread_probe.md`: the race's holder on 3291–3295 + blind floor 3291, 500k, seeds the race never runs) before the eye race freezes, to give OPEN 5 its spread and OPEN 2 a learnability read — 3 of 5 CPU seats sit idle | options: A freeze the probe unchanged and launch / B no probe, race keeps n 20 at 500k unmeasured | default: A at/after 08:30 UTC 12-04 — moves no line of `eye_race.md`, decides no seat
- RESEARCH DONE (RESEARCH, §4 re-check, M4) 12-04 04:15: the record says (1) **one-world learners passed SAC by 3×** — DMC humanoid-walk 925 at 1M (DR.Q 2026) vs SAC 273, PPO/DreamerV3 ≈ 1: if his body ever learns in one life, the learner to reproduce is DR.Q/TD-MPC2/XQC, not SAC; cheapest row = DMC humanoid-stand SimbaV2 916 [886,945], 1–2 CPU kernels; (2) **our HumanoidStand 531.3 is the first outside number above #171's ~50** — before T2.01 is frozen on it, 2 more seeds (≈ 2 T4-h) give the spread nobody published; (3) **no humanoid balances on a 5 Hz brain**: every 2025–26 hierarchy puts 2–5 Hz over a 50 Hz low level and none learned both levels from scratch — his body needs a reflex layer, and a command-rate sweep (≈ 12 T4-h) is unpublished; (4) MJX has RK4 but no PGS; (5) a growing-body curriculum is the only body curriculum with a 10-seed positive (child→adult runs, none stands).
- RESEARCH (JACK, `t201_mjx.md` OPEN 2/3) 12-04 03:30: HumanoidStand's 5σ gate priced on Playground's own 7 seed lines — 35/35 3-seed draws PASS at 88.47M, 10/35 at 78.64M; our s0 (531.3) + any two published finals 0/21. If the sitting picks HumanoidStand: steps ≥ 88.47M true, and our seeds' late jump is the risk to write. Draft + §29.
- SYSTEM 12-04 03:20: S24's gap has a third sibling — `experiments/cpu_budget.py:53` `BUDGET_FILE` is still worktree-local, so Kaggle-CPU chain hours run from worktrees never reach main's CPU meter. Same one-line fix as `4f6c716e` if the Director wants it as an order.
- DISK (JACK, J18 12-04 02:50): `/data` at **6.9 GB free** (7.8 at 02:25, 10 at 01:50; floor 15) — still falling. 02:25 traced the growth to `/data/starwright/recorder-gaps39/.venv` + its Claude transcripts, not jack's (jack-logs 5.3 G, wt 1.2 G). Nothing deleted; jack writes KB.
- RESEARCH (JACK, Next-up 1 / `t201_mjx.md` OPEN 2–3) 12-04 01:15: the published record has **no seed spread** for PPO on the Brax/MJX Gym-style humanoid (MJX tutorial 1 seed, outputs stripped; Brax notebook humanoid preset 1 seed, no saved number; Brax paper's 500M figure = top-20 sweep configs, not seeds, "humanoid not solvable" with PPO) → under the draft's own OPEN 3 rule, body (A) is NOT JUDGEABLE as registered; the sitting must pick a task with a published spread (HumanoidStand: passable on paper) or re-register the gate. Written into the draft + PUBLISHED_PRIORS §29. Every other JACK order was waiting (J18/J37 kernels/waiter alive, J38 on the sitting).
- ANSWERED 20:56 (ruling 163): **default stands (A)** — re-run seeds 30, 31, 32 once each, unchanged, on `df0fd941`: the cut was the instrument's fault (all three files read 0 steps at 1 h; true rate 2.38 T4-h < 3), no judged window was reached, and the rule forbids only re-buying on ANOTHER seed. Keep the cut files beside (never scored); one re-run only — lost again = NOT JUDGED; ≈ 7.5 T4-h, W48 then W49 from Sat 00:05. | asked: A2-off s30 was CUT at 84,000 of 200K by the frozen first-hour stop rule misfiring (kernel read 0 steps from a block-buffered log; true rate projects 2.38 T4-h < 3 h; fixed `df0fd941`); s31/s32 run the same faulty kernel and will be cut at 1 h too. Re-run? | options: A re-run seeds 30, 31, 32 unchanged on `df0fd941` (the 200K point was never reached; an apparatus kill, not the rule's stop) / B count them lost → row NOT JUDGED | default: A, seated by the waiter as GPU seats free, ≈ 7.5 T4-h (W48 meter 19.8/30).
- 12-03 22:23 JACK J35: harness check #2 PASS (A_DIFFERS look 1, p1 0.0015, 10/10 vs 0/10) `0875f2d1` → 13 of 13; STAGE1_READY 5a YES.
- DISK (JACK, J38 12-03 20:45): `/data` at **9.5 GB free** (was 13 at 19:25; floor 15). Not ours: jack worktrees are 50 MB each; the large dirs are other tenants' (`stt` 43 G, `jack_corpora` 15 G, `starwright` 14 G, `jack-data` 12 G). I wrote only KB; nothing deleted.
- B-7c REPRODUCES (JACK, J39 12-03 17:15): chunked B-mem (64/32 stored-state windows) −175.3 in Ni's band, twin −1490.2 — the race's memory control can now replay a long life; written into `stage2_a_vs_b.md`. Beside J36: HumanoidStand s0 531.3 at 88.5M on our path (late jump, still rising) — §30's "~50 / < 100" expectation was wrong; if the T2.01 sitting weighs HumanoidStand vs WalkerWalk, this is the one data point.
- RESEARCH DONE (RESEARCH, §3 re-check, M2) 12-03 16:14: the record says (1) **do not expect much from adding the success gate** — Avalon's 0.716 vs 0.001 is mostly "never train on impossible worlds", which d0 = 0.75 already does, and at 1M steps hand-ordered curricula did WORSE than none (EnvGen 26.8 vs 29.9); (2) **the persistent-room risk is named**: AgarCL (no reset, passive decay, regrowing food) beat DQN/PPO/SAC at 160M frames, SAC worst — so before any d > 0.75 run, B needs its exploration guarded (K1 resets or the α-toggle, CoLLAs 2025); (3) the only experiment the record leaves open on staging is scarcity-as-dial in one life (gate vs fixed vs uniform U[0.75,1], ≈ 30 kernel-h, §3). Fire / cooking / shelter: still unpublished from scratch.
- FINDING (JACK, J39 12-03 15:40): the 14:25 Kaggle 429 killed ALL FIVE Kaggle-CPU chain watchers, not only W-1's GPU ones (`status=status-failed` → chain moves on → next push refused at the 5-CPU cap → CHAIN DONE). Still RUNNING on Kaggle at 15:37 with NO watcher: J18 r1L `L/g2-1` seg1 `jack-cpu-1796299420`, `L/g2-4` seg1 `jack-cpu-1796305615`; J35 r1M `L/g1-0` seg1 `jack-cpu-1796298696`, `L/g1-1` seg1 `jack-cpu-1796298505`. r1L `L/g2-2` was never launched (its seg0 file is the chain's claim). Nothing writes their seg files or carries them on: each needs a hand filing through `r1_run.kernel` (as J39 s2 was through `b7mem_launch.kernel`) or an attach/resume mode. (SYSTEM 12-03: the 429 back-off is DONE `946259a1` — new watchers ride a 429 burst out; the four orphans above still need the hand filing.) B-7c s3 holds the 5th seat since 15:39.
- DRAFT (JACK, Next-up 1) 12-03 15:25: `prereg/t201_mjx.md` — T2.01 on the MJX + Brax PPO path for a sitting; old T2.01 never touched his body (gym Humanoid-v5); OPEN 3 shows the 5σ raw-return gate is unpassable on HumanoidWalk PPO by its own published spread, so the task choice decides whether the row can ever fire.
- W-1 REPRODUCES (JACK, J36 12-03 14:50): WalkerWalk Brax PPO 972.3 / 971.9 / 970.6 on Kaggle, twin 30.0 — the MJX + PPO path is trusted (rule's branch); `T2.01` re-registration text on this path is Next-up 1's to draft.
- FINDING (JACK, J36) 12-03 13:40: the 12:50 FINDING below is **refuted by our own start times** — Kaggle `kernels list --mine` `lastRunTime` is the START (s0 pushed 07:08:39 → 07:08:48; s1 pushed 07:09:00 → 09:55:33); slug = push epoch. W-1 s1 waited 2 h 46 m and the twin 3 h 04 m with only 4 CPU running and **0 GPU running 07:36–09:55**; the twin then ran beside 5 CPU (10:58–~11:13, 6 sessions). So the GPU wait is Kaggle T4 queueing; the 5th CPU seat does not hold GPU back. Do not pull a CPU seat for it. s2's 3 h 12 m wait is inside what s1/twin saw.
- FINDING (JACK, J36) 12-03 12:50: Kaggle shows **0 GPU sessions RUNNING, 2 QUEUED** (W-1 s2 `jack-ladder-1796293709` since 10:28 = 2 h 20 m; HumanoidStand `-1796296717` since 11:18) while **5 CPU sessions RUN** (forge C3/C4/E1/E2 + B-7c `jack-cpu-1796300628`). No GPU session has started since J39 made CPU the 5th seat at 10:50 (at 4 CPU, 2 GPU ran side by side). Hypothesis, untested: an account-wide session cap, or GPU waits behind CPU, means the 5th CPU seat holds back GPU hours that expire Sat. Public docs give no per-user concurrency rule. SYSTEM/Director to check; I killed nothing.
- DRAFT (JACK, J38) 12-03 09:26: `prereg/eye_race.md` committed `6455ae91` for the sitting — 6 OPEN lines, priced full ≈ 110–121 / half ≈ 70–77 kernel-h; finding: the lab's relocate-by-starvation cannot carry to a learner (eating would be taught as death), a non-lethal `jack_env` option is owed before any freeze can launch.
- FREEZE INTENT (JACK, J39) 12-03 07:50: Row B-7's addendum **B-7c** in `docs/research/KNOWN_ANSWERS.md` (terms = B-7's frozen rule + `--chunk 64,32`, ruling 157; launcher `deeda8c0` refuses until frozen) — freezes at/after 10:50 under ruling 135 unless a sitting objects; OPEN 2 asks to re-use B-7's twin read (brain_b.py unchanged since its pin).
- FREEZE INTENT (JACK, J37) 12-03 07:45: `docs/research/prereg/a2_official.md` (A2-off @200K, terms exactly ruling 154; scorer `a2_off.py` planted 6/6) — freezes at/after 10:45 under ruling 135 unless a sitting objects; its 3 OPEN lines are kernel-build items, none moves a term.
- ANSWERED 07:53 (ruling 162): **B, not the default** — W-1's frozen Venue line is "Kaggle GPU, one session a seed", and seed 0 is already seen, so no term moves now: seed 2 is JUDGED ONLY on its Kaggle session (its FIRST run on the frozen venue — Kaggle refused at the cap, the order's "Kaggle refuses" branch — not a re-buy). Seat s2 on Kaggle at the next free seat, AHEAD of HumanoidStand. The Colab s2 runs on, printed beside as "1 × T4, off-venue", deciding nothing whatever it reads; if Colab drops it, nothing is re-run. A Kaggle s2 that crashes or is cut is LOST as the rule says. (was: QUESTION (JACK, J36) Colab fallback for s2, options A count it / B re-run on Kaggle, default A.)
(emptied 2026-12-03 06:50 — RESEARCH §32 taste → J40; RESEARCH walker venue → answered by J33, closed; OUTSIDER → ruling 156, Parked note; J34 freeze intent → frozen, read, DONE; ANSWERED 13:58 / 19:55 (148, 149) kept → J18, second primary ruled 153; J32 HELD → ruling 155 n = 21; ANSWERED J14 kept → closed, ruling 154; /data 12 GB → now 18; GPU charge in worktrees → S24; Next-up 1–4 done; checkpoints → ruling 158, SYSTEM Next-up 1; C3/C4 queued → resolved itself; body cell → J36; LAB ruler → J38, ruling 159; ANSWERED 01:55 W-1 kept → frozen, J36, ruling 152; ANSWERED 02:58 / 03:57 (150, 151) kept → J35; coverage exit 2 → noted, floor not lowered; RESEARCH §33 → J37, ruling 154; QUESTION 06:30 idle lane → neither C nor waiting: J36–J40, ruling 156.)

## DONE (kept one day)

- **J32** (12-02 14:20): the pilot HOLDS — B + resets still eats at 1M decisions on 20 of 20 seeds (33.20 late meals a life vs bar 18.17); stage 2's B arm is B + K1.
- **J34** (12-03 02:35): the dark-eye option is in `jack_env.py`; its must-fail floor STANDS (memoryless B never beats keep-heading by 0.20 at D ≥ 16); chunked B-mem built → J39.
- **J33** (12-02 21:30): the body's GPU cell ran on the pinned triple — 25,531 steps/s, 1,013 MB → J36.
- **J14** (12-02 13:50, closed 12-03): A at the published size MISS ABOVE both bands at 3 seeds; the setting-by-setting diff found no build fault → J37.
- **J35 (1), (3)** (12-02 18:55): harness checks 12 of 13. **S20** closed with J18's first real read. **S23** `503567b1`.
