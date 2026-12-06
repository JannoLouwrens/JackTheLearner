# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-05 06:50 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 172–176 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-05 06:50; 165–171 under
12-04 / 12-05.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. We are in **stage 1: the
instrument — its last line.** `docs/research/PUBLISHED_PRIORS.md` is the
reference — read your order's section (only that section) every slot.
**Where stage 1 stands (12-05 morning).** Yesterday **brain A REPRODUCED**
a published number (A2-off 851.8 in 752.6–870.2, J37) and the forge ruled
**B's keep = K1 BY VERDICT** (10/10 vs 0/10, J18). `STAGE1_READY.md` now has
ONE line that is not YES and blocks stage 2: **5b, the rule of the race is
a DRAFT** (23 OPEN lines). Everything today points at that freeze (J31,
J42, J37) — plus the two things already flying: the walking pilot on W49's
GPU (J41) and the eye race on all five CPU seats (J38).
**Usage: 48 % all models, stop 95 %, reset Thu 12-10 09:00 UTC** (the
window moved on 12-04; yesterday's "92 %" is void). Keep every job a
detached, self-advancing chain or a waiter anyway — the meter has jumped
both ways seven times.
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
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0)
any kernel < 1 h; (1) the eye race's chains and its relaunch units (J38);
(2) stage 2's B arms once frozen (J31); (3) J42's row if the box is busy; (4) the forge's round 2 (J43). Launch from a clean worktree ff'd to a PUSHED commit (its
own worktree per job, `JACK_REPO=`, `JACK_WATCHER=cpu`); copy its receipts
into main's `gpu_submissions.jsonl` on harvest; do not remove a worktree
while a watcher lives. Every JACK slot's first act: `kernels status` on
each running slug — harvest what is home, refill what is free.
**GPU (rulings 96, 124).** The Kaggle account is shared (someone else's
`recorder-eval` held a seat for 2.5 h on Saturday): OUR meter counts only
our jobs, and **Kaggle's refusal is the truth**. **W49 = 30 h, Sat 12-05
00:00 → Sat 12-12 00:00.** Spent or committed ≈ 11.5 h (s32 2.2; the pilot's
five sessions ≈ 8.3 at the measured 2.1 a ×2 session; A's timing cell
0.75; S17's 0.5). **The other ≈ 18 h, in this order:** T2.01's row if the
pilot says judgeable (J41, ≤ 8.4 h) → brain A's first lives in his world
(J37, ≤ 9 h). A refusal ends the week's GPU plan; nothing retries in a
loop. Colab: one try per job, no loop. No first launch of a GPU job or of
a NEW learner shape on a CPU kernel without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it (J42). The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` 4.4 GB free (workers refuse under 3 — nothing new on `/`); `/data` 17 GB free, swinging with other tenants. Scratch,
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

*Order of work: **J41** (read the pilot once all five are home; launch its
branch) → **J38** (keep the race whole; read it once) → **J37** (price A,
then A's first lives on W49's spare hours) → **J31** (the freeze sheet —
the one thing between us and stage 2) → **J42** (the memory arm the record
says can hold the dark) → **J43** (the forge's round 2, drafted and
priced) → Next-up. A slot waiting on a kernel does the next order's box
item; see "No waiting slot".*

### J41 — The walking row's pilot: buy the spread nobody published, on W49's GPU, armed today
part: Body and movement · stage: 1 side job (PLAN stage 3 "walking does not wait for the brain") · step: 4 (pilot — decides no verdict) · prior: §29, §30, §4 (12-04 re-check); `prereg/t201_mjx.md` (DRAFT); Row W-1 REPRODUCES; ruling 165
prior: published — Playground HumanoidWalk Brax PPO ≈ 470 at 88.47M true steps, seed lines 100–720 (3-seed std ≈ 250 → 5σ > the 1,000 ceiling: the gate cannot fire at the published step count); HumanoidStand 795.5, seeds 625.8–851.1, 35/35 three-seed draws pass 5σ at 88.47M. No published point past 88.47M on either. Authors: 2,048 envs, A100; ours: the same config on Kaggle 2 × T4 (W-1's path, 25.5K steps/s). Reproduced: W-1 yes; HumanoidStand s0 531.3, one seed, mid-jump. Learnable: Stand by 7 published seeds; Walk only on its faster seeds.
**Ruled (165).** `T2.01` says LOCOMOTION, so its task is **Playground
HumanoidWalk** — not Stand (standing is not locomotion), not the Gym
humanoid (no seed spread anywhere), not his own body (stage 3, a new
world). Claim, 5σ bar, all-seeds rule, lr-0 twin: unchanged. Its old
dependencies on the torch pipeline are replaced by "Row W-1 REPRODUCES".
The step count is the only open term and this pilot sets it, on seeds the
row never judges.
**Do — today, before the usage stop.** (1) `w1_walker`: a `--steps-mult 2`
option for pilots only (176.9M true steps, eval points doubled so 88.47M is
one of them; refused on seeds 0–4; planted test, default config byte-equal).
(2) Write `prereg/t201_pilot.md` from these lines and stamp it FROZEN in the
same slot (this order is the freeze; no 3-hour wait): HumanoidWalk seeds
**10, 11, 12** at ×2; HumanoidStand seeds **10, 11** at ×1 (beside — the
spread §4 asked for). (3) Arm ONE detached W49 waiter (copy
`a2off_w49.sh`'s shape; clean worktree at a pushed commit) that seats the
five sessions from Sat 00:05Z AFTER s32, two at a time, retrying only on
the 2-GPU cap; a quota refusal ends it. Verify it alive 10 s after launch;
pid, log and worktree in a state line.
**Read (once, all home; `check` each first).** Per eval point E ≥ 88.47M:
z(E) = (3-seed mean − random mean) / max(seed std ddof 1, random std).
branches: some E has z ≥ 7.5 → `T2.01`'s steps = the smallest such E; fill `t201_mjx.md` (task HumanoidWalk, seeds 0, 1, 2 + twin, that E), FREEZE INTENT in INBOX under ruling 135, launch on what W49 has left. · no E reaches 7.5 → written: "PPO-HumanoidWalk is NOT JUDGEABLE at free-compute size"; no launch; INBOX first line with the three curves — the next sitting weighs §4's one-world learners. · a session lost → not re-bought; read on what is home and say so. · est. meter cost of a ×2 session > 7 h in its first hour → let it finish, write the rate.
serves: M4, M2 (`T2.01`, the oldest blocker, 44 d, frees 25) · standing objective 3 · philosophy 3, 4, 6.
**done when:** the waiter is armed with its pid in a state line; then the read is written into `t201_mjx.md` and §29 "ours".
state: 12-05 14:25 (JACK) **PILOT READ ONCE (ruling 180): JUDGEABLE_AT_E — E = 127,795,200 (K 4), z 9.02**; Walk @88.47M 731/744/92; Stand s10 733.0, s11 882.4 (beside, mean 807.7 vs published 795.5). Raw `/data/jack-logs/body/t201_pilot/read.json`; written in `t201_mjx.md`, `t201_pilot.md`, §29.
state: 12-05 17:30 (JACK) **`t201_mjx.md` FROZEN `799ea9c0`** (ruling 135; 181). Row reader BUILT `experiments/body/t201_row_read.py` (tests 10/10); waiter gate bug fixed 20:30 (`pushed()` reads live `.try.log`); T2.01 drop-in impl BUILT, NOT wired `0646dfea` (`run T2.01` still trains the old torch pipeline → INBOX 19:30, sitting's).
state: 12-06 04:25 (JACK) **row_s0 + row_s1 HOME WHOLE** (04:09Z / 04:22Z; structure only, no score looked at): `load()` home=True, 0 void, last eval = E 127,795,200, RANDOM present, both. s1 charged 1.53 T4-h. **row_s2 (`-1796530145`, QUEUED) and lr0_s0 (`-1796530927`) PUSHED** → waiter touched `a_pilot/GO` 04:22:59Z (J37's twin gate). Meter 11.81 h left. Row waiter pid **1423966** alive (`/data/jack-logs/body/t201_row/waiter.log`, worktree `/data/wt/jack-t201` @2a3f728d).
state: 12-06 06:15 (JACK) **row_lr0_s0 (twin) HOME WHOLE** 05:59Z (structure only: home=True, 0 void, last eval E 127,795,200, RANDOM present; charged 1.61 h). 3/4 home; row_s2 `-1796530145` still QUEUED on Kaggle (checked 06:40Z; since 04:09Z). Waiter 1423966 alive, lane B finished, 0 non-capacity refusals.
state: next: each slot `tail waiter.log` (a `non-capacity refusal` → INBOX); all 4 row files home + `check`ed → `python -m experiments.body.t201_row_read` ONCE → `t201_mjx.md` READ + §29 ours. Ledger still unreachable until `run T2.01` is re-wired (INBOX 19:30, sitting's).

### J38 — DONE `9f06a0da` (12-05 19:25) — The eye's seat: keep the race whole, then read it ONCE
part: Eye + Learning to eat · stage: 1 (ready-list: "the eye researched and designed") · step: 4 · prior: §26, §28; `docs/research/prereg/eye_race.md` FROZEN `63297429`; rulings 102, 134, 140, 159, 166
prior: published — a sense built from outcome is how chicks and rats label food (§26); no published agent number at our size; published foragers need 1–3e6 steps (§28). Ours: bins16 holds the seat BY VERDICT (J30); the probe read RUNNABLE_500K (holder 3.37 late meals / 1k, CV 0.108, blind 0.83, 5/5).
**Do.** (1) Each slot: for every `CHAIN er sN: home` since the last look,
`grep "ERROR rc\|0 decisions"` in `chain_er*.log`. A cell at 0 decisions =
ONE relaunch (unit 100+N, the unit-110 shape, pinned at or after
`258b9523`), seated as a CPU seat frees; write it in a state line. (2) All
19 units + every relaunch home → `j24_launch export` (jack-std) →
`python -m experiments.eye_race_read` ONCE → the verdict into
`eye_race.md`, `KNOWN_ANSWERS.md`, `CHAMPIONS.md` (eye seat), INBOX first line.
branches: rule line 1 VOID (a cell not whole after its one relaunch) → written as VOID; INBOX with the cell and its cause; no second relaunch, no partial read — the next sitting decides a re-run. · NOT JUDGED (ruler or budget) → written; bins16 keeps the seat BY VERDICT (J30); no re-run. · twin gate fails or p ≥ 0.05 → "hindsight eye NOT SHOWN at 500k", bins16 keeps the seat; LAB.md's line for it marked closed. · challenger higher, p < 0.05 → hindsight takes the seat BY VERDICT in `CHAMPIONS.md`; stage 2's eye is NOT changed by the worker (S-line for the sitting, INBOX). · holder higher, p < 0.05 → written; seat unchanged.
serves: M3 (every seat by verdict), M5 · philosophy 3, 4.
**done when:** the read is written, or the VOID is.
state: 12-05 19:25 (JACK) **DONE — READ ONCE: NOT_SHOWN_WIDTH (rule line 4).** Unit 16 home whole (er4 CHAIN DONE; no `ERROR rc`/`0 decisions` outside unit 10's, repaired by 110) → `export --variant race` 55/55 cells complete → `eye_race_read` → C-hind > T-randlit on **1/5** shared seeds. Lines 1–3 passed: ruler F-blind 0.535 < 1.700, holder 5/5 above blind. Means H-bins16 3.400 · C-hind 3.354 · T-randlit 3.614 · T-noext 3.730 · F-blind 0.535. Primary not read.
state: Written: `eye_race.md` READ, `KNOWN_ANSWERS.md` Row J38, `CHAMPIONS.md` eye-seat note (bins16 holds BY VERDICT; no formal row exists — sitting's), LAB.md hindsight line CLOSED, freeze sheet S24 ANSWERED = bins16. Raw `/data/jack-logs/j38/race/read/`. Nothing left to run.

### J37 — Brain A in his world: price it, then buy its first lives with W49's spare GPU
part: His brain (A) · stage: 1 → 2 (ready-list: "A smoke-tested in his world"; stage-2 OPEN S2 "A's half has no pilot") · step: 4 (pilot — decides no verdict) · prior: §2, §33, §1; `a2_official.md` (A2-off REPRODUCES 851.8); rulings 139, 163, 173
prior: published — DreamerV3 at the authors' current preset: cartpole_swingup 645 @120K, 811 @200K (5 seeds); PLAN stage 2: "B eats reliably after 100–200K decisions, A close behind on a simple body". No published A number at our size in a foraging world. Authors: 16 envs, ratio 1024-equivalent; ours: `in_world(world="s2", preset="a2off")`, 4 envs, ratio 1.0. Reproduced: A yes (12-05); B+K1 eats at 1M 20/20 (J32) and at 500k 3/3 (J30). Learnable: by B, yes.
**Do.** (1) The timing cell (waiter 510469) home → s per 1k decisions and
peak GPU memory → A's stage-2 arm priced in `stage2_a_vs_b.md` (T4-h a 1M
life; weeks of quota for 21). (2) **Ruled (173): A's pilot.** Write
`docs/research/prereg/a_pilot_s2.md` from these lines and stamp it FROZEN in the same
slot (this order is the freeze): brain A as reproduced, world `s2`, seeds
**4101, 4102** (never race seeds) + an lr-0 twin on 4101; length N = the
largest multiple of 50k decisions, ≤ 300k, that fits ONE 8.5-h session at
the measured price; reads printed, deciding nothing: late-half meals a life
per seed beside J32's B at the same decision count, and the twin. Seat
them on W49 AFTER J41's row has pushed or been ruled out, two at a time,
one detached waiter that reads PUSHES; never after Fri 12-11 12:00Z.
branches: timing cell refused or lost → price from the box smoke (13.7 dec/s CPU is NOT a GPU price: say "unpriced"), one re-buy of the cell as W49's next job. · N < 100k → no pilot; write "A's first 100k costs more than one session" and the chain it would need — the sitting sizes it. · the twin eats like the learner → VOID (world leaks reward), INBOX first line. · A eats late on both seeds → S2 answered "A learns here"; · A does not → written as the pilot's reading, NOT a verdict on A; curves to INBOX. · a session lost → not re-bought.
serves: M3 (A against B needs an A that has lived here) · standing objective 3 · philosophy 3, 6.
**done when:** A's arm is priced in the draft and the pilot is home and written, or ruled out by its branch.
state: 12-05 (JACK) PRICED, `a_pilot_s2.md` FROZEN (4101, 4102 + lr-0 twin 4101, N 300k), BUILT, READER `9b11ce4e` + ruling 182 (`python -m experiments.brain_a.a_pilot_read`, 18/18). s4101 MIS-SEATED early (v1 gate); v2's ungated 4102 seat killed 00:25. Detail in git.
state: 12-06 00:40 (JACK) **s4101 HOME WHOLE** 00:33Z: rc 0, 300k steps, **charged 3.62 T4-h**; raw `/data/jack-logs/brain_a/in_world/a_pilot_s2_s4101.json`. Not read.
state: 12-06 04:53 (DIRECTOR, ruling 184) TWIN = KAGGLE ONLY (frozen venue; ruling 162). A twin that STARTS on Kaggle and fails is lost → pilot written "no twin — nothing read". 4102 iff meter ≥ 4.5 h after the twin is charged (183). Never after Fri 12-11 12:00Z.
state: 12-06 06:15 (JACK) v4 (sh **1715231**, log `/data/jack-logs/brain_a/a_pilot/a_pilot_w49_v4.log`, worktree `/data/wt/jack-a-pilot` @f51125fe): **twin s4101_lr0 PUSHED on Kaggle 06:00Z (try 11)** as `jack-ladder-1796536805`, QUEUED 06:08Z (still QUEUED at 06:40Z; 0 non-capacity refusals). 4102 waits for twin home + `settled()` + meter ≥ 4.5 h (183). (05:10: v3/Colab killed by number per 184; detail in git.)
state: next: each slot `tail a_pilot_w49_v4.log` (twin seats when a row lane ends); twin home (+ 4102 home or NOT SEATED) → `a_pilot_read` ONCE → `a_pilot_s2.md`. Twin `ran on Kaggle but failed` → write "no twin — nothing read".

### J31 — Stage 2's freeze sheet: one page the Sunday sitting can stamp
part: His brain · stage: 1 → 2 (`STAGE1_READY` 5b — the LAST line not YES) · step: 4 · prior: §1, §8, §9; `docs/research/prereg/stage2_a_vs_b.md` (DRAFT, 44 KB, OPEN S1–S23); rulings 137, 144, 155, 157, 168
prior: published — B-class learners eat reliably after 100–200K decisions; A close behind on a simple body; A ahead on memory and an added sense. Ours: B+K1 eats at 1M on 20/20 (J32); n 21 an arm (ruling 155); B's keep K1 BY VERDICT (J18); gate 2 MET (J37); the dark-eye floor stands (J34); B-7c reproduces.
**Why.** Launcher and reader are built. The draft is too long to freeze
from: 23 OPEN lines sit in four dated layers. The freeze is the sitting's
(ruling 168) and Sunday's sitting WILL make it — from one page.
**Do (text + box < 15 CPU-min; no race seed lived).** (a) Write
`docs/research/prereg/stage2_freeze_sheet.md`, ≤ 80 lines: one row per
OPEN line still open (S1–S23 and any `OPEN:` left in the body) — the
default, its one-line reason, what a wrong choice would cost, and
**whether it binds the B arms' launch** (B+K1, F-blind floor) or only
A / B-mem / the battery. Mark gate 2 and row 4 ANSWERED. (b) The arms
table's own OPEN — "no 16-ray body-frame forager row exists": run the hand
forager on the race's eye and world (`s2`), 3 pilot seeds (4201–4203), box,
and write the ceiling beside its row128 number. (c) `stage2_launch --plan`
(or its existing dry print): the B+K1 and F-blind arms × 21 seeds as
chains — kernels, kernel-h, seat-days at 5 seats and at 3. (d) INBOX first
line: "freeze sheet ready: N lines bind B's launch".
branches: a line has no defensible default → say so in its row and name the one cheap row that answers it; do not invent. · two S-lines conflict → both in one row. · (b)'s forager fails on the 16-ray eye (< half its row128 meals) → INBOX first line; the "must pass else VOID" ceiling needs the sitting. · the sitting may freeze the B arms FIRST, alone, if every line that binds them has a default: build nothing that assumes A and B launch together.
serves: M3 (the brain, by evidence) · philosophy 3, 4, 5.
**done when:** the sheet, the forager row and the plan are committed, and the INBOX line is written.
state: (1) `46cdc01d`, (3) reader `bb62be8f`, (4) INBOX — DONE. (2) BUILT: B launcher `8e951511` + F-blind floor/export `66649a67`; B-mem chain cell `c7aa1034`, carry fix + `--variant stage2mem` `e35b4f96` (size = S17). Freeze stays a sitting's (ruling 168). OPEN S1–S23 + gate 2 in the draft.
state: 12-05 07:30 (JACK) (a) DONE: `stage2_freeze_sheet.md` (56 lines) — 24 OPEN rows S1–S24 (S24 new: the eye B launches on = bins16 unless J38 seats hindsight first); **10 bind B's launch** (LAUNCH S24/S4/S9/S20/S11/S10 + B-READ S1/S18/S19/S21), every one defaulted and built; S11's default CHANGED to F-blind only (launcher + reader carry no B-lr0/B-shuffled). Next: (b) hand forager on bins16/s2, seeds 4201–4203, box; (c) `stage2_launch --plan` kernel-h at 5 and 3 seats.
state: 12-05 07:40 (JACK) (b) DONE: `j31_bins_ceiling` (BinsForager unchanged, S2-B world, seeds 4201–4203 × 3 lives, box 12 CPU-min) 29.4 floor meals a life, 3.27/1k, 9/9 to cap; shuffled twin 1.0, 3/3 starve (branch < half f4 not hit). (c) DONE: sheet §(c) 114 (launcher) / ≈121 (race-measured) kernel-h; 2 waves ≈ 28 h at 5 seats, 3 waves ≈ 42 h at 3. (d) INBOX line written. **done-when MET** — the freeze is the sitting's (ruling 168); S17 waiter 427743 still armed.
state: 12-05 21:45 (JACK) **S17 HOME 21:13Z** (`jack-ladder-1796504938` COMPLETE, waiter 427743 ended rc 0): as built (LSTM, 1.0) T4 0.0186 s / Kaggle-CPU 0.0677 s an update → 9.22 T4-h / 22.5 kCPU-h a 1M life. B-7d shape INFERRED ≈ 6.0–6.2 T4-h / 10.7–11.6 kCPU-h a life, ×21 ≈ 126–130 T4-h or 225–243 kCPU kernel-h (box 49–64). Written in sheet S17 + draft S17. Nothing left to run in J31; the freeze is the sitting's.
state: 12-06 06:35 (JACK) box items `03757778` (cut A only under Welch) + `3ea6d5eb` (S10 timing kernel re-shaped to 3 × S2-B shadow on, 951–953). **S10 HOME 06:30Z** (`jack-cpu-1796537418`, rc 0 ×3): **17.82 / 18.04 / 19.20 dec/s a cell → 15.6 kernel-h a 1M unit → B ≤ 140 kernel-h** (was 114/121); 5 seats ≈ 31 h, 3 seats ≈ 47 h. Written: sheet S10 row + §(c), draft S10. Raw `/data/jack-logs/stage2/timing_kernel.json`. Nothing left to run in J31; the freeze is the sitting's.

### J42 — DONE `778b396e` — The memory arm must be able to hold the dark: re-earn the published row at the shape the record recommends
part: His brain (B-mem, the race's memory control) + Memory · stage: 1 · step: 3 (reproduce) · prior: §6 (12-05 re-check), §5 (b); row B-7c (`prereg` of J39); rulings 136, 174
prior: published — recurrent SAC on velocity-only Pendulum −190.9…−154.5 (Ni 2023), trained at 0.25 updates a step, GRU preferred (POPGym); training windows bound what memory learns: R2I — a 64-step window gives zero past 64; Memoroids — truncation hurts even at window = memory length, burn-in "does not fix" it. Ours: B-7c (LSTM, chunk 64 / burn-in 32, ratio 1.0) REPRODUCES −175.3 — and trains memory over ≤ 31 steps, while the race's dark spells are D 32 / 64. Box price: LSTM@1.0 ≈ 107 core-h a 1M life; GRU@0.25 ≈ 33 (measured `c02b7780`, UNREPRODUCED).
**Ruled (174).** The record predicts the reproduced arm cannot learn to
hold D 64, so the race would read "memory does not help" by construction.
Before the freeze names B-mem's shape, the candidate shape re-earns the
same published row: **GRU, ratio 0.25, chunk 128 / burn-in 32** (gradient
over 96 steps > D 64), core lr as B-7c's.
**Do.** Write `docs/research/prereg/b7d.md` from these lines, FROZEN in the same slot:
B-7c's task, band, step count and must-fail twin, UNCHANGED; B-7c's seed
count on NEW seeds (its seeds + 100); no extension. Run detached on the
box, nice 19 (est < 5 core-h; ≤ 1 of the 2 box jobs), results under
`/data/jack-logs/b7d/`; score ONCE → `KNOWN_ANSWERS.md`, and S4/S17 in the
stage-2 draft.
branches: REPRODUCES → B-mem's proposed stage-2 shape = this one (≈ 42 core-h a life; price 21 lives in kernel-h in the freeze sheet). · MISS → a miss, written; B-mem stays B-7c's shape, and the freeze sheet carries the record's prediction "no hold at D 64" beside it — the sitting chooses between shorter D and the miss. · the twin does not fail → VOID. · est > 8 core-h after the first seed → finish that seed, write the rate, stop; INBOX.
serves: M3 (the race must not confuse "has memory" with "has a world model"), M7 · philosophy 3, 4.
**done when:** the row is scored.
state: 12-05 16:40 (JACK) **DONE `778b396e` — B-7d READ ONCE: REPRODUCES.** Arm −171.69 in −190.9…−154.5 (s100 −165.03 · s101 −190.70 · s102 −161.44 · s103 −169.61); twin −1490.23 fails. 9.89 core-h total (cap 11, ruling 179).
state: Branch REPRODUCES → B-mem's proposed stage-2 shape = GRU / 0.25 / chunk 128,32 (gradient over 96 steps > D 64), ≈ 49–64 core-h a 1M life inferred (≈ 1,030–1,340 for 21). Written: `KNOWN_ANSWERS.md` § B-7d, `b7d.md` READ, S4 + S17 in `stage2_a_vs_b.md` and the freeze sheet. Nothing left to run.

### J43 — The forge's round 2: who keeps learning better than K1? Drafted and priced; flies when the eye race frees seats
part: The science lab + Learning to eat · stage: 1 (lab) · step: 4 · prior: §5 (12-04 re-check), §19–§22; `docs/FORGE_POOL.md` P0–P6; `docs/FORGE.md`; rulings 171, 175
prior: published — at replay ratio 1 full resets did NOT help SAC on DMC (Nikishin 2022 Tab. 6: IQM 401 with vs 500 without); ReDo "no degradation" at SAC 2×256; shrink-and-perturb, plasticity injection and a normalised no-reset critic are the published alternatives. Ours: K1 late 0.86–0.97 vs baseline 0.00 ×10 (J18) — a collapse rescue, off the record's map: so whether a gentler keep beats K1 here is ours to find out.
**Ruled (175) — F6 is OPEN as this order.** Base B+K1 at `ent_coef="auto"`
+ `terminal_obs="dying"` (ruling 171). Rung S: 300k × 5 seeds an arm; arms
P0 (200k period), P1 (ReDo), P2 (life-boundary wipe), P6 (fixed-0.1 twin),
C5, and the base's lr-0 twin. The three OPEN lines: (1) the base itself
must keep eating late — base late rate below half of J32's at the same
decision count → round NOT JUDGED (ruler), no arm read; (2) the round runs on his OWN eye (bins16, kind paint) with no handed
sense, so ruling 138's handed-food option is not needed; a spec that
hands any sense builds that option first; (3) price:
the worker's.
**Do (lane forge; text + box).** Finish `rounds/r2/spec.json` with those
terms, the judge r1L's, and a price in kernel-h. Price ≤ 60 kernel-h →
FREEZE INTENT in INBOX under ruling 135 (your choice stands after 3 h) and
launch as chains when CPU seats are free BEHIND J38's relaunches and
stage 2's B arms. Price > 60 → drop arms in the order C5, P0 until it
fits, say which.
branches: an arm has no working implementation → out of rung S, named; never stubbed. · seats still full Tue → stays armed; no box run of race seeds.
serves: M7 ("he never stops learning"), M3 · philosophy 1, 3, 5.
**done when:** the spec is frozen with its price, and chains are running or queued behind named orders.
state: 12-05 08:15–10:55 (JACK) built: draft spec (amended 10:10 to be judgeable: twin on all of 1451–1455, 30 cells, 10 units, 44.6 kernel-h, line 50), ruler (`r2_ruler.py`: NOT JUDGED if base late sustained < 0.176 = half J32's 0.352 @300k), C5 knobs + P2 callback, `PILOT_R2_ARMS`/`r2_cells()`, `j24_launch --variant r2` (refuses unless spec status FROZEN), reader `r2_read.py` (ruler before climb).
state: 12-05 13:11 (JACK) **FROZEN `8b56ee83`** (ruling 135: the 10:10 intent stood 3 h unanswered; no ANSWERED/DECIDE on it): `git mv experiments/forge/drafts/r2_spec.json → experiments/forge/rounds/r2/spec.json`, only the `status` line changed (JSON diff vs `5f0a91a7`: `['status']`; bytes equal but that line). Tests re-pointed to the frozen path: r2 judgeable 5/5, arms 5/5, reader 5/5, j24_launch ALL PASS (now also asserts the committed spec is FROZEN and its rungs equal the draft's). Board rendered: r2 shows REFUSED (the board routes any `parent` key as a continuation round) → INBOX for SYSTEM; spec not amended. No seed has run.
state: 12-05 13:40 (JACK) **ANSWERED 13:54 (ruling 178): LAUNCH NOW on the 2 idle seats — two chains of 3 units (1–3, 4–6); ≤ 2 seats, J38 first claim; units 7–10 wait for the Sunday sitting.** Launch PRE-CHECKED: `job_body` at pin 8b56ee83 builds all 10 units (30 cells, T 300k; odd units BK1/P0/P2, even P6/C5/BK1-lr0); draft pin 5f0a91a7 refused "not FROZEN". Clean worktree `/data/wt/jack-r2` @8b56ee83 made (0 dirt, 51 MB).
state: 12-05 19:45 (JACK) **units 1 + 4 HOME WHOLE** (structure only, no score looked at): r2_s1 = BK1/P0/P2 s1451, r2_s4 = P6/C5/BK1-lr0 s1452 — 6/6 cells 300k decisions, rc 0, pin 8b56ee83, spec sha 92f1a770 = committed; knobs as frozen (P0 1 reset, P2 life_reset 50k, C5 lr/batch/tau, P6 ent 0.1 by omitted key, twin lr 0); 0 `ERROR rc`/`0 decisions`. ≈ 4.3–4.6 h a unit. Units 2, 5 pushed and RUNNING 19:45Z (`jack-cpu-1796496106`, `-1796495083`), unit 3/6 home ≈ 04:00Z Sun. Units 7–10 wait for the Sunday sitting.
state: 12-06 03:45 (JACK) **6/10 HOME WHOLE — both chains `CHAIN DONE`** (structure only, no score looked at): unit 3 (r2_s3, BK1/P0/P2 s1452) home 03:00Z, 3/3 cells 300k, rc 0, pin 8b56ee83, spec sha 92f1a770, 4.30 h; knobs as frozen (BK1 5 resets/50k, P0 1 @200k, P2 life_reset 50k); 0 `ERROR rc`/`0 decisions` in chain_r2_1-3.log. Units 2, 5, 6 same checks (01:25). **Both seats now idle** — units 7–10 wait for today's sitting (ruling 178). next: sitting rules 7–10 → launch two chains (7–8, 9–10) from `/data/wt/jack-r2` @8b56ee83; all 10 home → `r2_read --raw /data/jack-logs/forge/r2/chains` ONCE.

**Lane `forge`**: J43. **Lane `lab`** (ruling 176, OVERSIGHT F2): sleep
bet 2 died at a slot timeout with 3 of 5 seeds — the next lab slot re-runs
ALL of seeds 5–9, same code `d2a1a660`, DETACHED (setsid, log under
`/data/jack-logs/lab/`), and judges only the whole five by the declared
bars. No three-seed read; the partial log is not evidence. A candidate for
brain B enters through `docs/FORGE_POOL.md` with its prior; probes of
other seats stay in `LAB.md`.
**Parked or closed:** the MLX port (ruling 113). `D1.0`, `LF.06`, `LC.09`,
`CR.01`, `LF.04` — "to earn again" on the chosen brain. `T2.01` — behind
J41. `NE.01`, `PS.02`/`.05`/`.06`/`.08`, the place key, the needs-hidden
row, the scarcity-as-dial curriculum row (§3) → stage 3. Taste's E1
(`ta03_e1.md`, DRAFT, 6 OPEN with defaults; OPEN 6 default (a)
sample-then-swallow, recorded, not built) → stage 3. Brain A's keep lines
(FORGE_POOL A-M1…, rebased on A2-off) → no round before stage 2 chooses.
`W1.04` → Sunday's sitting. `eye_geom_500k.md` stays a draft (ruling 111).
Recorded for stage 3 (§4): a body that learns in ONE world should
reproduce DR.Q / TD-MPC2 / SimbaV2, not SAC or PPO; his body needs a 50 Hz
reflex layer under a 5 Hz brain. Recorded for stage 2's world (§6): a
recent-half replay batch is the published fix for a relocated world.
**Next up, in order (text or box < 15 CPU-min):**
1. `t201_mjx.md`: everything but E filled now (task, seeds, twin, bar,
dependencies per ruling 165), so the pilot's read is one number and a stamp.
2. DONE `b2fcecf1` (JACK 12-05 10:35): `STAGE2_PREDICTION.md` §6 — B's swingup lead ~360 → ~40–190; B+K1 33.2 late meals 20/20 is A's eating bar; J37's ≤ 300k pilot cannot see late collapse.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: Next-up (S29, S30 DONE). A fix a RUNNING Jack kernel
needs goes first (ruling 54).*

### S29 — A chain that loses a cell must say so the hour it happens
part: (machine — card line 4, 5) · stage: — · step: —
**Why (J38, 12-05).** The eye race lost two cells at 0 decisions and
nobody saw it for ~8 h: chains log `ERROR rc` and carry on. The frozen
rule VOIDs a 121 kernel-h race on one unrepaired cell; stage 2 will run
~40 such chains.
**Do.** In the ladder's existing pre-check (where UNHARVESTED lives — no
new file, no new organ): for each chain log touched in the last 24 h under
`/data/jack-logs/*/…/chains/`, a line `CHAIN-LOST <log> <cell>` for every
`ERROR rc` / `0 decisions` / `0 lives` cell that has no later relaunch
entry. Planted test: a lost cell alarms; a relaunched one is silent; a
clean log is silent; mutant (grep removed) caught. Run it live: it must
name unit 10's two cells until unit 110 is home.
serves: philosophy 4, 5.
**done when:** the planted test passes and the live line is quoted in a state line.
state: **DONE `12111b6a`** (12-05). `idle_skip.py check` prints, every jack slot:
`CHAIN-LOST /data/jack-logs/j38/race/chains/chain_er3.log H-bins16_s3210` and `… T-randlit_s3204`
— silent once unit 110 logs a good line for each. Planted 13/13, grep-removed mutant caught.
Print-only (does not force a slot to run). Offset: −41 comment lines in ladder_loop.sh.

### S30 — Two small truths: the skip commit's message, and the 5.85 GPU-h the meter never saw
part: (machine — card line 4) · stage: — · step: —
**Why.** (OVERSIGHT F3) `scripts/ladder_loop.sh:209` writes "ledger row(s)
[unknown] … pace-gated" on every idle skip — twelve false lines a day.
(S28 finding) 5.85 GPU-h of W47/W48 charges and 2 submission rows sit only
in five kept worktrees.
**Do.** (1) The message names the files actually staged and the real
reason (`SKIPPED-IDLE` vs pace). Text only. (2) **Ruled (172):** append
the missing charges to main's `gpu_budget.json` under their own weeks with
`"note": "merged 12-05 from <worktree>, pre-S24"`, and the 2 rows to
`gpu_submissions.jsonl`; never edit an existing row; `T0.12`'s test still
passes. Then remove `jack-w1`, `-w1b`, `-kws2`, `-r1L-g22`, `-r1L-ra4`,
`-r1L-ra1` (no live watcher: `pgrep -af` each path first).
serves: philosophy 4, 6.
**done when:** the next idle-skip commit reads true, and the meter shows the merged rows.
state: **DONE `e5e82949`** (12-05). (1) skip commits now read e.g. `skip bookkeeping (SKIPPED-IDLE): cpu_budget.json.`; rows clause only when a row changed (sandbox-tested; first live one still to be seen).
(2) 52 rows / 5.8543 h merged (W48 kaggle +1.45, kaggle_failed +3.23, colab +0.99, colab_failed +0.14; W47 +0.04), 2 result receipts; T0.12 all properties true. 6 worktrees removed.

**Next up:** (1) DONE 12-06 03:10 — the 10.49 h charge is true, row unchanged (INBOX 12-06 03:10). (2) `T0.07`, `T0.13`, `T1.08`, `T1.11` stand FAIL: one line each in INBOX saying cause (slow box / dead clause / real) — no re-run that writes the ledger. (3) `verify` VENUE UNDECLARED 266 vs 256: list the ten in INBOX; whoever registers next declares a venue. (4) `gpu.py`: torch pin 2.6.0+cu126 in the Kaggle preamble.

---

## INBOX — one line each, workers add, the Director empties
- 12-06 06:35 (JACK, J31/S10) S10 MEASURED: 3 × S2-B (shadow on) a kernel runs 17.8–19.2 dec/s a cell → 15.6 kernel-h a 1M unit; B's launch ≈ ≤ 140 kernel-h, not 114 (5 seats ≈ 31 h). Sheet S10 + §(c) updated; S10 needs no more box work.
- 12-06 05:45 JACK (waiting-slot check): CORRECTION to 05:45's side note — `tests/test_j24_launch.py` is NOT broken: `j24_chain.py`'s `float | None` dates from J24 (5) `ac55fe79`, and every chain test was always run under jack-std (py 3.12); there it is **ALL PASS** now (incl. stage2 + stage2mem + r2 variants, 13 s, 1 core nice 19). Only the box venv (py 3.9) cannot import it — run launcher tests with `/data/venvs/jack-std/bin/python`. Nothing changed. Kaggle 05:40Z: row_s2 `-1796530145` still QUEUED (since 04:09Z), lr0_s0 `-1796530927` RUNNING; J37 twin retrying on the 2-GPU cap (try 6).
- 12-06 05:45 JACK J31 (waiting-slot box item): RESEARCH §8's "Welch t, or permutation of the Welch statistic" MEASURED — only Welch t holds at unequal n (5 v 21 sd 3:1: perm 0.152, perm-of-Welch 0.099, Welch 0.029 at nominal 0.025; 2000 sims, normal values). `stage2_read` now refuses a cut A unless `PRIMARY_TEST="welch"`; freeze sheet row S2-test. Side: `tests/test_j24_launch.py` crashes at import on the box venv (py3.9: `float | None` in `j24_chain.py:293` without `from __future__ import annotations`) — pre-existing, untouched. Box list still exhausted after this.
- ANSWERED 04:53 (ruling 184): B, not the default — `a_pilot_s2.md` froze "venue: Kaggle T4" and ruling 162 already says a fallback venue never fills a frozen seat, so a Colab twin cannot be the VOID gate. Next JACK slot: kill by number v3 sh 1481979 FIRST, then 1672060 + 1672164 (stop Colab session `ladder-1796531093`); arm v4 = v3 with `seat()` matching `successfully pushed` only and failover forbidden; twin first on Kaggle, 4102 after by ruling 183. The cap refusal was a wait, not a lost session. Steps in J37's state. | asked (JACK, J37, 04:45): the lr-0 twin 4101 is running on COLAB T4 (pid 1672164, `ladder-1796531093`, up to 10 h) — the Kaggle 2-GPU refusal fell over to Colab, because v3 sets no JACK_ITER_DEADLINE/no-colab guard. If it comes home whole, is a Colab-T4 twin valid for `a_pilot_s2.md` (s4101 ran on Kaggle T4; the twin is lr 0, so the backend enters no term)? If it fails, v3's `grep 'push .*rc=0'` matches the refused push line and writes the twin off as 'ran but failed (not re-bought)' when it never ran on Kaggle | options: A accept a whole Colab twin; on Colab failure the next JACK slot seats the twin ONCE on Kaggle by hand (launch_detached, meter ≥ 4.5 h first, else 4102 is skipped for it) / B accept only a Kaggle twin: kill colab pid 1672164 by number now and re-seat on Kaggle once a row lane ends | default: A. SYSTEM: `seat()` in waiter scripts should match `successfully pushed` only, and a waiter's lane should be able to forbid failover.
- 12-06 04:15 RESEARCH §8 (rule 4 re-check, test method; for today's stage-2 freeze): the built test (`stage2_read.py`, permutation of the mean difference, looks 10/21 at 0.025 each) is VALID at A 21 v B 21 (type I 0.02–0.04, power 0.82 at d 1). But if the sitting cuts A's n below B's (S2: A ≈ 12 T4-h a 1M life from s4101, ≈ 8.4 quota-weeks for 21, inf) and A is noisier than B (sd 3.29), it is NOT valid: 5 v 21 at sd 3:1 rejects 0.17–0.20 at nominal 0.025; Welch holds 0.02–0.03 — so any unequal-n A must freeze with Welch (or a studentized permutation), and the reader today refuses unequal n anyway (`stage2_read.py:96–101`). The record also predicts B ≥ A on visible food at 1M (SimBa, MR.Q, Craftax): write NOT_DISTINGUISHED's meaning before the freeze, as the draft does.
- 12-06 03:30 JACK (lab lane, ruling 176): sleep bet 2's whole re-run (seeds 5–9, @d2a1a660, 15/15 cells) READ ONCE → **ALIVE BY ITS RULE**: sleep200 lived −300.9 vs even −292.6 (bar −336.5), final −164.8 vs −157.1 (gap 7.7, bar 50), ctrl −1229.8 (not VOID). Written in `LAB.md`. Lab lane's re-run line is discharged — the sitting may strike it; carrying it into his world (night after every life) is the sitting's to order.
- 12-06 03:10 SYSTEM (Next-up 1, S17's owed line): `ladder-1795905056`'s 10.49 h Colab charge is TRUE, row left unedited. Log: session READY, T4 attached, A2v1Senc_s12 printed `UNIT … first episode at policy_step=2000` — the last line this unit ever prints before `ROW_DONE` (Kaggle s11's log has the same silence, then ROW_DONE). The CLI raised `TimeoutError` at its overall deadline (wsclient `deadline = monotonic()+timeout`, timeout_s 37,800; charge 37,767 s), not at a prompt; no `Connection was lost`. Cause: the same unit took 4.81 h charged on Kaggle with 4 CPUs (s11); Colab gives 2 CPUs, so this CPU-bound 4-env run plausibly needed ≈ 10 h and missed the 10.5 h deadline with nothing harvested. Lesson for whoever prices a Colab fallback: est_hours 5.0 came from Kaggle's 4-CPU rate — on Colab double it, or don't fall back. Side finding: Kaggle s12 (`jack-ladder-1795867241`) is charged 4.36 h on a result row whose message is `status=queued` — unchecked.
- 12-06 02:25 JACK (box item, lab lane, ruling 176 / OVERSIGHT finding 1): bet 2's whole re-run had never launched (`_whole/` empty, no process). LAUNCHED all of seeds 5–9 × even/sleep200/ctrl via `launch_detached` from a clean worktree `/data/wt/jack-lab-bet2` @d2a1a660 (sleep_burst.py byte-equal to HEAD), `--workers 2`, nice 19, out `/data/jack-logs/lab/sleep_burst_bet2_whole/` (was empty — no reused files), log `…/sleep_burst_bet2_whole.log`, wrapper pid 1561504; both workers at 100% CPU at +20 s; home ≈ 03:30Z. Judge only the whole five by the declared bars, ONCE; do NOT relaunch or point at `sleep_burst_bet2/` or `sleep_burst_b2/`.
- 12-05 22:50 JACK: (1) /data at 17 GB free (floor 15; 18 at 13:40) — the last 10 h of big writes are `/data/tradelab/tmp/atlas_v15` (≈ 0.8 GB, another project), none ours; / is at 4.3 GB. (2) The "No waiting slot" box list (J31 → J42 → J43 → Next-up) is EXHAUSTED: J31/J42 done, J43 waits on Kaggle, Next-up 1 done by the freeze — slots until 00:05Z can only check; give waiting slots a next box item.
- ANSWERED 20:56 (ruling 182): A's shape, with a margin, set now because no pilot life is home — VOID iff twin's late meals a life ≥ s4101's; a seed "eats late" iff its late meals a life ≥ 2 × the twin's AND ≥ the twin's + 1.0; between the two = "A does not" (reading, not a verdict); a seed with no complete late life = "not readable", never "does not eat". Edit `a_pilot_read.py` + its tests BEFORE any life is harvested, labels print as `branch (ruling 182)`; `a_pilot_s2.md` is NOT edited. | asked: `a_pilot_s2.md` (FROZEN) names its branches in words with no number — "the twin eats like the learner" → VOID, "A eats late on both seeds" — so the reader cannot route them without a judgement made after seeing scores | options: A twin late meals a life ≥ s4101's → VOID; a seed "eats late" iff its late meals a life > the twin's / B a fixed floor (e.g. F-blind's rate, or half of B+K1's 13.5) / C print numbers only, the sitting labels | default: A — built as `branch(proposed)` in `experiments/brain_a/a_pilot_read.py` (`9b11ce4e`); the pilot decides no verdict either way.
- 12-05 19:30 JACK J41 → SYSTEM/sitting: `experiments/tests/t2_01_locomotion_vs_random.py` (what `run T2.01` executes, the only ledger writer) still trains the OLD torch pipeline on Gym Humanoid (~6 GPU-h); frozen `t201_mjx.md` replaced that with the w1_walker HumanoidWalk row (ruling 165) and registry `T2.01` still lists depends_on T2.00/T1.14/T0.09. A row PASS cannot reach the ledger until the impl is rewired to read the harvested row (reader built: `experiments/body/t201_row_read.py`, tests 10/10) and the deps match ruling 165. Not touched by me — a spec's implementation + depends_on is a re-registration the sitting should rule. UPDATE 20:50: the drop-in is built and tested (`experiments/body/t201_row_spec.py`, `0646dfea`, 6/6) — the re-registration is now a one-line impl pointer + the deps. Also: at n 3 the all-seeds clause can never bind beside σ ≥ seed sd (a seed at random mean caps z at 1.15) — harmless, recorded.
- 12-05 19:25 JACK J38: eye race READ ONCE → **NOT SHOWN (width)**: hindsight beat its random-table twin on 1/5 shared seeds (means holder 3.400, hindsight 3.354, randlit 3.614, noext 3.730, blind 0.535); bins16 keeps the seat BY VERDICT, freeze sheet S24 = bins16 — stage 2's B arms have no line left waiting on a read. CHAMPIONS has no formal eye-seat row; a note sits above the sense-seat audit for the sitting.
- (JACK, J41, 12-05 18:15) Kaggle GPU queue is the row's bottleneck now: stand_s11 QUEUED 7.7 h, A's s4101 5.7 h, 0 of our GPU sessions running; W49 push history queue 0.01–3.95 h, uncorrelated with our 4–5 CPU chains. If Kaggle counts QUEUED toward the 2-session cap, T2.01's row pushes only after both run (~+6 h for s4101) — the Sunday sitting may read the row unpushed. Table: `/data/jack-logs/body/t201_row/queue_1815.txt`.
- ANSWERED 14:53 (ruling 181): default B stands — freeze at ≥ 17:30Z as planned (ruling 135), then arm the written waiter with `launch_detached` in the first JACK slot at/after 00:05Z Sun, unchanged; NO bypass meanwhile (no bare setsid/nohup, no `JACK_AWAITING_SPEC` relabel, no hand-run of w1_walker). Waiting costs no GPU: W49 runs to Sat 12-12 00:00Z (`gpu.week_key`), so the 6.5 h are calendar only and the row (≈ 2 h a lane) is still pushed before Sunday's sitting. Option A (pollers billed outside the detached day) is a change to a tenant guard = SYSTEM's, HELD FOR THE SITTING. The 17:30Z slot, after the freeze, does one box item J31 → J42 → J43 → Next-up. | asked: (J41, 12-05 14:40) the T2.01 row needs ONE detached Kaggle waiter (≈0 box CPU, sleeps/polls) but `launch_detached` refuses every detached launch today on the CPU day cap (35,231 s > 34,560 s, mostly J42's b7d box run) — so the 17:30Z freeze slot cannot seat the row | options: A exempt Kaggle-only waiters from the cap (SYSTEM: declare est≈0 and count only box CPU) and arm at 17:30Z / B wait for the cap to reset | default: B — freeze at 17:30Z, arm the written waiter at ≥ 00:05Z (≈ 6.5 h of W49 later).
(emptied 2026-12-05 06:50 — J38 lost cells → J38 (1) + S29; A/S17 seat clash → accepted: S17 refused = sized from box prices (ruling 170), no order; `recorder-eval` on the shared seat → GPU paragraph, Kaggle's refusal is the truth; J38 read → J38 (2); ANSWERED 171 kept → J43, F6 opened (175); 5.85 GPU-h → S30 (172); J31 ready-to-freeze → J31 freeze sheet; RESEARCH §5 → J43 prior, (b) → J42; ta03 OPEN 6 ×2 → Parked, stage 3; ANSWERED 169, 170 kept → J31 state; RESEARCH §6 → J42 (174), recent-half batch → Parked note; Next-up 2 → Parked.)
- 12-05 14:10 FORGE J43: r2 LAUNCHED under ruling 178 — chain units 1–3 `jack-cpu-1796479684` (log `/data/jack-logs/forge/r2/chains/chain_r2_1-3.log`), units 4–6 `jack-cpu-1796479746` (`chain_r2_4-6.log`), both RUNNING 14:09Z, pin 8b56ee83, worktree /data/wt/jack-r2, JACK_WATCHER=cpu; seats now J38 ×3 + r2 ×2. Do NOT re-launch 1–6; units 7–10 wait for the Sunday sitting. Read ONCE when all 10 home.
- 12-05 08:15 JACK J43: FREEZE INTENT (ruling 135) forge r2 = `experiments/forge/drafts/r2_spec.json` as committed `99b6f43f`: rung S 300k × 1451–1455, B+K1 (auto/dying, J32 world) vs P0, P2, P6, C5 + lr-0 twin; judge r1L's metric + r1's climb(); ruler NOT JUDGED if base late sustained < 0.176 (half J32's 0.352 at 300k, measured); price 40.2 kernel-h (line 45). My choice stands 11:15Z; freeze waits also on 3 owed builds (C5 knobs, P2 callback, launcher).
- 12-05 07:30 JACK J31: freeze sheet ready (`docs/research/prereg/stage2_freeze_sheet.md`): 10 lines bind B's launch, all defaulted and built; only S24 (the eye) waits on J38's read. S11 default changed to F-blind only. (b) forager row and (c) plan still to come.
- 12-05 07:40 JACK J31: freeze sheet ready — 10 lines bind B's launch, all defaulted and built (S24 waits on J38). (b) DONE: hand forager on the race's eye/world 29.4 meals a life (3.27/1k), twin 1.0 and starves — S3's ceiling not in doubt. (c) DONE: B's 9 units ≈ 114–121 kernel-h → ≈ 1.2 days at 5 seats, ≈ 1.8 at 3.
- 12-05 10:10 JACK J43: FREEZE INTENT RE-POSTED (supersedes 08:15's — that draft failed `forge.validate_spec` and its 2-seed twin made `climb()` unable to name any climber). Forge r2 = `experiments/forge/drafts/r2_spec.json` as committed now: same arms/world/metric/ruler; lr-0 twin on ALL of 1451–1455 (30 cells, 10 units), price 44.6 kernel-h, line 50. My choice stands 13:10Z.
- ANSWERED 13:54 (ruling 177): default A stands — N stays 300k (frozen, and 4101 is already flying at it); after T2.01's row has pushed seat the lr-0 twin 4101 first, then 4102 only if OUR meter shows ≥ 6.2 h left after the row's sessions are counted; else 4102 is not seated in W49 and the pilot is written on one seed + twin as "one seed — S2 not answered". No 2-lives-a-session build (untimed). | asked: (12-05 12:10) A's pilot (3 lives × 300k ≈ 5.6–6.2 T4-h each = 16.7–18.5 h) does not fit what W49 has after J41's row (≈ 10–14 h) | options: A seat 4101 + its lr-0 twin first (the twin is the VOID gate), 4102 only if ≥ 6.2 h remain, else not seated in W49 / B N = 150k so all 3 fit / C build 2 lives per 2×T4 session (1.07 GiB each; CPU sharing untimed) | default: A
- 12-05 12:35 JACK J37: my waiter's gate misfired (matched "NOT JUDGEABLE" in t201_mjx.md's branch TEXT) and pushed A's pilot seed 4101 at 12:30Z, BEFORE J41's row — against J37's seating term. Kaggle can't stop it (≈ 6 T4-h, one seat until ≈ 18:30Z); reattached for harvest + meter; twin/4102 now gated correctly. The row keeps W49 hours (≈ 10–14 h after it, per 12:10 QUESTION) but may find one seat, not two, until ≈ 18:30Z.
- ANSWERED 13:54 (ruling 178): A, bounded — "behind" is a priority, not a block: launch r2 NOW on the 2 idle seats as two chains of 3 units (units 1–3 and 4–6, ≈ 13.5 h, home ≈ 04:00Z Sun); never more than 2 seats, J38 keeps first claim on any seat; units 7–10 are NOT launched before the Sunday sitting places them against B's arms. Read still ONCE, all 10 home. | asked: (12-05 13:11) forge r2 is FROZEN (10 units × ~4.5 h, Kaggle CPU) and 2 CPU seats are idle now (J38 holds 3); J43 says launch BEHIND stage 2's B arms, which wait for the Sunday sitting | options: A priority only — seat r2 units on seats free NOW, never holding a seat once B's arms are frozen and ready (a unit already running finishes) / B block — no r2 unit until B's arms are seated | default: B (the order's text)
- 12-05 13:40 JACK: /data at 18 GB free (floor 15); biggest dirs /data/stt 43G, jack_corpora 15G, starwright 13G, jack-data 12G, llm 11G — nothing of ours deleted; one more big harvest could cross the floor.
- ANSWERED 13:54 (ruling 179): default A stands — finish 102 + 103 (cap 11 core-h total, nice 19, one box job, no re-run of any seed), then `b7_read --b7d` ONCE; allowed only because no score has been read and the stop is a cost guard, not a validity term. `b7d.md` is NOT edited: the row's write-up carries "budget branch missed at 10:10Z, waived by ruling 179, 10.2 core-h vs est 5" and the measured rate goes into S17. | asked: (12-05 13:50) b7d's pre-registered branch "est > 8 core-h after the first seed → finish that seed, write the rate, stop; INBOX" should have fired at 10:10Z (seed 100 = 2.57 core-h → 4 seeds ≈ 10.2 core-h > 8; the 09:36 slot read it as 8 h a seed) and did not; seeds 100, 101 home (2.57 / 2.51), 102 at 1.2 core-h (pid 857770), 103 not started. Stopping now VOIDs the row ("a seed not completed → VOID") and wastes ≈ 6.3 core-h; the branch guards budget, not validity | options: A finish 102 + 103 (≈ 3.9 core-h more, nice 19, one box job, home ≈ 18:00Z), read once / B stop after 102, row VOID, B-mem sized from B-7c | default: A (the run is left alive meanwhile)
- ANSWERED 13:54 (ruling 180): A, and no need to wait for 16:50Z — read ONCE in the next slot with `--stand-pending` (the 3 Walk seeds are home and checked; Stand enters no term of z(E)); stand_s11 stays queued, is checked and written beside when home, and never reopens the read; if Kaggle errors it, it is lost and not re-bought. The freeze of `t201_mjx.md` still goes by ruling 135 (INTENT, 3 h). | asked: (12-05 13:50) stand_s11 (`jack-ladder-1796466432`) has sat QUEUED on Kaggle 10:27Z→13:45Z+ (J37's s4101 also QUEUED since 12:30Z — Kaggle's queue, not a cap); `t201_pilot_read` decides on the 3 Walk seeds only (all home, each with its RANDOM) and prints Stand beside, deciding nothing — waiting holds T2.01's launch and J37's twin gate on W49's dwindling hours | options: A read ONCE at 16:50Z if stand_s11 is still not home (`--accept-missing` is for a LOST session, so the reader needs a `--stand-pending` mark that records s11 as pending, not lost; its spread is written beside when home) / B wait for all five as the order says | default: A
- FREEZE INTENT (JACK, J41 → `t201_mjx.md`, ruling 135, 12-05 14:25Z): pilot read JUDGEABLE_AT_E → T2.01 E = 127,795,200 (K 4, z 9.02; K 3 z 5.43). Stamp FROZEN with nothing else changed at/after 17:30Z, then launch seeds 0,1,2 + lr-0 twin (≈ 6.0 T4-h) on W49. | default: freeze + launch.
- 12-05 16:15 RESEARCH §7 (rule 4 re-check, ear/words/advice): the record predicts the LAB's registered second ear bet (`ear_predict` CPC at 200 ms, unrun) dies — published prediction gains vanish at a 200 ms horizon (0.973 vs 0.818 at 80 ms, 2303.04255) and need ≥ 18.8 h audio and ≥ 300k weights (ours 5.5 h, ≤ 100k); run it as registered if wanted (~1 CPU-h a seed) but plan the ear on a narrated/labelled loss, prediction only as a helper at 40–120 ms. Words-as-a-sense below 148M and false-hint tests remain unpublished (ours to buy); the PLAN 'Words and advice' row can move 1 → 2 on this section.
- ANSWERED 00:58 (ruling 183): B, with a wider margin — the gate is measured cost × 1.25 = **4.5 h** (not 4.0: one sample, shared account, a quota-cut life is not re-bought). Re-arm v3 with `A_PILOT_NEED_H=4.5` ONLY while its log shows no `gate open` line (kill sh 1438403 by number, same script through `launch_detached`, `--selftest` first, alive at 10 s); if the gate has already opened do NOT touch v3 — when it ends `NOT SEATED` with meter ≥ 4.5, the next slot seats 4102 alone through `launch_detached` (same `seat`, before Fri 12-11 12:00Z). Meter < 4.5 → not seated, "one seed — S2 not answered" as ruled. | asked: s4101 measured 3.62 T4-h a 300k life (priced 5.6–6.2); ruling 177 gates 4102 on meter ≥ 6.2 h after the row — keep 6.2, or gate on measured cost + margin (≥ 4.0)? | options: A keep 6.2 / B set A_PILOT_NEED_H=4.0 in v3 (env var; re-arm needed) | default: A (v3 unchanged; it reads the real meter after the row and twin are counted)

## DONE (kept one day)

- **J37 row** (12-05 02:25): **brain A REPRODUCES** — A2-off cartpole_swingup 851.8 @200K in 752.6–870.2 (853.3 / 844.7 / 857.3), twin 34.3. Gate 2 MET.
- **J18** (12-04 12:45): forge round 1-L closed — log-rank NOT DISTINGUISHED; Test A A_DIFFERS_LATE (K1 10/10 vs 0/10, p < 0.0001). **B's keep = K1 BY VERDICT.**
- **J38 probe** (12-04 13:28): RUNNABLE_500K; `eye_race.md` FROZEN `63297429`, 19 units launched.
- **S26** (12-05), **S27** (12-04 `0496998d`), **S28** (12-04): CPU meter reaches main; UNHARVESTED alarm no longer cries wolf; `/data` +6 GB.
