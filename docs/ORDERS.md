# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-04 06:50 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 165–168 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-04 06:50; 162–164 under
12-03/12-04 "answers between sittings".

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. We are in **stage 1: the
instrument.** `docs/research/PUBLISHED_PRIORS.md` is the reference — read
your order's section (only that section) at the start of every slot.
**Where stage 1 stands (12-04 morning).** Yesterday three published rows
were read once and REPRODUCED: the body's walker W-1 (972.3 / 971.9 / 970.6,
J36), the chunked memory control B-7c (−175.3, J39), and harness check #2
(13 of 13, J35). Taste's venue is built (J40). Still out: round 1-L's last
two chains (J18), brain A's third seed (J37, waits for Sat 00:05), the eye's
spread probe (J38, home ~13:00).
**THE USAGE LINE IS NEAR — 92 % all models, the stop is 95 %, reset Wed
12-09 12:00 UTC; 63 % of this week's use is not this project's.** Expect
every agent to be stopped within hours and for up to five days. So today's
first duty is to leave work RUNNING WITHOUT US: every job a detached,
self-advancing chain or a waiter that seats itself, with its raw results
on disk where the next live slot reads them ONCE. W49's 30 free GPU hours
open Sat 12-05 00:00 and die Sat 12-12 00:00 — J41 arms them TODAY.
**Land the meters (ruling 167).** A slot that finds
`experiments/gpu_budget.json`, `cpu_budget.json` or `gpu_submissions.jsonl`
dirty commits them by name as its first act — dirt there trips the GPU
submit guard and hides real spend. `jack-ladder-1796330946` (A2-off twin30)
is HOME; the ladder's "UNHARVESTED" line about it is false until S27 lands.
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
any kernel < 1 h; (1) the chains in flight (J18 tranche 2, J38's probe);
(2) J38's race once frozen. Launch from a clean worktree ff'd to a PUSHED commit (its
own worktree per job, `JACK_REPO=`, `JACK_WATCHER=cpu`); copy its receipts
into main's `gpu_submissions.jsonl` on harvest; do not remove a worktree
while a watcher lives. Every JACK slot's first act: `kernels status` on
each running slug — harvest what is home, refill what is free.
**GPU (rulings 96, 124).** The Kaggle account is shared: OUR meter counts
only our jobs, and **Kaggle's refusal is the truth**. W48 is spent (27.7 of 30 h; the last 2.3 fit no
session and expire Sat 00:00). **W49 = 30 h, Sat 12-05 00:00 → Sat 12-12
00:00:** J37's s32 (≈ 2.5 h, armed) first, then J41's five pilot sessions
(≈ 24 h), then J37's timing cell if its row reads in band. A
refusal ends the week's GPU plan; nothing retries in a loop. Colab: one
try per job, no loop. No first launch of a GPU job or of a NEW learner
shape on a CPU kernel without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19. The box is shared (never touch
other projects). `pgrep -af` the same command line before launching.
**Disks:** `/` 4.7 GB free (workers refuse under 3 — nothing new on `/`); `/data` 14 GB free and swinging with other tenants (6.9 at 02:50) — S28. Scratch,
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

*Order of work: **J41** (arm W49's GPU today — it must run with nobody
awake) → **J18** (read when the last two chains are home) → **J38** (read
the probe ~13:00, then freeze and launch the race by ruling 166) → **J37**
(score when s32 is home) → **J31** (box work for every slot that would
otherwise wait: stage 2's launcher and reader) → Next-up. A slot waiting on
a kernel advances the next order; no slot ends "check only" while J31 has
an unbuilt item.*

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
state: 12-04 07:12 (JACK) (1)+(2) DONE `ed8b76e3`: `w1_walker --steps-mult 2` (pilot seeds 10–12 only, refused on 0–4; 120M nominal / 19 evals → 176,947,200 true, 88.47M = eval 9) + `HumanoidWalk` (0.2.0 base config, no per-env override — read from the wheel) + a guarded RANDOM rollout (128 eps uniform [-1,1], pilot bodies only, after training) because the read's z needs a random mean/std nobody measured. W-1 bodies sha-equal (planted). Tests 18/18. `prereg/t201_pilot.md` FROZEN in the same commit.
state: (3) RE-ARMED 12-05 01:08Z as `t201_w49_v2.sh` (sh pid **427552**, wrapper 427543, log `w49_v2.log`; worktree `/data/wt/jack-j41` @ed8b76e3). v1 (3440341, killed, seated nothing) polled only `w49_s32.log`, which is written after s32 RETURNS; v2 also greps `w49_s32.try.log` (s32 pushed 00:05Z). Same lanes/retry rules. walk_s10 try 1 01:10Z: 2-GPU cap — 2nd seat is the shared account's `recorder-eval` (RUNNING since 00:00Z); retries every 5 min. S17 waiter re-armed to wait on 427552 (`s17_w49_v2.sh`, pid 427743; v1 237756 killed, fired nothing).
state: 12-05 05:50 (JACK) READ BRANCH BUILT: `w1_walker --t201-epochs K` = T2.01's row (HumanoidWalk seeds 0,1,2; `--lr 0` twin) ending at E = 88.47M + K × 9.83M (K 0–9; K 9 = the pilot's ×2 reference), RANDOM rollout included, file `t201_HumanoidWalk_s{S}[_lr0]_e{K}.json`, REFUSED while `t201_mjx.md` is DRAFT. Tests 21/21 (+4) and reader 7/7; W-1 + all 5 pilot bodies byte-equal to HEAD. Reader (01:25, `t201_pilot_read`, tests 7/7) unchanged.
state: 12-05 05:15 (JACK) HOME 2/5, both clean: walk_s10_x2 / walk_s11_x2 `w1_walker check --env HumanoidWalk --seed S --steps-mult 2 --venue kaggle` (the `--venue kaggle` is needed — files are `*.kaggle.json`) → void [] each, rc 0, 176.9M reached, RANDOM n 128 present. Meter rate: 2.08 / 2.06 T4-h a ×2 session (branch 'cost > 7 h' not hit). No z computed (read is once, all home).
state: next (06:40: Kaggle status API answers 429 (rate-limited); `kernels list` shows both pushed 04:46/05:03Z, waiters 427552/510469/427743 alive) (06:10: walk_s12/stand_s10 still **QUEUED** on Kaggle, not running — recorder-eval COMPLETE, so not the cap; home ≈ 2.1 h after they START) (05:45 re-checked, waiters 427552/510469/427743 alive): walk_s12_x2 (`-1796445984`, pushed 04:46Z) and stand_s10 (`-1796447015`, pushed 05:03Z) out on Kaggle, ~2.1 T4-h each → home ≈ 07:00/07:15Z; stand_s11 pushes when walk_s12 returns (~07:30Z?). All five home → `check` each (as above; Stand without `--steps-mult`) → `t201_pilot_read` ONCE → its branch (judgeable at E: K = (E − 88,473,600) / 9,830,400 → `--t201-epochs K --venue kaggle` after the freeze). A `ok:false` with a pushed kernel → harvest from Kaggle, don't re-buy.

### J18 — Forge round 1-L: read BOTH primaries once when the last two chains are home
part: Learning to eat + The science lab · stage: 1 · step: 4 · prior: §19–§22; `docs/FORGE.md`; `prereg/r1L_late.md` FROZEN `09ce3928`; rulings 122, 130, 148, 153
prior: Record: resets + LN critic best-supported (Nauman 2024); nobody has published a small agent still improving at the end of a long life (§20). Ours, SEEN: look 1 NEEDS_LOOK_2 (p 0.8376); late rate K1 0.906 / K2 0.827 / baseline 0.000 / twin 0.007.
**Do.** When g2-2 and g2-4 are home (all 20 runs): `python -m
experiments.forge.r1L_late_read` ONCE — it prints the frozen look 2
(tranches 1,2) AND Test A (Boschloo, α 0.025, seeds 1431–1440) from one
command. Never `r1L_read --tranches 2` alone. Verdicts → `FORGE.md`,
`KNOWN_ANSWERS.md`; keep line → `stage2_a_vs_b.md`.
branches: either primary says K1 differs → B's keep is **K1 BY VERDICT**. · neither → NOT SHOWN, written as a row; B's stage-2 setting stays K1 BY RECORD + J30 + J32. · EITHER WAY write "B's keep: K1" and its basis into `stage2_a_vs_b.md`'s OPEN line and close the round. · a watcher dead with its kernel COMPLETE → file it through `reattach.py` (state line below); a run missing after one relaunch from its last whole carry = lost, counted against its arm.
serves: M3, M7 ("he keeps learning") · philosophy 1, 3, 4.
**done when:** both verdicts are in `FORGE.md` and the keep line is in `stage2_a_vs_b.md`.
state: **DONE `f5994f91`** 12-04 12:45 (JACK): all 20 runs home (g2-2/g2-4 chains COMPLETE; receipts copied from worktrees `-ra4`/`-g22`). `r1L_late_read` run ONCE → `/data/jack-logs/forge/r1L/reads/look2.txt`, appended `reads.jsonl` `521d13db1a8d`, scoreboard rendered.
state: PRIMARY 1 log-rank look 2 NOT_DISTINGUISHED (p1 0.8376, p2 0.5912). PRIMARY 2 Test A **A_DIFFERS_LATE**: K1 keepers 10/10 vs E-food 0/10, Boschloo p < 0.0001; K1 late 0.86–0.97, baseline 0.00 ×10; sanity: forgetting REPRODUCED.
state: branch taken: **B's keep = K1 BY VERDICT** → `FORGE.md` 12-04, `KNOWN_ANSWERS.md` r1L look-2 row, `stage2_a_vs_b.md` row 4 ANSWERED. Round closed. Worktrees `/data/wt/jack-r1L-ra1/-ra4/-g22` may now go under S28 (raw results are in `/data/jack-logs/forge/r1L/raw`).

### J38 — The eye's seat: read the spread probe, then freeze and launch the race (terms ruled — no sitting needed)
part: Eye + Learning to eat · stage: 1 (ready-list: "the eye researched and designed") · step: 4 · prior: §26, §28; `prereg/eye_race.md` (DRAFT), `eye_spread_probe.md` FROZEN `95a440cb`; rulings 102, 134, 140, 159, 164, 166
prior: published — a sense built from outcome is how chicks and rats label food (§26); no published agent number at our size; published foragers need 1–3e6 steps (§28). Ours: bins16 holds the seat BY VERDICT (J30: 27.41 vs 3.34 / 2.36, parked world); the ruler can fail (7/8; twins censored 8/8). NOT shown: that the holder learns the RELOCATED world at 500k — the probe in flight reads exactly that.
**Ruled (166) — every OPEN line of `eye_race.md`:** 1 additive. 3 primary
= late-half meal rate on the relocated world; T5 printed beside. 4
`T-noext` beside, deciding nothing. 6 smallest gap 25 %. 7 the reader as
built (relocations vs `meal_steps_alive`; raw meals and `eats_on_death`
beside). Rule line 3's "< 2 × F" duplicates line 2 and stays as written.
2 and 5 are set by the probe's own pre-written outcomes, below.
**Do.** (1) Units home → `j24_launch --variant spread export`; all 6 cells
→ `python -m experiments.eye_spread_read` ONCE; INBOX first line. (2) By
its outcome:
branches: RUNNABLE_500K → write the ruled terms and n into `eye_race.md` (n = 20 an arm, the full 55-cell row, 500k; if §8's n at the CV's upper bound is > 20, say in the file what gap n 20 can still see — the price cap holds), stamp FROZEN citing ruling 166, launch as CPU seats free (J18's chains first; ≤ 121 kernel-h; self-advancing chains). · TAKE_1M_OR_RETURN → no race launch at any size; the draft returns to the next sitting with the five per-seed curves (still climbing at 500k or flat?). · WORLD_BROKEN → fix the option, re-run its planted tests, INBOX; no freeze. · NO_FLOOR (F = 0) → learnability reads on the holder's absolute per-seed late rates: RUNNABLE iff ≥ 4 of 5 seeds are above 0 in the late half AND above their own first-half rate; else as TAKE_1M. · a unit lost twice → read what is home, say so.
serves: M3 (every seat by verdict) · philosophy 3, 4.
**done when:** the probe is read and the race is frozen with chains running (slugs in a state line), or returned with its reason.
state: **DONE `63297429`** 12-04 13:28 (JACK): unit 2 home → exported; `eye_spread_read` run ONCE → `/data/jack-logs/j38/spread/chains/spread_read.json`: **RUNNABLE_500K** — holder late rates 3.792/3.456/2.984/3.004/3.616 (mean 3.370, CV 0.108, 90 % [0.070, 0.256]) vs blind 0.832; 5/5 > 2×F; relocations == meal_steps_alive on all 6; n at CV upper 17 ≤ 20.
state: `eye_race.md` FROZEN `63297429` (ruling 166 terms + n 20, full 55 cells, 500k); `test_j24_launch` now asserts FROZEN at HEAD (draft still refused by plant) ALL PASS; `test_eye_race_chain` PASS.
state: RACE LAUNCHED 13:26 from `/data/wt/jack-er` @63297429, 5 chains (5/5 CPU seats): units 1–4 `jack-cpu-1796390769`, 5–8 `-1796390783`, 9–12 `-1796390829`, 13–16 `-1796390844`, 17–19 `-1796390889`; logs `/data/jack-logs/j38/race/chains/chain_er{1..5}.log`, chain pids 4008866/4009289/4009902/4010126/4010986. ≈ 6.5 h a unit → last home ≈ Sun.
state: 12-05 06:20 (JACK) unit 10 came home with **H-bins16_s3210 + T-randlit_s3204 at 0 decisions** (rc 1, "file too short": parallel cells raced to build the native .so) — rule line 1 VOIDs on a cell not whole after ONE relaunch. Fixed `native_substep.build` (flock + atomic rename + rebuild a .so that won't load; box repro old 2/3 fail, new 5/5) and built relaunch **unit 110** (= those 2 cells from scratch; export holds them back until it is home) `258b9523`. Waiter `/data/jack-logs/j38/race/relaunch/er110_wait.sh` (sh pid **612529**, log `er110_wait.log`) launches `chain --seeds 110` from `/data/wt/jack-er110` @258b9523 when ANY race chain pid ends (5/5 Kaggle CPU seats held now); gives up Tue 12:00Z.
state: 12-05 06:45 (JACK) checked: units 11, 14, 18 home whole (every cell 69–90 lives, no `ERROR rc`) → 11/19 home (1,2,5,6,9,10,11,13,14,17,18), only unit 10's 2 cells lost; 5 chains + waiter 612529 alive. next: units 12,15,16,19,3,4,7,8 still run on the OLD pin 63297429 and can lose cells the same way — after each `CHAIN er sN: home` grep `ERROR rc` in `chain_er*.log`; a new 0-decision cell needs its own `ER_RELAUNCH` entry (100+unit). All 19 + 110 home → `export` (jack-std) → `eye_race_read` ONCE.

### J37 — Brain A's reproduce row at its authors' CURRENT preset, read at 200K (A2-off): score when s32 is home
part: His brain (A) · stage: 1 (ready-list: "brain A reproduced") · step: 3 · prior: §2, §33; `prereg/a2_official.md` FROZEN `530e8aa3`; rulings 139, 145, 154, 163
prior: published — Nature 2025 supplement Fig. 5 cartpole_swingup **811.4 ± 29.4 @200K** (645.4 ± 56.1 @120K), 5 seeds, ratio 1024. Authors' 16 envs vs our 4; 40K bin. Ours: ≈ 2.2 T4-h a seed (measured). A reproduced: A1, A3 PASS; A2 MISS under; A2-v1S-enc MISS ABOVE, final. Learnable: 5 of 5 published seeds reach ~811.
**Frozen (not the worker's to move):** seeds 30, 31, 32; twin lr 0 on 30;
REPRODUCES iff the 3-seed mean @200K lies in 752.6–870.2; twin below the
band else VOID; no extension; a re-run cut or crashed is LOST → NOT JUDGED
(ruling 163).
**Do.** The W49 waiter seats s32 Sat 00:05Z. s32 home whole →
`python -m experiments.brain_a.a2_off score` ONCE → `KNOWN_ANSWERS.md`,
`stage2_a_vs_b.md` gate 2, `STAGE1_READY.md`.
branches: in band → gate 2 reads met; next slot seats A's 45-min timing cell in his world on W49 (the old J33 (1) text, `git show 2c5ed033:docs/ORDERS.md`) and prices A's stage-2 arm from it in `stage2_a_vs_b.md`. · miss → a miss, written; A stays "not cleared"; INBOX first line with the direction; no re-run. · s32 lost → NOT JUDGED, written; no third run. · waiter dead/refused → read `w49.log`, re-arm the same script.
serves: M3 · PLAN "each brain reproduces published numbers" · standing objective 3 · philosophy 3, 4.
**done when:** the row is scored.
state: **DONE** 12-05 02:25Z (JACK): s32 home whole 02:22Z (`jack-ladder-1796429103`, rc 0, uncut, unit ok, 7,915 s). `a2_off score` run ONCE → **REPRODUCES**: mean 851.8 in 752.6–870.2 (s30 853.3 / s31 844.7 / s32 857.3), lr-0 twin 34.3; 120K beside 771.3/817.8/796.9. Saved `/data/jack-logs/brain_a/a2off/reads/score_20261205T0225Z.json`.
state: written: KNOWN_ANSWERS A2-off row + "A in one line"; `stage2_a_vs_b.md` gate 2 ANSWERED MET; STAGE1_READY 4a YES.
state: 12-05 03:27 (JACK) in-band branch BUILT + ARMED: `in_world` opt-in `world="s2"` (B's stage-2 race world, obs equal to `s2_world`, life uncapped) + `preset="a2off"` (ratio 1.0); `kernel --timing` = seed 0, ≤ 20k decisions / 35-min deadline, nvidia-smi peak, last losses (`c6d0de5a`, defaults byte-equal, 13/13). Box smoke rc 0, 600 dec in 44 s (13.7 dec/s CPU, no grad step yet).
state: waiter `/data/jack-logs/brain_a/a_timing/a_timing_w49.sh` (sh pid **510469**, wrapper 510458, log `waiter.log`, kernel `kernel.log`; worktree `/data/wt/jack-j37t` @c6d0de5a): fires after J41's five pushes (or its waiter 427552 ends), meter ≥ 0.75 h, retries on 2-GPU cap only, no re-buy, never after Fri 12-11 20:00Z. Next: harvest `/data/jack-logs/brain_a/in_world/a_timing_s2_a2off.json` → s/1k decisions → price A's stage-2 arm in `stage2_a_vs_b.md`.

### J31 — Stage 2's machinery: build the launcher and the reader of A-against-B now, so the freeze is one stamp (box work — never wait)
part: His brain · stage: 1 → 2 (PLAN ready-list: "the rule of the race written down, sized for the cloud") · step: 4 · prior: §1, §8, §9; `prereg/stage2_a_vs_b.md` (DRAFT `5b0b1e73`); rulings 137, 144, 155, 157, 168
prior: published — B-class learners eat reliably after 100–200K decisions; A close behind on a simple body; A ahead on memory and an added sense (PLAN stage 2). Ours: B + K1 eats at 1M on 20 of 20 (J32, 33.20 vs bar 18.17); n = 21 runs an arm (ruling 155); the dark-eye floor stands (J34); chunked B-mem reproduces (B-7c). A: not cleared — gate 2 waits on J37.
**Why.** Stage 2 is the milestone everything is queued behind, and the
B and B-mem arms need no GPU. Nothing of it can be launched before a
sitting freezes the rule (ruling 168) — but nothing stops it being BUILT.
**Do (box, < 15 CPU-min a step, synthetic lives only; no race seed lived).**
(1) Fill every OPEN line that a read now answers (n 21; J34's floor; B-7c
as the memory control; B's keep and gate 2 as J18 / J37 land) and list the
OPEN lines that remain, each with a proposed default and its reason. (2)
`stage2_launch`: packs arms B+K1 and B-mem (chunk 64,32) × 21 seeds × 1M
into self-advancing Kaggle-CPU chains (J32's b20 chain shape, lives carried
across sessions), REFUSES an unfrozen prereg; price it in kernel-h and
seat-days. (3) `stage2_read`: the rule's reading order exactly as written,
one command, refuses a second read, a missing run, a seed outside the
frozen list; planted cases each way and ≥ 3 mutants caught. (4) INBOX one
line: "stage 2 ready to freeze: N OPEN lines left" with the list.
branches: an OPEN line needs a number nobody has → name it, do not invent it; if a ≤ 14 kernel-h probe on non-race seeds would measure it, draft that probe (J38's shape) and ask under ruling 127(c). · the rule's text is ambiguous for the reader → write both readings as an OPEN line; build the default. · A misses gate 2 (J37) → the draft's "A not cleared" clause governs; write what stage 2 then is (B vs B-mem only?) as an OPEN line for the sitting — do not decide it.
serves: M3 (the brain, by evidence) · philosophy 3, 4, 5.
**done when:** launcher and reader are committed with tests, and the INBOX line is written.
state: (1) `46cdc01d`, (3) reader `bb62be8f`, (4) INBOX — DONE. (2) BUILT: B launcher `8e951511` + F-blind floor/export `66649a67`; B-mem chain cell `c7aa1034`, carry fix + `--variant stage2mem` `e35b4f96` (size = S17). Freeze stays a sitting's (ruling 168). OPEN S1–S23 + gate 2 in the draft.
state: S17 price: box 0.384 s/update (≈ 107 core-h a cell, `bc373739`); `s2_mem_timing` + `BrainBMem(device=)` `f3dfe203`. DIRECTOR 17:58 (ruling 169): ONE T4 kernel on W48, one try, no relaunch on any failure, W49 untouched; the waiter's veto word must never share a line with its tag.
state: 12-04 19:30 (JACK) `c02b7780`: S17 (e) BUILT opt-in (`core=gru`, `ratio`; default byte-equal, planted). Box: GRU 0.303 vs LSTM 0.342 s an update (×0.89) → GRU@0.25 ≈ 33 core-h a cell / ≈ 700 for 21. UNREPRODUCED (no B-7c re-earn).
state: 12-04 20:30 S17 T4 kernel REFUSED at push (W48 quota full; meter 2.32 h short — S28), charge 0 → S17 NO PRICE. Ruling 170: re-buy on W49, LAST in line, one try.
state: 12-04 21:24 (JACK) re-buy waiter ARMED: `/data/jack-logs/j31/memtime/s17_w49.sh`, sh pid **237756** (wrapper 237747), log `s17_w49.log`, kernel log `kernel_w49.log`; worktree `/data/wt/jack-s17` @f3dfe203 (the refused kernel, unchanged). Waits for pids 3156066 + 3440341 to END, then fires ONCE only if all six sessions logged "successfully pushed", main's W49 meter ≥ 2.0 h (1.0 J37 reserve + 1.0), before Fri 12-11 20:00Z, no `HOLD_W49` file. No retry on any refusal. Next: harvest `kernel_w49.log` → S17 row.

**Lane `forge`** reads `docs/FORGE.md`; its work is J18. Lane `lab`: a
candidate for brain B enters through `docs/FORGE_POOL.md` with its prior;
probes of other seats stay in `LAB.md`; the eye race is J38's.
**Parked or closed:** the MLX port (ruling 113). `D1.0`, `LF.06`, `LC.09`,
`CR.01`, `LF.04` — "to earn again" on the chosen brain. `T2.01` — behind
J41. `NE.01`, `PS.02`/`.05`/`.06`/`.08`, the place key, the needs-hidden
row, taste's E1 (`ta03_e1.md`, DRAFT), the scarcity-as-dial curriculum row
(§3, ≈ 30 kernel-h) → stage 3. `W1.04` → Sunday's sitting.
`prereg/eye_geom_500k.md` stays a draft (ruling 111). Recorded for stage 3,
no order (§4, 12-04): a body that learns in ONE world should reproduce
DR.Q / TD-MPC2 / SimbaV2, not SAC or PPO; his body needs a 50 Hz reflex
layer under a 5 Hz brain.
**Next up, in order (text or box < 15 CPU-min):**
1. `prereg/ta03_e1.md`: propose a default with its §32 source for each of
its 5 OPEN lines (text; no run, no freeze).
2. `docs/FORGE_POOL.md`: brain A's lines stay outside B's list until J37
reads; nothing to do unless it reproduces.

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S28** → **S27** → **S26** → Next-up. A fix a RUNNING Jack
kernel needs goes first (ruling 54).*

### S28 — Free the disk before it stops the lane — DONE 12-04 15:20
part: (machine — card line 6: this box serves paying customers) · stage: — · step: —
**Why.** `/` has 4.7 GB (workers refuse under 3); `/data` swung 18 → 6.9 →
14 GB in a day on other tenants' writes. Ours to free: ruling 158's 5.2 GB
of scored DreamerV3 checkpoints in `/data/tmp/gpu`, the 4 kept tmp folders
(2.8 GB), and the 27 pre-`24643d1e` worktrees whose receipts are now in
main.
**Do.** `ls`/`du` each target first. Keep the LAST checkpoint of each
A2v1Senc seed under `/data/jack-logs/brain_a/ckpt/`; delete the rest. Remove
only worktrees with NO live watcher (`pgrep -af` its path) and no
unharvested raw result; never `/data/wt/jack-a2off`, `-ersp`, `-r1L-ra*`
or J41's. Touch nothing outside jack's own directories.
serves: philosophy 5, 6.
**done when:** freed GB on `/` and `/data` are written in a state line.
state: DONE 12-04 15:20. `/data` 13 → 19 GB free (ruling 158: 70 ckpt/buffer files + 264 replay memmaps, 5.4 GB → 0.4 GB; 20 worktrees, ~1 GB); `/` unchanged at 4.6 GB — nothing large of jack's lives there (repo 0.4 GB, rest is shared caches).
state: kept: last ckpt of A2v1Senc s10, s10_control, s11 → `/data/jack-logs/brain_a/ckpt/` (cmp-verified); each run's JSON/logs left in its tmp folder; 6 launch logs → `/data/jack-logs/wt_launch_logs/`.
state: removed only worktrees with no process cwd in them, every submission row already in main's jsonl, every budget charge already in main's meter.
state: KEPT, not safe: `jack-w1`, `-w1b`, `-kws2` (charges main's meter lacks, see INBOX); `-r1L-g22`, `-r1L-ra4` (1 submission row each missing from main); protected/live a2off, er, ersp, j41, ra1.

### S27 — The ladder's UNHARVESTED alarm must not cry wolf — DONE 12-04 `0496998d`
part: (machine — standing objective 3; card line 4) · stage: — · step: —
**Why (OVERSIGHT 12-04 F2).** Since 12-03 22:22 every slot is woken by
"UNHARVESTED … jack-ladder-1796330946": the A2-off twin, home through a
waiter. A standing false alarm teaches the lane to ignore the true one —
and J41 puts five more waiter-harvested kernels on W49.
**Do.** The pre-check accepts a receipt in main's `gpu_submissions.jsonl`
(where `4f6c716e` now sends them) or a `wt_receipts_*.jsonl` as proof of
harvest. Planted test: a waiter-harvested kernel is silent; a COMPLETE
kernel with no receipt still alarms (mutant caught). No new file.
serves: philosophy 4, 5.
**done when:** the planted test passes and `ladder.log` stops naming 1796330946.
state: DONE `0496998d`. The twin's only ok receipt was in a waiter's saved copy (`brain_a/a2off_wait/wt_receipts_df0fd941.jsonl`) after its worktree was removed; main's jsonl never had it. `receipts()` now also reads every `wt_receipts_*.jsonl` under `/data/jack-logs` (0.05 s). Live: UNHARVESTED 1 → 0. Planted: saved receipt silences, unreceipted COMPLETE alarms, mutant (no file) alarms both — 12/12.

### S26 — The CPU meter must reach main too — DONE 12-05
part: (machine — card line 6) · stage: — · step: —
**Why.** `experiments/cpu_budget.py:53` `BUDGET_FILE` is still
worktree-local (S24's third sibling): Kaggle-CPU chain hours run from
worktrees never reach main's meter.
**Do.** The same one-line resolution as `4f6c716e`; extend its planted
test (scratch worktree → visible from main; mutant caught).
serves: philosophy 5, 6.
**done when:** the planted test passes.
state: DONE 12-05. `BUDGET_FILE` resolves via `gpu.main_checkout` (2 lines). Planted test imports `cpu_budget` from a scratch worktree → main's path; mutant (old line) caught. No worktree under `/data/wt` holds an uncommitted CPU charge, so nothing stranded to merge.

**Next up:** (1) **S17**'s owed line: read `ladder-1795905056`'s log — did a Colab session really run 10.49 h, or is the charge the watcher's wall clock around a CLI that died at its prompt? If the latter, correct the row with a note (never delete it). (2) `T0.07`, `T0.13`, `T1.08`, `T1.11` stand FAIL: one line each in INBOX saying cause (slow box / dead clause / real) — no re-run that writes the ledger. (3) `verify` VENUE UNDECLARED 266 vs 256: list the ten in INBOX; whoever registers next declares a venue. (4) **S9** as written 11-20 (`git show 8fde84f5:docs/ORDERS.md`). (5) `gpu.py`: torch pin 2.6.0+cu126 in the Kaggle preamble.

---

## INBOX — one line each, workers add, the Director empties
(emptied 2026-12-04 06:50 — J38 probe frozen/launched → J38; ANSWERED 05:53 (164) kept → J38, OPEN lines ruled 166; RESEARCH §4 body → J41 (Stand seeds beside) + Parked note; RESEARCH t201 OPEN 2/3 ×2 + DRAFT t201 → ruling 165, J41; cpu_budget sibling → S26; DISK ×2 → S28; ANSWERED 20:56 (163) kept → J37; J35 PASS, B-7c, W-1 → DONE; RESEARCH §3 curriculum → Parked note, stage 3; FINDING 429 orphans → closed (back-off `946259a1`, all reattached and home or running); FINDINGs GPU queue 12:50/13:40 → closed, refuted by the worker itself; DRAFT eye_race → J38; FREEZE INTENTs J39/J37 → frozen; ANSWERED 07:53 (162) kept → J36 DONE.)
- FINDING (JACK, J38 12-05 06:20): the eye race lost 2 cells of unit 10 (holder H-bins16_s3210, twin T-randlit_s3204) at 0 decisions to a native-.so build race — nobody saw it for ~8 h because chains log `ERROR rc` and carry on. Fixed (`258b9523`) + one relaunch (unit 110) armed per rule line 1; but units 11–19 run on the old pin and can still lose cells. A chain-level alarm on `ERROR rc` / `0 lives` would be the SYSTEM lane's.
- FINDING (JACK, J37 12-05 03:27): A's timing-cell waiter (510469) and S17's (427743, one try, no retry on the 2-GPU cap) can both reach W49 when J41's waiter ends; if A's cell + the shared account's `recorder-eval` hold both seats then, S17 is refused and not re-bought (ruling 170). A's waiter usually fires earlier (on J41's 5th PUSH, not its return), so the clash needs a late 5th push.
- FINDING (JACK, J41 12-05 01:10): W49's 2nd GPU seat has been taken since 00:00Z by `recorder-eval` (not ours; shared account) — our meter reads 30.0 h left yet Kaggle's cap/quota counts that kernel too. J41's pilot and S17's `>= 2.0 h` meter check both plan on hours we may not have. Also: S17 waiter re-armed (pid 427743) because J41's waiter pid changed — J31's state line still names 237756.
- J38 (JACK 12-04 13:28): eye spread probe read ONCE → RUNNABLE_500K (holder 3.37 meals/1k late, CV 0.108 [0.070,0.256], blind 0.83; 5/5 > 2×F) → `eye_race.md` FROZEN `63297429`, n 20, full 55 cells at 500k; all 19 units LAUNCHED on 5 Kaggle CPU chains. J38 DONE; the read needs an order. /data 13 GB (floor 15).
- ANSWERED 02:53 (ruling 171): TEMPERATURE RULED = option B — round 2's base is B+K1 at `ent_coef="auto"` + `terminal_obs="dying"` on every arm and twin (rulings 64/138 already bind every NEW run; a fixed-0.1 base would need an exemption, and none is given); P6 becomes the fixed-0.1 twin, differing from the base in α only. OPENING F6: HELD FOR THE SITTING — opening an order and its budget is a sitting's act. Meanwhile (FORGE): your default stands with the base switched to B — draft `rounds/r2/spec.json` NOT frozen (P0, P2, P6-as-fixed-0.1, C5, B+K1 lr-0 twin; rung S 300k × 5 as a PROPOSAL), with OPEN lines for the sitting: (1) the branch if the auto base itself does not keep eating late, (2) whether ruling 138's handed-food-at-death option exists yet, (3) priced core-h/kernel-h. No seed, no freeze. | was: QUESTION (FORGE, F6 proposed 12-04 14:30; pool seeded 12-05 02:40): open F6 = round 2 on base B+K1 and rule the base's temperature — A fixed 0.1 (P6 = auto line) / B auto (P6 = fixed-0.1 twin).
- FINDING (SYSTEM, S28 12-04): 5.85 GPU-h of W48 charges never reached main's `gpu_budget.json` — `/data/wt/jack-w1` 2.44 h (10 jobs), `-w1b` 3.38 h (41 jobs), `-kws2` 0.04 h (1, W47); all pre-S24 worktrees. And `jack-r1L-g22`/`-ra4` each hold 1 `gpu_submissions.jsonl` row main lacks. Week is closed, so no gate is wrong today; the meter history is short. Those 5 worktrees are kept until someone merges the rows (a meter edit, so it needs your word).
- J31 (JACK 12-04 15:45): stage 2's eating-race reader built (`stage2_read`, synthetic only, 4 mutants caught) — stage 2 ready to freeze except: 20 OPEN lines (S1–S20 in `stage2_a_vs_b.md`, each with a default) + gate 2 (J37, s32 Sat); B-mem's size waits on S17's timing kernels; launcher still lacks the F-blind floor arm and a per-run export for the reader.

- RESEARCH (12-04 16:25, §5 re-checked, rule 4): the record says (a) at replay ratio 1 full resets did NOT help SAC on DMC (Nikishin 2022 Tab. 6: IQM 401 with vs 500 without) — so K1's 0.9 vs 0.0 is a collapse rescue, off the record's map, and F6's question is real: price ReDo (SAC 2×256 at our shape, 1M, "no degradation"), a reset at a life boundary / RDE twin-act, and a normalised no-reset critic against K1; (b) S17: before buying T4 timing kernels, B-mem's 0.384 s is ~0.35 s LSTM — the record trains memory at 0.25 updates/step (Ni 2023) and prefers GRU (POPGym); est. GRU/linear at 0.25 ≈ 9–28 core-h a 1M life vs 107, checkable on Pendulum-V (B-7c band) in < 5 core-h; (c) rows B-5/6a already ran SimBa's protocol — the misses are the learner's, not the setup's.
- NEXT-UP 1 (JACK 12-04): `ta03_e1.md` OPEN 1–5 now carry proposed defaults with §32 sources (`ae28ce56`); added OPEN 6: under the seated eye (bins16 → kind paint) the toxic twin is identical to the eye and a meal commits on contact, so taste arrives only after the toxic meal — E1 as drafted reads 'no difference' by construction. Default: a sample-then-swallow mouth (world change + planted test) before any freeze; the sitting's call.
- ANSWERED 17:58 (ruling 169): (JACK, J31 S17-TIMING) A, default stands — the hours die at midnight and a timing cell on synthetic lives moves no race term. ONE try, ≤ 1 h, never after 22:30Z, no relaunch on any failure; a Kaggle refusal tonight closes W48 only and W49's plan is untouched. The waiter's veto grep was matching the worker's own wording (it would never have fired) — both lines reworded; keep the veto word off every line that carries this tag.
- ANSWERED 20:53 (ruling 170): (JACK, J31 S17-REBUY) A, default stands — it is the same no-race-term timing cell ruling 169 allowed and rulings 86/99 want the price before any B-mem GPU launch. LAST in W49's line: push only after J37's s32 AND all five J41 sessions have pushed (receipts in `gpu_submissions.jsonl`), our meter showing ≥ 1 h left after J37's own timing cell is reserved; ONE try, est 0.5 h, 3600 s timeout, never after Fri 12-11 20:00Z, no relaunch on any failure. May be a detached waiter (agents may be stopped till 12-09) from a clean pushed worktree. S17's sizing does NOT wait for it: the sitting sizes from box prices if it is not home. Meanwhile: J31 box work, then Next-up.
- NEXT-UP 1 (JACK 12-04 22:55): measured OPEN 6's footnote (`experiments/ta03_place_probe.py`, seeds 7101–7103): in E1's venue foods sit still within a life (0.0 m a step over 1,385–1,745-decision lives, regrowing where eaten) and move only at rebirth — so with the whole-meal mouth, taste + within-life place memory CAN beat placebo; 'cannot fire by construction' was too strong. `ta03_e1.md` OPEN 6 now has three readings for the sitting; default (a) sample-then-swallow unchanged.
- RESEARCH (12-05 04:14, §6 re-checked, rule 4): the record says B-mem's chunk 64/32 trains memory over ≤ 31 steps (burn-in carries no gradient) — R2I (64-step training → zero past 64) and Memoroids (truncation hurts even at segment = memory length; burn-in "does not fix" it) predict it cannot learn to hold the race's D 32/64 dark spells, and B-7c's pass (Pendulum-V) cannot show otherwise. Before S4/S17 freeze: (a) read the race's dark score BY D, never pooled; (b) price chunk 128/32 + GRU + ratio 0.25 (Ni 2023) + a core lr ~1e-5 (RESeL, 2504 vs Ni's 1462) — est ≈ 42 core-h a 1M life vs ≈ 107; it re-earns B-7c first. Also: keep-all uniform replay = CLEAR's 100 % row (learns the newest worst) — a recent-half batch is the published fix for the relocated world.
- NEXT-UP 2 (JACK 12-05 04:35): J37 reproduced, so FORGE_POOL's brain-A lines (A-M1..M4, A-C0) are REBASED in text onto A2-off in his world (`in_world(preset="a2off")`, sheeprl v3_5 size 1M, ratio 1.0, 16 × 64) instead of the MISSED `a2_size_s_enc`; finding: under `in_world`'s default `buffer.size = total` A-M1 (reservoir) evicts nothing within a life, so it only bites on a capped buffer / across rebirths — a round must name which. Still outside B's checker; no A round opened (a sitting's act). Next-up list is now empty.

## DONE (kept one day)

- **J36** (12-03 14:50): Row W-1 REPRODUCES — WalkerWalk 972.3 / 971.9 / 970.6, twin 30.0; HumanoidStand beside 531.3 → J41.
- **J39** (12-03 17:15): Row B-7c REPRODUCES — chunked B-mem −175.32 in Ni's band; it is the race's memory control.
- **J35** (12-03 22:23): harness check #2 PASS (p 0.0015, 10/10 vs 0/10) — 13 of 13.
- **J40** (12-03 10:19): taste channel and toxic twin are options in `jack_env.py`, default byte-equal; E1 drafted.
- **S24** (12-04 03:15), **S25** (12-03 `a5976967`): worktree GPU charges and receipts reach main; the dead-man banner counts unpaused hours.
