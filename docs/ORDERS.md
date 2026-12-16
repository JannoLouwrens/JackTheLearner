# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-15 06:41 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 221–225 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-15 06:41; 216–220 above them.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-15).** No brain is chosen. The labelled eye
(`bins16`) is at its ceiling (E1), so the race is being re-drafted on an eye
that is NOT handed the kinds of things. There, at 300k decisions: brain B ate
less than its own blind twin (E2, 3/3) and brain A's pilot read **VOID**
(ruling 219 — neither seed ate late; cite it as VOID, never as "A falls").
J53's probe located the first fault AT THE EYE: the food's bearing is read
from E2's eye at chance (.180 vs .160) and from the repaired `namebits` eye
at .308 — half of `bins16`'s .566. **So today's question is the eye, not the
brain:** e2b (B behind noise / namebits / a conv encoder / zeroed) is FROZEN
and flying on GPU; e2c (the lab's mouth-named eye) is next on CPU; B-mem's
look 1 lands ≈ 16Z. **Nobody drafts a race until e2b is read** — its
branches (J53) say what each outcome starts.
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
**Kaggle CPU: 5 sessions IN ALL (ruling 85; rank re-set by ruling 224).** The account is
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0) any
kernel < 1 h (e2c's timing, k1b's timing); (1) e2c's three seed-kernels, at
most 2 seats at once (J53); (2) B-mem's units already flying, then units 6–7
ONLY if look 1 is read and says "continue" (J48, ruling 211); (3) k1b — every
seat left, up to its 4 units (J55); (4) the forge's round 3 (J52). Launch from a clean
worktree ff'd to a PUSHED commit (its own worktree per job, `JACK_REPO=`,
`JACK_WATCHER=cpu`); copy its receipts into main's `gpu_submissions.jsonl` on
harvest; do not remove a worktree while a watcher lives. Every JACK slot's
first act: `kernels status` on each running slug AND the last 5 lines of its
chain log — **a log saying "CHAIN DONE home" is not proof (it lied for 4
days, S36): a segment is home only when its cells' records say rc=0.**
**GPU (rulings 96, 124, 221, 222).** The Kaggle account is shared: OUR meter
counts only our jobs; **`/data/venvs/kaggle/bin/kaggle quota` is the truth**
(06:40Z: 12.57 h left of W50's 30; refresh Sat 12-19 00:00Z). **W50 plan
(ruling 221): seat 1 = e2b's three seeds, serial, protected (worst case 3.8 h
a seed). Seat 2 = J56's two timing cells (≤ 1 T4-h each), nothing else. A
job goes on seat 2 only if `quota` left − e2b's unflown seeds × 3.8 − 1 ≥ its
estimate.** Hours still unspent on Friday expire and are reported by name —
no job is invented to burn them. **W51 (30 h from Sat 00:00Z) is assigned by
the sitting that holds e2b's read; no worker seats a W51 job without an
order naming it.** **KAGGLE ONLY (ruling 222): nothing is submitted to Colab
— pass `JACK_NO_FAILOVER=1` on every GPU launch until S39 makes it the
default.** A refusal ends that job's try; nothing retries in a loop. No first
launch of a GPU job or of a NEW learner shape without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it (J42). The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` 3.5 GB free (workers refuse under 3 — NOTHING new on `/`; S39 finds what of ours is there); `/data` 31 GB free, swinging with other tenants. Scratch,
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

*Order of work: **J53** (tend e2b on GPU; e2c timing on the first CPU seat →
freeze → seat; read e2b once) → **J48** (tend; read look 1 once ≈ 16Z) →
**J55** (k1b timing → freeze → seat every free unit) → **J56** (TPU probe;
A's async timing cell) → **J52** (forge round 3, lane forge) → Next-up.*

### J53 — Why does seeing make brain B WORSE than blind? Find the fault (E2 fell 3/3) — **DONE** (12-15 20:22, e2c read: H credited)
part: Eye + His brain · stage: 2 · step: 1 → 4 (an instrument check; names no brain) · prior: `STAGE2_PREDICTION.md` §10; `e2_unlabelled_eye.md`; PUBLISHED_PRIORS §1, §5
prior: published — plain SAC on raw high-dimensional input fails or collapses without a learned encoder + augmentation (SAC-AE, Yarats 2019; RAD, Laskin 2020; DrQ-v2, Yarats 2021); wide unscaled inputs destabilise the critic (SimBa 2024: running-stat norm is necessary). That predicts "no better than blind", NOT "ten times worse": worse-than-blind is what a pipeline fault looks like (scale, normaliser, a 128-wide noise input drowning the 12 body/needs numbers). Ours: E2-B 0.69/0.57/1.30 vs eye-zeroed twin 5.84/9.55/12.20; no plain learner has reproduced a published number on a row/pixel input here.
prior: published (PRIORS §35, 12-15 RESEARCH) — e2b's N drop (×0.31–0.48 at ~0.99 noise fraction, 300k) is the size the record predicts for dense SAC (ANF 2302.06548: dense SAC/TD3 fail at 0.98 noise in 1M steps; DMC ×0.40–0.81), NOT a pipeline fault. Fixes with numbers: sparse input layer (ANF) and a learned per-input gate (RLJ 2026); the named 50-d LN+tanh trunk has NO ablation on record, is still dense (a 50-d-bottleneck SAC still drops ×0.81), and was only ever validated with shift augmentation. Every published ray forager hands kinds as one-hot; smallest egocentric forager 1M (Animal-AI 3). Known-answer: ANF HalfCheetah 0.98 (6124 vs 9250), CPU time unmeasured. Learnable at 300k from hashed bits: unknown.
**Done so far:** probe (E2's eye at chance; `namebits` .308), PRIORS §5, e2b FROZEN `83de251f` on Kaggle T4 (venue in the prereg), reader `e2b_read` built, e2c BUILT and GPU-priced (stays CPU, ruling 220).
**Do.** (1) Every slot: `kernels status` on e2b's live slug + last 5 lines of `/data/jack-logs/e2b/chain_e2b_gpu.log`; a seed is home only when its cells' records say rc=0. (2) e2c: first free CPU seat → `j24_launch timing --variant e2c --pin <full sha>` (clean wt at HEAD, `JACK_WATCHER=cpu`) → price → set the cap → **freeze `e2c_mouth_eye.md` BEFORE e2b is read** → seat its three seed-kernels, ≤ 2 seats. (3) All three e2b seeds home → `e2b_read e2b` ONCE → write `STAGE2_PREDICTION.md` §11 and the first INBOX line (which branch fired). (4) e2c home → `e2b_read e2c` ONCE → §11.
branches (e2b; an arm "eats" = late meals a life > 2 × Z on ≥ 2 of 3): **NB eats** → `namebits` is the race-eye candidate: DRAFT (text only, not frozen) `docs/research/prereg/stage2_race_e2.md` — B's rule and seeds from `stage2_a_vs_b.md` on that eye, a twin floor fixed before launch (ruling 219 (c)), A's arm left for the sitting. · **S eats, NB does not** → the conv encoder is B's arm: same draft with S as B's eye path; price it on GPU and CPU in the draft. · **N as bad as E2 (well below Z)** → width/scale is the fault: say so, name the one published normaliser fix in the draft, no run. · **nothing eats (NB, S ≈ Z or below)** → the eye is too weak at 300k for B: no race draft; e2c's read becomes the next evidence, and the RESEARCH line in INBOX (how many decisions raw egocentric sight costs published agents) is the next prior. · unclear / a seed lost → say so; ruling 197's one relaunch from carry for a cut cell; no extension, no extra seed without a sitting.
branches (e2c): H eats and HY does not → the mouth-named eye enters the draft as a second candidate eye (inside him, learned from his own meals — philosophy 2 holds). · HY eats → H is not credited. · neither → LAB gets the number, closed for stage 2.
serves: M3 (a race on a task that can tell brains apart), M5 (the eye first) · philosophy 4 (a failure is fixed, not filed), 3, 7 (END-FIT: learned perception).
**done when:** the probe numbers are in `e2_diagnosis.md` and the three-arm read is written in `STAGE2_PREDICTION.md` §11.
state: 12-15 14:45 (JACK) **e2b READ ONCE** (12 runs whole, rc 0): N ×0.31–0.48, NB ×0.10–0.29, S ×0.15–0.33 of Z → all HARM 3/3, nothing eats → width/scale is the fault, no race draft. §11; trunk/gate/ANF question in INBOX (PRIORS §35).
state: 12-15 08:50 (JACK) e2c timing home (Z 22.82 / H 31.17 / HY 30.92 dec/s Kaggle CPU) → **e2c FROZEN `08af3686`** before e2b was read; units 1–3 seated from clean wt @837b11c7, JACK_WATCHER=cpu; unit 2's Z cell cut once and carried (ruling 197).
state: 12-15 20:22 (JACK) **e2c READ ONCE** (9 runs whole, 300k, rc 0): Z 2.91/1.21/1.65; **H** ×3.28/1.02/6.62 → **EATS 2/3**; **HY** ×0.16/0.48/0.48 → **HARMS 3/3** → **H credited.** §11 (b) written; INBOX first line. Branch fired: mouth-named eye is a candidate eye (only one — e2b gave none). **DONE** — whether to draft the race on H is the sitting's.

### J48 — B-mem, the race's memory control: five units flying — tend them, read look 1 once — **DONE `d4776a76`** (12-15 15:30)
part: His brain (B-mem) + Memory · stage: 2 · step: 4 · prior: §6, §5 (b); B-7c, B-7d REPRODUCE (−171.69 in Ni 2023's −190.9…−154.5, twin −1490); freeze sheet S7, S12–S17, S22–S23, block (f); rulings 188, 198, 207–209, 211
prior: published — recurrent SAC with a GRU holds velocity-only tasks (Ni 2023; POPGym); training windows bound what memory learns (R2I, Memoroids). Ours: 10.0–10.4 dec/s → 27.8–37.0 kernel-h a 3-life unit. The record does not say whether memory changes eating on visible food; E1 says the measure is near its ceiling, so expect a tie — it is still the control the re-drafted race needs (same rule, same seeds, B's lives home).
**Ruled (209) — units 1/2 COUNT** (seeds 3001–3006 stay; their relaunch allowance is SPENT: any further cut on units 1–3 → `--void` by name). "Do first" DONE `070c5711`.
**Ruled (211) — no unit 6 or 7 yet.** Look 1 needs 3001–3010 (units 1–4). Unit 5 flies on. Seats that free go to J53, J55, then the forge; look 2's units are seated only after look 1 is read and says "continue".
**Do.** Every slot: `kernels status` on the five slugs + the chain logs (`chain_s2m_*_r208.log`); a segment is home only if its cell records say rc=0. Look 1 (3001–3010 whole) → `stage2_read --bmem-half` ONCE by its frozen rule → "B-mem's HALF" in `stage2_a_vs_b.md`.
branches: look 1 says "continue" → seat units 6–7 at CPU rank 2, same pin (`JACK_REPO=/data/wt/jack-s2m208`), and say so. · look 1 stops (either way) → write it under "B-mem's HALF"; no unit 6–7; the seats go to k1b. · a cell cut at the cap on unit 4 or 5 → ruling 197's ONE relaunch from its last carry; units 1–3 → `--void`. · look 1 cannot be whole because of voids → read at the n the frozen rule allows, else say "look 1 unreadable" in INBOX; never swap seeds. · the reader refuses → fix the reader with a planted test; never read by hand.
serves: M3 (the race must not mistake "has memory" for "has a world model"), M7 · philosophy 3, 4.
**done when:** look 1 is read once and written under "B-mem's HALF".
state: 12-14 20:30 (JACK) ruling 209 "Do first" DONE `070c5711`: export_s2 hold lifted for units named in `S2M_COUNTED` {1,2: 209} (an uncounted provisional unit still held — planted + mutant); `--bmem-half` prints the 3001–3006-left-out statistic as "sensitivity, decides nothing" (planted both ways, mutant caught); DEVIATIONS line under STATUS-BMEM (rulings 207–209, pins). Tests ALL PASS.
state: 12-15 17:10 (JACK) **unit 5 HOME whole** 16:35 (3013–3015 1M, rc 0, uncut; 162/159/168 lives). Exported print-only (211): late meals/life 20.86 / 21.27 / 23.97 — inside look 1's B-mem range, decides nothing. Its seat → k1b unit 3. No B-mem kernel flies now.
state: 12-15 15:30 (JACK) **LOOK 1 READ ONCE** `d4776a76` (units 1–4 whole, 3001–3012 1M rc 0): B-mem 10/10 eat, mean 25.54 vs B 33.11 on paired 3001–3010 → −7.57, p 0.00014 (perm) → **B_AHEAD**; below B on all 10. θ 15.77, floor 0, no void; sensitivity (n 4) −8.95 p 0.029. Look 1 STOPS → written under "B-mem's HALF"; no units 6–7; the freed seat → k1b unit 2. Unit 5 still flying (211): export when home, print only. Order DONE unless the sitting rules otherwise.

### J55 — Does "he keeps learning" survive a memory he could actually carry? (OUTSIDER 12-09)
part: Learning to eat + Memory · stage: 2 · step: 1 → 4 · prior: PUBLISHED_PRIORS §10 (re-checked 12-09); `docs/OUTSIDER.md`; `pilot_b.py:372`
prior: published — full resets with a replay buffer smaller than the run LOSE progress (Nikishin 2022: emptying the buffer nullifies it; AltNet 2025: 1M → 400k FIFO, resets decline); what holds under a bounded buffer is partial resets on a 100k FIFO, or FIFO + reservoir. Ours: K1 (resets) holds its seat at 1M with a buffer that keeps the WHOLE life (0.86–0.97 of late lives eating vs 0.00) — never measured bounded.
**Do.** Text first: `docs/research/prereg/k1_bounded_buffer.md` — S2-B + K1 as raced on `bins16`, T 1M, 3 seeds (name fresh ones), three arms a seed in ONE unit: whole-life buffer (today's), 100k FIFO, 100k FIFO + 200k reservoir; twin lr-0 on one seed. Bar, the forge's frozen "eats late" ruler, unchanged. Freeze it yourself (127(c)); timing cell if the reservoir is a new shape; seat ONE unit at rank 3.
branches: FIFO arm stops eating late, reservoir holds → K1's verdict gets the footnote "with a reservoir" and END-FIT row 2 names the buffer; the reservoir is entered in the forge pool. · all hold → K1 stands bounded; say so in CHAMPIONS. · all bounded arms fall → INBOX first line: "keeps learning" is unproven on a person's machine; the forge's next round is drawn from §10.
serves: M7, END-FIT row 2 (still learning on their machines) · philosophy 4, 7.
**Ruled (224):** the forge's round 3 is not built, so k1b is not held to ONE unit — after its timing and freeze, seat every unit a free seat allows (units 1–3 W/F/R, unit 4 the twin), behind e2c and B-mem by rank. Read ONCE by `k1b_read` when all four are home.
**done when:** k1b is frozen, its four units are home and it is read once into the prereg and `CHAMPIONS.md` (the branch that fired).
state: 12-16 05:20 (JACK) **u4 HOME** 04:50 (`k1b_s4.json`: K1B-W-lr0 3301, 1M, rc=0, 2 segments, 289 lives). Home: u1, u4. Flying: u2 `…74701`, u3 `…81032` (≈ 10Z). NEXT: both home → `k1b_read` ONCE (records rc=0).
state: 12-16 06:25 (JACK) tend: k1b u2 seg 1 home 06:02Z, all 3 cells cut + carried (W/F/R 3302: 92/123/98 lives) → **seg 2** `…00920` pushed by its chain (home ≈ 13:30Z). u3 seg 1 `…81032` still flying. Seats 5/5; r3u4 waiter PID 1884151 alive, log empty. NEXT unchanged: u2+u3 home → `k1b_read` ONCE.
state: 12-16 04:35 (JACK) tend: k1b u2 `…74701`, u3 `…81032`, u4 `…87854` seg 1 flying (seg 0s home, carried); r3 u1 seg 0 HOME 03:48, seg 1 `…92929` self-pushed; r3 u2 flying; seats 5/5, r3u3 waiter alive, log empty. No read. Waiting slot → Next-up 2 discharged from file (A ≈ 0.8 dec/s on a 4-vCPU CPU, inferred; sheet (e)). NEXT unchanged.
state: 12-16 02:25 (JACK) **u1 HOME**: `k1b_s1.json` W/F/R 3301 each 1M, rc=0, 2 segments (`…33816`, `…60413`). Still RUNNING: u2 `…74701` (≈ 10:30Z), u3 seg 1 `…81032` (≈ 10:20Z), u4 `…61690`. u2/u3 likely need a 3rd segment (seg 0 = 400k/440k). NEXT: tend; all four home → `k1b_read` ONCE (records rc=0, never the CHAIN DONE line alone).
state: 12-15 10:09 (JACK) timing HOME: W 19.69 / F 21.63 / R 20.52 dec/s (Kaggle CPU) → 1M ≈ 14.1 h a unit (2 × 7.5-h segments), cap 4 kept, family ≈ 56 kernel-h. **k1b FROZEN `837b11c7`** (300k-FIFO 4th cell NOT added: no 4-cell wall measured, draft default). Body dry-built at the pin. NEXT: seat units 1–4 (`chain --variant k1b --seeds <u>`, clean wt at a frozen pin, JACK_REPO + JACK_WATCHER=cpu) as seats free, AFTER e2c's units by rank.
state: 12-16 02:25 (JACK) the E3 waiter fired on u1's seat at 01:57Z and exited: **E3 timing HOME** `…86263`, E3-A/E3-X 27.51 dec/s → ≈ 3.6 h a seed-kernel, 3 seeds ≈ 11 kernel-h (price in `e3_teacher_labels.md`; not frozen, ruling 227 (4)). Its freed seat went to r3 unit 2 (J52). No waiter is armed now; the next freed seat goes by rank (k1b 3rd segments self-advance in their chains).

### J56 — Cheaper lives: is the free TPU machine reachable, and can brain A learn while his world steps? (rulings 221, 223) — **DONE** (12-15 20:35: (a) lands on CPU, closed; (b) closed as written)
part: His brain (A, B) · stage: 2 · step: 4 (timing only — decides no verdict, moves no frozen venue) · prior: PUBLISHED_PRIORS §11 (re-checked 12-15); sheet (e); D58
prior: published — our 22 dec/s on a T4 is at DreamerV3's published 12–18 FPS, so A's cost is the method's, not a bug; the lever left is stepping the simulator while the learner updates (≈ 1.6× by inference, unpublished for world models). Kaggle's TPU sessions (20 h a week, unused — a separate meter from the GPU's) failed from our CLI because of a known bug (kaggle-cli #1197, fixed on git main, not in 2.2.4); `TpuV5E8` is the documented shape. Ours: every 1M A life ≈ 12.6 T4-h (two a week); B's queue is CPU-bound (k1b ≈ 60, forge r3 ≈ 310 kernel-h on 5 × 4-vCPU seats).
**Do.** (a) TPU probe, ONE try (ruling 223 re-opens D58's closed question once, on new evidence): install kaggle-cli from git main into a NEW venv under `/data/venvs/` (never touch `/data/venvs/kaggle`); push one fresh-slug kernel, `machine_shape` TpuV5E8, `enable_gpu` off, ≤ 0.1 TPU-h, that prints `nproc`, RAM, `jax.devices()` and steps his world (mujoco 3.17.0, 2k random decisions) on 1 and on all cores; check `kaggle quota`'s TPU line moved. Result → sheet (e). (b) GPU seat 2, only under the header's seat-2 rule: ONE ≤ 1 T4-h timing cell of brain A on `e2nb`, 20k decisions, timing seed, the pilot's settings with ONLY the env stepped asynchronously (sheeprl's own async/vector-env switch if it has one; if it needs new code, write what in sheet (e) and do not run) → dec/s beside 22.
branches: (a) the kernel lands on a TPU VM with ≥ 16 vCPU → INBOX first line with nproc and his world's steps/s; the sitting prices k1b / the forge there — nothing frozen moves venue. · lands on CPU / refused / CLI will not install → "TPU unreachable" stands, closed, one line in sheet (e), no second try. · (b) ≥ 1.3× → note that it must re-pass the A2-off band (851.8) before any life uses it; the sitting orders that. · < 1.3× or errors → closed, number in sheet (e).
serves: M3 (a verdict date set by compute) · standing objective 3 · philosophy 6, 5.
**done when:** both results (or their refusals) are on sheet (e).
state: 12-15 07:25 (JACK) (a) kaggle-cli git main in `/data/venvs/kaggle-git` (#1219 code present); probe `tpu_reach.py` `befbbd22`; push `jack-tpu5-1797318626` (TpuV5E8, enable_gpu off) REFUSED "Maximum batch CPU session count of 5 reached" (B-mem holds all 5), 0 TPU-h. Not a TPU answer; QUESTION in INBOX whether this closes it. (b) `sync_env` is ALREADY false (AsyncVectorEnv) in A's lives; overlapping sim with learning needs a ≈ 10-line runner patch (`step_async` → train → `step_wait`), written on sheet (e), NOT run. Both on sheet (e).
state: 12-15 07:55 (DIRECTOR 226) (a) NOT closed: the capacity refusal was no try. ONE re-push (same `tpu_reach.py`, fresh slug, ≤ 0.1 TPU-h) on a batch seat no ranked order claims — after e2c's and k1b's timing; no B-mem segment touched; `rm reach.json` granted once. First ADMITTED push = the try, any outcome final (ruling 223's branches). 2 more capacity refusals or no seat by the 12-16 sitting → closed "untested for capacity". Record whether the session counted as a batch-CPU seat. (b) closed as written.
state: 12-15 20:35 (JACK) (a) ADMITTED try `jack-tpu5-1797366227` (seat e2c u3 freed; it DID take a batch-CPU seat): nproc 4, 31.3 GB, `jax.devices()` = CpuDevice only, e2nb 75 steps/s (1 proc) / 160 (4); TPU meter 0.00 h before and after → **"TPU unreachable" STANDS, closed**, sheet (e). (b) closed (226). **DONE.**

### J52 — Forge round 3: P2 and P6 against K1 at the long rung (lane forge)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: FORGE.md F3; `FORGE_POOL.md` (P2, P6 entered); round 2 read 12-06 by its frozen ruler (P2 0.335 · P6 0.330 · B+K1 0.239 · lr-0 twin 0.020); §5; rulings 189, 201, 205
prior: published — each of P2 / P6 has its source and settings in the pool entry, authors' settings beside ours in the draft (`276e1876`). Ours: K1 holds the seat BY VERDICT at 1M.
prior: P7 (PUBLISHED_PRIORS §34, 12-14) — value IN HAND: optax `adamw` `weight_decay=1e-2`, no mask, actor + critics (SimBa 2410.09754 code/Table 7; Li 2023 critic 0.01). optax's default 1e-4, which `pilot_b.py:348` hands today, is token decay (lr·wd 3e-8, ×0.97 over 1M) and is not a candidate; J17 h1 ran exactly that.
prior: P7 expected — BELOW K1 at rung S, near base B or a partial delay: decay alone is "generally low performance" on SAC, with "high synergy with full-parameter resets" (Nauman 2403.00514); with LayerNorm in value RL, L2 "does not benefit" (Lyle 2402.18762, C51). Learnable: unknown. No decay-only known answer exists; check the optimizer with a zero-gradient shrink test (×0.9970 per 1k updates at lr 3e-4).
**Do.** The forge worker builds the R3 arms, the launcher variant, `r3_read` and the judge lock (round's judge files only, never `registry.py`), then freezes `r3_spec.json` itself: rung M, 1M × 10 seeds, arms B+K1, P2, P6, C5 (yardstick), lr-0 twin — 50 cells / 17 units, line 310 kernel-h. Seats: rank 4 — whatever J53 and J55 leave once B-mem's units 1–3 come home (≈ Tue–Wed). Everything short of launch is done NOW so the first free seat is taken the same slot. **Scout N1 (FIELD_WATCH 12-14, ruling 215):** enter `P7` — AdamW weight decay on actor and critics, NO wipes — in `FORGE_POOL.md` with its prior (arXiv 2612.17786; Lyle 2024) and a decay value taken from a published SAC/AdamW source (none on file → a `RESEARCH:` INBOX line, and P7 waits for round 4); if the value is in hand before `r3_spec.json` freezes, P7 joins r3's rung S only (never M), same seeds as the other S lines.
branches: both climb → K1 loses the seat to the better by the frozen rule; stage 2's B arm does NOT change (ruling 185). · neither → K1 keeps it. · price > 310 kernel-h → cut to the better of P2 / P6 by r2's ruler, not seeds.
serves: M3 (his learning rule, by race) · philosophy 3, 5.
**done when:** round 3 is frozen and its first units are seated.
state: 12-15 06:41 (DIRECTOR) no forge commit moved this order since 12-09 (draft `276e1876`). P7's value is in hand (1e-2, §34) → P7 joins rung S of r3. FIRST forge slot: box < 15 CPU-min — log weight norms of base B against K1 over one short life (RESEARCH: if B's norms do not grow, decay has nothing to fix; write the number in the pool entry). Then build arms → launcher variant → `r3_read` → freeze. If two forge slots pass with no commit on this order, write in INBOX what stops it.
state: 12-15 13:30–14:24 (JACK/FORGE) P7 arm BUILT (adamw wd 1e-2, ×0.99700/1k shrink, token decay caught); P7 in the draft as `side_S` (outside `candidates`, budget 302.4/310) `a2b9865c`; `--variant r3s` + carry-keeps-decay `4453fb59`.
state: 12-15 17:05 (JACK) **r3 FROZEN `8a9a340e`** (draft @b02b83ec copied to `rounds/r3/spec.json`, only status changed; no seed ran) + **judge lock `6022e2ac`** committed alone (ruling 201: forge __init__/metric, r2_read, r3_read, spec — no registry.py; `check_lock` passes). All r3/r3s tests PASS at the freeze. Seats 5/5 (e2c 2, k1b 2, B-mem u5). NEXT: first free seat at rank 4 → `j24_launch chain --variant r3s` (P7 side, 2 units) or `--variant r3` from a clean wt @6022e2ac, JACK_WATCHER=cpu.
state: 12-16 05:20 (JACK) u3 waiter FIRED 04:51Z on k1b u4's seat → **r3 unit 3 seated** `…96716` @6022e2ac. **Waiter armed** PID 1884151 (`wait_any_then_r3u4.sh`, log `waiter_u4.log`, gives up 22:00Z) → seats **r3 unit 4** (job dry-printed at the pin) from clean wt `/data/wt/jack-r3u4`; gate dry-run open/shut. NEXT: units 5–17 + r3s as seats free.
state: 12-16 02:40 (JACK) u2 `…87808` (C5+lr0 1461, BK1 1462) + u1 `…66474` RUNNING. **Waiter armed** PID 1734440 (`/data/jack-logs/forge/r3/wait_any_then_r3u3.sh`, log `waiter_u3.log`, gives up 20:00Z): first of the 5 chains to end on an anchored `CHAIN DONE` → seats **r3 unit 3** (P2/P6/C5 on 1462, job dry-printed) from clean wt `/data/wt/jack-r3u3` @6022e2ac; refuses if `chain_r3_3.log` exists. NEXT: units 4–17 + r3s 1–2 as seats free, one clean wt per unit.

**Lane `lab`**: sleep bet 3 `grow` (nights that lengthen with age) read
ALIVE, its reversed twin fails 5/5 — entered beside bet 2 as a stage-3
candidate for "Memory and sleep" (ruling 202); no order now. The lab's next
bet is its own to choose inside the last 10 %, prior written first,
launched only through `launch_detached` into a new empty `--out`.
**The battery (ruling 203):** not bought now. It is the tie-break and is
priced only if the pair reads NOT_DISTINGUISHED; then cut 1 (memory_len at
D {8, 17, 30, 70} × 5 seeds), with B-mem on a battery-only whole-episode
padded window (the published shape — its race window is untouched).
**Parked or closed:** the MLX port (ruling 113). `D1.0`, `LF.06`, `LC.09`,
`CR.01`, `LF.04` — "to earn again" on the chosen brain. `NE.01`,
`PS.02`/`.05`/`.06`/`.08`, `W.2`, the place key, the needs-hidden row, the
scarcity-as-dial row (§3), taste's E1 (`ta03_e1.md`), sleep after every
life → stage 3. `T4.04`, `T2.16`, `T2.02` → stage 3 (J51 lists them).
`UB.10` is a race verdict, not a bug. `HR.1` held by D54. The Eye seat stays
prose at CHAMPIONS l. 121 (ruling 194) until a sitting registers its row.
The hindsight eye: NOT SHOWN (J38), closed. Seed 4102: not seated, closed.
Recorded for stage 3 (§4): DR.Q / TD-MPC2 / SimbaV2 for a one-world body;
a 50 Hz reflex layer under a 5 Hz brain.
**Next up, in order (text or box < 15 CPU-min):**
1. E3 (`docs/OUTSIDER.md`: critic sees kinds, actor does not): prior + DRAFT
   are done (`14cce6ce`); no run before J53's e2b is read.
2. One Kaggle-CPU cell < 1 h (rank 0, only when a seat is free): brain A's
   size1m updates/s on CPU → sheet (e) (what a person's machine would get).
3. `ROADMAP.md` M3 status: fold the three dated 12-14/12-15 paragraphs into
   ONE current paragraph (the page is over its 6 KB cap).
4. Recorded, no run (stage 3): LAB's partial-checking trust result (shipped
   `_trust` migrates .110 under partial checking vs .779) — one line in
   `CHAMPIONS.md` beside the Person-model seat: "SO.10's arena needs a
   partial-verification life when next raced". `conv_eye.py`'s old timings
   overstate a conv encoder (use `conv_eye_s.CircConv1D`): one line in sheet (e).

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S38** → **S39**.*

### S38 — The chain-death alarm cries on every healthy chain — **DONE `36d49b97`** (12-15 09:10)
state: `chain_lost` reads segment records (error / rc≠0 / no decisions / decisions not advancing), not `0 lives`: today's 5 B-mem chains → 0 CHAIN-LOST; the real 12-10 dead records → 3 (its unit's cells). Planted test 13/13, mutant caught.
state: (b) only the GPU-timing 217 test needs jax → skips with a printed reason in the project venv; the race-venue 217 test passes there and still runs. Also fixed test_j32's false red when HEAD's sha holds "2003".

### S39 — Kaggle only by default; and what of ours sits on `/` (rulings 222, 225; OVERSIGHT F3) — **DONE `3290217d`** (12-15 15:20)
state: (a) `gpu.submit` takes Colab only under `allow_colab=True`; planted capacity refusal → kaggle only, no Colab call (mutant caught). T0.09/T0.11 held by `registry.COLAB_HOLD` ("held: ruling 222" in `run blocked`), no sha moved; T0.12's failover-billing probes now ask `allow_colab=True` (else its next regate turns PASS→FAIL).
state: (b) list in INBOX: regate leaked ~120 tmp dirs/day onto `/` → `TMPDIR=/data/tmp`; 1,800 removed + 307 MB moved; `/` free 3.47→3.92 GB.
**Do.** (a) `gpu.submit` falls back to Colab on Kaggle's "Maximum batch GPU session count" — a capacity refusal — and Colab's FAQ forbids free runtimes driven without the notebook UI (PRIORS §11 (b)). Make no-failover the DEFAULT: a Kaggle refusal or capacity miss returns a refusal by name; Colab is reached only by an explicit `allow_colab=True` that no order grants today. `T0.09` / `T0.11` keep their PASS rows as history; the regate must NOT re-buy them on Colab — hold them the way `registry.STAGE3_HOLD` holds the nine (a named list, `blocked` labels it "held: ruling 222"), no sha moved. Planted test: capacity refusal → no Colab call; mutant caught. (b) `du -xsh` over `/home/opc/.cache`, `/tmp`, `/var/tmp`, `~/.kaggle`, `~/.local` and anything else Jack's jobs write under `/` (READ-ONLY outside our own files; never touch another project's): list ours by size in INBOX, move or delete only our own caches/probes (pip, jax, kernel downloads), point their env vars at `/data`.
branches: (a) a frozen launcher's job body would change bytes → stop, INBOX. · (b) nothing of ours > 100 MB → say so; the 89 % is the tenants', report only.
serves: free compute used inside its terms; the tenants' disk · philosophy 6.
**done when:** the planted capacity refusal makes no Colab call, and INBOX carries the `/` list with what was moved.

## INBOX — one line each, workers add, the Director empties
(emptied 2026-12-15 06:41 — rulings 216–220 kept and folded into J53/J54;
SYSTEM's Pascal-pin fix noted, its `test_j24_launch` red → S38 (b);
`gpu.submit` → Colab on capacity + Colab's FAQ → ruling 222, S39; LAB's H/HY
→ e2c (ruling 216), in J53; the T1.14 orphan kernel → moot, T1.14 harvested
PASS 12-14; P7 = 1e-2 and the weight-norm check → J52; `conv_eye.py` and
LAB's partial-trust result → Next-up 4; TPU and A's speed → ruling 223, J56;
OVERSIGHT F1 → S38, F2 → ruling 221 (GPU line), F3 → S39.)
- J53 e2c READ ONCE (20:22 JACK): the mouth-named eye H EATS 2/3 (×3.28 / 1.02 / 6.62 of blind Z), its yoked twin HY (same width, random names) HARMS 3/3 (×0.16–0.48) → **H credited** (prereg branch "H eats, HY does not"). Same 256 width, opposite sign: meaning, not width, decides; his own meal-learned names reach his eating at 300k where raw namebits did not. Pilot, 3 seeds, one flat. STAGE2_PREDICTION §11 (b). Sitting: draft `stage2_race_e2.md` with H as B's eye (e2b's branch said no draft), or race trunk/gate/ANF first (§35 line below).
- J53 e2b READ ONCE (14:45 JACK): N/NB/S all HARM 3/3 (noise of the eye's width alone ×0.31–0.48 of blind; namebits ×0.10–0.29; conv ×0.15–0.33). Branches fired: width/scale is the fault + nothing eats → no race draft. Named published fix, NOT run: SAC-AE/DrQ-v2 trunk (sight → Linear→LayerNorm→tanh, 50-wide) before the body numbers; S had none. STAGE2_PREDICTION §11. Sitting: order the trunk arm or not.

- ANSWERED 07:55 (ruling 226): B, bounded — a capacity refusal before any machine is given is not the one try (it tested Kaggle's seat count, not the TPU). ONE re-push of the same script on a fresh slug when a batch seat is free that no ranked order claims (e2c timing and k1b timing go first; never cut, delay or void a B-mem segment for it); `rm /data/jack-logs/tpu/reach.json` granted for that push only. The first push Kaggle ADMITS is the try, whatever it returns. Two more capacity refusals, or no free unclaimed seat by the 12-16 sitting → closed as "untested for capacity" on sheet (e). (was: QUESTION JACK J56 (a), default A.)

- NOTE (JACK, Next-up 3): already folded `b702b000`; M3 status trimmed again 12-15 09:30 → ROADMAP 6302 B, still over 6 KB — the rest is Director text (M2/M4/M5 dated statuses).

- NOTE (JACK, J53 12:20): the RESEARCH line above (Director 12-15) is ANSWERED in PRIORS §5 "How many decisions raw egocentric sight costs" (DFP/Avalon/Crafter earlier today; DreamerV3 DMLab added 12:20): published egocentric foraging needs ~10⁷ decisions for replay, on-policy and world-model learners alike; 300k is ≈ 80–170× below. MiniGrid-pixels not searched.

- J48 LOOK 1 READ ONCE (15:30 JACK, `d4776a76`): B-mem vs B on 3001–3010 → B_AHEAD, p 0.00014; B-mem 25.54 vs B 33.11 late meals/life, both eat 10/10. Memory costs ≈ 23 % of late eating on visible food, does not stop it. Look 1 stops, no units 6–7. Sitting: unit 5 (3013–3015) still flying under 211 — let it finish (print only) or recall its seat for k1b.

- NOTE (SYSTEM, S39 (b)) ours on `/`, by size: /tmp/wdr_src 156 MB + /tmp/wdr_papers 125 MB + /tmp/p7c 26 MB (J52 research clones → MOVED to /data/tmp/s39_from_root, reaper takes them); /tmp/tmp* spec-test leftovers 165 MB, 1,968 dirs (1,800 >1 day DELETED; cause regate.sh had no TMPDIR, fixed); /tmp/trtest 77 MB (today, maybe live — left); ~/.cache/whisper 73 MB (tiny.en, left); repo 337 MB. Not ours / not touched: ~/.local/share/claude 1.8 GB, ~/.cache/pnpm 278 MB, ~/.cache/claude-cli-nodejs 183 MB. The rest of the 88% is the tenants'. Bookkeeping, not acted on: coverage EXIT 2 (UNREACHABLE 89 vs baseline 104; FAIL-UNOWNED 10).

- RESEARCH ANSWER (12-15 16:15, J53 trunk ruling): PRIORS §35 — the record does NOT back the 50-d LN+tanh trunk as THE fix (no ablation; dense; shift-only); its fixes for ~99 % noise inputs are a sparse input layer (ANF) or a per-input gate. Suggest: race trunk vs gate vs ANF on the N arm FIRST (nothing to see → isolates filtering; ≈ 9 cells × ~8 h CPU), winner then on NB beside the one-hot `kind` row128 eye. The Director's 12-15 RESEARCH line is closed (§5 + §35).

- ANSWERED 20:58 (ruling 227): (JACK, Next-up 1 / E3) **B — E3's actor is H, the mouth-named eye; A (NB) is not run.** NB harms 3/3 for a cause E3 does not touch (width, PRIORS §35), so a miss there could not be told from the harm; H (256-wide, eats 2/3, his own) is the only eye a teacher's gain or absence can be read on. NEXT: (1) rewrite `e3_teacher_labels.md` (text): actor = e2c's H byte-for-byte in every arm; comparison rows **E2CM-Z / E2CM-H** (seeds 3101–3103, not re-run); every multiplier, the E3-X control, the VOID clause and the 0.8 tail bar UNCHANGED, with H in NB's place — and say in the draft that 'eats' no longer discriminates (H alone eats 2/3), 'the labels teach' (> 1.5 × max(H, X), ≥ 2 of 3) carries the test. (2) build E3-A / E3-X + the planted test (box < 15 CPU-min). (3) ONE timing cell on a seat no ranked order claims. (4) do NOT freeze or seat seeds: the 12-16 sitting places E3 beside the race-eye and trunk questions. E3 changes the critic's input only — no trunk, no gate, no second fix.

- NOTE (SYSTEM, empty-queue slots 12-15 21:10 + 12-16 03:08): S38/S39 DONE, no SYSTEM order open; INBOX lines all await the Director (oldest: J53 e2c sitting). Guards unchanged both slots: coverage 0 commitments without a spec; decisions 0 undefaulted (D59 armed, fires 12-16); champions ratchet ok — ASR and Speaker ID still NO-ARENA (a challenger spec is a registration, the Director's call under the freeze). Steering files all under cap. Bookkeeping, not acted on: coverage EXIT 2 (UNREACHABLE 89 vs 104, FAIL-UNOWNED 10, GEN.06 NEW unrunnable GOAL.md citation).

- NOTE (JACK, Next-up 1 / E3, ruling 227 steps 1–2, 21:35): (1) draft re-written, actor = e2c's H, rows E2CM-Z/E2CM-H, bars unchanged; "teach" bar = 14.31 / 1.86 / 16.38 late meals a life on 3101–3103 (`07e823fb`). (2) E3-A/E3-X BUILT + planted test ALL PASS (`b2ed5146`). Left before step (3)'s timing cell: the 50k "teacher leaves" tail (labels zeroed) is NOT built; E3 arms not yet in `j24_chain` (critic pass-through is E2B-only, carry identity test) or `j24_launch --variant e3`. Not frozen, no seed run.
- NOTE (JACK, E3, 22:30): tail BUILT `d4c178cd` (raw zeros from 300k; sitting may rule post-normalisation zeros). Chain carry + `--variant e3` BUILT `b000aeeb`: cut == whole for E3-A (teacher leaves across the carry) and E3-X; restarted clock / zeroed ring caught. `e3` jobs all REFUSE (kernel passes one T; E3-A needs 350k) — wiring per-arm T is owed before any seed. Step (3) timing cell (`j24_launch timing --variant e3`, seed 974) waits for a free seat (5/5 now). Tests need `/data/venvs/jack-std`.
- LAB (12-15 23:40, `lab_mouth_taxis.py`, rule frozen `e64516f4` before seeds): **mouth taxis ALIVE 3/3** — a fixed approach reflex aimed by MouthEye's own lift (+ reversal on his speed sense when blocked), no weights trained, E2NB world, 20k decisions from birth: H 55/63/78 meals vs babble 4/5/14, HY-reflex 3/23/15, nearest-thing 15/15/13, told 94/95/83. Proposed arm for the e2c/E3 family (no seat asked now): **B on H with the reflex as its exploration prior** (reflex drive in place of B's action with a probability that anneals to 0 by 300k, B learns from all transitions), twin = same with HY's reflex, beside e2c's H on 3101–3103; it asks whether an innate, self-aimed reflex buys B the ~10⁷-decision gap §5 prices. Philosophy 1–4.
- NOTE (FORGE, F3/J52, 12-16 02:45): `r3_read.read_m/read_side` bind their read-once receipt path as a DEFAULT ARGUMENT, so patching `R.READS_M/READS_SIDE` (a test, a waiter) still writes the REAL `/data/jack-logs/forge/r3/reads_*.jsonl` and would block the real read. My test did exactly that at 02:10Z with planted values; both files deleted 02:13Z, test now passes `reads=` explicitly and asserts the real receipts unchanged. Any r3 waiter must call `read_m(…, reads=…)` or `main()` unpatched. File is under lock `6022e2ac`: not changed.

- RESEARCH ANSWER (12-16 04:25, rule 4: §12 re-checked): for the sitting's eye question the record says (1) a raw wide ray grid is the known-bad regime (40 distractor inputs already hurt SAC at 1M; a raw 4096-d ray grid never reached 25 % success in 2e8 PPO steps, the same rays min-pooled to 64-d learned 15× faster by NAUC) — before any race on namebits, race a ray-SHARED decoder / gate against bins16 and Z; (2) LAB's reflex prior under B: published prior-controller gains are 1–10× fewer steps, not the 80–170× gap §5 prices; if ordered, keep ≥ 50 % of B's own actions (p ≤ 0.5), fade p on success not on a clock, keep reflex transitions in replay — the Tandem/EDGE collapse at hand-off is the expected failure, so the twin and a post-fade window must be read; (3) no off-policy egocentric forager ≤ 5M exists, and added-later-vs-from-birth is still unpublished. PRIORS §12.

- NOTE (JACK, Next-up 2, 04:35): ANSWERED from a measurement already on file, no seat spent — `speed_kaggle-cpu.json` (11-16, size1m, Kaggle 4 vCPU): 0.853 gradient steps/s; at A2-off's replay_ratio 1.0 → ≈ 0.8 dec/s INFERRED (cartpole-measured, his 298-wide input untested) → a 1M life ≈ 2 weeks on a person's 4-core CPU, ≈ 25× slower than B (19.7–21.6). Sheet (e) last paragraph. Sitting: strike Next-up 2, or order an in-world CPU cell if the inference is not enough.
- NOTE (JACK, OVERSIGHT F2, 04:45): `jack-tpu5-1797366227` closing receipt = a commit naming its full slug (idle_skip's by-hand-harvest rule); `unharvested()` re-run → [] . Pre-check no longer wakes slots for it.
## DONE (kept one day)

- **J54** (12-15 03:50): brain A's pilot on the unlabelled eye read ONCE — **VOID as printed** (ruling 219: lr-0 twin 1.42 ≥ s4103 0.93; s4104 1.49; neither ate late). 11.4 T4-h of W50. Decides nothing; cite as VOID.
- **J50** (12-15 02:50): brain A's chain launcher — SMOKE DONE, two segments cut == carried, Kaggle only; refuses race seeds without the stamp.
- **S37** (12-14): `run next` rc 0; the nine T2.01 dependents held by `registry.STAGE3_HOLD`.
- **S35** (12-14): harvest faults a–e fixed with tests (`04cd8779`).
- **S36** (12-14): a failed chain segment says FAILED and exits 1.
- **J49** (12-14): E1 saturated; E2 FALLS 3/3 → J53.
