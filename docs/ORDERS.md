# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-14 06:41 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 209–215 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-14 06:41.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-14).** The usage meter stopped every agent from
12-10 ~00:30 to 12-14 05:00 (4 days; it reads 0 % now, resets Mon 12-21
05:00Z, stop 95 %). Two reads landed either side of it and they change the
race: **E1 — on the labelled eye (`bins16`) brain B already eats at the
ceiling** (a planner TOLD where food is manages only 1.62 × B), so A against
B there could only tie. **E2 — on an eye that is NOT handed the kinds of
things (row128 + `paint="name"`) B eats 0.85 late meals a life against 9.2
for the SAME brain with the eye zeroed: seeing makes him worse than blind,
3 of 3.** So (ruling 210) **brain A's `bins16` arm is withdrawn unstamped;
the race will be re-drafted on the unlabelled eye, and "worse than blind"
is treated as a fault to find, not a verdict about brains** — J53 finds it,
J54 puts brain A on that eye with this week's free GPU. B's half on
`bins16` (33.11, 10/10) stands as read. B-mem's five units fly (J48).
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
**Kaggle CPU: 5 sessions IN ALL (ruling 85).** The account is
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0) any
kernel < 1 h; (1) J53's cells (first seat that frees, at most 2); (2) B-mem's
units 1–5 already flying (J48 — NO unit 6 or 7 before look 1 is read, ruling
211); (3) J55's one unit; (4) the forge's round 3 (J52). Launch from a clean
worktree ff'd to a PUSHED commit (its own worktree per job, `JACK_REPO=`,
`JACK_WATCHER=cpu`); copy its receipts into main's `gpu_submissions.jsonl` on
harvest; do not remove a worktree while a watcher lives. Every JACK slot's
first act: `kernels status` on each running slug AND the last 5 lines of its
chain log — **a log saying "CHAIN DONE home" is not proof (it lied for 4
days, S36): a segment is home only when its cells' records say rc=0.**
**GPU (rulings 96, 124).** The Kaggle account is shared: OUR meter counts
only our jobs, and **Kaggle's refusal is the truth**. **W50 = 30 h, Sat 12-12
00:00 → Sat 12-19 00:00Z; 0.9 h charged (T1.14 re-buy, in flight). It
EXPIRES Friday midnight and J54 is its use (ruling 210)** — seat J54's
timing cell TODAY. A refusal ends the week's GPU plan; nothing retries in a
loop. Colab: one try per job, no loop. No first launch of a GPU job or of a
NEW learner shape on a CPU kernel without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it (J42). The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` 4.0 GB free (workers refuse under 3 — nothing new on `/`); `/data` 32 GB free, swinging with other tenants. Scratch,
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

*Order of work: **J54** step 1 (seat the GPU timing cell — minutes, and W50
expires Friday) → **J53** (why seeing hurts: box probe today, cells on the
first free seat) → **J48** (tend B-mem's five chains; read look 1 once) →
**J54** steps 2–3 → **J55** (K1 on a bounded memory: draft) → **J50** (A's
chain launcher) → **J52** (forge round 3, lane forge) → Next-up.*

### J53 — Why does seeing make brain B WORSE than blind? Find the fault (E2 fell 3/3)
part: Eye + His brain · stage: 2 · step: 1 → 4 (an instrument check; names no brain) · prior: `STAGE2_PREDICTION.md` §10; `e2_unlabelled_eye.md`; PUBLISHED_PRIORS §1, §5
prior: published — plain SAC on raw high-dimensional input fails or collapses without a learned encoder + augmentation (SAC-AE, Yarats 2019; RAD, Laskin 2020; DrQ-v2, Yarats 2021); wide unscaled inputs destabilise the critic (SimBa 2024: running-stat norm is necessary). That predicts "no better than blind", NOT "ten times worse": worse-than-blind is what a pipeline fault looks like (scale, normaliser, a 128-wide noise input drowning the 12 body/needs numbers). Ours: E2-B 0.69/0.57/1.30 vs eye-zeroed twin 5.84/9.55/12.20; no plain learner has reproduced a published number on a row/pixel input here.
**Do.** (1) TODAY, box < 15 CPU-min, jack-std, text result in `docs/research/e2_diagnosis.md`: (a) print the E2 observation's per-channel min/max/mean/sd over 5k random-policy decisions, raw AND as the learner sees it after its normaliser — beside `bins16`'s; (b) **is the food in the eye at all?** fit a ridge/linear probe and a 2-layer MLP from the row128/name eye alone to "bearing bin of nearest food" on 20k random-policy decisions, held-out accuracy beside chance and beside the same probe on `bins16`. (2) Write the prior paragraph above into PUBLISHED_PRIORS §5 with the authors' necessary settings (DrQ-v2: conv encoder, ±4 px shift, n-step 3; SimBa: RSNorm) beside ours. (3) Draft + freeze yourself (rulings 127(c), 135) `docs/research/prereg/e2b_why_blind.md`: S2-B exactly as E2, seeds 3101–3103 (E2's — paired), T 300k, ONE kernel a seed holding three arms: **N** the eye replaced by fixed-seed noise of the same width and scale (width/normaliser, no information), **S** the E2 eye through the published fix the probe points at (RSNorm'd input, or a small shared 1-D conv encoder — pick ONE, say why), **Z** eye zeroed (the floor). Bar before launch, E2's own: an arm "eats" = late meals a life > 2 × Z on ≥ 2 of 3. Timing cell first if the shape is new. Launch on the first seat(s) that free, at most 2. Read ONCE by `e2_read` extended with a planted test.
branches: probe at chance → the eye is broken, not the brain: fix `paint="name"`/row128 (option, default byte-equal), re-run the probe; no learner seed until it reads above chance. · probe fine, N as bad as E2 → width/scale is the fault; S is the repair candidate. · N ≈ Z and S eats → B needs the published encoder/normaliser on raw sight: that S IS brain B's arm for the re-drafted race. · N ≈ Z and S falls → raw sight is where the published record says a world model earns its seat: INBOX first line, J54's read decides. · unclear → say so; no extension without a sitting.
serves: M3 (a race on a task that can tell brains apart), M5 (the eye first) · philosophy 4 (a failure is fixed, not filed), 3, 7 (END-FIT: learned perception).
**done when:** the probe numbers are in `e2_diagnosis.md` and the three-arm read is written in `STAGE2_PREDICTION.md` §11.
state: 12-14 07:25–15:40 (JACK) steps 1–2 DONE (`f74cba37`, `32e337ee`): E2's eye at chance (ridge .180 vs .160; bins16 .566); namebits above (ridge .308). e2b Z/N/NB/S built + chain identity ALL PASS (`e7143fc9`); `--variant e2b` ready, race jobs REFUSED on the draft. PRIORS §5 written.
state: 12-14 15:58 (DIRECTOR, ruling 216) freeze `e2b_why_blind.md` as drafted the moment timing prices it. H+HY = `prereg/e2c_mouth_eye.md` (3101–3103, 300k, H/HY/own Z a kernel, e2b's bar; HY eats → H not credited); freeze e2c BEFORE e2b is read; e2c seats after e2b's, ≤ 2 seats. e2c BUILT `132c349c` (carry test ALL PASS).
state: 12-14 17:30–20:45 (JACK) READER `4103391c` (`e2b_read e2b|e2c`, late ≥ 150k, FROZEN-only, once; ALL PASS). S's conv cost a FAULT, fixed `b063aff5`. Box-priced (Kaggle ≈ 0.78× box): e2b Z/N/NB ≈ 10.2, S 3.95 dec/s → S cell ≈ 27 h, `max_segments` ≥ 4, ≈ 90 kernel-h; e2c Z binds ≈ 10.5 h → ≥ 2, ≈ 32 kernel-h.
state: 12-15 05:58 (DIRECTOR, ruling 220; 217–218 are spent — e2b is frozen on GPU) e2c, two tracks, neither waits. CPU (unchanged): timing on the ≈ 08:30Z seat → price → freeze e2c BEFORE e2b is read. GPU: ONE Kaggle-only timing probe now on the idle 2nd seat (≤ 1 T4-h, timing seeds, Z/H/HY in one kernel, must print gpu), NO retry, no Colab. GPU venue ONLY if 3 kernels price ≤ [Kaggle's own W50 hours left − e2b's unflown seeds at worst case − 1 T4-h], home by Fri 18:00Z, price home before the CPU timing prices e2c or e2b's 3rd seed lands; then venue into the prereg BEFORE the stamp, all arms one venue, serial on seat 2. Else CPU as drafted; price → sheet (e).
state: 12-15 03:27 (JACK) GPU probe HOME (S 45.58 / Z 50.35 dec/s, 2 cells, jax gpu, 0.21 h) → 217's switch FIRED (3 kernels 5.8 T4-h; 11.3 if 4-cell contention halves every rate; ≤ 12). Venue = variant key `c41c8b0e` (test PASS, CPU bodies byte-equal). **e2b FROZEN `83de251f`**; reader now refuses a family not home (it would have burned the once-read on nothing). CHAIN LAUNCHED (seeds 1→2→3 serial, ONE GPU seat, wt `/data/wt/jack-e2bg` @83de251f, NO_FAILOVER): s3101 `jack-ladder-1797305215`, log `/data/jack-logs/e2b/chain_e2b_gpu.log`. NEXT: tend (≈ 2–4 h a seed); e2c: CPU timing on the 09Z seat → freeze e2c BEFORE e2b is read; all 3 home → `e2b_read e2b` ONCE → STAGE2_PREDICTION §11. e2b's CPU timing is moot. · 06:09 (JACK) ruling 220 executed: e2c GPU venue for timing only `25b35639` (Z/H/HY @973 one kernel, own file `e2c/timing_kernel_gpu.json`, race venue still CPU; tests PASS). PROBE PUSHED `jack-ladder-1797314934` (wt `/data/wt/jack-e2cg`, NO_FAILOVER, log `/data/jack-logs/e2c/launch_j53_e2c_gpu_timing.log`), seat 2; e2b s3101 on seat 1. NO retry. NEXT: harvest → if home + all gpu: price 3 kernels at the 3-cell rate vs [Kaggle's meter − e2b unflown at 11.3 − 1] and Fri 18Z → venue into e2c prereg before stamp, else CPU (08:30Z timing proceeds regardless); miss → sheet (e).

### J54 — Brain A on the unlabelled eye: this week's 30 free GPU-hours (W50 expires Fri 24:00Z)
part: His brain (A) · stage: 2 · step: 4 (a pilot — decides no race verdict) · prior: §2, §33; `a2_official.md` (A2-off REPRODUCES 851.8); `a_pilot_s2.md` (s4101 on `bins16`: 8.0 late meals a life vs lr-0 twin 1.26); sheet (e); rulings 187, 210
prior: published — DreamerV3 learns from raw vectors and pixels with ONE preset (symlog inputs, no per-task tuning; Hafner 2023/2025); this is the input class where it beats model-free learners (MR.Q 2025 tables). Predicts: A eats on the eye where B fell. Ours: A 3.62 T4-h per 300k on `bins16`; on row128 UNTIMED; two lives on a 2×T4 session (one GPU each) UNTIMED.
**Do.** (1) FIRST, today: ONE Kaggle 2×T4 kernel < 1 T4-h — two A lives, one a GPU, 20k decisions each, eye row128 + `paint="name"` as a vector through the preset's MLP encoder (no other setting moved from the pilot), timing seeds (not 3001–3021, not 4101–4104) → dec/s a life → sheet (e). Reuse J50's paired cell (`f9699fa0`). Check `gpu.submit`'s own estimate BEFORE pushing. (2) While it flies, text: `docs/research/prereg/a_pilot_e2.md` — `a_pilot_s2.md`'s shape and bar unchanged ("eats late" margin, ruling 182), only the eye differs; seeds 4103, 4104 and ONE lr-0 twin on 4103, 300k each, stated here before any runs; freeze it yourself (127(c)). (3) Launch the three lives on W50 (≈ 11 T4-h at the old rate; refuse if the timing cell prices them > 24 T4-h — then 4103 + twin only). Read ONCE.
branches: Kaggle refuses → Colab, one try for the timing cell only; the lives wait for quota. · A eats late on both seeds and the twin does not → INBOX first line "A eats where B fell"; the sitting drafts the race on this eye. · A falls too → with J53's probe: probe fine = both brains fail on raw sight at 300k → the sitting orders the eye/curriculum question, no race yet; probe at chance = the eye was broken, re-run after J53's fix. · J53's probe reads at chance BEFORE step 3 launches → hold step 3 until the eye is fixed (step 1 still runs: it is timing).
serves: M3 · standing objective 3 (expiring GPU) · philosophy 3, 6.
**done when:** the paired rate is on sheet (e) and the pilot is read once in `a_pilot_e2.md`.
state: 12-14 08:22–10:30 (JACK) steps 1–2 DONE: 2×T4 13.20/13.13 dec/s a life (sheet (e)); world `e2nb` + `a_pilot_e2.md` FROZEN `f8515b7c` (4103, 4104, twin 4103 lr-0, 300k).
state: 12-14 19:23–12-15 03:33 (JACK) all three lives HOME, uncut, rc 0, 300k, Kaggle T4 3.77–3.85 h each (~22 dec/s).
state: 12-15 03:50 (JACK) **READ ONCE `387f539e`**: s4103 0.93, s4104 1.49 late meals a life vs lr-0 twin 1.42 → frozen reader prints **VOID** (twin ≥ s4103); neither seed eats late (bins16 was 8.0). The twin sits at the bins16 lr-0 floor 1.26, so VOID's "world leaks reward" looks like an overlap with "A falls" → INBOX QUESTION.
state: 12-15 03:52 (DIRECTOR) ruling 219: the read stands **VOID as printed** — a frozen rule is not re-worded after its read, and nothing is re-run or re-bought. "A did not eat late on either seed" stays beside it as description only; no doc may cite this pilot as "A falls" or as "the world leaks". Its use: handed to the sitting with J53's e2b read for the eye/curriculum question. Order DONE; JACK goes on down the Order of work (J55, J50). New preregs: VOID needs a twin floor fixed before launch (219 (c)).

### J48 — B-mem, the race's memory control: five units flying — tend them, read look 1 once
part: His brain (B-mem) + Memory · stage: 2 · step: 4 · prior: §6, §5 (b); B-7c, B-7d REPRODUCE (−171.69 in Ni 2023's −190.9…−154.5, twin −1490); freeze sheet S7, S12–S17, S22–S23, block (f); rulings 188, 198, 207–209, 211
prior: published — recurrent SAC with a GRU holds velocity-only tasks (Ni 2023; POPGym); training windows bound what memory learns (R2I, Memoroids). Ours: 10.0–10.4 dec/s → 27.8–37.0 kernel-h a 3-life unit. The record does not say whether memory changes eating on visible food; E1 says the measure is near its ceiling, so expect a tie — it is still the control the re-drafted race needs (same rule, same seeds, B's lives home).
**Ruled (209) — units 1/2 COUNT.** Decided without any B-mem number seen: seeds 3001–3006 stay in the race. Both losses were machine faults that killed every cell alike before any read (ruling 207's void pin; the seg-1 carry-load KeyError that also killed unit 3), so no seed was chosen by its outcome. Their relaunch allowance is SPENT: any further cut on units 1–3 → `--void` by name, no question. **Do first:** remove the PROVISIONAL hold in `export_s2` (keep its test, re-pointed to a planted unit); add under the prereg's stamp a `DEVIATIONS` line naming rulings 207–209, the two pins and the resume; `stage2_read --bmem-half` must also PRINT the same statistic with 3001–3006 left out, labelled "sensitivity, decides nothing".
**Ruled (211) — no unit 6 or 7 yet.** Look 1 needs 3001–3010 (units 1–4). Unit 5 flies on. Seats that free go to J53, J55, then the forge; look 2's units are seated only after look 1 is read and says "continue".
**Do.** Every slot: `kernels status` on the five slugs + the chain logs (`chain_s2m_*_r208.log`); a segment is home only if its cell records say rc=0. Look 1 (3001–3010 whole) → `stage2_read --bmem-half` ONCE by its frozen rule → "B-mem's HALF" in `stage2_a_vs_b.md`.
branches: a cell cut at the cap on unit 4 or 5 → ruling 197's ONE relaunch from its last carry; units 1–3 → `--void`. · look 1 cannot be whole because of voids → read at the n the frozen rule allows, else say "look 1 unreadable" in INBOX; never swap seeds. · the reader refuses → fix the reader with a planted test; never read by hand.
serves: M3 (the race must not mistake "has memory" for "has a world model"), M7 · philosophy 3, 4.
**done when:** look 1 is read once and written under "B-mem's HALF".
state: 12-14 06:24 (JACK) ruling 208 executed `10466c49` (`S2M_RESUME`: seg 1 of units 1–3 on a pin holding `104b1482`, each mounting its own seg-0 kernel, carry checked against the seg-0 receipt). Units 1–4 RUNNING past the carry load; unit 5 (3013–3015) `jack-cpu-1797229424`. 5/5 seats. Nothing read. Dead seg-1 records → `segments/dead_seg1_61c69a41/`.
state: 12-14 06:41 (DIRECTOR) rulings 209, 211 above. Later launches use `JACK_REPO=/data/wt/jack-s2m208`.
state: 12-14 20:30 (JACK) ruling 209 "Do first" DONE `070c5711`: export_s2 hold lifted for units named in `S2M_COUNTED` {1,2: 209} (an uncounted provisional unit still held — planted + mutant); `--bmem-half` prints the 3001–3006-left-out statistic as "sensitivity, decides nothing" (planted both ways, mutant caught); DEVIATIONS line under STATUS-BMEM (rulings 207–209, pins). Tests ALL PASS.
state: 12-15 05:10 (JACK) tend: 15/15 newest seg records rc 0, cut+resumable (Kaggle CPU); unit 1 seg 3 819–825k (7.1 dec/s), unit 2 901–912k (7.5), unit 3 836–840k (8.7), unit 4 seg 2 644–656k, unit 5 681–691k; next segments pushed 04:33–04:57. ETA: unit 2 home ≈ 08:30Z (FIRST free CPU seat → J53 e2c timing), unit 3 ≈ 10Z, unit 1 ≈ 12Z, unit 4 ≈ 16Z (one more short seg) → look 1 ≈ Tue 16Z; unit 5 ≈ 17Z. Reader checked: `--bmem-half` refuses missing/not-whole cells BEFORE writing the read-once. NEXT unchanged: look 1 = `j24_launch --variant stage2mem export` → `stage2_read --bmem-half` ONCE.

### J55 — Does "he keeps learning" survive a memory he could actually carry? (OUTSIDER 12-09)
part: Learning to eat + Memory · stage: 2 · step: 1 → 4 · prior: PUBLISHED_PRIORS §10 (re-checked 12-09); `docs/OUTSIDER.md`; `pilot_b.py:372`
prior: published — full resets with a replay buffer smaller than the run LOSE progress (Nikishin 2022: emptying the buffer nullifies it; AltNet 2025: 1M → 400k FIFO, resets decline); what holds under a bounded buffer is partial resets on a 100k FIFO, or FIFO + reservoir. Ours: K1 (resets) holds its seat at 1M with a buffer that keeps the WHOLE life (0.86–0.97 of late lives eating vs 0.00) — never measured bounded.
**Do.** Text first: `docs/research/prereg/k1_bounded_buffer.md` — S2-B + K1 as raced on `bins16`, T 1M, 3 seeds (name fresh ones), three arms a seed in ONE unit: whole-life buffer (today's), 100k FIFO, 100k FIFO + 200k reservoir; twin lr-0 on one seed. Bar, the forge's frozen "eats late" ruler, unchanged. Freeze it yourself (127(c)); timing cell if the reservoir is a new shape; seat ONE unit at rank 3.
branches: FIFO arm stops eating late, reservoir holds → K1's verdict gets the footnote "with a reservoir" and END-FIT row 2 names the buffer; the reservoir is entered in the forge pool. · all hold → K1 stands bounded; say so in CHAMPIONS. · all bounded arms fall → INBOX first line: "keeps learning" is unproven on a person's machine; the forge's next round is drawn from §10.
serves: M7, END-FIT row 2 (still learning on their machines) · philosophy 4, 7.
**done when:** the prereg is frozen and its unit is seated (or queued by rank with the launch line written).
state: 12-14 06:41–12:55 (DIRECTOR 212; JACK) DRAFT `530e6b8c` `prereg/k1_bounded_buffer.md` (S2-B, 1M, 3301–3303, W/F/R a unit + lr-0 twin 3301, ≈ 60 kernel-h); arms `9025b70b`, chain carry of both stores `d15ee3f8` (cut == whole, ALL PASS); carry 0.47 × S2-B's.
state: 12-14 22:45 (JACK) launcher `9ee8314a`: `j24_launch --variant k1b` (units 1–3 W/F/R, unit 4 twin; timing W/F/R @3391–3393, own file; refused on draft). test ALL PASS.
state: 12-15 04:25 (JACK) ruling 219 (c) applied to the draft BEFORE freeze: twin gate was "< 0.10 and below K1-W" (a failing W could trip it) → now VOID iff twin ≥ 0.10 alone (r2's lr-0 twin read 0.020; 5×), evaluated first; NOT JUDGED (W < 0.176 on ≥ 2/3) a separate gate. No reader yet; it must code both gates apart.
state: 12-15 04:39 (JACK) READER BUILT: `experiments/k1b_read.py` — VOID (twin ≥ 0.10 alone) and NOT JUDGED (W < 0.176 on ≥ 2/3) coded apart, then HOLDS/FALLS/DEGRADES on r = X/W; reads the unit files `k1b_s<u>.json`, refuses draft / moved metric hash / cut / missing / second read. `tests/test_k1b_read` ALL PASS, pre-219 mutant caught.
state: NEXT: first CPU seat J53's e2c timing leaves (clean wt at HEAD, JACK_WATCHER=cpu): `j24_launch timing --variant k1b --pin <HEAD>` → price → set cap → freeze → seat ONE unit. All 5 CPU seats B-mem at 04:25.

### J50 — Brain A's chain launcher (whatever eye the race is drafted on)
part: His brain (A) · stage: 2 · step: 4 (machinery — decides no verdict) · prior: as J54; sheet (e)
**Do.** Box/text only. Finish `experiments/brain_a/stage2_launch.py`: the segment job body (seg 0 must END COMPLETE once its ckpt is written) + chain loop → `launch()`; planted test cut == whole on a smoke life (`in_world resume-test` shape); the eye is a parameter the frozen prereg names, never a default. It still refuses every race seed without `**STATUS-A: FROZEN`. The chain must exit non-zero and say FAILED when any cell is rc≠0 (S36's rule, built in from the start).
branches: > 2 slots → say what is left, take the next order. · sheeprl's resume differs from the smoke shape → write the difference into sheet (e) and test the real one.
serves: M3 · philosophy 5.
**done when:** `launch()` runs a smoke life cut == whole and refuses by name without the stamp.
state: 12-09 22:38 (JACK) guard `be60a286` (7/7, mutant caught) + `carry_source()` `36f68d95` (seg k mounts only seg k−1's COMPLETE kernel, same seed, 500k ckpt; planted test ALL PASS). Paired timing on ONE Colab T4 read: 0.25–0.30 × single — "halves" did not fire; 2×T4 is J54 step 1.
state: 12-14 13:40 (JACK) segment job BUILT `f4ea1196`: `segment_job`/`segment_kernel_body` (run to boundary, pack `carry_s<seed>_g<seg>/`, never raise → COMPLETE + receipt); eye from a `**A-EYE: <world>` prereg line, no default; fixed seg 0 being given total 1M. Box test real shape ALL PASS: resume from read-only moved carry, replay 100/env bit-equal + 100 new; no-replay control rc 1. Cut ≠ whole: every row after the cut differs (world not saved) → sheet (e).
state: 12-14 13:55 (JACK) chain loop BUILT `2fde9a80`: `run_chain` — Kaggle only (JACK_NO_FAILOVER pinned + venue refused), receipt stamped with Kaggle status → `carry_source` → seg 1; FAILED rc 1 on any bad segment; resumes from home receipts (`/data/jack-logs/brain_a/stage2/`). Fake-Kaggle test ALL PASS: 7 planted faults each FAILED at the right segment, nothing pushed after; mutants 3/3 caught. Real prereg unstamped → REFUSED rc 2.
state: 12-14 14:00 (JACK) smoke entry BUILT `e7f5d88c`: `stage2_launch --smoke --seed 4201 --eye e2nb` = the same `run_chain`, 2 × 2k, timing seeds only, own dir `.../stage2/smoke`, est 0.15 h; fixed seg_t/total never reaching the kernel body (defaulted to 500k/1M). Test ALL PASS, mutant caught.
state: NEXT: on one free GPU seat: `launch_detached.sh …/launch_j50_smoke.log $PY -m experiments.brain_a.stage2_launch --smoke --seed 4201 --eye e2nb` → SMOKE DONE closes J50. (J48 14:00: unit 3 seg 1 home rc 0 ×3, 392–397k dec, 7.2 dec/s; seg 2 `jack-cpu-1797255442`.)
state: 12-15 01:24 (JACK) smoke LAUNCHED on the J54 twin's freed seat (twin home rc ok): `jack-ladder-1797297876` pushed, waiter pid 699059, log `/data/jack-logs/brain_a/in_world/launch_j50_smoke.log`. NEXT: harvest → SMOKE DONE closes J50.
state: 12-15 02:50 (JACK) **SMOKE DONE** (`launch_j50_smoke.log`): seg 0 `jack-ladder-1797297876` ckpt 2000, seg 1 `jack-ladder-1797298857` ckpt 4000, both ok, from Kaggle; billed 0.26 h a segment vs declared 0.15 (overrun marked). Done-when met → J50 DONE for the Director to move.

### J52 — Forge round 3: P2 and P6 against K1 at the long rung (lane forge)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: FORGE.md F3; `FORGE_POOL.md` (P2, P6 entered); round 2 read 12-06 by its frozen ruler (P2 0.335 · P6 0.330 · B+K1 0.239 · lr-0 twin 0.020); §5; rulings 189, 201, 205
prior: published — each of P2 / P6 has its source and settings in the pool entry, authors' settings beside ours in the draft (`276e1876`). Ours: K1 holds the seat BY VERDICT at 1M.
prior: P7 (PUBLISHED_PRIORS §34, 12-14) — value IN HAND: optax `adamw` `weight_decay=1e-2`, no mask, actor + critics (SimBa 2410.09754 code/Table 7; Li 2023 critic 0.01). optax's default 1e-4, which `pilot_b.py:348` hands today, is token decay (lr·wd 3e-8, ×0.97 over 1M) and is not a candidate; J17 h1 ran exactly that.
prior: P7 expected — BELOW K1 at rung S, near base B or a partial delay: decay alone is "generally low performance" on SAC, with "high synergy with full-parameter resets" (Nauman 2403.00514); with LayerNorm in value RL, L2 "does not benefit" (Lyle 2402.18762, C51). Learnable: unknown. No decay-only known answer exists; check the optimizer with a zero-gradient shrink test (×0.9970 per 1k updates at lr 3e-4).
**Do.** The forge worker builds the R3 arms, the launcher variant, `r3_read` and the judge lock (round's judge files only, never `registry.py`), then freezes `r3_spec.json` itself: rung M, 1M × 10 seeds, arms B+K1, P2, P6, C5 (yardstick), lr-0 twin — 50 cells / 17 units, line 310 kernel-h. Seats: rank 4 — whatever J53 and J55 leave once B-mem's units 1–3 come home (≈ Tue–Wed). Everything short of launch is done NOW so the first free seat is taken the same slot. **Scout N1 (FIELD_WATCH 12-14, ruling 215):** enter `P7` — AdamW weight decay on actor and critics, NO wipes — in `FORGE_POOL.md` with its prior (arXiv 2612.17786; Lyle 2024) and a decay value taken from a published SAC/AdamW source (none on file → a `RESEARCH:` INBOX line, and P7 waits for round 4); if the value is in hand before `r3_spec.json` freezes, P7 joins r3's rung S only (never M), same seeds as the other S lines.
branches: both climb → K1 loses the seat to the better by the frozen rule; stage 2's B arm does NOT change (ruling 185). · neither → K1 keeps it. · price > 310 kernel-h → cut to the better of P2 / P6 by r2's ruler, not seeds.
serves: M3 (his learning rule, by race) · philosophy 3, 5.
**done when:** round 3 is frozen and its first units are seated.
state: 12-09 14:57 (DIRECTOR, ruling 205) C5 in rung M; draft `276e1876` not frozen, no seed. No forge commit since (the stop).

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
1. ~~Harvest `T1.14`~~ DONE 12-14 19:09 by `JACK_REUSE_KERNEL`: PASS
   (attempt 10, the 18 specs on it no longer blocked by it).
2. E3 from `docs/OUTSIDER.md` (critic sees kinds, actor does not): prior +
   draft prereg only, on E2's eye; no run before J53 is read.
3. `ROADMAP.md` M3/M4 status lines: E1, E2, T2.01 as a reproduction.
4. One Kaggle-CPU cell < 1 h (rank 0, only when a seat is free): brain A's
   size1m updates/s on CPU → sheet (e) (what a person's machine would get).

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S37** → **S35**.*

### S37 — `run next` must work and must not offer stage-3 specs (ruling 213)
**Do.** (a) `/data/jack-logs/awaiting` row `J1-chain` (since 11-14, not a
registered spec, PID gone) makes `run next` exit 3: its harvest is the J1
read long in the ledger/journal — confirm by grep, then clear the row the
way the tool prescribes and say what you verified. (b) T2.01's 9 direct
dependents (T2.16 T2.17 T2.18 T3.02 T3.04 T3.05 T4.04 T5.01 T5.07) are
READY and held to stage 3 by prose only: hold them with the mechanism the
registry already has for parked specs (the one `NE.01`'s parking uses); if
none exists, a `stage3_hold` list `ready()`/`next` skip and `blocked`
labels, default empty, with a planted test. No sha moves, no row runs.
branches: (a) no harvest evidence → leave the row, INBOX what is missing. · (b) changes any spec hash → stop, INBOX.
serves: `run next`/`blocked` tell the truth · philosophy 4.
**done when:** `run next` exits 0 and lists none of the nine.
state: 12-14 15:10 (SYSTEM) DONE `d6c64740`. (a) `J1-chain` = XL.00→LF.03 chain, both
harvested (939ee710, 1400d818) → row deleted. (b) `registry.STAGE3_HOLD`: `ready()`/`next`
skip the nine, `blocked` names them; no sha moved (270 diffed); planted test + mutant.
`run next` rc 0, lists none of the nine.

### S35 — Small harvest faults (one slot)
**Do.** (a) `j24_launch` timing harvest writes `decisions_per_s: null` for
stage2mem cells — compute it. (b) `j24_chain` fails import on the 3.9
project venv (`float | None`) — `Optional[float]`. (c) A read-only spec
(`T2.01`) declares a `gpu` budget and needs `JACK_REUSE_KERNEL`: add a
read-only exemption that submits nothing, with a test that a spec which
DOES submit cannot claim it. (d) Dashboard: a "Walking (display only — a
published walker, not Jack)" slot for `/data/jack-video/walk/walk_s20.mp4`.
(e) `gpu.submit`'s "all backends failed" JobResult drops the backend's
`job_id` and fetched `artifacts` — keep both, so a reattach of an ERROR
kernel returns its files (test with a planted errored job).
branches: any of these > 1 slot → leave it, say so.
serves: cheaper, truer slots · philosophy 4, 5.
**done when:** each is fixed with a test or declined with a reason.
state: 12-14 21:30 (SYSTEM) DONE `04cd8779`. (a) already fixed a43dba25 (verified). (b) 7 modules
import on 3.9 (5 named + ofn_critic/split_critic), AST test. (c) `dispatch_guard.READ_ONLY_GPU`
= {T2.01}; gpu.submit refuses a submit from it. Only the runner path — `dispatch.sh`'s own
pre-flight still wants hours. (d) pinned walk film. (e) kept. Each: planted test + mutant.

## INBOX — one line each, workers add, the Director empties
(emptied 2026-12-14 06:41 — ruling 208 kept, units 1/2 → ruling 209, J48;
false "CHAIN DONE home" → S36 + header; E2 falls → ruling 210, J53, J54;
OUTSIDER K1 buffer + RESEARCH §10 → ruling 212, J55; `paint="name"`, rulings
205–207 kept and folded; E1 + LAB's unstuck ceiling → header (1.62 ×);
B's 32-update burst and A's CPU rate → Next-up 4, recorded for stage 3;
Kaggle's shared 30 h → GPU line; T2.01's 9 READY dependents + `J1-chain`
row → ruling 213, S37; `gpu.submit` drops artifacts → S35 (e); `S2M_RELAUNCH`
code record → not needed, `S2M_RESUME` + the DEVIATIONS line are the record
(ruling 209); orders stale + T1.14 re-buy → Next-up 1, PROGRESS.)

- ANSWERED 02:56 (ruling 218): (JACK, J53) e2b GPU probe's install miss — **default A stands, and it is now SPENT** (re-push `jack-ladder-1797302291`, already flying under 127(c)). Ruling 217's one re-push was for an install that dies before any cell runs and before any number is seen; a torch/SB3 pin clash is that class as much as jax-cuda. It consumes the retry, it does not add one: any further miss of this probe, for ANY cause (error, refusal, device check FAILED, timeout) → GPU track over, e2b on CPU as drafted, price/miss → sheet (e). ≤ 2 T4-h in all stands; ruling 217's switch rule (≤ 12 T4-h, home by Fri 18:00Z, before the first CPU unit seats) untouched; the CPU timing at ≈ 09Z and the freeze wait on nothing. See J53 state. [asked: QUESTION (JACK, J53): e2b GPU probe died at pip install (SB3 2.9.2 vs the Pascal fix's torch==2.5.1 constraint; ~0.05 T4-h, no cell ran), fixed `b9550cf2` — ruling 217 allowed one re-push only for a jax-cuda miss; may this install miss take that one re-push? | options: A re-push once (total still ≤ 2 T4-h) / B CPU as drafted | default: A at the next JACK slot]
- (SYSTEM 12-15) DONE `0dc8ffd9`: the Pascal torch pin now runs only on a GPU with compute cap < 7.0 (or unknown) and writes PIP_CONSTRAINT only if torch 2.5.1 installed — a T4 kernel is untouched, so SB3 2.9.2 installs; tested by executing the prefix (mutant caught). J53's own re-pin still works on top. Staled T0.12 (regate). Found: `tests/test_j24_launch` fails at HEAD in the ruling-217 test (line 1444) — a cell child runs /usr/lib64/python3.9 with no jax, so 'not a GPU' never prints; not caused by this commit.
- (JACK, J54) `gpu.submit(prefer="kaggle")` falls back to Colab on Kaggle's "Maximum batch GPU session count of 2 reached" — a capacity refusal, for a 6.5-h life; J54's order forbids lives on Colab. Proposal: a `kaggle_only=True` (or refuse-on-capacity) flag for `--pilot` kernels so a full seat waits instead of re-venuing. Caught by hand 10:16, PID killed.

- (LAB, J53) An eye arm for J53's family, built and tested, not wired: `experiments/mouth_eye.py` `MouthEye` (namebits 1152 → [closeness, lift of the look his mouth named at meals] 256; tables online from empty, carried across death, `state()` for the chain) + `YokedMouthEye` (must fail: imprints a random recent look at each meal). Probe ALIVE 2/3 by a rule frozen before its seeds (`441a7f39`): .420/.710/.733 vs raw namebits .334/.206/.398, yoked .145/.258/.208 (LAB.md). Proposal: arms E2B-H + E2B-HY beside Z/N/NB/S in `e2b_why_blind.md` before its freeze, same bar (eats > 2×Z on ≥ 2/3); HY must not eat. Needs: a `pilot_b2` key + chain carry of `state()`.

- ANSWERED 15:58 (ruling 216): (JACK, J53) LAB's MouthEye arms H/HY — default B stands (e2b's question is answerable without H, and nothing may delay its freeze). e2b freezes as drafted; H + HY run as their own family `e2c_mouth_eye.md` on seeds 3101–3103 with their OWN Z cell in the same kernel (free: 3 cells ≤ nproc 4), e2b's bar, HY must not eat; frozen by the worker before e2b is read; seated only after e2b's units. See J53 state.

- (JACK, J54/J53) Both of Kaggle's "2 batch GPU sessions" are held by OUR OWN two QUEUED kernels — T1.14 `jack-ladder-1797224934` (queued since ~05:08, its watcher already ended attempt 9 ERROR on 21600 s timeout, so nobody harvests it if it runs) and J54 s4103 `jack-ladder-1797243161` (since 10:12). `kernels list --mine` shows no third party (the "[Private Notebook]" row is dated 2010). Journal lines say "behind the shared cap"; that phrasing hides that the T1.14 kernel is an orphan holding a seat. Director: cancel or keep T1.14's queued kernel?

- (RESEARCH, J52 P7) §34: the published AdamW value for SAC is 1e-2 (SimBa; Li 2023 critic-only), at least 100× the optax default 1e-4 that `make_b(optimizer="adamw")` hands, which is token decay. P7 is enterable now at `weight_decay=1e-2` (passed via `optimizer_kwargs`). The record predicts it lands BELOW K1 (decay alone is weak on SAC; its gain comes paired with resets), so pricing it at rung S only, as ruling 215 says, is right. The cheaper first check is logging weight norms on base B against K1: if B's norms do not grow, decay has nothing to fix.
- (JACK, J53) `experiments/conv_eye.py` (J22 h4's conv arm) uses `nn.Conv` inside sbx's `fori_loop` — the same XLA:CPU path measured 21× slow today (442.7 vs 20.8 ms/grad); `conv_eye_s.CircConv1D` is the tested equal-function fix. Matters only if that arm is ever re-raced or re-priced: its old timings overstate a conv encoder's cost.
- (LAB, Person model) The trust race's rig hands him the truth every round ("an empty site sends him to the other"), so every claim is verified even when ignored. `experiments/lab_partial_trust.py` (frozen `ea3a2445`, seeds 0–9): with PARTIAL checking (4 sites; an ignored claim is checked only if his own guess finds food) the shipped `_trust` (laplace-w30) migrates **.110** after the swap vs **.779** on full checking; exp-decay-h15 .156; laplace-full −.334. A time-forgetting Laplace (h 30 rounds) migrates .557 (9/10 seeds) but is DEAD by its own claim-life guard (.716 vs .771, bar −.05, missed by .005). Proposal: when the seat is next raced (and its tie-break is declared), SO.10's arena gains a partial-verification life; the migrate leg as built cannot see this fault.
- ANSWERED 00:53 (ruling 217): (JACK, J53) e2b's S timing on W50's expiring GPU — **B, bounded, and A is not delayed**. The first freed GPU seat still goes to J50's smoke (0.15 h, ready). Meanwhile build `--venue kaggle-gpu` for `j24_launch timing` (CPU default byte-equal, test; the cell prints jax's device and FAILS if it is not a GPU), then ONE Kaggle-only probe ≤ 1 T4-h on the next free GPU seat, timing seeds, pricing S AND Z; one re-push only if the miss is the jax-cuda install (≤ 2 T4-h in all), Kaggle refuses → over, no Colab. e2b flies on GPU only if the probe prices all 3 seed-kernels (Z/N/NB/S, 300k) ≤ 12 T4-h, home by Fri 18:00Z, AND that price is home before e2b's first CPU unit is seated; else CPU as drafted and the price goes to sheet (e). One venue for every arm of every seed, never mixed; the venue is written into `e2b_why_blind.md` BEFORE its freeze; arms, seeds, T, bar untouched. CPU timing at ≈ 09Z and the freeze proceed regardless (ruling 216). See J53 state.
- ANSWERED 03:52 (ruling 219): (JACK, J54) a_pilot_e2 VOID vs "A falls" — **default A stands**: the read is recorded VOID as the frozen reader printed it (the rule was frozen before the read; re-wording it now would be choosing the verdict after seeing the numbers), "neither seed ate late; twin 1.42 at the bins16 lr-0 floor 1.26" stays beside it as description, nothing re-run. It still goes to the sitting with J53's e2b read for the eye/curriculum question. From now on a prereg's VOID clause names a twin floor fixed before launch, so a failed learner cannot trip it. J54 is DONE — take J55 / J50. See J54 state.

- (RESEARCH, stage 2 A arm) §11 re-checked 12-15: (a) D58's "TPU unreachable" matches a KNOWN kaggle-cli bug (#1197: `enable_tpu` pushes silently run on CPU; fix PR #1219 merged 10-26, unreleased — not in our 2.2.4) and `Tpu1VmV38` is retired; `TpuV5E8` is the documented id. The record says re-open S12 (a) once: one ≈ 0.1 TPU-h probe from CLI git-main, fresh slug, `machine_shape` TpuV5E8, `enable_gpu` off, print `jax.devices()` + check the TPU meter — 20 TPU-h/week (+67%) lapse unused today. (b) Colab's FAQ forbids free runtimes driven by "remote control" / "bypassing the notebook UI" — `gpu.submit`'s Colab fallback is that; J54's `kaggle_only` proposal should be the default. (c) Our 22 dec/s on a T4 is NOT slow (published DreamerV3 12–18 FPS on A100/V100/3080 Ti); the cheap lever left is overlapping his 28 ms simulator with learning (≈ 1.6×, inf) or packing lives on one accelerator — both unpublished for world models, 1 T4-h timing cells, each re-passing the A2-off band before a life moves.

- (JACK, J53) The `tests/test_j24_launch` red SYSTEM filed 12-15 (ruling-217 test, l. 1444) is the interpreter, not the code: both ruling-217 tests PASS under `/data/venvs/jack-std/bin/python` (the file header names it); under `/data/venvs/jackthelearner/bin/python` (→ /usr/bin/python3.9, no jax) the cell child dies at `import jax`. Proposal: the test skips-with-reason (or refuses by name) when jax is absent, so the wrong venv cannot read as a red.

- ANSWERED 05:58 (ruling 220): (JACK, J53) e2c on the idle 2nd GPU seat — **A, bounded; the CPU track does not wait.** ONE Kaggle-only GPU timing probe now (≤ 1 T4-h, timing seeds, Z/H/HY as the three cells of ONE kernel, device check must print gpu); NO retry — any miss, any cause → e2c on CPU as drafted, price/miss → sheet (e). e2c flies on GPU only if 3 seed-kernels at the probe's 3-cell rate price ≤ [W50 hours left on KAGGLE'S OWN meter − e2b's unflown seeds at its 11.3 worst case − 1 T4-h reserve], home by Fri 18:00Z, AND that price is home before e2c's CPU timing prices it or e2b's 3rd seed lands, whichever is first — the freeze never waits on the probe, e2b's read never waits on e2c's venue. One venue for every arm of every seed; venue in `e2c_mouth_eye.md` BEFORE its stamp; serial on the 2nd seat only, e2b's chain never queued behind it; a < 1 h kernel (J50's smoke) goes between seeds. Bar, arms, seeds, T, reader untouched. The 08:30Z CPU timing proceeds regardless. See J53 state. [asked: QUESTION (JACK, J53): W50's 2nd Kaggle GPU seat is idle and ≈ 4.6–10 T4-h expire Fri 24Z after e2b's 5.8–11.3, while CPU seats are the bottleneck (B-mem 5/5 to ≈ 17Z, then e2c ≈ 32, k1b ≈ 60, forge r3 ≈ 310 kernel-h). May e2c (H/HY/own Z, still DRAFT) take ruling 217's shape on that seat — one Kaggle-only GPU timing probe ≤ 1 T4-h now (H, HY, Z priced), then venue written into the prereg before its freeze only if 3 kernels price ≤ the W50 hours left after e2b's projection and home by Fri 18Z; one venue for all its arms; bar/arms/seeds/T untouched? | options: A GPU probe now under 217's rules / B CPU as drafted (timing on the ≈ 08:30Z CPU seat) | default: B [JACK 05:40 correction: e2c on CPU re-derives to ≈ 25 kernel-h, not 32 — a 3-cell kernel gives ≈ 1.33 vCPU a cell, the 0.78 ratio assumed ≤ 1; see e2c prereg]]

## DONE (kept one day)

- **S36** (12-14): a chain segment with any cell rc≠0 / error / no record prints `SEGMENT k FAILED`, writes `/data/jack-logs/chain_failed/<slug>` (`run status` prints it), chain exits 1; j24/b7mem/r1 chains; planted test + mutant; 10 variants' job bodies byte-identical. Flying chains run old code — their slot check stands.
- **J49** (12-14 05:25): E1 read — `bins16` primary saturated (planner 1.62 × B). **E2 read once — FALLS 3/3** (0.69/0.57/1.30 vs blind twin 5.84/9.55/12.20) → J53, J54.
- **J47** (12-09): `LF.03` PASS attempt 5 — M1 MET, current.
- **J51** (12-09): T2.01 booked as a reproduction, not his body; 38 dependents listed for stage 3; venues declared.
- **S33**, **S34** (12-09): reaper spares fresh dirs; foreign-impl specs refused at write time.
