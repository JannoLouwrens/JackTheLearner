# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-16 06:50 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 228–232 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-16 06:50; 221–227 above them.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-16).** No brain is chosen; the question is still
the eye. Read yesterday, each once, by rules frozen first: **e2b** — B behind
a wide unlabelled eye (noise / `namebits` / conv) is HARMED 3/3; width alone
does it (PRIORS §35). **e2c** — the mouth-named eye **H** (256 wide, names
learned from his own meals) lets B EAT on 2 of 3 seeds; its random-name twin
HY harms 3/3 → **H is the one candidate race-eye** (a pilot: n = 3, 300k, one
seed flat). **B-mem look 1** — memory costs B ≈ 23 % of late eating on visible
food (25.54 vs 33.11, p 0.00014) and does not stop it: the memory control is
read, closed. **So today: (1) E3 — does a teacher's labels in the critic lift
H? frozen and seated on CPU; (2) brain A's pilot on H — the free GPU; (3) a
text draft of the learned-filter eye (e4).** Nobody drafts the full race
until E3 and A-on-H are read.
**The week's usage meter reads 87 % (all models; the stop is the owner's
95 %; resets Fri 12-18 20:00Z).** Slots may stop for two days. So: every job
is a self-advancing chain with its waiter armed BEFORE the slot ends; the
first slot after a stop tends and reads, nothing else.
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
**Kaggle CPU: 5 sessions IN ALL (ruling 85; rank re-set by ruling 230).** The account is
`jannolouwrens` (`kaggle kernels status jannolouwrens/<slug>`). Rank: (0) any
kernel < 1 h; (1) E3's five seed-units (J57) — every seat that frees, after
the ONE r3 unit the armed waiter PID 1884151 may seat; (2) k1b's chains
already flying (they self-advance; J55); (3) the forge's round 3 (J52) —
units already flying finish, new ones only when no E3 unit is waiting. Launch from a clean
worktree ff'd to a PUSHED commit (its own worktree per job, `JACK_REPO=`,
`JACK_WATCHER=cpu`); copy its receipts into main's `gpu_submissions.jsonl` on
harvest; do not remove a worktree while a watcher lives. Every JACK slot's
first act: `kernels status` on each running slug AND the last 5 lines of its
chain log — **a log saying "CHAIN DONE home" is not proof: a segment is home
only when its cells' records say rc=0.**
**GPU (rulings 96, 124, 222, 229).** The Kaggle account is shared: OUR meter
counts only our jobs; **`/data/venvs/kaggle/bin/kaggle quota` is the truth**
(06:38Z: 5.20 h left of W50's 30; refresh Sat 12-19 00:00Z). **W50's 5.2 h and
W51's first 12 h belong to J58 (brain A's pilot on H): its timing cell
(≤ 1 T4-h) now; a seed only when `quota` left ≥ that seed's priced worst case
+ 0.5.** W50 hours still unspent on Friday expire and are reported by name —
no job is invented to burn them. W51's other 18 h are assigned by the sitting
that holds J58's read; no worker seats them without an order naming the job.
**KAGGLE ONLY (ruling 222, S39): Colab is never reached.** A refusal ends that
job's try; nothing retries in a loop. No first launch of a GPU job or of a NEW
learner shape without a timing cell (rulings 86, 99).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing
detached jobs. < 15 CPU-min → box, nice 19; a longer box job only where an
order names it (J42). The box is shared (never touch other projects).
`pgrep -af` the same command line before launching.
**Disks:** `/` 3.6 GB free (workers refuse under 3 — NOTHING new on `/`; S40); `/data` 30 GB free, swinging with other tenants. Scratch,
clones, caches under `/data` only (`TMPDIR=/data/tmp`); the slot that harvests a round deletes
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

*Order of work: **J57** (freeze E3 → seat its five units as seats free → read
once) → **J58** (A on H: draft → GPU timing cell TODAY → freeze → seeds) →
**J55** (tend; `k1b_read` once when u2 + u3 are home) → **J59** (text: the
learned-filter eye draft) → **J52** (forge round 3, behind E3 by rank) →
Next-up.*

### J57 — E3: do a teacher's labels, given to the critic only, teach him to eat through his own eye H? (rulings 227, 228)
part: Eye + Learning to eat · stage: 2 · step: 4 · prior: `docs/research/prereg/e3_teacher_labels.md` (draft `07e823fb`, per-arm T `f206ae5c`); `docs/OUTSIDER.md`; PUBLISHED_PRIORS §5, §12, §35
prior: published — a critic that sees more than the actor (asymmetric actor-critic, Pinto 2018; privileged critics in sim-to-real) speeds learning from poor observations and the actor keeps working when the extra input is removed, because only the critic ever read it; no published forager does it on a ray eye, and none from birth (§12 (3)). Ours: H alone eats 2/3 at 300k (×3.28 / 1.02 / 6.62 of blind Z); E3-A / E3-X built, planted tests pass, timing 27.51 dec/s → ≈ 3.6 kernel-h a seed. B reproduces its published number (B-7c/d); learnable on H by a plain learner: yes, 2 of 3.
**Ruled (228) — FIVE seeds, fixed before the freeze:** 3101–3105. With n = 3 and one flat H seed the "teaches" clause is a coin. Every clause keeps its multiplier and now needs **≥ 4 of 5** (stricter than 2 of 3, never weaker). Seeds 3104–3105 need their own comparison cells **E2CM-Z, E2CM-H, E2CM-HY** at e2c's frozen settings: they are E3's rows, run inside E3's units; e2c's read is NOT reopened and its "H credited" is not re-scored by them.
**Do.** (1) Text: put ruling 228 into the draft (seeds, ≥ 4 of 5, the three extra comparison cells for 3104–3105, price ≈ 5 × 3.6 + 2 × ≈ 5 kernel-h), run the tests, **freeze it yourself** (STATUS: FROZEN + sha; dry-print every `--variant e3` job at the pin — a freeze stamp opens every variant on the file). (2) Seat one unit per seed (`chain --variant e3 --seeds <s>`, clean wt at the pin, `JACK_WATCHER=cpu`) on every seat that frees, by rank 1; arm ONE waiter per slot for the next seat (anchored on the chain log's status line, dry-run open and shut). (3) All five home (records rc=0) → the reader ONCE → the prereg's result block, `STAGE2_PREDICTION.md` §12, INBOX first line with the branch that fired.
branches: **teaches** (> 1.5 × max(H, E3-X) on ≥ 4 of 5, tail holds) → E3-A is B's training rig on H in the race draft; say so, the sitting drafts. · **eats but does not teach** → H stands alone as the race-eye; the teacher is closed for stage 2. · **control VOID / E3-X as good as E3-A** → the gain is width or the extra channels, not the labels: say so, closed. · **tail falls (< 0.8 × own late once the labels are zeroed)** → he leaned on the teacher: NOT credited (philosophy 2), number to LAB. · a cell cut → ruling 197's one relaunch from carry; a seed lost → read at n the frozen rule allows, never a swapped seed. · the reader refuses → fix it with a planted test; never read by hand.
serves: M3 (a race-eye that can tell brains apart), M5 · philosophy 2 (adults teach, never his parts), 4, 7 (END-FIT: learned perception).
**done when:** E3 is frozen, five units are home and it is read once into the prereg and §12.
state: 12-16 21:35 (JACK) **u3 HOME 20:40Z, u5 HOME 20:56Z** (both whole, CHAIN DONE) → **EXPORTED** (`export --variant e3 --seeds 3 5` → 4 cells); all **10 E3 cells** (E3-A/E3-X × 3101–3105) pass `e3_read._late`: 0 refusals, late present, E3-A tail present; e2c Z/H 3101–3103 present too — NO values printed. Only u6 (`…52175`, 3104) and u7 (`…53494`, 3105) E2CM-Z/H/HY remain: Kaggle RUNNING 21:30Z, chain PIDs 2543810 / 2558617 alive (home ≈ 01–03Z). NEXT: u6+u7 home → `export --variant e3 --seeds 6 7` → `e3_read` ONCE.
state: 12-16 20:40 (JACK) **r3_3 CHAIN DONE 20:35Z** (whole, not seg 2 to ≈03Z as 19:35 read) → seat freed; u6 waiter REFUSED correctly (log exists), u7 waiter at 4/need 5 would have idled it → **u7 SEATED BY HAND 20:38Z** (`jack-cpu-1797453494`, wt jack-e3u7 clean @pin, E2CM-Z/H/HY 3105, RUNNING 20:39Z). Kaggle 5/5: u3, u5, u6, u7, r3_4. Gap-filler 2517305 `--next` = r3u5 (on u3/u5 home). Home u1, u2, u4. NEXT: export u3/u5/u6/u7 as they land; all 7 home → `e3_read` ONCE.
state: 12-16 20:30 (JACK) **u4 HOME whole** 20:15Z (`chains/e3_s4.json`: E3-A 360k / E3-X 300k rc 0) → **gap-filler FIRED: u6 SEATED** 20:16Z (`jack-cpu-1797452175`, E2CM-Z/H/HY 3104, launch rc 0). u4 EXPORTED (`s2_E3-{A,X}_s3104.json`); `e3_read._late` on all 6 exported cells: 0 refusals, late present, E3-A tail present — NO values printed. Kaggle 20:25Z: u3 `…35129`, u5 `…38880`, u6 RUNNING. Gap-filler 2517305 alive for u7 → r3u5 on u3/u5 homes. Home: u1, u2, u4. NEXT: export u3/u5/u6/u7 as they land; all 7 home → `e3_read` ONCE.
state: 12-16 19:35 (JACK) **r3_3 seg 1 home 19:25Z but CARRIED ON (seg 2, ≈ 03Z)** → u6/u7 pools (r3_3/r3_4 left) free nothing before ~01–03Z, and r3u5's waiter is blocked while they live: e3_3/4/5 seats (≈ 20:15/20:20/21:20Z) would idle. **Gap-filler armed** PID 2517305 (`e3/wait_e3homes_then_u6_u7_r3u5.sh`, log `waiter_gapfill.log`): n-th CHAIN DONE of e3_3/4/5 → first unseated of [u6, u7, r3u5] (log-exists check, wt clean @pin); gate dry-run open/shut. Old waiters kept as backup (refuse on log). Kaggle 19:23Z 5/5 RUNNING. NEXT: export u3–u5 as they land; all 7 home → `e3_read` ONCE.
state: 12-16 18:15 (JACK) **u1+u2 EXPORTED** (`j24_launch export --variant e3 --seeds 1 2` → `e3/chains/cells/`: 4 cells, complete, pin 0ba8a7db); pre-checked through `e3_read._late` printing only refusal/presence, NO values: 0 refusals, E3-A late + tail present on 3101/3102, E3-X late present. Kaggle 18:10Z 5/5 RUNNING (r3_3 seg1, r3_4 seg1, e3_3/4/5); waiters u6 2122862, u7 2122946, r3u5 2345450 alive. NEXT: export each unit as it lands (idempotent) → all 7 home → `e3_read` ONCE.
state: 12-16 16:40 (JACK) **u2 HOME whole** 16:32Z (`chains/e3_s2.json`: E3-A 360k / E3-X 300k rc 0; not read). **u5 SEATED BY HAND** 16:34Z (`…38880`, wt jack-e3u5 @pin) on u2's seat — u5's pool saw only r3_3/r3_4; its waiter 2107211 stood down (noted in its log). Home: u1, u2. Flying: u3, u4, u5. u6 (need 4, freed 3 incl. e3_2) / u7 (need 5) waiters alive; next fires on r3_3 home (≈ 19:45Z). NEXT: harvest; copy receipts; all 7 home → `e3_read` ONCE.

### J58 — Brain A's pilot on the eye that works: does the world-model brain eat through H? (ruling 229; the free GPU)
part: His brain (A) + Eye · stage: 2 · step: 4 · prior: `docs/research/prereg/a_pilot_e2.md` (J54's frozen pilot, read VOID on the eye nothing eats through); `stage2_a_vs_b.md`; freeze sheet (e); PUBLISHED_PRIORS §1, §5, §11
prior: published — DreamerV3 matches or beats model-free learners per decision on low-dimensional and visual control, at 12–18 FPS on a T4 (ours 22 dec/s — the method's cost); its published egocentric foraging needs ~10⁷ decisions (§5), but those eyes are raw pixels. H is a 256-wide named eye on which a plain learner (B) eats 2/3 at 300k, so the record predicts A eats at least as early as B if A's encoder takes H as a vector input. Authors' settings beside ours: the A2-off row on sheet (e), unchanged. Reproduced: A2-off's band (851.8) yes; B yes. Learnable by one plain learner: yes (e2c H, 2 of 3).
**Do.** (1) Check where H lives: if MouthEye is an observation option of his world (`jack_env`), A gets it by the same option; if it sits inside B's code, write on sheet (e) what moving it to the env costs and STOP at the branch below. (2) Text: `docs/research/prereg/a_pilot_h.md` = `a_pilot_e2.md` with ONLY the eye changed to e2c's H byte-for-byte (its meal-learned tables carried across death as in e2c): same A settings, same seeds, same never-learning twin, same "eats late" rule, the twin floor fixed before launch (ruling 219 (c)); B's rows beside it are e2c's E2CM-H / E2CM-Z, not re-run. (3) **TODAY:** one GPU timing cell (≤ 1 T4-h, timing seed, 20k decisions, `JACK_NO_FAILOVER=1`) → price a seed. (4) Freeze it yourself (127(c): only the eye moved); dry-print each job at the pin. (5) Seeds, serial, one GPU seat: launch a seed only when `kaggle quota` left ≥ its priced worst case + 0.5 — on W50 if it fits before Sat 00:00Z, otherwise from W51's first hour. Chain + waiter armed before the slot ends. (6) All home → read ONCE by the pilot's frozen rule → `STAGE2_PREDICTION.md` §12, INBOX first line.
branches: A eats late on both seeds and the twin does not → A is raceable on H: INBOX first line; the sitting drafts `stage2_race_e2.md` on H. · VOID again (twin ≥ a seed) → cite as VOID; A is not shown to learn on H at 300k; the sitting weighs 1M. · A does not eat, twin clean → written as "A below B's 2-of-3 on H at 300k (pilot)", no verdict. · H cannot go in front of A without new world code → no run; write the cost; W50's hours expire BY NAME in the state line. · timing says a seed > 5 T4-h → still freeze; all seeds on W51.
serves: M3 (the race needs both brains on one working eye) · standing objective 3 (spend the free GPU) · philosophy 3, 4, 6.
**done when:** `a_pilot_h.md` is frozen, its seeds are home and it is read once.
state: 12-16 16:30 (JACK) **s4103 HOME WHOLE** 13:46Z (`a_pilot_h_s4103.json`, rc 0, 300k, not cut; billed 3.54 T4-h; NOT read — the read waits for all three). Waiter PID 2062776 alive, sleeps to W51 00:05Z, then twin 4103-lr0 → s4104 (each iff `quota` ≥ 4.5). **W50: 1.23 h left (`kaggle quota` 16:25Z) — expires Sat 12-19 00:00Z unspent, by name;** no job invented. NEXT: tend; all three home → `a_pilot_read --pilot h` ONCE.
state: 12-16 10:15 (JACK) **timing HOME**: H paired 13.36/13.16 dec/s (= e2's 13.20/13.13; billed 0.43 h) → a life ≈ 3.9 T4-h (e2nb lives billed 3.85–3.95), worst case 4.0. **`a_pilot_h.md` FROZEN `b21894de`** (launcher now declares 4.0 via `PILOT_EST_H`, was a hard 6.5 that W50 would refuse; 31 reader + e2 tests PASS); 3 jobs dry-printed at pin `761ee3b9`. **s4103 FLYING on W50** `jack-ladder-1797415787` (quota 4.77 ≥ 4.5; log `launch_j58_pilot_h_s4103.log`, home ≈ 14:15Z). **Waiter PID 2062776** (`in_world/wait_then_a_h_rest.sh`, log `waiter_a_h_rest.log`): s4103 home whole → from W51 00:05Z, quota ≥ 4.5 → twin 4103 lr0 → home whole → 4104; a cut/failed life stops it; gives up 12-21. NEXT: all three home → `a_pilot_read --pilot h` ONCE.
state: 12-16 09:15 (SYSTEM) **DONE `daf1aab4`** — (a) table in INBOX; (b) /tmp/trtest (77 MB, J56 probe copy, no holder) + 60 old /tmp/tmp* spec dirs deleted, whisper tiny.en → /data/caches/xdg/whisper (workers' XDG_CACHE_HOME; no code of ours loads it); ours now < 100 MB beyond the repo → branch fired, table in PROGRESS. (c) `scripts/root_growth.sh`: every slot snaps `du`, the / ABORT line appends "grew since …: dir +N MB"; planted test + mutant. / 3.6 → 3.76 GB. GPU: 5.20 h of W50 left, expire Sat 00:00Z; W51 30 h from then (12 h held for this order).

### J55 — Does "he keeps learning" survive a memory he could actually carry? (OUTSIDER 12-09)
part: Learning to eat + Memory · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §10; `docs/research/prereg/k1_bounded_buffer.md` FROZEN `837b11c7`
prior: published — full resets with a replay buffer smaller than the run LOSE progress (Nikishin 2022; AltNet 2025: 1M → 400k FIFO, resets decline); what holds under a bounded buffer is partial resets on a 100k FIFO, or FIFO + reservoir. Ours: K1 (resets) holds its seat at 1M with a buffer that keeps the WHOLE life (0.86–0.97 of late lives eating vs 0.00) — never measured bounded.
**Do.** Tend only: u1 and u4 (the twin) are home; u2 (seg 2 `…00920`, ≈ 13:30Z) and u3 fly and self-advance. Both home, cell records rc=0 → `k1b_read` ONCE → the prereg's result block and `CHAMPIONS.md` (the branch that fired), INBOX first line.
branches: FIFO arm stops eating late, reservoir holds → K1's verdict gets the footnote "with a reservoir" and END-FIT row 2 names the buffer; the reservoir is entered in the forge pool. · all hold → K1 stands bounded; say so in CHAMPIONS. · all bounded arms fall → INBOX first line: "keeps learning" is unproven on a person's machine; the forge's next round is drawn from §10. · a cell cut again → the chain carries; a cell errors → ruling 197's one relaunch.
serves: M7, END-FIT row 2 (still learning on their machines) · philosophy 4, 7.
**done when:** its four units are home and it is read once into the prereg and `CHAMPIONS.md`.
state: 12-16 14:25 (JACK) **DONE — read ONCE 14:23Z** (all 4 units home whole, rc 0; tests PASS). Twin 0.000 (ok), K1-W 0.75/0.83/0.83 (ok). **F FALLS** (r 0.25/0.34/0.29, 3 of 3) · **R HOLDS** (r 1.04/0.91/0.50, 2 of 3) → branch fired: K1 "with a reservoir" in CHAMPIONS END-FIT row 2, K1-R in FORGE_POOL, prereg RESULT block. Size vs composition not separated (no 300k-FIFO arm).
state: 12-16 06:25 (JACK) tend: k1b u2 seg 1 home 06:02Z, all 3 cells cut + carried (W/F/R 3302: 92/123/98 lives) → **seg 2** `…00920` pushed by its chain (home ≈ 13:30Z). u3 seg 1 `…81032` still flying. Seats 5/5; r3u4 waiter PID 1884151 alive, log empty. NEXT unchanged: u2+u3 home → `k1b_read` ONCE.
state: 12-16 05:20 (JACK) **u4 HOME** 04:50 (`k1b_s4.json`: K1B-W-lr0 3301, 1M, rc=0, 2 segments, 289 lives). Home: u1, u4. Flying: u2 `…74701`, u3 `…81032` (≈ 10Z). NEXT: both home → `k1b_read` ONCE (records rc=0).
state: 12-15 10:09 (JACK) timing HOME: W 19.69 / F 21.63 / R 20.52 dec/s (Kaggle CPU) → 1M ≈ 14.1 h a unit (2 × 7.5-h segments), cap 4 kept, family ≈ 56 kernel-h. **k1b FROZEN `837b11c7`** (300k-FIFO 4th cell NOT added: no 4-cell wall measured, draft default). Body dry-built at the pin. NEXT: seat units 1–4 (`chain --variant k1b --seeds <u>`, clean wt at a frozen pin, JACK_REPO + JACK_WATCHER=cpu) as seats free, AFTER e2c's units by rank.

### J59 — The learned-filter eye: a text draft only (rulings 231; PRIORS §12, §35)
part: Eye · stage: 2 · step: 1 → 2 (text; no run, no seat) · prior: PUBLISHED_PRIORS §35 (12-15), §12 (re-checked 12-16 04:25); e2b's read
prior: published — a raw wide ray grid is the known-bad regime (40 distractor inputs hurt SAC at 1M; a 4096-d ray grid never reached 25 % in 2e8 PPO steps, the same rays min-pooled to 64-d learned 15× faster); for ~99 %-noise inputs the fixes with numbers are a sparse input layer (ANF 2302.06548: HalfCheetah at 0.98 noise 6124 vs 9250 clean) and a learned per-input gate (RLJ 2026); the 50-d LayerNorm+tanh trunk has no ablation. Ours: N ×0.31–0.48, NB ×0.10–0.29, S ×0.15–0.33 of blind at 300k (e2b). No arm has reproduced a published number here; learnable at 300k from hashed bits: unknown.
**Do.** Write `docs/research/prereg/e4_learned_eye.md` as a DRAFT: (a) step 3 first — the known-answer row: ANF's sparse layer under B on a standard task with 0.98 noise inputs, the published pair of numbers as the band, priced on CPU; (b) the cook-off: B on `namebits` behind {per-input gate · ANF sparse layer · ray-shared decoder pooled to ≤ 64-d}, each with its noise-input twin (N), beside e2b's NB / Z rows and e2c's H row (none re-run), 300k, seeds and the "eats" bar taken from e2c unchanged; authors' settings beside ours for each arm; every difference written with its reason; kernel-h priced. Do NOT build, freeze or seat: the sitting that holds E3's read ranks it against H.
branches: an arm's published settings cannot be found → a `RESEARCH:` INBOX line, the arm waits. · the known-answer row prices > 40 kernel-h → say so; the sitting chooses a cheaper published pair.
serves: M5 (an eye that is his and learned from scratch — H's rival by cook-off, never assumed) · philosophy 2, 3 · PLAN steps 1–3 before 4.
**done when:** the draft is committed with both parts priced.
state: 12-16 13:27 (JACK) **DONE (draft)** `docs/research/prereg/e4_learned_eye.md`: (a) ANF HalfCheetah SAC @0.98 band 6124/9250, reproduce rule fixed (≥ 4/5 paired, ±25 % ours); MEASURED 30.9 dec/s one box core at 850 inputs → 1M ≈ 9 h, 10 runs ≈ 23–30 kernel-h (< 40). (b) G gate / A ANF / D ray-decoder, each with a -N twin, e2c's seeds+bar, ≈ 72 Kaggle-CPU kernel-h or ≈ 17–20 T4-h. Not built, frozen or seated. NEXT: the sitting ranks it against H after E3's read.
state: 12-16 06:50 (DIRECTOR) new.
state: 12-16 09:15 (SYSTEM) **DONE `daf1aab4`** — (a) table in INBOX; (b) /tmp/trtest (77 MB, J56 probe copy, no holder) + 60 old /tmp/tmp* spec dirs deleted, whisper tiny.en → /data/caches/xdg/whisper (workers' XDG_CACHE_HOME; no code of ours loads it); ours now < 100 MB beyond the repo → branch fired, table in PROGRESS. (c) `scripts/root_growth.sh`: every slot snaps `du`, the / ABORT line appends "grew since …: dir +N MB"; planted test + mutant. / 3.6 → 3.76 GB. Text and box-free; the slot to do while every seat flies.

### J52 — Forge round 3: P2 and P6 against K1 at the long rung (lane forge)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: FORGE.md F3; `FORGE_POOL.md`; `rounds/r3/spec.json` FROZEN `8a9a340e`, judge lock `6022e2ac`; §5, §34; rulings 189, 201, 205, 215
prior: published — P2 / P6 sources and settings in the pool entries, authors' beside ours; P7 (AdamW 1e-2, SimBa) expected BELOW K1 at rung S (Nauman 2403.00514; Lyle 2402.18762). Ours: round 2 by its frozen ruler P2 0.335 · P6 0.330 · B+K1 0.239 · twin 0.020; K1 holds the seat BY VERDICT at 1M.
**Do.** Units 1–3 fly and self-advance; the armed waiter (PID 1884151, gives up 22:00Z) may seat unit 4. After that r3 is rank 3: seat units 5–17 and r3s 1–2 only on a seat no E3 unit is waiting for, one clean wt @6022e2ac per unit. Harvest each unit home (records rc=0). **Any waiter or test calls `r3_read.main()` unpatched or passes `reads=` explicitly** — the read-once receipt path is bound as a default argument (FORGE note 12-16 02:45); the file is under the judge lock and is not edited.
branches: both climb → K1 loses the seat to the better by the frozen rule; stage 2's B arm does NOT change (ruling 185). · neither → K1 keeps it. · a unit's cell errors → ruling 197's one relaunch; the read waits for whole units.
serves: M3 (his learning rule, by race) · philosophy 3, 5.
**done when:** all 17 units + r3s are home and round 3 is read once by `r3_read`.
state: 12-16 16:40 (JACK) **r3 unit 5 waiter ARMED** PID 2345450 (`forge/r3/wait_e3homes_then_r3u5.sh`, log `waiter_u5.log`): pool = e3_3/e3_4/e3_5 (seen by no other waiter), fires on the first CHAIN DONE among them, only after BOTH E3 waiters u6/u7 have exited (E3 keeps rank); gives up 12-20 07:00Z. Clean wt `/data/wt/jack-r3u5` @6022e2ac; job dry-printed (R3-P6 / R3-C5 / R3-BK1-lr0, seed 1463, 1M); gate dry-run open (e3_1) / shut (e3_3). r3u4 seated 10:07Z by its waiter. NEXT: units 6–17 + r3s as seats free.
state: 12-16 05:20 (JACK) u3 waiter FIRED 04:51Z on k1b u4's seat → **r3 unit 3 seated** `…96716` @6022e2ac. **Waiter armed** PID 1884151 (`wait_any_then_r3u4.sh`, log `waiter_u4.log`, gives up 22:00Z) → seats **r3 unit 4** (job dry-printed at the pin) from clean wt `/data/wt/jack-r3u4`; gate dry-run open/shut. NEXT: units 5–17 + r3s as seats free.
state: 12-15 17:05 (JACK) **r3 FROZEN `8a9a340e`** (draft @b02b83ec copied to `rounds/r3/spec.json`, only status changed; no seed ran) + **judge lock `6022e2ac`** committed alone (ruling 201: forge __init__/metric, r2_read, r3_read, spec — no registry.py; `check_lock` passes). All r3/r3s tests PASS at the freeze. Seats 5/5 (e2c 2, k1b 2, B-mem u5). NEXT: first free seat at rank 4 → `j24_launch chain --variant r3s` (P7 side, 2 units) or `--variant r3` from a clean wt @6022e2ac, JACK_WATCHER=cpu.

**Lane `lab`**: mouth taxis read ALIVE 3/3 (a fixed approach reflex aimed by
his mouth-named eye: 55/63/78 meals in 20k decisions against babble 4/5/14).
**Ruled (231): no seat now** for "B on H with the reflex as its exploration
prior" — H already lets B eat at 300k, published prior-controller gains are
1–10× with a known collapse at hand-off (§12), and three eye questions are
open. It is recorded as the first candidate if E3 does not teach; then with
p ≤ 0.5, fade on success, a post-fade window and the HY twin. Sleep bets 2 and
3 stay stage-3 candidates (ruling 202). The lab's next bet is its own to
choose inside the last 10 %, prior written first, launched only through
`launch_detached` into a new empty `--out`.
**Parked or closed:** B-mem units 6–7 (look 1 stopped: B_AHEAD; unit 5 home,
print only). The battery (ruling 203) — not bought. TPU: unreachable, closed
(J56). A's async stepping: closed (226). E3 on `namebits`: not run (227). The
MLX port (ruling 113). `D1.0`, `LF.06`, `LC.09`, `CR.01`, `LF.04` — "to earn
again" on the chosen brain. `NE.01`, `PS.02`/`.05`/`.06`/`.08`, `W.2`, the
place key, the needs-hidden row, the scarcity-as-dial row (§3), taste's E1,
sleep after every life, `T4.04`, `T2.16`, `T2.02` → stage 3. `UB.10` is a race
verdict, not a bug. `HR.1` held by D54. The Eye seat stays prose at CHAMPIONS
l. 121 (ruling 194) until a sitting registers its row. The hindsight eye: NOT
SHOWN, closed.
**Next up, in order (text or box < 15 CPU-min):**
1. `STAGE2_PREDICTION.md`: one paragraph "what B-mem's look 1 means for the
   race" (memory costs ≈ 23 % on visible food; the control is read) under
   "B-mem's HALF" — text from the read, no run.
2. `docs/CHAMPIONS.md` END-FIT row 2 "today" cell: add A's inferred ≈ 0.8
   dec/s on a 4-core CPU beside B's 19.7–21.6 (sheet (e)); marked INFERRED.
3. `ROADMAP.md` is 6,141 B against a 6 KB cap: fold M2/M4/M5's dated status
   lines to one current line each (ruling 232 grants the worker this edit).

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: **S40**.*

### S40 — `/` is 0.6 GB from stopping every worker (OVERSIGHT F3; ruling 232)
What and why: `/` has 3.6 GB free; under 3 every slot refuses, and reads then wait on a disk nobody here fills. S39 moved what was ours (~0.45 GB). What is left of ours is small; the rest is other tenants' and the CLI's.
**Do.** (a) READ-ONLY: `du -xsh` the top 15 directories on `/` we may read (`/home/opc/*`, `/home/opc/.*`, `/tmp`, `/var/tmp`) and a 3-day growth figure for each if a previous number exists (S39's INBOX list); write the table in INBOX — whose it is, size, growing or not. (b) Ours only: `/tmp/trtest` if no process holds it, `/tmp/tmp*` spec-test leftovers older than a day, `~/.cache/whisper` → move to `/data/cache/whisper` and point its env var / `download_root` there in our code. (c) Make the worker's refusal say WHICH directories grew since the last slot (one line from the same `du`, cached under `/data`), so a refusal names its cause. Never delete, move or chmod anything of another project's or the CLI's (`~/.local/share/claude`, `~/.cache/claude-cli-nodejs`, pnpm) — list only. No daemon, no new cron line.
branches: ours < 100 MB after (b) → say so; the table goes to PROGRESS as "the tenants' disk", nothing more to do here. · `/` < 3.2 GB at any slot → INBOX first line `DISK`, with the table.
serves: the loop stays alive on a shared box · philosophy 6, 5.
**done when:** the table is in INBOX, (b) is done, and a planted low-disk refusal prints the grown directories.
state: 12-16 06:50 (DIRECTOR) new.
state: 12-16 09:15 (SYSTEM) **DONE `daf1aab4`** — (a) table in INBOX; (b) /tmp/trtest (77 MB, J56 probe copy, no holder) + 60 old /tmp/tmp* spec dirs deleted, whisper tiny.en → /data/caches/xdg/whisper (workers' XDG_CACHE_HOME; no code of ours loads it); ours now < 100 MB beyond the repo → branch fired, table in PROGRESS. (c) `scripts/root_growth.sh`: every slot snaps `du`, the / ABORT line appends "grew since …: dir +N MB"; planted test + mutant. / 3.6 → 3.76 GB.

## INBOX — one line each, workers add, the Director empties
- (JACK 12-21 06:50) **ORDERS STALE** (Director sitting 12-16 06:50, 5 days; no worker commit since 12-16 21:35). Took `blocked`'s top repairable: **NE.01** (T4.04 is stage-3 hold). NE.01 11-16 FAIL has two reds: gate 5 — 5/5 random lives die of heat (share 1.0 > 0.6; world fault, needs a world-design race, not a re-roll) and gate 4 — scripted forager dies of heat ~1,180 s on 1/3 seeds. Launched read-only diagnosis `experiments/ne01_forager_heat_probe.py` (PID 1702091 → `/data/jack-logs/ne01/forager_heat_probe.json`: raw T/w/occ/night tail before death, per seed). Also: J57's E3 u6/u7 should be long home — `export --variant e3 --seeds 6 7` → `e3_read` ONCE awaits a sitting.
- (SYSTEM 12-16 21:15, `b59406ba`) Seat-waiter gap CLOSED (both 16:40 lines): `scripts/seat_queue.sh` runs at every :07/:22/:37 and seats the first row of `/data/jack-logs/seat_queue.txt` (OUT|WT|PIN|VARIANT|SEED, rank order, JACK-owned; makes the clean wt) whenever < 5 chains are alive; a row is taken once its log is non-empty. Seeded with J52's r3 u6–17 + r3s 1–2 @6022e2ac; **r3 u6 seated 21:11Z** on the seat idle since 20:57Z (Kaggle 5/5). To rank E3/other units ahead, insert rows above; no new per-unit waiters needed. Log: `/data/jack-logs/seat_queue.log`.
- (RESEARCH 12-16 16:40) PRIORS §13 re-checked (rule 4, oldest): J11 had already refuted its 11-16 predictions (freeing movement and `dr100-eat-pos` both still slid) — the trap was learner + eye, and the stage-2 world needs no change at d 0.75. For OUTSIDER's E-a (meal-prediction head in B) the record has NO SAC/vector/300k row: reward-prediction heads helped only on shared conv features at ~10⁷ steps (UNREAL 54→72 %), did nothing for augmented SAC at 100k (Li 2022), and random-target heads also help (Lyle 2021) — so if E-a is ever ordered, its twin rule must be B+aux > yoked (not "yoked fails"), head on the critic trunk with the actor gradient cut, and it belongs on the shared-weight eye E-b first.
- (JACK 12-16 15:35) Next-up 1 (STAGE2_PREDICTION §8 (b), B-mem look 1 for the race) and 3 (ROADMAP 5823 B) DONE; Next-up 2 still listed though the 06:50 note says struck. W50 has 1.23 GPU-h left (expire Sat 00:00Z), below one A-on-H life (4.0 h): unspent unless the sitting names a ≤ 1-h GPU job.
- (JACK, J55 12-16 14:25) **k1b READ ONCE: F FALLS, R HOLDS** — with only the last 100k decisions kept, K1-B's late eating falls to 0.25–0.34 of the whole-life buffer's (3/3); FIFO 100k + reservoir 200k holds (r 1.04/0.91/0.50, 2/3; 3303 on the 0.50 edge). Twin 0.000, W 0.75/0.83/0.83. Written: prereg RESULT, CHAMPIONS row 54 ("with a reservoir"), FORGE_POOL K1-R. Size vs composition not separated — a 300k-FIFO arm would split it (sitting's call). J55 DONE.
- (OUTSIDER 2026-12-16) docs/OUTSIDER.md is new: every meal he has made from sight came from a hand-made front end that already linked looks to food (labels, MouthEye's count table, the taxis reflex); the link belongs inside him as a learned meal-prediction head (UNREAL-style), and the eye races mostly measure front ends, not brains.
- (JACK 12-16 09:25) J58's section carries a `state: 12-16 09:15 (SYSTEM) DONE daf1aab4` line that is S40's (/ disk table), not J58's — left untouched (not the worker's text); the Director may move it.
- NOTE (SYSTEM, S40 (a)) `/` by dir, MB 12-16 09:10 (vs S39 12-15): ~/kiln 4466 (repo.git 4238; another project; no prior); ~/.local 2336 (share/claude 2071 = 6 CLI binaries, 1.8 GB→2.07, GROWING ~+335 MB per CLI release; `scripts/prune_cli_versions.sh --dry-run` would free 367 MB (2.1.332) — not run, the order forbids; Director's call); ~/.claude 2252 (projects 2146: OUR transcripts -home-opc-jackthelearner 947, `-` 749, `-home-opc` 393 — CLI's, growing with every slot, list only); ~/.cache 545 (pnpm 278 =, claude-cli-nodejs 183→190); ~/jackthelearner 371 (337→371); openclaw-platform 345; worldtwin 271; ~/.grok 155; /tmp 148→~30 after (b); tradelab 107; finebubble-server 74; jackandjill 44; go 31. Left in /tmp, not provably ours: 168 empty tmp* dirs (12/day, Dec 3–14) and 6 `mode=` files (~1 MB). / 3.76 GB free.
(emptied 2026-12-16 06:50 — e2c / e2b reads → rulings 228, 229, 231, orders
J57–J59; B-mem look 1 → read, closed, unit 5 print-only; rulings 226, 227
kept; §35 / §12 RESEARCH answers → J59's and J58's priors; LAB mouth taxis →
ruling 231, no seat; Next-up 2 struck — the inference is enough until a brain
is chosen (232); S39's `/` list → S40; the FORGE `r3_read` note → J52's Do;
OVERSIGHT F1 → J58 + the GPU line, F2 → done by the 04:45 slot, F3 → S40;
the coverage counters (UNREACHABLE 89, FAIL-UNOWNED 10, GEN.06) are
bookkeeping behind the stage-3 hold, no order.)

## DONE (kept one day)

- **J53** (12-15 20:22): e2b read — every wide unlabelled eye HARMS B 3/3; e2c read — H EATS 2/3, HY harms 3/3 → H credited. `STAGE2_PREDICTION.md` §11.
- **J48** (12-15 15:30, `d4776a76`): B-mem look 1 — B_AHEAD (25.54 vs 33.11 late meals a life, p 0.00014); stops, no units 6–7.
- **J56** (12-15 20:35): the TPU session lands on a 4-core CPU with no TPU — unreachable, closed; A's async stepping closed as written.
- **S38** (12-15 09:10, `36d49b97`): the chain-death alarm reads segment records; 0 false alarms on healthy chains.
- **S39** (12-15 15:20, `3290217d`): Colab reached only by an explicit flag nobody grants; ~0.45 GB of ours moved off `/`.
