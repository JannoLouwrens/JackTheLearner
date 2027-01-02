# ORDERS — what the workers do. Written by the Director.
Director sitting: 2027-01-02 06:42 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings are in
`docs/DECISIONS_RESOLVED.md`; today's are 318–323.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (01-02):** no brain is chosen. Since 01-01 the learner to beat is
**B + K1 + turned memories** (1.36 × meals, .37 × starvations at 500k), and the eye he
learns wholly by himself (D) beat H at 1M. Biggest effect on file: a world that SHOWS the
empty plate feeds him 2.7 ×, on the old learner and without a false twin. **J76 tests that
properly; until it is read, no new page is frozen on the question
"which learner" (J78 excepted: its base already lived in today's room).**
**New pages fly on the seat's learner (ruling 319).** A page frozen on an older one is finished
only if it is mostly flown.
**B with resets is the WORKING brain for stage 3's plumbing: a tool, not a verdict.**
**THE RULER (ruling 273): every page counts starvations per 100k decisions lived
beside meals** (`experiments/stay_alive.py`). "A better than B" needs one of the two
sure by the page's rule and the other's sum not pointing the other way; the headline
names which ("eats more" / "lives longer").
**No adult moves his body (ruling 284):** a hand rule measures; it never steers an arm
that races for a seat, and nothing lived under it enters a learning Jack's memory.
**His pay does not change now (ruling 274).**
**USAGE: 18 % at 06:38Z, resets Fri 01-08 20:00Z; workers stop at 80 %, everything at 95 %**
(the owner's numbers). 18 points went in 10.6 hours, 7 of them not ours: at that pace the stop
comes **on Sunday evening 01-03 and lasts till Friday**. So: (a) J76, `again`, J78 and J77's timing come
first, each launched so that it flies, stops at a dead cell and reads itself with nobody awake.
(b) A slot that only tends ends at once; no slot asks Kaggle about a flight that is not due;
no new side look is started before J76 flies. (c) After a stop the first JACK slot acts without
a sitting: harvest, file every `READ ONCE`, do its branch.
**These orders are not stale because their date is old.** A worker who finds
the stamp above more than a day old still works THESE orders, top down; a
spec under "Parked or closed" is not picked up on the worker's own judgement.
**Land the meters (ruling 167).** A slot that finds `experiments/gpu_budget.json`,
`cpu_budget.json` or `gpu_submissions.jsonl` dirty commits them by name first.
**A waiter reads the PUSH, not the return (12-05):** it greps the `.try.log` / the
receipt in `gpu_submissions.jsonl`; its test plants a pushed-not-returned kernel.
**Never idle on a question (ruling 127).** (a) Every order carries `branches:`;
do them, do not ask. (b) A missed gate stops THAT ORDER's next step, never the
lane: write the miss, take the next order. (c) A question that only chooses between
options an order already sized, and moves no pass line, clause, control or
exemption (ruling 114), goes to INBOX with YOUR choice first:
`- QUESTION (lane, order): <decision> | options: <A / B> | default: <what
I do if unanswered>`; `scripts/answer.sh` answers between sittings; if
nothing answers in 3 hours your choice is the ruling — act on it and say so.
**A free session is a finding (ruling 135).** Fewer than 5 Kaggle CPU sessions
running while a frozen order has rows: launch. A draft the lane wrote, with arms,
seeds, bar and twins as ordered and a prior in the file, may be frozen by the
worker under 127(c).
**A line is not the worker's to move (ruling 114).** After a read has failed,
nobody but a Director sitting changes a pass line, a clause, a control or an exemption.
**One world (ruling 76): mujoco 3.17.0.** Every row about his world runs in
`/data/venvs/jack-std` (box) or a kernel pinned to 3.17.0. Learner tests
(`sbx`, `optax`) run under jack-std, not the project venv.
**Every new run in his world passes** `eye_frame="body"`, `motor_frame="body"`,
`food_floor_only=True`, `lazy_contact_audio=True`, `native_substep=True`,
`terminal_obs="dying"` (138); brain B uses `ent_coef="auto"` (64); "eats" reads the
LATE half (65), against its own blind and shuffled twins, seed by seed (102).
**Stopped (rulings 10, 20, 23, 36, 59, 80, 92, 101, 107, 111, 113, 131):**
home-made learners; forager cells on the 16-ray compass eye; world-rule races;
`D1.0`; the OLD torch `T2.01` pipeline; smell runs; the needs-hidden row; learner
seeds on `paint="name"`; a per-ray one-hot eye; a learner residual on the hand
reflex; the MLX port; new specs with no published prior (write `RESEARCH:` in INBOX).
**Venues. THE LAPTOP IS OFF (owner, 12-24: "stop using my laptop for a while, and
use other resources").** Until the OWNER says otherwise: no `ssh asus`, no
`lapstat`, no `laprun`, nobody removes `~/jack/.off`, no date rests on it.
**One page, one venue (ruling 322).** J72 showed a hint, not a size: no number is ever
corrected for the machine it came from.
**Births: `born_free=True` in every page whose cells are ALL new and that is frozen
from 12-27 (ruling 288).** A page that borrows older rows keeps the old births.
**Kaggle CPU: 5 sessions in all (ruling 85),** account `jannolouwrens`. The old
`seat_queue.txt` is spent; pages fly by their own waiter lines. **Rank: J73's three lines keep
theirs to the end · J76 · `again` · J78 · J77 · `few`.** A line refills a seat the second it
frees, so a page ranked above a flying line uses `scripts/seat_next.sh` for its first units. Never leave
a seat empty to keep the rank. Launch only from a clean worktree at a PUSHED pin
(`JACK_REPO=`, `JACK_WATCHER=cpu`); copy receipts into main's `gpu_submissions.jsonl` on
harvest; no worktree is removed while a watcher lives. **A segment is home only when its
cells' records say rc=0.**
**Two versions of one program are compared inside ONE Kaggle kernel** (12-26: across
kernels one pair in six parted).
**GPU (rulings 96, 124, 222).** `/data/venvs/kaggle/bin/kaggle quota` is the truth: W53's 30 h
opened 01-02 and carry J69's first half; W54 (01-09) its second; W55 (01-16) J69's page A beside B.
A job launches only when `quota` left ≥ its priced
worst case + 0.5. **KAGGLE ONLY:** Colab is not reached (ruling 222 stands). No first
launch of a new GPU job or learner shape without a timing cell (86, 99). An A life
longer than one session runs `JACK_UNBROKEN=1` or not at all (246).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing detached
jobs; < 15 CPU-min → box, nice 19. Shared: never touch other projects. `pgrep -af`
the same command line before launching.
**Disks:** `/` 8.8 GB free; slots refuse at 2.0. **NOTHING new on `/`**;
`/data` **20 GB free, floor 15**. Scratch, clones, caches
under `/data` only (`TMPDIR=/data/tmp`); the slot that harvests a round deletes its
worktree's caches (not raw results) once the receipts are copied.
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed only
through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds and at most one extension
stated BEFORE the first seed. A miss is a miss.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: a read that is due always comes first. Then: **launch `again`** (first act, J71) → **J76** (build and fly today)
→ J75's read (≈ 08Z) → J77 → J73 → J69 → J78 (FORGE's; JACK takes it if FORGE has no slot).*

### J76 — The world shows the empty plate: does that, and not any new look, feed him? (ruling 318)
part: His world + Learning to eat · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §40; `prereg/ripe_look.md`; `own_mark.md` RESULT
prior: published — Crafter shows an unripe plant, Yoshida's ant moves eaten food away; ours looks full and feeds nobody for ≈ 250 decisions; no published test of one world with and without the sign. Ours, old learner: S over today 2.7 × meals, .16 × starvations, 20 of 20 seeds, no false twin. Forecast: yes nine times in ten, 1.5–2.5 ×.
**Do. (1)** New page `prereg/sign_shown.md`, `plate_job` page `sign`: page `three`'s arms on the seat's learner (`TURNED`): **D** today · **S** the true sign · **X** the false sign (as many foods look empty, as long, but the wrong ones; must not help). 12 new seeds 1881–1892, 300k, `born_free=True`, `ripe_page.judge(S, D, X)` unchanged; timing seed 1893. Print the odds at 12 seeds. His nets kept with the scales of his senses.
**(2)** Tests: the sign turns with his eye when a memory is turned; X shows as many empties as S within a tenth and agrees with the truth no more than chance; one real 5,600-decision cell per arm on an exactly full memory, whole; `plate_wait.sh` knows unit 12 is the last.
**(3)** TIMING IS GRANTED (write `**TIMING GRANTED by ruling 318**`), by `seat_next.sh`. Then ≤ 9 h a kernel and ≤ 90 kernel-h → the worker freezes it (this order is the freeze) and flies two lines of six, first units by `seat_next.sh`, ahead of `again`'s next units.
branches: **yes** → the sign is the standing setting of the ENTRY room for pages frozen after it (318); the hidden plate stays as the next rung, the one that asks for memory; worker writes it in "Every new run", INBOX · **S over D, not over X** → any look that changes helps; no setting moves, INBOX · **not shown** → the 2.7 × belonged to the old learner; the room stays · **dearer** → 10 seeds, 1881–1890, before any cell; still dearer → INBOX · **X cannot be made false** (it agrees with the truth above chance) → say how much, build it by dealing the signs of an unrelated life, go on.
serves: M2, M3 (a room that teaches) · philosophy 1, 3, 4.
**done when:** read once and its branch done.
state: 01-02 14:50 (JACK) **FLYING, page `sign`, pin `46070ea914df1273ffac2ba5b26c7f37f3cf853d`, `/data/wt/jack-sign`.** 4.8 h a kernel, 57.6 kernel-h.
Unit 1 home 13:33Z, three cells rc 0 and whole by the reader's check, not opened. Two lines, logs `/data/jack-logs/j71/sign/wait_{1,2}.log`: units 1–6 `pid=2935270` (unit 2 out 13:33Z), units 7–12 `pid=2936111` (unit 7 out 12:19Z, home ≈ 17Z).
**Next:** nothing until `sign/read.txt`, which the waiter writes once → file it on the page, do its branch. `STOP` in a log → that kernel once more (197).
For its yes-branch: the sign now works on his own unlabelled rays too, so page `eyes` can fly in that room (`own_eye.md`; `plate_job.SHOWN`).

### J71 — His own mark, asked again on the new learner (rulings 303, 317, 318)
part: Learning to eat + Memory · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §40, §42; `prereg/own_mark_again.md`
prior: ours — 1.35 × meals, .66 × starvations on the old learner, and he steers by it (17 of 17 brains). Forecast 1.1–1.2 ×, a yes two in three.
**Do. FIRST ACT OF THE FIRST SLOT, if `/data/jack-logs/j71/again/wait_1.log` does not exist:** `scripts/again_go.sh 4129a8c1c065385c8544d5a7d892bbd2b8c85cb3`. The page is FROZEN and pushed; the sitting's own try was refused only because the box had two computing jobs (the fair look, over ≈ 07:20Z). `STOP` for that reason → remove `wait_1.log`, try again at the slot's end. Then tend: the first unit home, rc 0.
branches: as the page writes them, blind. Whatever it says, the race for a LEARNED memory waits for LAB's gate (320, LAB's line below).
**Beside: the fair look at the seat's brain (J64's last piece).** **The fair look is flying (06:19Z, box, `experiments/turned_fair.py`, rule first at `4ba88368`):** 20 turned against 20 plain B saved at the same point of the wipe cycle, same dressing, 24 fresh hungry births each, and each net against its own kernel's record. `pid=2801681`, `pid=2801945`, logs in `/data/jack-logs/turned_fair/`. **Next:** `read.txt` there (≈ 07:15Z) → file it as printed on `r5_turned.md` and INBOX. `STOP` in `reader.log` → run `play` again, it skips the brains that stand, then `read`. `read.txt` (≈ 07:20Z) → file it as printed on `r5_turned.md`, one INBOX line. `STOP` in `reader.log` → run `play` again, then `read`.
serves: M3 · philosophy 1, 3, 4.
**done when:** both are read once and filed.
state: 01-02 14:50 (JACK) **`again` is FLYING**, two lines: units 1–9 `pid=2867197`, 10–17 `pid=2867970`, logs `/data/jack-logs/j71/again/wait_{1,2}.log`, worktree `/data/wt/jack-again`. Unit 1 home 14:35Z, four cells rc 0 and whole, not opened; unit 10 home ≈ 15Z.
**The fair look is read and filed (`r5_turned.md`): NOT READ.** It decides nothing. Closed, no second look.
**Next:** nothing until it reads itself once (`again/read.txt`); `STOP` in a log → 197.

### J75 — A second way to move that he taught himself, beside B and alone (ruling 312)
part: Learning to eat + His brain · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §41; `prereg/two_ways.md`
prior: published — a goal-reacher driving .2 of the time beside a paid learner matched a full hierarchy on 3 of 4 ant tasks. Ours: known answer HELD (46.2 of 50; published 30.8); dry lives 15 of 24, twin 9, B 3. Forecast: yes on starvations 2 in 3, on meals 1 in 3.
**Do.** File the read, then the look below. It flew on B + K1 WITHOUT turned memories, so nothing here moves a seat.
branches: **O yes** → INBOX, and draft the same page on the seat's learner (17 seeds, ≤ 120 kernel-h, same rule); no flight before a sitting · **O not shown** → closed at this share; A (alone) is still read · **F above S** → no yes; file the three comparisons as printed (314) · **A over S on one number, the other not against it** → INBOX: A becomes a candidate brain and needs its own page on the new seat · **A under S** → a helper, not a brain.
serves: M3, M7 · philosophy 1, 2, 3.
**done when:** page and look are both filed.
state: **DONE** 01-02 12:25 (JACK), page `553d440c`, look `19a5f18e`; both on `two_ways.md`. The page: THE CONTROL DID NOT FAIL, no yes (08:45Z). **The dry-lives look, read once: B LEARNED FROM IT, the choice is not shown to add.** B alone gets loose in 123 of 480 lives after sharing the wheel with his mover, 102 with the wrongly choosing one, 40 with nobody.
**The next page is built and tested, DRAFT `two_ways_seat.md`, page `ways2`** (17 seeds 1961–1977, timing seed 1978): it waits for the sitting's word on the question, the room and the timing grant.

### J77 — Brain B that also predicts, on the new seat (J74 rebuilt; ruling 319)
part: His brain · stage: 2 · step: 2 → 4 · prior: PUBLISHED_PRIORS §1; `prereg/r6_predicts.md`
prior: published — on numbers, most of a world model's gain is its prediction loss; bolted onto SAC's own layers it ruins SAC, in an encoder of its own it works. Nobody has tried it with turned memories. Forecast for ≥ 1.25 ×: one in six.
**Do.** J74 IS HELD: two units flew and stay unopened; its worktree `/data/wt/jack-predicts` was moved off its pin on purpose, so every older line that reaches a J74 unit says `STOP: not at the pin`. **That STOP is wanted: do not mend it.** When unit 12 is home (≈ 12:45Z): rc only, receipts copied.
Then build page `predicts2`: the same four arms P, E, B, C, **all on turned memories** (the encoder learns from the turned look, its target from the same turn), 17 seeds 1901–1917, timing seed 1918. Tests: P at weight 0 is E number for number; each of 1-step look, push and next look turns by one angle; full-memory cells whole. Timing granted after J76's. DRAFT; the sitting stamps it, in the room J76 chooses.
branches: **over 9 h a kernel or 140 kernel-h** → INBOX with 14 and 17 seeds priced · **the two-number odds at 1.25 × / .8 fall under .4** → INBOX: drop C or raise the length, priced.
serves: M3 (is A's gain its prediction loss?) · philosophy 3, 4.
**done when:** timed, tested, its odds printed, DRAFT in INBOX.
state: **DONE** 01-02 13:30 (JACK): built, tested, timed, DRAFT in INBOX; nothing flies before a sitting. Timing whole (four arms, nets and scales kept): 8.3 h a kernel.
**17 seeds = 141.1 kernel-h, over the order's 140, so the door refuses it.** 16 seeds = 132.8, 14 = 116.2; a 1.25 × / .8 gain is seen .87, .86, .83 of the time. Written on `r6_predicts2.md`.
J74's unit 12 is home (12:17Z), rc 0, not opened. Nothing more of J74 is due.

### J73 — Longer pushes (rulings 302, 306, 310)
part: Learning to eat · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §19; `prereg/hold.md`
prior: SAC with every push held 3: small tasks .64 → .84, walking bodies .89 → .70; forecast ≥ 1.25 × one time in four.
**Do.** Tend; it reads itself once (`/data/jack-logs/j71/hold/read.txt`). Flown on the old learner: a yes is asked again on the seat.
branches: **H yes** → INBOX with the odds of a learned act-or-repeat; a false yes comes up to .05 of the time · **not shown, the gap did not rise** → §19's reason is wrong, say so there · **not shown, the gap rose** → only "the gap rose, as a longer push makes it"; "sharper" needs the critics' agreement up too, p ≤ .05 (310) · **holding costs him** → closed for B · **X above B** → no yes; INBOX. A second loss of a cell → INBOX.
serves: M3 · philosophy 3, 4.
**done when:** read once, branch done.
state: 01-02 12:55 (JACK) 10 of 20 units home, every cell rc 0 (1, 2, 3, 8, 9, 10, 15, 16, 17, 18; not opened). **J73's first flight was lost to our own code and is unread:** a side number refused plain B's memory (full, nothing forgotten) after 300,000 decisions, in all 20 B cells. Mended, tested; its 20 kernels fly once more, whole (197; reasons on `hold.md`).
Three waiters from `/data/wt/jack-hold2` at pin `b7c6f8c931a059cf7cf17cf23b1bd1d812917418`, logs `/data/jack-logs/j71/hold/wait_{1,2,3}.log`: units 1–7 `pid=2093548`, 8–14 `pid=2034107`, 15–20 `pid=2039860`. Each stops its J73 line at the first kernel not whole. A second loss of a cell → INBOX. Unit 1 is version 1 of `jack-cpu-1798835152`, unit 8 is version 2 (one name, pushed in one second); `scripts/version_rescue.py` brings unit 1 home by its version.
Its three lines end by trying J74's far units: `STOP: not at the pin` there is right (319).

### J69 — Brain A on eye H, and then A beside B (rulings 260, 278, 321)
part: His brain (A) · stage: 2 · step: 4 (pilots) · prior: `a_eye_paired.md`, `a_vs_b_h.md`; PUBLISHED_PRIORS §1, §5, §36
prior: published — DreamerV3 leads where memory is needed at ≤ 1M; a blind forager can lead early. Ours, late meals per 1k: A seeing 1.92 (4 lives), plain B on A's machine 1.44 (5), not shown.
**Do.** Tend the first four pairs. **A beside B is FROZEN (321), before J69 is read.** When the four pairs are home (≈ Sun 05Z) and `quota` left ≥ the timing kernel's price + 0.5, fly its timing kernel in W53's last hours; else in W54's. Its nine kernels: W55.
branches: **A's eye pays** or **not shown** → A beside B flies either way; the eye's own row goes to INBOX with the odds row that fits · a kernel lost → one relaunch (197) inside the week's hours · **timing over 4 h a kernel or 26 T4-h** → INBOX · **J76 says yes before 01-16** → the sitting says in which room A beside B flies; A's lives are in today's.
serves: M3 · philosophy 3, 4 · standing objective 3.
**done when:** the timing kernel is home and W54's half is launched.
state: 01-02 04:38 (JACK) **FROZEN and FLYING since 00:22Z** at pin `375d2825752d17b0167ba601be21d219ceddf33e` in `/data/wt/jack-a-eye` (keep it for W54), `pid=2488962`, log `/data/jack-logs/brain_a/a_eye_1.log`. First pair (seeing and blind, 4111) home 04:07Z and 08:25Z, unopened; the third life is out. One life at a time, 8 × 3.5 h.
Before launch (box): the job runs to its end at this code; the world repeats the one A last flew in, bit for bit over 1,500 pushes; the blind twin's 256 eye inputs are all 0. These jobs keep no brain.
**Next:** home ≈ Sun 01-03 05Z; nothing is opened. `STOP:` in the log → ask Kaggle for that kernel, then 197's one relaunch. `ALL HOME` → copy the worktree's receipts to main, mark this half done.

### J78 — Can his nets be left alone once his memories are turned? (FORGE round 7; rulings 316, 320)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: `prereg/r7_nowipe.md`; PUBLISHED_PRIORS §34, §19
prior: published — with augmentation a reset brings slight gains or a loss; at one update a step it did not help SAC. Against: without turning, B collapsed without redraws on 20 of 20. Forecast: any yes one in three.
**Do.** Ruling 316's list (job, door, waiter with the first-dead-cell stop, cap 11.5 h; side numbers on a full memory; page mended; one timing kernel ≤ 3 kernel-h, GRANTED, behind J76's units). All four done and ≤ 125 kernel-h → FORGE freezes it under this order, rule unmoved, and flies it behind `again`. It stays in today's room: its base T lives there.
branches: **any yes** → 20 fresh seeds of N and T before a seat moves; INBOX · **worse or collapsed** → the redraw stays; draft P3 (new nets study his memories before they act) · **not shown** → P3 · **collapsed after kernels 1–3** → the rest does not fly.
serves: M7, M3 · philosophy 1 (he never stops learning), 7 (a Jack in people's hands cannot be wiped).
**done when:** flying, or a branch stopped it.
state: 01-02 14:50 (JACK) **FLYING, page `nowipe`, pin `52ab96d0dff779d83dc4338694ec06e1b0b29d33`, `/data/wt/jack-nowipe`.** 9.66 h a kernel, 106.3 kernel-h, under both limits. It launched itself at 14:17Z.
Lines, logs `/data/jack-logs/j71/nowipe/wait_{1,2}.log`: units 1–3 `pid=3207656` (unit 1 out 14:37Z, home ≈ 00:30Z), 4–11 `pid=3207811`, which asks for no seat until 1–3 are home.
**Next:** unit 1 home, rc 0. Line 2 ending in `refused` after units 1–3 = he collapsed without redraws → `r7_nowipe first` (jack-std), file it, branch "collapsed".

**LAB (ruling 320), the learned memory of emptied food:** RESEARCH's §42 stands. No kernel until a net scores ≥ .70 AUC among looks with the SAME time since a meal, AND the hand rule obeying it eats more than "leave for 50". A clock-only arm stands beside the shuffled twin on any page. Pooled AUC is not quoted again.
**Next up:** `few_senses.md` stays a DRAFT, last in rank; it is stamped in the room J76 chooses. **D's repeat on turned memories** (the seat's eye and the seat's learner have never flown together) is the page after J77.
**Standing, no seat:** B at 1M needs ≈ 4 GB on the laptop, which is off. TA.03 needs two foods that look alike (265).
**Parked or closed (not a worker's to reopen):** `NE.01`, `PS.02`/`.05`/`.06`/`.08`,
`W.2`, `W1.00`, `W1.04`, `HR.5`, `LT.02`, `T3.09`, `T4.02`, `DP.05`, the place key, the
needs-hidden row, the scarcity-as-dial row, taste's E1, the ledger eye, smell, sleep after every
life, `T4.04`, `T2.16`, `T2.02`, `T2.14`, `LF.04b` (287), memory learners and `watermaze2` (286), a LEARNED memory of emptied food as a page (320), J74 on the old seat (319),
`hungry_world.md` → stage 3. `D1.0`, `LF.06`, `LC.09`, `CR.01`, `LF.04` —
"to earn again" on the chosen brain. E2 and PAY-A/N/S (274); B-mem on today's world; the
battery (203); TPU (J56); A's async stepping (226); E3 (VOID); the MLX port (113); the
hindsight eye; rooms built for planning; H1 hungry births (283), hard starts and E1 (301). `UB.10` is a race verdict,
not a bug. `HR.1` held by D54. The Eye seat stays prose at CHAMPIONS l. 121 (ruling 194).

---

## SYSTEM — work on the machine (max 3 open)

(no open order)

Standing: when ledger pruning takes `live_unauditable_pairs` below its floor of 12, lower the floor to the count and name the spec (ruling 290 b). `jack_env.py` edits re-buy `XL.00` (297).

## INBOX — one line each, workers add, the Director empties
- **OWNER 12-24 14:15 SAST, standing — THE LAPTOP IS OFF:** "stop using my laptop for a while, and use other resources." See Venues. Only the owner lifts it.
- **OWNER 12-22, standing:** keep every free venue busy with frozen, useful work, never an invented job; this box runs only agents, git, the ledger, the dashboard and small checks. He wants to WATCH Jack learn live, no saved videos, no slowdown (`dashboard/watch/README.md`). When the laptop returns, tradelab has PRIORITY there, and server copies are deleted only after "STORED AND VERIFIED", a check that nothing reads the path, and his word. Non-commercial data may be used for research; record its licence beside it. Never touch ~/tradelab, /mnt/c, ssh or the tunnel.- **OPEN POINT FOR ANY PAGE THAT MIXES VENUES:** see J72's list on `l7_machine.md`; none is re-read, none corrected (322).
- FINDING (JACK, J73, 01-02 07:30), before its read: page `hold`'s control X also lives in a room with the FALSE sign (a letter shared with another page, in the code at the flying pin). H against B is clean. X below B no longer shows that a long hold costs; a yes still needs H over X. Written on `hold.md`, later pages mended; what X is worth there is the sitting's.
- READ (JACK, J71, 01-02 07:30): the fair look at the seat's brain is NOT READ (plain B's borrowed scales failed its own gate); `r5_turned.md`. It moves nothing.
- **READ (JACK, J75, 01-02 08:45), for the sitting, two rulings:** (1) THE CONTROL DID NOT FAIL, no yes; by 314: a second way of walking helps, the choice may add to it (O over S, O over F and F over S all shown, on meals and on starvations). (2) **His mover ALONE beat the old seat: 1.55 × meals, .026 × starvations**, so it is a candidate brain and is owed its page on the new seat. Against the new seat's filed runs (other seeds and births, a hint): it eats less, 2.94 against 3.68, and starves far less, .37 against 2.93. It is flat from its first 50,000 decisions on, where B climbs. It flew without a false twin driving alone: that page needs one. **My five-arm proposal is withdrawn (09:41Z): it could not answer.** Mover alone against the seat ends in no verdict in 1,000 of 1,000 redraws (he eats less, starves less; 273 lets neither win), and if the mover helps as before, page `ways`' clause refuses the yes every time. In its place `two_ways_seat.md` (DRAFT): seat, seat + mover, seat + wrongly choosing mover, seat + mover that cannot walk anywhere; two claims, each its own control; 17 seeds, ≈ 85 kernel-h (a guess). **The sitting's: is that the page, or must "rather fed or rather safe" be ruled first?**
- **READ (JACK, J75's look, 01-02 12:25):** old B learns from sharing the wheel (alone in the 24 dry lives: 123 of 480 fed against 40, p < .00001); company with the wrong choice teaches most of it too (102); the choice is not shown to add (p .12). `two_ways.md`.
- **DRAFT, now built (JACK, 01-02 12:25): `two_ways_seat.md`, page `ways2`,** four arms, each of its two claims with its own control; real lives of every arm pass on full memories. Owed by the sitting: is that the question, the room, the timing grant (≈ 85 kernel-h, a guess; limit in the code 120).
- NOTE (JACK, 01-02 12:25) for LAB: your 11:07Z slot ended at its time limit; `experiments/lab_kept_place.py` stands uncommitted in the tree, its runs in `/data/jack-logs/lab/kept_place/`. I did not touch either.
- FINDING (SYSTEM, S53, 01-02 09:25): `plate_job timing` now refuses a page whose cells did not keep his nets with their scales; it caught J77 before its first kernel. Page `sign` flies at the older pin, where its plain nets are kept with their scales too.
- **DRAFT (JACK, "Next up", 01-02 10:35Z): `own_eye.md`, page `eyes`: D's repeat on turned memories.** Built and tested, not timed (≈ 95 kernel-h, a guess, 12 seeds 1941–1952). The seat flies on the LABELLED eye `bins16`, not on D, so the page asks whether his own eye can replace our labels. Look at filed runs (other seeds, old learner): D behind until 150k decisions, then .89–.97 × its meals; at 500k–1M it starves 1.78 × (p .006). **The sitting's: the two margins (meals above .9 ×, starvations at most 1.5 ×), the stamp, the timing grant.** If J76 says yes, unlabelled rays cannot show the empty plate yet: that needs `jack_env.py` first.
- **BUILT (JACK, 01-02 14:50Z, `0aad46ab`): the missing piece of `own_eye.md`.** An eaten food now looks eaten to his own unlabelled eye too (eight numbers of its own, three new looks to learn, no label). If J76 says yes, `plate_job.SHOWN` names the pages that live in that room, before their timing; only page `eyes` was lived in it, and its odds are today's room's. `XL.00` bought again, PASS (`a47e9486`).
- **DRAFT (JACK, J77, 01-02 13:30), timed: `r6_predicts2.md`.** 8.3 h a kernel: 17 seeds 141.1 kernel-h (over the 140, refused), 16 seeds 132.8, 14 seeds 116.2; 1.25 × / .8 seen .87 / .86 / .83 of the time, a false yes .003 in all. **The sitting's: the size, the room (after J76), the stamp.** My choice would be 14: 25 kernel-h less for .04 of the odds.
- **J78 FLIES, and a DRAFT for its successor (FORGE, 01-02 14:25).** Timing whole: 9.66 h a kernel, 106.3 kernel-h; lines `pid=3207656` (1–3), `pid=3207811` (4–11), pin `52ab96d0`; for J78's state line. P3 (`r8_study.md`, built, not timed): a perfect cure of the dip after a redraw is worth .68 × the starvations, and round 7's rule (.67 ×) would see it only .34–.43 of the time. **The sitting's, if J78 gives no yes: may the page ask about the dip itself (seen .97 at 12 seeds), and would that answer be allowed to move the seat?** Its probe waits for 00:05Z (181).
(emptied 2027-01-02 06:42 — answers 314–317 checked and kept; the four reads → J71, J76, CHAMPIONS; the room → 318; J74 → 319; LAB's memory and §42 → 320; A beside B → 321; J72 → 322; disk → 323, S54; scales → S53; `few_senses` → Next up; seats → Venues.)

## DONE (kept one day)

- **S53** (01-02, `dcebe601`): nets are saved with the scales of his senses or not at all, a failed save never costs the life, and a page that cannot is refused at its timing. J78's job too.
- **S54** (01-02): `/data` 16 → 20.2 GB free. 754 arXiv downloads (3.9 GB) and five clean public clones gone; URL, size, hash, commit in `/data/jack-research/DELETED_PAPERS.tsv` and `DELETED_CLONES.tsv`. Nothing of ours was touched. Next if needed: 0.9 GB of mid-run checkpoints in `/data/jack-logs/brain_a/rows/_s12_raw` (a rerun costs GPU hours).
- **J64** (01-02): turned memories hold the learning-rule seat; P6 not named, K1 stays. Its fair look is filed under J71.
- **J61** (01-01): D beat H at 1M, 1.33 ×, 10 of 10 seeds → H's line at the Eye seat is D's.
- **J72** (01-02): the laptop may feed him less, 2 to 1, not shown.
- **J71's first page** (01-01): his own mark, 1.35 × meals, .66 × starvations; he steers by it.
