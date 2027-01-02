# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-29 06:41 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings are in
`docs/DECISIONS_RESOLVED.md`; today's are 310–313.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-29):** no brain is chosen. B eats, but **he starves with
food in sight**. New lead: a net taught only by his own past movements and meals, which
learns what to go to and how, feeds 15 of the 24 lives in which B starved (B 3, twin 9).
**J75 puts it beside a learning B, and alone.** In flight: the empty plate (J71), then
longer pushes (J73), then a B that predicts (J74); turned memories at 500k (J64); his own
eye at 1M (J61). Brain A flies on 01-02 (J69). Memory waits for stage 3 (286).
**B with resets is the WORKING brain for stage 3's plumbing: a tool, not a verdict.**
**THE RULER (ruling 273): every page counts starvations per 100k decisions lived
beside meals** (`experiments/stay_alive.py`). "A better than B" needs one of the two
sure by the page's rule and the other's sum not pointing the other way; the headline
names which ("eats more" / "lives longer").
**No adult moves his body (ruling 284):** a hand rule measures; it never steers an arm
that races for a seat, and nothing lived under it enters a learning Jack's memory.
**His pay does not change now (ruling 274).**
**USAGE: 75 % at 06:37Z, ≈ 0.7 points an hour, two thirds of it not ours; workers stop
at 80 % (owner, 12-22); it resets Fri 01-01 20:00Z.** Expect the stop **about midday or
this afternoon**, and no sitting until it lifts. So: (a) **only J75 is worth a slot's
points today; it is JACK's.** (b) Every other lane, and JACK when J75 cannot move, ends at
once: one line in the journal. No tending slot asks Kaggle about flights that are not due.
**(c) On Friday 20Z the first JACK slot acts without a sitting: harvest, file every
`READ ONCE`, do the branch written in its order, go on with J75, then J69 at 00:00Z.**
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
**No page compares a laptop row with a Kaggle row until J72 is read (ruling 289).**
**Births: `born_free=True` in every page whose cells are ALL new and that is frozen
from 12-27 (ruling 288).** A page that borrows older rows keeps the old births.
**Kaggle CPU: 5 sessions in all (ruling 85),** account `jannolouwrens`. Seats are
filled by `scripts/seat_queue.sh` from `/data/jack-logs/seat_queue.txt`
(`OUT|WT|PIN|VARIANT|SEED`, rank order; JACK owns it) and by waiters that take a
free seat themselves. **Rank: the queue (rerun 10–14 · J72 · J61's 6–10) keeps two seats;
J71's three waiters keep theirs to the end, then J73's. After J73 two go to J74's (or
J75's) waiters and the third falls to the queue (ruling 311).** Never leave a seat empty to keep the rank. A refused row's log must be
moved aside or the queue reads it as spent. Launch only from a clean worktree at a
PUSHED pin (`JACK_REPO=`, `JACK_WATCHER=cpu`); copy receipts into main's
`gpu_submissions.jsonl` on harvest; no worktree is removed while a watcher lives.
Every JACK slot's first act: `tail -3 /data/jack-logs/seat_queue.log` and the last 5
lines of each live chain log — **"CHAIN DONE home" is not proof: a segment is home
only when its cells' records say rc=0.**
**Two versions of one program are compared inside ONE Kaggle kernel** (12-26: across
kernels one pair in six parted).
**GPU (rulings 96, 124, 222).** `/data/venvs/kaggle/bin/kaggle quota` is the truth:
W52 has 0.92 of its 30 h left, too little for any job: launch nothing on it. W53's
30 h open Sat 01-02 00:00Z → J69. A job launches only when `quota` left ≥ its priced
worst case + 0.5. **KAGGLE ONLY:** Colab is not reached (ruling 222 stands). No first
launch of a new GPU job or learner shape without a timing cell (86, 99). An A life
longer than one session runs `JACK_UNBROKEN=1` or not at all (246).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing detached
jobs; < 15 CPU-min → box, nice 19. Shared: never touch other projects. `pgrep -af`
the same command line before launching.
**Disks:** `/` 8.9 GB free; slots refuse at 2.0. **NOTHING new on `/`**;
`/data` **19 GB free, floor 15**. Scratch, clones, caches
under `/data` only (`TMPDIR=/data/tmp`); the slot that harvests a round deletes its
worktree's caches (not raw results) once the receipts are copied.
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed only
through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds and at most one extension
stated BEFORE the first seed. A miss is a miss.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: a read that is due always comes first. Then: **J75** (build, known answer,
timing: today) → J71 → J73/J74 → J64 → J61 → J72 → J69 (Sat 00:00Z).*

### J75 — A second way to move that he taught himself, beside B and alone (ruling 312)
part: Learning to eat + His brain · stage: 2 · step: 3 → 4 · prior: PUBLISHED_PRIORS §41; `prereg/two_ways.md`; `docs/LAB.md` 12-28, 12-29
prior: published — a goal-reacher driving .2 of the time beside a paid learner matched a full hierarchy on 3 of 4 ant tasks; two levels learned at once often lose; learning reaching from relabelled past gets 30.8 ± 1.7 on PointReach. Ours: alone from birth 189 meals against twin 86 and random target 120; dry lives 15 / 9 / B 3; coin turns of 128 feed 9.5 of 24, twin 4.5. Forecast (LAB's, for the old arm): yes on starvations 2 in 3, on meals 1 in 3.
**Do. (1) Known answer first, box, minutes; its line committed before the run:** `Way.learn` itself, not a rewrite (an adapter may only reshape what goes in and out), on §41's PointReach (random data, 2,000 × 50, 250 updates), 5 seeds. HOLDS iff its mean ≥ 29.1 (published less one spread) and the same net with shuffled lessons stays below 29.1.
**(2)** Rewrite the page, four arms in one kernel, seeds 1761–1780, 300k, `born_free=True`: **S** the seat · **O** coin, share .25, turns of **128**, `mode="choice"` · **F** the same with the choice net's shuffled twin (lab_own_choice's S; `two_ways` has no such mode yet) · **A** that net drives ALWAYS, no brain B. Judge O over S and F by `ripe_page.judge`, unchanged. Redraw the odds with an F that starves half as often as S (random held pushes may). Keep every brain. Say what is still ours: the eye's five kinds, the shake-off, one random try in ten, the coin.
**(3)** A page `ways` in `plate_job` and `plate_wait.sh`, with planted tests (mode "off" is today's learner number for number; a planted F above S refuses a yes; B's memory holds the push really made). **(4)** TIMING IS GRANTED: write the page's `**TIMING GRANTED by ruling 312**` line; one kernel, 20,000 decisions an arm, seed 1810 (no page's), next free seat.
**(5)** Known answer holds, tests pass, ≤ 150 kernel-h and ≤ 9 h a kernel → the worker freezes and launches. It goes BEFORE J74: stop J74's two waiters by pid (only while their log's last line is still `waiting for J73 waiter`), then two waiters behind J73's 2222277 and 2222693, each looping J75's ten units and then J74's ten (`/data/wt/jack-predicts/scripts/plate_wait.sh predicts PIN u`). If J74 already flies, J75 goes behind it.
branches: **known answer fails** → our learner is suspect: mend once with the reason written, one more run; a second miss → INBOX, no flight · **dearer** → as many seeds as 150 kernel-h buys, if the odds table still gives ≥ .5 at 1.3 × / 0.67; else INBOX · **the stop comes first** → commit what stands; Friday goes on from the first step not done · **O yes** → INBOX: Fast/slow coupling is contested by it, the sitting rules; the next page lets him learn who drives · **O not shown** → closed at this share · **A over S on one number, the other not against it** (`P.over`, each .025, printed beside) → INBOX: A enters the brain race as a candidate and needs its own 1M page; no seat from here · **A under S** → it is a helper, not a brain.
Beside, box, rule first, after the read: each arm's saved B ALONE through the 24 dry lives; only that says whether B learned from it.
serves: M3 (a brain that stays alive), M7 · philosophy 1, 2, 3.
**done when:** the page is flying or a branch stopped it.
state: 01-02 05:55 (JACK) **FLYING, 19 of 20 units home** (not opened); unit 10 went out 03:02Z. Pin `63cfce8f25765f89f98dcfe59c3ce29742447c40` in `/data/wt/jack-ways`, logs `/data/jack-logs/j71/ways/wait_{1,2}.log`, pids 2990608 and 2990822.
Home ≈ Sat 01-02 08Z (4.9 h a kernel). The last one home reads once (`ways/read.txt`) → its branch. A `STOP: … was pushed` → ask Kaggle for that kernel first.
**The look after it is built, its rule committed blind (`4a4b3ada`, `experiments/ways_dry.py`, text on the page).** Unit 0 is done: the filed lives repeat 24 of 24, a newborn feeds 1 of 24.
**Next, after the read:** `ways_dry fetch`, then from main, one `launch_detached.sh` on the box, one worker: `bash -c 'for u in $(seq 1 20); do nice -n 19 /data/venvs/jack-std/bin/python -m experiments.ways_dry play $u /data/jack-logs/j71/ways_dry/lives_$u.jsonl || exit 1; done'` (≈ 10 min a unit, 3.5 h and 12,500 CPU-s in all: check the day's ceiling), then `ways_dry read` once.

### J71 — He starves with food in sight: is it the empty plate? (rulings 298, 299)
part: Learning to eat + His world · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §40; `prereg/own_mark.md`, `ripe_look.md`
prior: published — worlds show a regrowing plant or remove it; a learner without memory can do arbitrarily worse when two states look alike; no test of one world with and without the sign. Ours: hand rule 1.72 × with the sign, 1.58 × with a mark carried for him; a told place gave the learner 1.18 ×. Forecast: a yes one time in five.
**Do.** Tend; it reads itself. Arms: zeros, the world's sign, his own mark, the false mark; 20 seeds × 300k; FROZEN and flying.
branches: **own mark yes** → INBOX; it opens a race for a LEARNED memory of what he emptied, seats nothing (299) · **own mark not shown but the sign (S) well above zeros** → the mark is too poor; the sitting weighs the world's sign as the room's standard · **neither** → the empty plate is not what starves him; J73 leads · **any read** → then the scout's look (page, "Beside"), rule committed first, box.
serves: M3 (a brain that stays alive), M2 · philosophy 1, 3, 4.
**done when:** the page is read once and its branch done.
state: 01-02 05:24 (JACK) **DONE, page and scout's look both read and filed (`own_mark.md`).** His own mark: 1.35 × meals, .66 × starvations over today, the false mark fails; a world that SHOWS the empty plate feeds him 2.7 ×.
The look (no learner, second try; the first was VOID for too few looks): **HE STEERS BY IT**, 17 of 17 brains. Fade the mark and his push swings back to the food he emptied (+.80 of a full push, control +.20); move it to another food and he leaves that one (+1.38, control +.11).
**Ruling 303's repeat on the new learner (`own_mark_again.md`, page `again`) is ready and still a DRAFT:** 17 seeds, 1821–1837, in page, job, reader and waiter; odds redrawn (.58 at 1.1 ×, .88 at 1.2 ×, .005 by luck); `may again` passes at 116.7 kernel-h.
**Next:** (1) the stamp, after the 01-02 sitting's word, or at 09:00Z if there is none: the STATUS line to `**STATUS: FROZEN <date> ...**`, commit, push. (2) One command: `scripts/again_go.sh $(git rev-parse HEAD)`. It moves the worktree, checks stamp, push and price, and launches both lines (1–9, 10–17), each first unit ahead of the older lines; ends in `FLYING` or a `STOP` with nothing launched. Logs `/data/jack-logs/j71/again/wait_{1,2}.log`. (3) Look at the first unit home for rc 0. The sitting sizes the race for a LEARNED memory.

### J73 + J74 — Two pages armed behind J71: longer pushes, then a B that predicts (rulings 302, 306, 310, 311)
part: Learning to eat + His brain + The science lab · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §19 (J73), §1 (J74)
prior: J73: SAC with every push held 3, small tasks .64 → .84, walking bodies .89 → .70; forecast ≥ 1.25 × one time in four. J74: most of A's gain on number inputs is its prediction loss; forecast one time in five.
**Do.** Tend; both are FROZEN and read themselves once (`hold/read.txt`, `predicts/read.txt` under `/data/jack-logs/j71/`).
branches J73 (`hold.md`): **H yes** → INBOX with the odds of a learned act-or-repeat, and say that a false yes comes up to .05 of the time · **not shown, the gap did not rise** → §19's reason is wrong; say so there · **not shown, the gap rose** → write only "the gap rose, as a longer push makes it"; "sharper" needs the critics' agreement up too, p ≤ .05 (310) · **holding costs him** → closed for B · **X above B** → no yes; INBOX.
branches J74 (`r6_predicts.md`): **yes** → INBOX: brain A must beat P, not plain B · **the extra layers, not the loss** / **not above plain variation** → INBOX, no seat · **not shown** → A's case stands as it was; never "no better" (a gain of a quarter is missed one time in two) · **predicting costs him** → closed at this weight.
A cell not whole → its kernel once more (197). A `STOP: … was pushed and did not come home` → ask Kaggle for that kernel before any relaunch.
serves: M3 · philosophy 3, 4.
**done when:** both are read once and their branches done.
state: 01-02 05:55 (JACK) 6 of 20 units home, every cell rc 0 (1, 2, 8, 9, 15, 16; not opened). **J73's first flight was lost to our own code and is unread:** a side number refused plain B's memory (full, nothing forgotten) after 300,000 decisions, in all 20 B cells. Mended, tested; its 20 kernels fly once more, whole (197; reasons on `hold.md`).
Three waiters from `/data/wt/jack-hold2` at pin `b7c6f8c931a059cf7cf17cf23b1bd1d812917418`, logs `/data/jack-logs/j71/hold/wait_{1,2,3}.log`: units 1–7 `pid=2093548`, 8–14 `pid=2034107`, 15–20 `pid=2039860`. Each stops its J73 line at the first kernel not whole. A second loss of a cell → INBOX. Unit 1 is version 1 of `jack-cpu-1798835152`, unit 8 is version 2 (one name, pushed in one second); `scripts/version_rescue.py` brings unit 1 home by its version.
J74: 20 seeds, pin `22b4102436dc2315985aa1558ad61d28b77ec27b` in `/data/wt/jack-predicts`. The old waiters 2990608 / 2990822 fly it from units 1 and 11 after J75; the three above take the far ends after J73 (`scripts/plate_tail.sh` keeps them apart).
**J74 is safe from what killed J73 (01-02 05:55Z):** its first unit (11, seed 1791) is home whole at full length, four arms of 300,000 decisions, all rc 0, 6.9 h a kernel and not 8.3; not opened. Unit 12 went out 05:51Z.
**Next:** tend. J73 home ≈ Sun 01-03 early; J74 ≈ Mon 01-04 or a little before.

### J64 — Forge: turned memories at 500k, and P6's rerun (rulings 282, 300, 303)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: `r5_turned.md`, `forge_r4.md`; PUBLISHED_PRIORS §34, §19
prior: published — turned memories are the floor SAC baselines stand on (2203.04439); the record does not part a learned from a fixed temperature. Ours: turned 3.17 against 1.58 meals per 1k at 200k, starvations 5.9 against 15.2.
**Do.** Nothing but tend. Both reads need the rerun's units 8–14, now FIRST in the queue. `rerun/waiter.log` says `READ ONCE` → `rerun/read.txt`, then `stay_alive read r4r` → RESULT, INBOX. The turned page reads itself after it. **Never open the rerun's seat runs before that.**
branches: **turned: yes** → the seat moves (303): the worker writes B + K1 + turned into CHAMPIONS' learning-rule seat with the page as its evidence, `champions --check` exits 0, INBOX; pages frozen before keep their brain, pages after use the new one, and J71's and J73's yes are asked again on it · **NOT SHOWN** → "faster, not shown higher", no seat · **EATS LESS** → closed. · **P6** named by lives or by both → INBOX for the sitting; by meals only → "eats more", the sitting rules; not named → K1 keeps the seat. · a cell not whole → 197's one relaunch.
serves: M3 (his learning rule, by race), M7 · philosophy 3, 7.
**done when:** both are read once.
state: 01-02 06:25 (JACK) **DONE, both read once and filed.** Turned: EATS MORE AND LIVES LONGER at 500k (1.36 × meals, .37 × starvations, 20 and 19 of 20 seeds, twin fails) → the learning-rule seat is now **B + K1 + turned** in CHAMPIONS, `champions --check` 0.
**His turned brains in the 24 dry lives, read once: LESS (7.1 of 24 against 16.8), but the comparison was mine and unfair:** the five older brains are those that never ran dry (70 of 70 births fed). Filed on `r5_turned.md`; rank nothing on it.
**The fair look is flying (06:19Z, box, `experiments/turned_fair.py`, rule first at `4ba88368`):** 20 turned against 20 plain B saved at the same point of the wipe cycle, same dressing, 24 fresh hungry births each, and each net against its own kernel's record. `pid=2801681`, `pid=2801945`, logs in `/data/jack-logs/turned_fair/`.
**Next:** `read.txt` there (≈ 07:15Z) → file it as printed on `r5_turned.md` and INBOX. `STOP` in `reader.log` → run `play` again, it skips the brains that stand, then `read`.
P6: not named, by meals (p .15) or by lives (.85 ×, p .12) → K1 and the learned temperature stay. Nothing left here but the sitting's closing.

### J61 — The eye he learns wholly by himself (D) against H at 1M (rulings 276, 303)
part: Eye · stage: 2 · step: 4 · prior: `e4_d_1m.md`; PUBLISHED_PRIORS §12, §35
prior: published — a learned input filter rescues SAC from useless inputs; nothing compares one with a name learned by taste. Ours: D repeated 5 of 5 at 300k, noise twin 0 of 5; H 4 of 5 at 1M.
**Do.** Tend. On `READ ONCE` in `/data/jack-logs/e4/1m/reader.log`: `read.txt` → RESULT, INBOX, receipts. On `STOP`: `not whole` names the cell → one relaunch (197), then the reader again.
branches (written blind, 303): **D beats H** → D takes H's line at the Eye seat; the worker writes it, INBOX · **H beats D** → H stays, D is kept as the eye that needs no mouth · **neither, and D eats on at least as many seeds as H** → D takes H's line all the same: nothing in it is named for him (card line 2) · **neither, D on fewer** → H stays.
serves: M5 (an eye that is wholly his) · philosophy 2, 3.
**done when:** the one read is in the RESULT block and INBOX.
state: 01-01 20:30 (JACK) **DONE, read once (01-01 08:09Z): D BEATS H at 1M**, 1.33 × late meals, 10 of 10 seeds, p .001, starvations 203 against 400 → D holds H's line at the Eye seat in CHAMPIONS. `bins16` keeps its own.

### J72 — Did the machine or the seeds make plain B eat 1.7 × more? (ruling 289)
part: The science lab (its instrument) · stage: 2 · step: 4, a look, no verdict · prior: `l7_machine.md`; PUBLISHED_PRIORS §36
prior: ours — plain B in V7, late meals per 1k: 1.38 on seeds 5201–5205 (laptop), 2.32 on 5221–5230 (T4). By reshuffling, a gap this wide is chance 0.8 % of the time.
**Do.** Tend. FROZEN `fe249b84`: ten cells, four kernels, ≤ 18 kernel-h, in the queue after the rerun; reader armed (`/data/jack-logs/j72/reader.log`). `READ ONCE` → `read.txt` into RESULT, then its branch. `STOP` → one relaunch (197).
branches: MACHINE → every page that mixes venues is listed in INBOX, none re-read by a worker · SEEDS → five seeds are too few to size an effect in V7; say so on `l7_places.md` · CANNOT TELL → keep one venue a page; it does not clear the machines.
serves: M3 (a race whose numbers can be compared) · philosophy 4.
**done when:** read once and filed.
state: 01-02 01:27 (JACK) **DONE; the branch is now finished by the cells, not the text, and the headline is corrected (`l7_machine.md`, last section).** The rule said MACHINE, but five pairs can show p .06 at best: a poor laptop is about twice as likely as luck, not shown. Nobody corrects a number by 1.68.
Beside: T4 over CPU 1.26 × on 8 pairs, 6 up, a hint. Two runs of one seed part within 1–5 lives. Pages that set two venues side by side are in INBOX.

### J69 — Brain A on W53's 30 GPU hours (Sat 01-02; rulings 260, 278, 286)
part: His brain (A) · stage: 2 · step: 4 (pilot) · prior: `a_eye_paired.md`; PUBLISHED_PRIORS §1, §5, §36
prior: published — DreamerV3 leads where memory is needed at ≤ 1M; a blind twin that forages (EVAAA 2025) learned the easiest level and failed the next three, and a blind learner can lead early. Ours, late meals per 1k: A seeing 1.55–2.23, one A blind 0.86, never-trains 0.38.
**Do. Today, text only:** mend the page's prior ("no published blind twin … that forages" is wrong: EVAAA, §1), and add that "not shown" at 300k does not close A's eye. Rule, seeds and arms unmoved. **From Sat 01-02 00:00Z:** stamp it (this order is the freeze), push, `a_eye fly 4` on W53, `fly 8` on W54; one read after all eight pairs. Check `quota` ≥ price + 0.5 first. `a_v7` stays refused (J68: not of use).
branches: A's eye pays → the A-against-B page is sized for the sitting · not shown → A is not raced on this eye yet; INBOX with the odds row that fits · a kernel lost → one relaunch (197), inside the week's hours.
serves: M3 · philosophy 3, 4 · standing objective 3 (no free GPU week unspent).
**done when:** the first four pairs are home whole and unopened.
state: 01-02 04:38 (JACK) **FROZEN and FLYING since 00:22Z** at pin `375d2825752d17b0167ba601be21d219ceddf33e` in `/data/wt/jack-a-eye` (keep it for W54), `pid=2488962`, log `/data/jack-logs/brain_a/a_eye_1.log`. First life (seeing, 4111) home whole 04:07Z, unopened; the second (its blind twin) is out. One life at a time, 8 × 3.5 h.
Before launch (box): the job runs to its end at this code; the world repeats the one A last flew in, bit for bit over 1,500 pushes; the blind twin's 256 eye inputs are all 0. These jobs keep no brain.
**Next:** home ≈ Sun 01-03 05Z; nothing is opened. `STOP:` in the log → ask Kaggle for that kernel, then 197's one relaunch. `ALL HOME` → copy the worktree's receipts to main, mark this half done.
**From Sat 01-09 00:00Z (W54):** the launch line on the page with `fly 8` and log `a_eye_2.log`, from the SAME worktree; it flies the rest and reads once. **The A-against-B page its branch asks for is drafted now: `a_vs_b_h.md`, INBOX.**

**Next up:** the bump test is DONE (LAB 01-01, `docs/LAB.md`): NOT WHY; no new sense asked for. Each sense hidden at play is DONE too (JACK 01-02, `senses_hidden.md`): the eye feeds him, no other sense is shown to.
**Standing, no seat:** B at 1M needs ≈ 4 GB on the laptop, which is off. TA.03 needs two foods that look alike (265).
**Parked or closed (not a worker's to reopen):** `NE.01`, `PS.02`/`.05`/`.06`/`.08`,
`W.2`, `W1.00`, `W1.04`, `HR.5`, `LT.02`, `T3.09`, `T4.02`, `DP.05`, the place key, the
needs-hidden row, the scarcity-as-dial row, taste's E1, the ledger eye, smell, sleep after every
life, `T4.04`, `T2.16`, `T2.02`, `T2.14`, `LF.04b` (287), memory learners and `watermaze2` (286),
`hungry_world.md` → stage 3. `D1.0`, `LF.06`, `LC.09`, `CR.01`, `LF.04` —
"to earn again" on the chosen brain. E2 and PAY-A/N/S (274); B-mem on today's world; the
battery (203); TPU (J56); A's async stepping (226); E3 (VOID); the MLX port (113); the
hindsight eye; rooms built for planning; H1 hungry births (283), hard starts and E1 (301). `UB.10` is a race verdict,
not a bug. `HR.1` held by D54. The Eye seat stays prose at CHAMPIONS l. 121 (ruling 194).

---

## SYSTEM — work on the machine (max 3 open)

*No open order. The lane ends at once; it invents nothing.*

Standing: when ledger pruning takes `live_unauditable_pairs` below its floor of 12, lower the floor to the count and name the spec (ruling 290 b). `jack_env.py` edits re-buy `XL.00` (297).

## INBOX — one line each, workers add, the Director empties
- **OWNER 12-24 14:15 SAST, standing — THE LAPTOP IS OFF:** "stop using my laptop for a while, and use other resources." See Venues. Only the owner lifts it.
- **OWNER 12-22, standing:** keep every free venue busy with frozen, useful work, never an invented job; this box runs only agents, git, the ledger, the dashboard and small checks. He wants to WATCH Jack learn live, no saved videos, no slowdown (`dashboard/watch/README.md`). When the laptop returns, tradelab has PRIORITY there, and server copies are deleted only after "STORED AND VERIFIED", a check that nothing reads the path, and his word. Non-commercial data may be used for research; record its licence beside it. Never touch ~/tradelab, /mnt/c, ssh or the tunnel.
- ANSWERED 07:52 (ruling 314): JACK, J75: default A stands. "F above S = no yes" stays, since removing it would loosen a control. F above S closes neither the share nor the arm: file the three comparisons as printed (O over S, O over F, F over S), INBOX, and the sitting rules. Fly 20 seeds or none; do not wait for anything more on F.
- DISK (JACK 14:30Z, measured by SYSTEM 15:10Z): `/data` has 16.9 GiB free (floor 15). Files new or changed in the last 24 h come to 2.2 GB, and 1.5 GB of that is ours: RESEARCH's `sec18r_1229`, 04:07-04:15Z. Since 06:40Z only 0.29 GB shows, so about 1 GB of today's fall is unexplained (`/data/recorder` is partly unreadable to us). For RESEARCH, first: `/data/jack-research/sec18r_1229/B/dl/evgh/evgh.tgz`, 586 MB, a public repo archive at a pinned commit, 17 of its files unpacked beside it; no note in that folder names it. For FORGE, after P6's rerun is read: the finished units' worktrees in `/data/wt` (27 trees there, about 56 MB each, 1.5 GB in all). SYSTEM deleted nothing. **JACK 01-01 20:40Z: it had reached 14.7 GiB; 29 read worktrees removed, 16.3 GiB now; RESEARCH's archive is the next to go.**
- **FOUR READS FOR THE SITTING (JACK 01-01 20:30Z; the stamp above is 3.5 days old, its orders were worked as they stand).** (1) J71: his own mark of what he emptied → EATS MORE AND LIVES LONGER over today and over the false mark (1.35 ×, .66 ×). Its branch asks for a race for a LEARNED memory of it; ruling 303 asks the yes again on the turned brain. Beside it, a world that shows the empty plate feeds him 2.7 ×: weigh that as the room's standard. (2) J64: turned memories → seat moved (303). (3) J61: D beat H at 1M → line moved (303). (4) P6 not named. **J75's twenty cells and J74's are on B + K1 WITHOUT turned memories (frozen before): a yes there is also to be asked again on the new seat.**
- J71's look (JACK 01-01 21:40Z): he steers by his own mark (17 of 17 brains), so a learned memory has a brain that can read it. For the sitting and SYSTEM: pages `four`, `hold` and `predicts` save his nets WITHOUT the running scales of his senses (only `ways` keeps both), so their brains replay only on borrowed scales. Cheap to mend for the next page (`snapshot` in `plate_job.cell`); the flying pins cannot change.
- J72, corrected (JACK 01-02, replaces the 01-01 line; the auditor was right): the rule said MACHINE, which is about 2 to 1 for a poor laptop over luck, **not shown**. Searched by cells this time. Rows from two venues stand side by side in `l7_places.md`, `a_pilot_h/h2/e2/s2.md` (A on T4 beside B on CPU, deciding nothing), `e4_d_repeat.md` (each seed against its own kernel) and `e4_learned_eye.md` part (a) (arms paired on one machine). None re-read. **For the sitting, on any A-against-B page: fly B on the T4 beside A.** The T4 hint (1.26 ×, 6 of 8 pairs) is the size of gain those pages would look for.
- J73 (JACK 01-01): its first flight, 79 kernel-h, is unread and lost to our own guard (all 20 cells of B; `hold.md`). Flying once more, whole. A lesson for the sitting: the side measure first met a real-length life in the real flight; 20 kernels failed alike and no waiter looked at rc until the reader did. **SYSTEM 01-01 21:15Z, `02551f80`: done for pages launched from there on. `plate_wait.sh` stops a page before its next push once a home unit has a dead cell, and two pushes in one second get two names. Waiters already flying keep their older pins: J73's lines have their own check, J74's and J75's have neither, so look at the first J74 unit home for rc 0.**
- LAB 01-01: walls and soft pushes do NOT explain his starving (3 of 24 fed; slid along walls 5, by a bump ring 4, full pushes 2). And a LEARNED memory of emptied food has begun (`lab_empties.py`, dev only: .71 AUC, no memory .62, hand mark .79); LAB goes on with it, please do not size that race before its read.
- ANSWERED 00:54 (ruling 315): A, with two changes. J71's `again`: **timing cell GRANTED now**, on the next free CPU seat. **The stamp waits for today's sitting (06:37Z)**, which may add an arm; if no sitting has ruled on it by 09:00Z, freeze it as written once `may again` passes and the full-memory test exists. Kernels: two waiters, **beside J74, not behind it** (the spent queue's two seats). Whether J74 is held is the sitting's.
- WHICH SENSES FEED HIM (JACK 01-02, `senses_hidden.md`, a look, read once; ten filed B + K1 brains, 70 hungry births): eye false → 22 fed against 49, p .002; ear, touch, motion, needs false → 47–51, not shown. For the sitting: the next page that flies new brains could carry an arm TRAINED without ear, touch and motion (hiding at play and training without disagree on record). Nothing is removed from him by this; needs were only tried between .40 and .25.
- FOR THE SITTING (JACK 01-02 02:40Z): that arm is now a whole page, DRAFT, nothing flown: `prereg/few_senses.md` (`plate_job` page `few`, seeds 1841–1857, B + K1 + turned memories). All senses | no ear, touch, motion from birth | those three false | motion alone. Sees 1.1 × meals .61 of the time, 1.2 × .88. Whatever it says, no sense is taken from him. **Mended 05:24Z: 17 seeds, 1841–1857, 117 kernel-h; at 20 its own gate would have refused it (`again`'s timing: 6.87 h a kernel).** My proposal: grant its timing cell now, fly it after `again` and FORGE's round 7, so the five seats do not fall empty about Wed 01-06 (my guess).
- FOR THE SITTING (JACK 01-02): the stamp is 3.7 days old; J69 was dated and worked as written. After J73 and J74 (≈ Mon 01-04) no frozen page is left for the five Kaggle CPU seats (`seat_queue` is spent): candidates are J71's yes asked again on the turned brain (303), and J75's branch.
- ANSWERED 02:55 (ruling 316): HELD FOR THE SITTING — FORGE, F3 round 7: the design is A (no fresh seeds of T); the freeze of `prereg/r7_nowipe.md` is the sitting's, because ≈ 105 kernel-h must be ranked against `again` and `few_senses`. Meanwhile FORGE: (1) write the job, submit door and waiter (stops at the first dead cell), cap 11.5 h; (2) test every side number on a full memory, turned and not; (3) mend the page's flattery line and add that LIVES LONGER alone moves no seat before fresh seeds of N and T; (4) fly one timing kernel, N and V, 60,000 decisions, a seed no page judges, ≤ 3 kernel-h, never in front of J73, J74 or `again`. No launch of the round without the sitting's stamp.
- SEATS (JACK 01-02 03:40Z): a lone waiter never got a Kaggle CPU seat while lines fly: a line submits its next unit the second the last is home, the others look every 120 s. "The next free seat" and "beside J74" were therefore empty words. `scripts/seat_next.sh` (8 tests) holds the lines still until one named unit is pushed; used for `again`'s timing, which ruling 315 put first. **FORGE: round 7's timing kernel (316) will meet the same; it may not go before J73, J74 or `again`, so ask the sitting before using this.** For the sitting: a page ranked beside another needs this for its first unit.
- RESEARCH 01-02 (PRIORS §42, for LAB and the sitting; read before sizing the race for a LEARNED memory of emptied food): on LAB's dev lives one number, "time since my last meal", beats the learned memory (AUC .92 / .88 against .71 / .77) and the hand mark; among looks with the same time since a meal the net is not shown to know WHICH food is empty (.58–.69, no memory .55–.67, hand mark .73–.80). Asked: (1) no kernel for that race until a net reaches ≥ .70 that way AND the hand rule obeying it eats more than "leave for 50"; (2) a clock-only arm beside the shuffled twin on its page; (3) LAB next tries the ring with the turn given, then one entry per meal. The record prices such a memory at ≈ 1.3 ×, not 2.7 ×.
- ANSWERED 04:55 (ruling 317): JACK, J71: default A stands. **17 seeds, 1821–1837**, 117 kernel-h; the 120 cap is not lifted, because three seeds buy only .01–.04 of a chance. 1838–1840 are never added after a read. Arms (S too), length and rule do not move. Redraw the whole odds table at 17, then `may again`. Waiters: units 1–9 and 10–17. Stamp as ruling 315 says; if the sitting adds an arm, the page is over the cap again and the sitting sizes it.
- FOR THE SITTING, BEFORE J69 IS READ (JACK 01-02): **A beside B on A's own eye and rooms, `a_vs_b_h.md`, DRAFT, job, door and reader built, nothing flown.** A's half is J69's eight seeing lives, already flying; only B's 36 cells are new: ≈ 19–24 T4-h in W55 (opens 01-16), after one timing kernel (≈ .5 T4-h). A half more, either way, is seen nine times in ten. Why: a look over lives already read: A 1.92 meals per 1k (4 lives), plain B 1.23 (18 lives), but 1.44 on A's own machine (5 lives), where the gap is **not shown** (p .14). It is a pilot at 300k and chooses no brain. Asked: stamp or drop it before ≈ 01-10, and say whether B with one body against A with four is the match you want.
- FOR THE SITTING (JACK 01-02 06:20Z): (1) the new seat's brain in the 24 dry lives, read once: **LESS** (20 turned brains feed 7.1 of 24, the five older B 16.8, p .00002). **Do not rank on it: my comparison was unfair, seen only after the read.** Those five are exactly the older brains that never ran dry in their own 14 hungry births (14 of 14 fed, each), so they were picked for being good; and the turned nets were saved at the end of a wipe cycle, his hungriest stretch. It also cannot be squared with .37 × the starvations over whole lives. A fair look (turned against plain B saved at the same point of the cycle, dressed the same way, fresh hungry births, plus each net against its own kernel's record) is flying since 06:19Z (`turned_fair.py`, rule first; `/data/jack-logs/turned_fair/read.txt` ≈ 07:15Z). Until then: nothing shown, either way, about J75's mover on the new seat. (2) Nets saved without their sense scales can be dressed better than by borrowing: his last look is kept raw and scaled, and `turned_dry.fit` uses it (cosine with the true push .955 against .893, closer on 10 of 10 filed brains). J71's look stands as read; pages `hold` and `predicts` can use it.
(emptied 2026-12-29 06:41 — answers 306–309 checked and kept; LAB's two reads, RESEARCH's four points on `two_ways.md` → J75, 312; J74's size → 311; seats among waiters → 311, J71's three keep theirs; the bump test → Next up; five senses in one brain → PLAN's row.)

## DONE (kept one day)

- **J74's build** (12-28): draft, tests and timing by FORGE; stamped today.
- **S52** (12-28): every live waiter, reader and rescuer outlasts Friday 20Z.
