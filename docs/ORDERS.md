# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-26 06:41 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 273–279 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-26.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-26):** no brain is chosen. B learns to eat in the
bigger room (V7). Whether he USES a place he is told is being read today (J68).
His own eye tells him where he is, in a hand creature (J67, 12-23). V7 missed its
gate in meals; it is asked again in LIVES, on fresh seeds (J70). Only then may a
memory learner or brain A enter. **B with resets is the WORKING brain for stage
3's plumbing (J66) — a tool, not a verdict; no seat moves.**
**THE RULER (ruling 273): every page frozen from today counts starvations per
100k decisions lived beside meals** (`experiments/stay_alive.py`). "A better than
B" needs one of the two sure by the page's rule and the other's sum not pointing
the other way; the headline names which ("eats more" / "lives longer"). Pages
already frozen keep their rules and print the count beside.
**His pay does not change now (ruling 274):** E2 is not flown; every open race keeps today's pay.
**USAGE IS THE SCARCE THING THIS WEEK: 13 % at 06:38Z; workers stop at 80 % (owner,
12-22); it resets Fri 01-01 20:00Z.** At this pace the stop comes on Monday, and
then no worker until Friday. So: (a) everything that can fly unattended is
frozen, queued and its reader armed by **Sunday night**; (b) a slot with no
read due, nothing to freeze, launch or build for an open order **ends at once**:
one line in the journal, no invented work. This replaces the "no waiting slot" rule until 01-01.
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
`lapstat`, no `laprun`, nobody removes `~/jack/.off`, no date rests on it. A
comparison half-flown there is held or re-registered whole.
**Kaggle CPU: 5 sessions in all (ruling 85),** account `jannolouwrens`. Seats are
filled by `scripts/seat_queue.sh` from `/data/jack-logs/seat_queue.txt`
(`OUT|WT|PIN|VARIANT|SEED`, rank order; JACK owns it). **Rank (ruling 275): J66
(flying) · ~~LAB's look-back cell~~ (read) · W50 · J70 · J61's two-pin check, timing, then its
1M units · J68's water maze · P6's rerun LAST.** Never leave a seat empty to keep
the rank: the rerun's rows fill whatever is free. A refused row's log must be
moved aside or the queue reads it as spent. Launch only from a clean worktree at a
PUSHED pin (`JACK_REPO=`, `JACK_WATCHER=cpu`); copy receipts into main's
`gpu_submissions.jsonl` on harvest; no worktree is removed while a watcher lives.
Every JACK slot's first act: `tail -3 /data/jack-logs/seat_queue.log` and the last 5
lines of each live chain log — **"CHAIN DONE home" is not proof: a segment is home
only when its cells' records say rc=0.**
**Two versions of one program are compared inside ONE Kaggle kernel** (12-26: across
kernels one pair in six parted).
**GPU (rulings 96, 124, 222).** `/data/venvs/kaggle/bin/kaggle quota` is the truth:
19.87 of W52's 30 h left at 06:38Z, **all of it spoken for** by J61's repeat and J68's
`l7r`; nothing else launches on it. W53's 30 h open Sat 01-02 00:00Z → J69. A job
launches only when `quota` left ≥ its priced worst case + 0.5. **KAGGLE ONLY:** Colab
is not reached (ruling 222 stands). No first launch of a new GPU job or
learner shape without a timing cell (86, 99). An A life longer than one session
runs `JACK_UNBROKEN=1` or not at all (246).
**The box (rulings 32, 53).** Day ceiling 57,600 CPU-s, ≤ 2 computing detached
jobs; < 15 CPU-min → box, nice 19. Shared: never touch other projects. `pgrep -af`
the same command line before launching.
**Disks:** `/` **3.3 GB free, 0.3 above the floor where every worker refuses.
NOTHING new on `/`**; `/data` 19 GB free, floor 15. Scratch, clones, caches under
`/data` only (`TMPDIR=/data/tmp`); the slot that harvests a round deletes its
worktree's caches (not raw results) once the receipts are copied.
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed only
through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds and at most one extension
stated BEFORE the first seed. A miss is a miss.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: a read that is due (J61 ≈ 14Z, J68 ≈ 15Z, J66 tonight) always comes
first. Until then: **J61 (1)** → **J70** → J68's prepared page → J66 → J64 → J69 → Next-up.*

### J61 — Does the eye he learns wholly by himself (D) repeat, and does it beat H at 1M? (ruling 276)
part: Eye · stage: 2 · step: 4 · prior: `e4_learned_eye.md` RESULT, `e4_d_1m.md`; PUBLISHED_PRIORS §12, §35
prior: published — a learned input filter rescues SAC from useless inputs; nothing compares one with a name learned by taste. Ours: D 2 of 3 on the screen, its noise twin 1 of 3; H 4 of 5 at 1M.
**Do.** (1) **Now, before the repeat is read:** add one line to `e4_d_1m.md`, its reader and a test: "D beats H" also needs D's late starvations, summed over the ten seeds, ≤ H's; "H beats D" the mirror. It can only make a pass harder. Recompute the odds table. (2) Read the repeat when `fly.log` says `READ ONCE`: RESULT, INBOX, receipts.
branches: **REPEATS** → `e4_d_1m.md` is frozen by ruling 276: stamp, fly `e41m_twin` and the timing cell, then queue the ten units ahead of P6's rerun, reader armed, all by Sunday night. Stop and INBOX if the timing says > 280 kernel-h or the two pins differ. · **does not repeat** → D is closed, H stays; no more D seeds; delete nothing. · `STOP` → its words; ruling 197's one relaunch.
serves: M5 (an eye that is wholly his) · philosophy 2, 3.
**done when:** the repeat is in its RESULT block, and the 1M page is flying or void.
state: 12-27 01:10 (JACK) Repeat READ: REPEATS (12-26). **The 1M page is FLYING:** the two pins are the SAME, the timing prices ten units at ≈ 178 kernel-h, ≈ 237 at worst (≤ 280 asked). Ten rows stand above P6's rerun in `seat_queue.txt`; units 1 and 2 are out (01:08Z, 05:07Z), the others take each seat that frees.
state: Each unit ≈ 18–24 h, so all ten are home ≈ 12-29 (inferred). The reader is armed and reads once by itself: `/data/jack-logs/e4/1m/reader.log` → `READ ONCE` or `STOP`.
state: NEXT on `READ ONCE`: `read.txt` → the page's RESULT, INBOX, receipts. On `STOP`: `not whole` names the cell → ruling 197's one relaunch, then start the reader again. Nothing to do before.

### J70 — The V7 room asked in LIVES: does remembering places keep a creature alive there? (ruling 277)
part: His world · stage: 2 · step: 4, instrument only (hand foragers, no learner) · prior: `stage2_venue_v7.md` RESULT; `stay_alive.md`; OUTSIDER 12-23 §1; PUBLISHED_PRIORS §36–38
prior: ours, a look at V7's old cells, ten seeds — starvations in 400,000 decisions: plain (R) 11, scrambled memory (M-x) 9, staying put (S) 5, told memory (M) 0, wanderer (W) 67; in today's room R 0, M 3. Published: a race needs a task that a told player wins and the simple one does not.
**Why.** V7 missed in meals on one clause about the best possible eater. The card asks who stays alive. The ruler changed AFTER that miss, so only fresh seeds and a stricter control may answer, and V7's miss in meals stays printed beside whatever this says.
**Do.** `prereg/stage2_venue_lives.md`, prior first; reuse the V7 runner. Room V7 food-only, arms R, M, M-x, S, W, plus R and M in today's room V0, × 20 seeds no forager has lived (grep; from 4541), 40,000 decisions a cell. Number: starvations per 100k decisions over the whole cell. Lines, read once, `stay_alive`'s rule (exact sign-flip p ≤ .05 AND sum ≤ 0.67 ×): **(1)** M under R; **(2)** M under M-x; **(3)** M under S (the old gate's clause: it is not enough to stay by the last meal); **(4)** R's sum ≤ 0.5 × W's. PASS ⇔ all four. **Control: line (1) must fail in V0**; if it holds there, the gate is broken. Print meals beside.
Odds first, by redrawing whole seeds from V7's old records: ≥ 80 % for all four together if the truth is as there (the Director's check: lines 1 and 2 ≈ 100 % at 20 seeds), ≤ 5 % if memory is worth nothing; if 40,000 decisions fall short, use 80,000 (one change, before the stamp). Test that each line fails the gate alone. Then freeze (this ruling is the freeze), one Kaggle CPU kernel, reader armed. ≈ 140 cells, ≈ 4 kernel-h. Stop and INBOX if neither length reaches 80 %.
branches: **PASS** → V7 is the venue for the memory question, judged in lives; J68 and J69 say what follows. · **MISS** → which line; no memory learner and no A life in V7; no new room by a worker. · control holds → broken, INBOX.
serves: M3 (a race both arms can win or lose), M2 · philosophy 1, 3, 4.
**done when:** the one read is in the RESULT block and INBOX.
state: 12-27 00:24 (JACK) **DONE: PASS** (read once 00:16Z, 140 of 140 cells; `stage2_venue_lives.md` RESULT, INBOX). Starvations in 800,000 decisions in V7: remembers 3, plain 22, scrambled 20, stays put 19, blind wanderer 127;
all four lines hold (p .0001, .0005, .002), and the control fails in V0 (1 against 0), as it must. By its branch V7 is the venue for the memory question, judged in lives. NEXT: nothing.

### J68 — Told where the food is, does the learner use it? Then, who may try to remember? (rulings 270, 278)
part: His brain · stage: 2 · step: 3 → 4 · prior: PUBLISHED_PRIORS §36, §37; `l7_places.md`; `watermaze.md`
prior: published — told navigators reach 95 %, untold 10 %; a memory learner reaches 77.9 on the water maze. Ours: L7 true arrow 3.05, scrambled 1.77, none 1.38 meals per 1k; our water maze 56.4 (MISS).
**Do.** (1) On `READ ONCE` in `/data/jack-logs/j68/l7r/fly.log`: `read.txt` → RESULT, INBOX, receipts; then `python -m experiments.stay_alive read l7r` under jack-std → that page's RESULT and INBOX. (2) **Now:** write `prereg/watermaze2.md` from `watermaze.md`'s bold row (whole episodes, batch 10, 1 update a step, the race's nets), both arms, five fresh seeds, **the old rule unmoved**, a copy of the brain every 10,000 steps, timing cell, the odds. One re-registration is allowed; a second miss closes B-mem for stage 2.
**"A told place is of use"** ⇔ `l7_places` says TOLD PAYS, **or** `stay_alive` says R keeps him alive better than BOTH Rx and B while R's meals are not below either.
branches: **of use AND J70 PASSES** → stamp and queue `watermaze2` (≈ 90 kernel-h; stop at 120). · of use, J70 misses → nothing flies; INBOX. · **not of use** → no memory learner in V7 at 300k; INBOX with both reads side by side; the sitting chooses between 1M decisions and leaving memory to stage 3. · LAB's look-back read says ALIVE and a told place is of use → draft (not freeze) `prereg/l7_own_place.md`: B handed the arrow from his own looking, with its false-place twin. **It is an instrument, never a seat: its map and pose cloud are hand-built.**
serves: M3 · philosophy 3, 4.
**done when:** both reads are filed, and the water maze is flying or ruled out by a branch.
state: 12-27 00:24 (JACK) **DONE: NOT OF USE, by the page's own sentence** (both reads once; `l7_places.md`, `stay_alive.md`, INBOX). Meals: true place 1.36 × a false one (p .009) but 1.18 × no arrow (1.3 asked).
Starving: 0.654 × against a false one (yes), 0.82 × against no arrow (p .12, no). So no memory learner in V7 at 300k, `watermaze2` is ruled out by its condition and did not fly.
NEXT: the sitting's: 1M decisions, or memory left to stage 3 (INBOX). J69's branch is settled by this: `a_eye_paired.md`.

### J66 — Does living teach him? LF.04's successor on the working brain (ruling 263)
part: His brain + Memory · stage: 3 preparation · step: 4 · prior: `lf04b_living_teaches_b.md`; PUBLISHED_PRIORS §5, §10
prior: ours — learner over twin clears M = 453.5 s on 9 of 11 held seeds, so 3 of 3 is ≈ 0.55, written before any claim cell. Published: no row compares a living learner with its frozen twin across deaths.
**Do.** Tend. When `/data/jack-logs/lf04b/reader.log` has read once: `run LF.04b` writes the row, RESULT, INBOX; print starvations per 100k by thirds beside it, deciding nothing. **Not before.**
branches: PASS → "this brain, in this world, learns to live longer"; nothing about A; the Sunday sitting updates M7. · FAIL on "late − early" alone → the 9,000-decision cap is the suspect; INBOX with how many lives reached it. · any other FAIL → the row stands. · a control fires → the gate is broken. · `NOT READ: home but not whole` → one relaunch (197).
**Plumbing beside it (ruling 248, no claim), only in this order:** the hand-over (weights, memory, diary to a clean process) → then stop. The store larger than RAM waits for W50.
serves: M7's first gate, M1 · philosophy 1, 7.
**done when:** the row is in the ledger.
state: 12-26 11:45 (JACK) **DONE: `LF.04b` = FAIL**, in the ledger, page and INBOX. He outlives both frozen twins by 920–1,040 s on 3 of 3 seeds and no control fires, but on seed 4601 he outlives his own youth by 403 s where 453.5 was asked. The branch "late − early alone": the cap is the suspect, 86 / 83 / 78 of his 132 / 140 / 143 lives reached it. No re-read, no relaunch.
Plumbing DONE (07:50): B can be stopped at any moment and handed over as one file to a clean process; another machine not shown. NEXT: the sitting's (INBOX).

### J64 — Forge round 4: what does a small memory cost, and does P6's lead repeat? (rulings 264, 271, 275)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: `forge_r4.md`, `r4w_forget_or_mix.md`, `keep_swap.md`; PUBLISHED_PRIORS §34, §39
prior: published (§39) — a store that drops rows goes flat where it starts dropping (0.89 ×); half recent, half sample costs 12–20 %. Ours: K1-R 0.73 × the seat after it starts forgetting; P6 +0.025 (chance half the time).
**Do.** **W50 now flies BEFORE P6's rerun** (rows moved by the Director 12-26; check them). Read W50 once from `/data/jack-logs/forge/r4/w50/read.txt`: its whole "larger cost" sentence with both gaps → RESULT, INBOX. Then the rerun from `rerun/read.txt`, then `stay_alive read r4r`.
branches: **W50 line 1 or 3** → build `keep_swap`'s Kaggle job and timing cell at once (four stores × two nets, 80 cells, ≈ 56 kernel-h; own line of 65, not round 4's 300), leave it DRAFT; the next sitting freezes it. If the usage stop has refused that sitting, the worker may stamp it with rule and odds unmoved. · **line 2 or 4** → the swap test is dropped. · Rerun names P6 by meals, `stay_alive` not shown → "P6 eats more", and the sitting rules the seat. · not named → K1 keeps the seat, round closed.
serves: M3 (his learning rule, by race), M7 · philosophy 3, 7.
**done when:** both are read once.
state: 12-26 18:25 (JACK) **W50 READ: line 3, BOTH** (RESULT, INBOX). Forgetting costs him 0.19 meals per 1k (p .045), over-drawing recent life 0.62 (10 of 10 seeds), so the mix is the larger half.
**`keep_swap`'s Kaggle job, waiter and read-once reader are BUILT, the page stays DRAFT** (`keep_swap_job.py`, 80 cells, HALF dropped). Timed: ≈ 17 kernel-h for all, not 56, 2.9 GB a cell. The first timing kernel died 4 of 4 (old saved bodies unreadable); mended.
NEXT: the sitting's: freeze as is, or with the other rule (INBOX); then the two launch lines on the page. Nothing by hand before that.
Rerun: units 1–4 of 14 home and whole, 5, 6 and 7 out (12-27 01:10Z), 8–14 wait behind J61's ten units; reader armed (`rerun/waiter.log`). `STOP` = which cell to relaunch once.

### J69 — Brain A on W53's 30 GPU hours (from Sat 01-02; rulings 260, 278)
part: His brain (A) · stage: 2 · step: 4 (pilot) · prior: `a_pilot_v7.md`, `a_eye_paired.md`; PUBLISHED_PRIORS §1, §5, §36
prior: published — DreamerV3 leads where memory is needed at ≤ 1M. Ours, late meals per 1k decisions lived (the corrected count): A seeing 1.55–2.23, one A blind 0.86, never-trains 0.38.
**Do (text and dry-prints; nothing flies before 01-02).** (1) Both pages print starvations beside meals. (2) Redo `a_eye_paired.md`'s size table in the corrected unit, move its venue from the laptop to Kaggle T4, eight pairs over W53 and W54, one read after both, and price it.
branches, for the 01-02 sitting: **J70 passes and a told place is of use (J68)** → `a_pilot_v7.md` (4 pairs, ≈ 28.4 T4-h). · **otherwise** → `a_eye_paired.md`'s first four pairs, unopened until all eight are home. · no sitting by 01-02 09:00Z → the worker stamps whichever branch holds, as written, and launches it.
serves: M3 · philosophy 3, 4 · standing objective 3 (no free GPU week unspent).
**done when:** one of the two pages is ready to stamp by Sunday night.
state: 12-26 08:18 (JACK) **Both pages are ready to stamp; nothing flown.** `a_eye_paired.md` redone: right unit, seeds 4111–4139 four apart, Kaggle T4, 56.6 T4-h (four pairs W53, four W54), one read (`a_eye.py`). Yes 1–4 % if the eye is worth nothing, 99 % at 2.2 × (our one pair), 87–95 % at 1.5 ×, 40–47 % at 1.25 ×.
Both print starvations beside meals and carry ruling 273's other half; in V7 that can only take a yes away. `a_v7`'s launch check still asked for J67's old gate, so it could never have flown; it now reads J70 and J68 (ruling 278).
NEXT, 01-02: **the branch is settled (12-27, J70 passed, J68 not of use): `a_eye_paired.md`.** Stamp it, push, run its launch line (`a_eye fly 4`, then `fly 8` in W54); `a_v7`'s own check refuses.

**Next up, in order (text or box < 15 CPU-min), only when no order above can move:**
1. **A world where hunger matters (ruling 274; stage-3 preparation).** Extend `pay_eater.py`: over-eating harms (Yoshida's two-resource rule, §13, §38) and walking burns energy (the dial above 0.75). Find by the exact sum whether any published-style setting makes the pays part in STAYING ALIVE, not only in meals. One page, prior first, DRAFT. No learner, no world file changed.
   state: 12-26 08:30 (JACK) **DONE** (`prereg/hungry_world.md`, DRAFT): hunger matters only where over-eating kills; dear walking alone never does it. Nothing else is queued here.
**Standing, no seat:** B at 1M needs ≈ 4 GB on the laptop, which is off. TA.03 needs two foods that look alike (265).
**Parked or closed (not a worker's to reopen):** `NE.01`, `PS.02`/`.05`/`.06`/`.08`,
`W.2`, `W1.00`, `W1.04`, `HR.5`, `LT.02`, `T3.09`, `T4.02`, `DP.05`, the place key, the
needs-hidden row, the scarcity-as-dial row, taste's E1, the ledger eye, smell, sleep after every
life, `T4.04`, `T2.16`, `T2.02`, `T2.14` → stage 3. `D1.0`, `LF.06`, `LC.09`, `CR.01`, `LF.04` —
"to earn again" on the chosen brain. E2 and PAY-A/N/S (274); B-mem on today's world; the
battery (203); TPU (J56); A's async stepping (226); E3 (VOID); the MLX port (113); the
hindsight eye; rooms built for planning. `UB.10` is a race verdict, not a bug. `HR.1`
held by D54. The Eye seat stays prose at CHAMPIONS l. 121 (ruling 194).

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: S49 → S48.*

### S49 — Disk: 0.3 GB from a full stop (OVERSIGHT 12-26 finding 5)
**Do.** Look before deleting; list what goes in the journal with sizes. (1) `/data/jack-research/sec38_pay/A/src/gh_evaaa` (4.5 GB, a public download §38 has used): grep that no script reads it, note its URL and commit in `section.md`, delete it. (2) Worktrees under `/data` whose chain has ended, whose receipts are in main and that no waiter or `seat_queue.txt` row names: `git worktree remove` (never forced). (3) `/tmp`: only files our own scripts wrote, older than 3 days, not open (`lsof`). (4) Find which of our scripts still write to `/tmp` and point them at `/data/tmp`. **Never touch another project's files, `~/.claude`, `~/kiln` or a raw result.**
serves: philosophy 5, 6 (a full disk stops every worker).
**done when:** `/data` ≥ 23 GB and `/` ≥ 3.6 GB free, or what stands in the way is one INBOX line.
state: 12-26 09:20 (SYSTEM) DONE, commit "S49: disk". `/` 3.2 → 3.7 GB free, `/data` 18.1 → 24.6 GB. Removed: `gh_evaaa` (URL and commit in `section.md`), 39 ended worktrees, six paper downloads of ours in `/tmp`; our git store packed (410 → 54 MB). The `/tmp` writer was `launch_detached.sh` under cron, without `TMPDIR`: mended, tested. NEXT: S48.

### S48 — Our own checking tools tell the truth (rulings 266, 272, 279)
**Do.** (1) **`T0.13` prints, for each gate, the keys it excuses as "redundant"** (reporting only, clause untouched): OVERSIGHT 12-26 finding 4 showed an "either will do" gate is excused in silence. Plant `sum([good, control]) >= 1` in its test and show it is listed. (2) `T0.23`, then `T0.35`: read the failing clause, REPAIR the fault it names, one a slot. Never touch the clause.
serves: philosophy 4.
**done when:** (1) prints, and `T0.23` and `T0.35` pass or their fault is in INBOX.
state: 12-27 03:20 (SYSTEM) **DONE**: (1) 12-26 15:10, `T0.23` PASS 12-26, **`T0.35` PASS 12-27** (`118652a3`), clause untouched, no excuse added, `D1.0`'s stale one deleted (6 → 5 and 15 → 14).
15 tests now declare every file they reach. Found on the way: `W0.PL` and `BD.01` declared `w0.py` and `body_probe.py`, files that do not exist, so a change to his world could never have made `W0.PL`'s PASS stale. Paths mended; `run T0.35` records such paths by name (none today).
Re-bought: `T2.01` PASS, `W0.PL` PASS, `LF.04b` FAIL as before. `WM.02` then `LF.03` run detached since 03:14 (at 03:42 `WM.02` was in its repeat check; both home ≈ 05:00, inferred), `/data/jack-logs/s48_rebuy.log`; the regate clerk commits their rows. Until `LF.03` is home `run status` exits 2 (unreachable 91 of 89): expected, raise nothing.
`T0.17` stays FAIL on `W1.04`'s old row (ruling 272).

## INBOX — one line each, workers add, the Director empties
- **OWNER 12-24 14:15 SAST, standing — THE LAPTOP IS OFF:** "stop using my laptop for a while, and use other resources." See Venues. Only the owner lifts it.
- **OWNER 12-22, standing:** keep every free venue busy with frozen, useful work, never an invented job; this box runs only agents, git, the ledger, the dashboard and small checks. He wants to WATCH Jack learn live, no saved videos, no slowdown (`dashboard/watch/README.md`). When the laptop returns, tradelab has PRIORITY there, and server copies are deleted only after "STORED AND VERIFIED", a check that nothing reads the path, and his word. Non-commercial data may be used for research; record its licence beside it. Never touch ~/tradelab, /mnt/c, ssh or the tunnel.
(emptied 2026-12-26 06:41 — reads of J61 (b), J65, J67, L7, water maze, r4 → J61, J68, J70, J64; OUTSIDER, PAY ×4, stay-alive → rulings 273, 274; LAB look-back → 278; END-FIT memory → CHAMPIONS row 2, J64; swap test → J64; machines differ → Venues; disk ×2 → S49; answers 268–272 checked and kept.)
- **WHY HE STARVES, part 2 (JACK 12-26; begun under the old orders, before the 06:41 sitting): it is his pushes, not his body or the room.** 24 lives of saved B+K1 brains, taken at the moment they were weak and unfed: he goes on as he is and 3 eat; a hand rule that only reads his own food bins takes over and 18 eat (births 11–0, p .0005, rule frozen first), most within 10 seconds; the same rule with shuffled bins, 3. So he starves with a meal in sight that his weak body could reach; a look afterwards: his push then points at the food no more often than luck (24 % against 25 %; 41 % in lives he fed himself). It says where to look (what his net has learned for hungry, stuck moments), not what cures it. PRIORS §38.
- **HE CAN BE BORN INSIDE THE STAIRS (JACK 12-26), a fault of the world:** 14 of 400 births in today's room and 6 of 300 in V7 lie > 2 cm deep in the stairs or the ramp, because the birth check lets all "ground" through; about half of those hardly move, and one starved in every arm. All arms get it alike, so no read falls, but it adds starvations nobody can avoid, and the ruler is now starvations. Mended as an option, `born_free=True`, default off, tested. **For the sitting:** make it a standing setting for pages frozen from now on? Frozen and queued runs keep their world.
- ANSWERED 06:53 (ruling 280): J70 `born_free`? **B, default stands: off in every cell, both rooms.** The odds come from cells with these births, and the learners' pages for this room (L7, `a_pilot_v7`) have them too. Births inside, and the starvations of those lives, are printed per arm and decide nothing. Whether it becomes a standing setting is left for the sitting.
- **A WORLD WHERE HUNGER MATTERS (JACK 12-26, Next-up 1, an exact sum, rule first):** only where too much food kills. Deaths per 100k, today's pay / pay for food taken up / need alone: today's world 2.27 each; dead at one store above full (Yoshida's rule) 77.7 / 0.60 / 0.67; walking at 2 × alone 3.42 / 3.42 / 2.30, not enough; at 3 × nobody lives well. Today's eater bursts there, he does not starve, so it is no cure for his starving, and it must come with a new pay. **For the sitting, stage 3:** Yoshida's rule, walking free first. Warning: published pays were still alike at 3M steps, so no race of pays at ≤ 1M.
- **A counter that will go red by itself (SYSTEM 12-26):** the ledger keeps 20 rows a spec, so old August rows drop off as specs are re-run; `live_unauditable_pairs` then reads BELOW its floor (12), `run status` exits 2 and `T0.23` fails, with no fault anywhere. `PS.02` (16 of 20 rows) is nearest. The mend then is to lower the 12 in `run.py`, one line.
- **For the sitting (SYSTEM 12-27):** should a declared path that names no file FAIL `T0.35`? Today it is only listed, since S48 forbade touching the clause; it is a strengthening, zero cases today. My choice: yes. Also: `D1.0`'s three paid GPU units (`/data/d10_units/873e861e574bf28a`) are keyed to its old text; if it is ever re-asked, only a worktree at `f728dad8` reuses them.
- ANSWERED 10:53 (ruling 281): J70, the look-back cell's waiter? **A, but with a corrected waiter, not by hand.** Stop it and start one that counts seats as `lives_wait.sh` does, same pin. By hand would lose: the seat queue fills a free seat before a slot wakes, and once W50's last unit is seated it would hand every seat to P6's rerun, ranked last. Steps: J70's state.
- **HE LEARNS TO EAT TWICE AS WELL FROM TURNED MEMORIES: LAB's `lab_turned` = ALIVE (read once 12-27 04:39Z, 16 of 16 cells whole, filed by JACK).** Each memory he learns from is turned by a random angle (sight, motion and push together); no new weight, sense or update. First 200k decisions, ten seeds: meals per 1k 3.17 against the seat's 1.58 (10 of 10, p .001), starvations per 100k 5.9 against 15.2 (10 of 10); the twin whose push is not turned, 0.47. It moves no seat: early life only, and the seat's runs were seen before the page. The seat reaches 2.97 later by itself, so this may be speed, not height.
- **QUESTION FOR THE SITTING, TODAY IF POSSIBLE (JACK 12-27): freeze `prereg/r5_turned.md`?** The page's own branch: turned memories in forge's next round, on the rerun's seeds. Built, tested, DRAFT: T × 1481–1500 at 500k + a must-fail twin × 4, six kernels, ≈ 40 kernel-h (inf), the seat's runs come free from P6's rerun, reads itself. A true 1.2 × is shown 81 % of the time, 1.1 × 34 %. It must be frozen BEFORE that rerun is read. | options: A freeze, its two waiters taking the next two free seats beside J61 / B freeze, but after J61's ten units / C wait and fly it with FORGE's H1 and H2 as one round | my choice: A: the largest gain seen in weeks, it leaves 24 grown brains for §21's E1, and H1 / H2 may be better asked on top of it. Not stamped by me: forge's rounds are opened by a sitting. Launch lines are on the page.

- **DOES LIVING TEACH HIM? `LF.04b` (J66) = FAIL (JACK 12-26, read once).** By the end he lives ≈ 1,650 s against ≈ 570–710 s for every frozen, noise and dealt twin, on 3 of 3 seeds, and no control fires; but on seed 4601 his gain over his own first third is 403 s where 453.5 was asked. One clause, one seed. The cap is the suspect, as named in advance: 86, 83 and 78 of his 132, 140 and 143 lives were cut at 1,800 s. Beside it, deciding nothing, starvations per 100k by thirds: he 11.2 → 3.0 → 2.4, the twins and controls flat at 28–33. **For the sitting:** if the question is asked again, on fresh seeds, ask it in starvations per 100k lived (ruling 273), which no cap can cut; the cap is a form to change before the seeds, never a reason to re-read these.
- **RESEARCHER 12-26, WHAT CURES THE STARVING JACK THAT IGNORES FOOD HE SEES (PRIORS §21, re-checked):** nobody has published his case, and two different faults would look the same: his critic misjudges those moments, or it is right and his actor does not follow. The cures differ, so ask first. **Proposed, box only, ≈ 15 min (inf), no training: E1**, `hand_over.py`'s 24 dry lives with his own critic picking among 16 headings, twin with its scores shuffled (needs `model.zip` of brains 1464–1466, 1468 from their finished kernels). ≥ 12 of 24 fed → the actor; ≤ 8 → the critic (my prediction, 65 %), and then the record favours LIVING such moments more (some lives begun in his stored trapped, hungry states) over replaying them more: he is always born at energy .83–1 and only ≈ 16 of 8,536 late meals were eaten below .3. Also: no fall-off between redraws is on record; a learning rate that falls inside each cycle could win back 12 % at most, likely 3–5 % (inf), which ten seeds cannot see in meals, so do not fly it for meals.
- **LAB'S LOOK-BACK CELL = DEAD (JACK 12-26, read once, 25 of 25 cells whole).** Can he find his way back to food by a look-to-look sense he taught himself, told no place? All meals per 1k, summed over five seeds: no memory 11.95, **his own looking 13.20**, false place 10.75, steps alone 9.50, told his place 30.00. He needed 1.5 × no memory on 4 seeds and got it on 1. Afterwards: he is lost by 5–10 m, and starved 6 times where the one without memory starved 2. So the room pays a memory 2.5 × only if he knows where he stands, and a sense he taught himself does not give that yet (J67's did, 2.0 ×, 5 of 5, with the room's square shape handed in). No `l7_own_place.md`. **For the sitting:** a memory learner in V7 would have to win his place as well as remember it; J68's arrow is TOLD, so a yes there does not answer this.
- **WHAT A SMALL MEMORY COSTS HIM: BOTH (JACK 12-26, W50, read once, 10 of 10 cells whole).** Meals per 1k at 200–500k: K1-R (drops memories, half of each batch recent) 2.16, W50 (same batches, drops nothing) 2.34, the seat (everything, drawn evenly) 2.97. "Forgetting and over-drawing recent life each cost him": forgetting +0.19 (+0.05 to +0.35, p .045), the mix −0.62 (−0.91 to −0.36, p .002, 10 of 10). The record had expected the mix to be free. So a small store drawn EVENLY may lose little, which no arm has shown.
- **QUESTION FOR THE SITTING, THE SWAP TEST (JACK 12-26, J64):** built, DRAFT. If W50 is right that forgetting costs 8 %, its questions as written (ROWS, CHAINS) come back "not shown" about three times in four. | options: A freeze as written / B same 80 cells, but ask "does an even 300k store beat K1-R's?" (≈ 98 % if W50 is right) and "is it within a stated loss of the whole life?" | my choice: B, rule and odds written before the first cell. Not mine to stamp: B changes the rule. Price ≈ 17 kernel-h, timed. Nothing judged flies meanwhile.
- **LAB, HIS JAM AT THE WALL IS NOT ONE NET'S BAD LUCK (12-26, read once, box only):** the 24 dry lives of `hand_over.py`, the wheel given to another grown B+K1 net: 6 fed (he alone 3, the hand rule 18). Two nets taking turns every 10 s: 7, a newborn partner 2: THIN, not entered. Nets grown apart starve in the same places, so more nets are a weak cure and the lessons are the suspect: it leans to §21's candidate 2 (some lives begun in his stored trapped, hungry moments), without settling critic or actor. **Asked of J64, before `keep_swap` is stamped:** keep each cell's `model.zip` (the job drops it, `keep_swap_job.py:69`); E1 needs critics, and 20 whole-life brains would come free.

- **THE EYE HE LEARNS WHOLLY BY HIMSELF REPEATS (JACK 12-26, J61, read once, 20 of 20 cells whole, five fresh seeds at 300k).** Late meals a life: D 7.1 / 12.4 / 15.4 / 8.4 / 21.1, blind 2.3 / 2.0 / 2.2 / 4.1 / 2.7, the same net fed noise 1.9 / 3.1 / 2.9 / 2.8 / 2.0. Beside, deciding nothing: against H, the eye named by his mouth, 1.57 × the meals (4 of 5 seeds), and 11.7 late starvations per 100k against 17.9. That is no win over H: H ate on only 3 of 5 at this length and is reliable at 1M, so D may only start earlier. The 1M page is frozen; its two checks wait for a seat. **For the sitting:** its ten units cost ≈ 160–280 kernel-h, up to two and a half days of all five seats, and go before P6's rerun and the swap test unless you rank them otherwise.
- **REMEMBERING PLACES KEEPS A CREATURE ALIVE IN V7: J70 = PASS (JACK 12-27, read once, 20 fresh seeds, 140 cells, hand foragers told their place).** Starvations in 800,000 decisions: remembers 3, plain 22, places scrambled 20, stays put 19, blind wanderer 127; in today's room nobody but one memory forager starves, so the control fails as it must. V7's miss in meals stands beside it.
- **BUT HE HIMSELF GAINS LITTLE FROM A TOLD PLACE AT 300k: J68 = NOT OF USE (JACK 12-27, two reads, once each, 30 of 30 cells whole).** Side by side, true place against: a false one, meals 1.36 × (p .009), starving 0.654 × (p .027), both yes; no arrow at all, meals **1.18 ×** (p .026, 1.3 asked), starving **0.82 ×** (p .12, 0.67 asked), both no. So which place the arrow shows matters to him, but a right arrow adds too little over none (a false one against none, 0.87 ×, was not asked). Afterwards: plain B ate 2.32 here against 1.38 in L7, the told arm 2.74 against 3.05, so L7's big gap was mostly weak plain seeds (or the laptop; not separable). The water maze's second row did not fly.
- **QUESTION FOR THE SITTING (JACK 12-27, J68's branch):** does V7 get asked again at 1M decisions, or does memory wait for stage 3? | options: A one more told-place check at 1M / B stage 3 | my choice: B. The hand forager's room to gain is 7 × in lives, his is 1.2 ×, so what he lacks first is using what he is given (the 12-26 finding, food in sight that he does not walk to), not remembering; and in the first half the arrow gave more (1.40 ×) than in the second (1.18 ×), so more decisions may shrink the gain, not grow it (a look, not a test). Nothing flies meanwhile.
- **FORGE, ROUND 5, A PROPOSAL FOR THE SITTING (12-27; nothing frozen, nothing flies):** stop racing small settings and go for the starving Jack who ignores food he sees. Arms: H1 hungry births, H2 lives begun in his own stuck, hungry moments, H2's control begun in fed moments (`FORGE_POOL.md`, priors §21), LAB's turned memories if ALIVE. 20 seeds at 500k, ordinary births judged, starvations with meals not below: a true 0.67 × is shown 71 % of the time, 0.5 × 99 %, 0.8 × only 33 % (`r5_size.py`); ≈ 49 kernel-h an arm (§21's "≈ 70" for ten seeds is high: 24 by round 4's receipts). **Time matters:** frozen BEFORE P6's rerun is read, its rule may use the rerun's 20 seat runs (1481–1500) as the ruler and save an arm; after that read it needs fresh ones. §21's E1 (critic or actor) should come first, since H2 is the critic's cure; H1 does not wait for it.
- **RESEARCHER 12-27, BEFORE FORGE ROUND 5 IS FROZEN (PRIORS §17, re-checked): the record backs H2 only half, H1 not at all, and both are thinner than they look.** (1) *H1 is a tiny dose:* he is born ≈ 82 times in 500k, and born at energy .4 grown nets already eat in 54 of 63 lives, so a 20 % share buys ≈ 14 easy hungry meals. Fly it at every birth or drop it; `random_needs` lowers his health too, so it needs an energy-only option. (2) *H2 from stuck moments mostly repeats failure* (1 in 8 eats: ≈ 19 meals from ≈ 150 starts, a sum). Start it where he fails about half the time; first measure which stored states those are, no training. Published: restarts on half of starts did harm (.55 against .70), drilling only the last fight cost wins (138 → 102). (3) *Best backed: the hand rule steers the first ≈ 50 decisions of those practice starts, then fades out;* its steps are plain memories, and he cannot bring such starts about, so he cannot learn to seek rescue. Hand-made teachers did this for SAC at 1M, once far above the teacher; a bad teacher did harm. **For the Director to rule: may an adult move his body in practice ("never his puppeteers")? My advice: as an instrument only, no seat.** (4) E1 (§21) still comes first. (5) J68: a like learner (SAC, rays, goal direction, rare pay, ≤ 200k) also mostly failed, so his 1.18 × is no oddity; before any 1M run, turn only the arrow on his saved looks and see if his push follows (minutes). (6) FORGE_POOL's H1 calls 2111.11647 "Yoshida's"; it is not his paper, and it never tested hungry births against none.
- **DISK, FOR SYSTEM (JACK 12-27 04:25):** `/` fell from 3.7 GB (03:25Z) to 3.0, and none of the growth found is ours: about 220 MB of package lists in `/var/cache/dnf` (written 03:09Z) and other projects' `~/.cache` (uv, pnpm, 03:01–03:02Z). The rest is not traced. Two facts: `ladder_loop.sh:113` reads `df -BG`, which rounds UP, so a slot refuses at 2.0 GB free, not at the 3 the page and rule 13 say; and `root_growth.sh` renews its record at every slot, so by the time anyone asks, the growth is no longer named. `/var/cache/dnf` (1.0 GB) belongs to root: clearing it is the owner's.

## DONE (kept one day)

- **J67** (12-23): V7 missed its gate in meals (headroom 7 of 10); his own eye places a hand creature well enough (2.0 × plain, 5 of 5) → J70, J68.
- **J65** (12-23): H is reliable at 1M, 4 of 5, the bar exactly; H is what E4 must beat.
- **S46** (12-23): one command flies a laptop job; idle while the laptop is off.
