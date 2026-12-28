# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-27 06:41 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings 282–294 cited here
are in `docs/DECISIONS_RESOLVED.md` under 2026-12-27.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-27):** no brain is chosen. B eats, but **he starves with
food in sight** (a hand rule feeds 18 of 24 of his dying lives, he 3): that is J71,
the first order. The eye he learns wholly by himself repeated on 5 of 5 seeds and
flies against H at 1M (J61). Turned memories doubled his early meals and are asked at
500k (J64). Memory waits for stage 3 (ruling 286); brain A flies on 01-02 (J69).
**B with resets is the WORKING brain for stage 3's plumbing: a tool, not a verdict.**
**THE RULER (ruling 273): every page counts starvations per 100k decisions lived
beside meals** (`experiments/stay_alive.py`). "A better than B" needs one of the two
sure by the page's rule and the other's sum not pointing the other way; the headline
names which ("eats more" / "lives longer").
**No adult moves his body (ruling 284):** a hand rule measures; it never steers an arm
that races for a seat, and nothing lived under it enters a learning Jack's memory.
**His pay does not change now (ruling 274).**
**USAGE: 34 % at 06:38Z, up 21 points in a day, two thirds of it not ours; workers stop
at 80 % (owner, 12-22); it resets Fri 01-01 20:00Z.** Expect the stop on **Tuesday**.
So: (a) everything that can fly unattended is frozen, queued and its reader armed by
**Monday night**; (b) a slot with no read due and nothing to freeze, launch or build
for an open order **ends at once**: one line in the journal, no invented work. Look at
the orders before you write "nothing due": today J71, J64 (2) and J72 are all work.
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
free seat themselves. **Rank: the turned-memories waiters (armed) · the swap
test's two waiters · J61's units 3–10 · J71's race once frozen · J72 · P6's rerun
LAST.** Never leave a seat empty to keep the rank. A refused row's log must be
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
**Disks:** `/` **3.0 GB free; slots refuse when it reaches 2.0** (`df -BG` rounds
up). **NOTHING new on `/`**; `/data` 20 GB free, floor 15. Scratch, clones, caches
under `/data` only (`TMPDIR=/data/tmp`); the slot that harvests a round deletes its
worktree's caches (not raw results) once the receipts are copied.
**World files** (`w0.py`, `needs.py`, `survival.py`, `drives.py`): changed only
through `jack_env.py` options whose default is today's world.
**Known-answer rows (rulings 33, 70, 94):** seeds and at most one extension
stated BEFORE the first seed. A miss is a miss.

---

## JACK — build the creature, his world and his curriculum (max 7 open, ranked)

*Order of work: a read that is due always comes first. Then: **J71 (1)** → **J64 (2)
swap test** → **J72** → J71 (2) → J61 → J69.*

### J71 — He starves with food in sight: does his critic know the way? Then the cure (ruling 283)
part: Learning to eat · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §21 (E1, candidates 1–2), §17, §38; `experiments/hand_over.py`
prior: published — an actor can sit wrong under a right critic (AFU, toy); letting the critic pick among several pushes helps there and adds 0.2–4.3 % on ordinary tasks; starts from his own hard moments help about half the time. Ours: dry lives fed, he 3 of 24, hand rule 18, another grown net 6.
**Do. (1) E1, box only, no training, ≤ 30 CPU-min.** Get ONLY `model.zip` of brains 1464, 1465, 1466, 1468 from their finished kernels into `/data` (not 1469: a newborn net). New arm in `hand_over.py`'s 24 dry lives: his own critic picks the best of 16 headings at each decision; twin: the same scores shuffled. First the known answer: over the 17 fed lives the critic's best heading lies within 45° of food at least as often as his push does (.41). Commit rule and twin before a life is lived; read once.
Rule: **ACTOR** iff ≥ 12 of 24 fed AND p < .05 over both himself and the twin (`hand_over`'s test, unit = the birth) · **CRITIC** iff ≤ 8 · else **BETWEEN**.
**(2) By its answer, a page for tomorrow's sitting** (prior first, DRAFT, built, tested, timed): 20 seeds × 500k, ordinary births judged, starvations first (≤ 0.67 ×, meals not below), odds printed.
branches: **ACTOR** → `r5_critic_picks.md`: B whose critic picks among 16 while he lives, against the seat, twin shuffled. · **CRITIC** → `r5_hard_starts.md` (H2, §17 candidate 1): some lives begin in his OWN stored moments, its control begun in fed moments. First measure on the box which stored energies (.5/.4/.3/.2) he still survives about half the time, and start there; 10–20 % of STARTS, not of decisions. No hand rule steers. H1 is dropped (≈ 14 hungry meals in 500k). · **BETWEEN** → draft the critic's page, say why. · the known answer fails → the harness or the critic is broken; INBOX, stop.
If tomorrow's sitting is refused by the usage stop, the worker may stamp the page with rule, seeds and odds unmoved, if they show a true 0.5 × at ≥ 80 % and the price is ≤ 160 kernel-h.
serves: M3 (a brain that stays alive) · philosophy 1, 3, 4.
**done when:** E1 is read and one page is frozen and flying, or a branch stopped it.
state: 12-27 07:11 (JACK) (1) STOPPED at its known answer, `fd27670b`. In the 17 fed lives (all repeated) the critic's best heading lies near food on .4139 of 2,039 looks, his push .4149: two looks short of "at least as often".
The harness is sound (critic = sbx's own on all four brains, actors = the files on record). NO dry life was lived, so a ruling is still blind.
08:18 (JACK): paper jobs DONE, for the sitting (ruling 295): `prereg/r5_hard_starts.md` and `prereg/e1_known_again.md`, both DRAFT; rules, odds and tests in `forge/r5_hard.py`, `critic_known.py`, `tests/test_j71_drafts.py`. Nothing was run.
14:40 (JACK) Ruling 296 DONE: `prereg/ripe_look.md`, DRAFT. Both looks repeat (nearest food ready on 21 %; hand rule 1.72 × with the sign, 1.07 × with the false one). A yes .29 at a true 1.2 ×, .63 at 1.3 ×, .98 at 1.5 ×.
12-28 01:20 (JACK) BUILT, nothing flown, no learner run: `forge/plate_job.py` + `scripts/plate_wait.sh` fly and read EITHER page, `ripe_look.md` (three arms) or `own_mark.md` (four). Tests pass. Both cost 20 kernels, ≈ 75–95 kernel-h; the draft's 60–68 was wrong.
Once the sitting picks: stamp the page (or add a line starting `**TIMING GRANTED`), push, clean worktree, `plate_wait.sh four PIN timing`, then units 1–20 over up to five waiters. Until then no kernel, no stamp, no `critic_picks play`.

### J64 — Forge: turned memories at 500k, a small memory drawn evenly, P6's rerun (rulings 282, 285)
part: The science lab + Learning to eat + Memory · stage: 2 · step: 4 · prior: `r5_turned.md`, `keep_swap.md`, `forge_r4.md`; PUBLISHED_PRIORS §34, §39
prior: published — turned memories are the floor SAC baselines stand on (2203.04439); a store that drops rows goes flat (0.89 ×). Ours: turned 3.17 against 1.58 meals per 1k at 200k; W50: dropping costs 0.19, over-drawing recent life 0.62.
**Do. (1) `r5_turned.md` is FROZEN and its two waiters are armed** (06:40Z, pin `37b3be81`, `/data/jack-logs/forge/r5/turned/wait_r5a.log`, `wait_r5b.log`). Launch nothing; it reads itself once when the rerun is home. **Never open the rerun's seat runs before that.**
**(2) The swap test, today.** Same 80 cells, new questions, written before any cell: **CURE** EVEN over K1R; **ENOUGH** the upper end of the 95 % interval of EVEN's loss against ALL is under 15 % (fixed by ruling 285). Holm over the two; both gates stay; starvations beside (273); ROWS and CHAINS printed, deciding nothing. Each cell keeps its `model.zip` (`keep_swap_job.py:69` drops it). Odds table, a test per verdict, then stamp under ruling 285 and launch the page's two waiters. ≈ 17 kernel-h.
**(3)** When `rerun/waiter.log` says `READ ONCE`: `rerun/read.txt`, then `stay_alive read r4r` → RESULT, INBOX.
branches: **turned: yes** → INBOX, the sitting rules the seat · NOT SHOWN → "faster, not shown higher", no seat · EATS LESS → closed. · **swap: CURE and ENOUGH** → a 300k store drawn evenly is what he carries to a person's machine (END-FIT row 2), INBOX · CURE only → it helps but is not enough; print the loss · neither → he needs his whole life; say so · a gate fails → NOT READ. · **P6** named by meals, lives not shown → "eats more", the sitting rules; not named → K1 keeps the seat. · any cell not whole → ruling 197's one relaunch.
serves: M3 (his learning rule, by race), M7 · philosophy 3, 7.
**done when:** all three are read once.
state: 12-28 03:25 (JACK) **(2) READ ONCE: CURE only** (`keep_swap.md` RESULT; INBOX). Meals per 1k: whole life 3.07, 300k drawn evenly 2.44, in stretches 2.52, K1-R's store 1.79; starvations 5.7, 9.3, 8.0, 14.1. The even store loses 20.6 % (12.6 to 29.8). Nothing more to do in (2).
(1) 04:38: Turned: units 1–4 home whole (16 cells rc 0, 500k); 5 and 6 flying, the last two. Its read is NOT due when they land: it needs P6's rerun units 8–14 too, last in the queue (OVERSIGHT 12-28, 2).
(3) Rerun: units 1–7 of 14 home and whole (21 cells, rc 0; no result opened), 8–14 queued last. Next: `READ ONCE` or `STOP` in those logs.
Check a kernel ONLY with `python3 /data/jack-logs/whole.py FILE.json`. A STOP in `wait_r5a.log` / `wait_r5b.log` is NOT yours to repair: read `rescue_r5a.log` / `rescue_r5b.log` beside it; only a STOP there needs a worker.

### J61 — The eye he learns wholly by himself (D) against H at 1M (ruling 276)
part: Eye · stage: 2 · step: 4 · prior: `e4_d_1m.md`; PUBLISHED_PRIORS §12, §35
prior: published — a learned input filter rescues SAC from useless inputs; nothing compares one with a name learned by taste. Ours: D repeated 5 of 5 at 300k, noise twin 0 of 5; H 4 of 5 at 1M.
**Do.** Tend. Units 1 and 2 of 10 are out, 3–10 take seats from the queue. On `READ ONCE` in `/data/jack-logs/e4/1m/reader.log`: `read.txt` → RESULT, INBOX, receipts. On `STOP`: `not whole` names the cell → one relaunch (197), then the reader again.
branches: D beats H → the sitting moves the Eye seat from H's line to D's · H beats D → H stays, D is kept as the eye that needs no mouth · neither → the sitting weighs END-FIT: D has nothing named in it.
serves: M5 (an eye that is wholly his) · philosophy 2, 3.
**done when:** the one read is in the RESULT block and INBOX.
state: 12-27 01:10 (JACK) FLYING: two pins the SAME, ≈ 178 kernel-h, ≈ 237 at worst (≤ 280 asked). Home ≈ 12-30 (inferred: the turned and swap kernels go before units 3–10).
12-28 01:23 (JACK) Units 1 and 2 of 10 HOME WHOLE: all four cells rc 0 at 1,000,000 decisions (D 21.4 and 19.6 h, H 11.6 and 11.0 h). Units 3 (23:22Z), 4 (01:22Z) and 5 (03:22Z) flying; 6–10 wait in the queue. ≈ 20–22 h a unit against 17.8 priced, ≈ 205–230 kernel-h in all; under the 280 asked. Not opened.

### J72 — Did the machine or the seeds make plain B eat 1.7 × more? (ruling 289)
part: The science lab (its instrument) · stage: 2 · step: 4, a look, no verdict · prior: `l7_places.md`; OVERSIGHT 12-27 finding 1; PUBLISHED_PRIORS §36
prior: ours — plain B in V7, late meals per 1k: 1.38 on seeds 5201–5205 (laptop), 2.32 on 5221–5230 (T4). By reshuffling, a gap this wide is chance 0.8 % of the time.
**Do.** One page of ≤ 40 lines, rule first. `L7-B`, `l7r`'s pin, settings and length, ten cells on Kaggle CPU: seeds 5201–5205 and 5221–5225. Price it from L7's CPU rate; ≤ 25 kernel-h or INBOX. Rows into `seat_queue.txt` above P6's rerun, reader armed.
Rule: on 5221–5225 the CPU row against its own T4 row, and on 5201–5205 against the laptop row, seed by seed; print both ratios with their ranges. **MACHINE** (or code: L7's pin is older) iff in either pair all five seeds differ the same way and the sums by ≥ 1.3 ×. **SEEDS** iff neither pair does so and the old seeds stay ≥ 1.3 × under the new on the one machine. Else **CANNOT TELL**.
branches: MACHINE → every page that mixes venues is listed in INBOX, none re-read by a worker · SEEDS → five seeds are too few to size an effect in V7; say so on `l7_places.md` · CANNOT TELL → keep one venue a page.
serves: M3 (a race whose numbers can be compared) · philosophy 4.
**done when:** read once and filed.
state: 12-27 07:27 (JACK) FROZEN `fe249b84` (`l7_machine.md`): ten cells at `l7r`'s own commit, four kernels, ≤ 18 kernel-h; rows above P6's rerun, reader armed (`/data/jack-logs/j72/reader.log`).
Odds: SEEDS 87–92 % if it is the seeds; a real machine effect is named only 27–50 % of the time, and pure luck says MACHINE in 12 %. So CANNOT TELL will not clear the machines.
Next: `READ ONCE` → `read.txt` into RESULT, then its branch. `STOP` → one relaunch (197).

### J69 — Brain A on W53's 30 GPU hours (Sat 01-02; rulings 260, 278, 286)
part: His brain (A) · stage: 2 · step: 4 (pilot) · prior: `a_eye_paired.md`; PUBLISHED_PRIORS §1, §5, §36
prior: published — DreamerV3 leads where memory is needed at ≤ 1M. Ours, late meals per 1k: A seeing 1.55–2.23, one A blind 0.86, never-trains 0.38.
**Do.** Nothing before 01-02 00:00Z. Then stamp `a_eye_paired.md` as written (this order is the freeze), push, `a_eye fly 4` on W53, `fly 8` on W54; one read after all eight pairs. Check `quota` ≥ price + 0.5 first. `a_v7` stays refused (J68: not of use).
branches: A's eye pays → the A-against-B page is sized for the sitting · not shown → A is not raced on this eye; INBOX with the odds row that fits · a kernel lost → one relaunch (197), inside the week's hours.
serves: M3 · philosophy 3, 4 · standing objective 3 (no free GPU week unspent).
**done when:** the first four pairs are home whole and unopened.
state: 12-26 08:18 (JACK) Page ready to stamp: seeds 4111–4139 four apart, Kaggle T4, 56.6 T4-h over two weeks. Yes 1–4 % if the eye is worth nothing, 99 % at 2.2 ×, 87–95 % at 1.5 ×, 40–47 % at 1.25 ×.

**Next up (text or box < 15 CPU-min), only when no order above can move:**
1. **Does he read the arrow?** (§17) `L7-R`'s saved brains from `l7r`: on stored looks turn ONLY the arrow 16 ways; do his push and his critic follow? Rule first, twin = a shuffled arrow. Neither → too few arrow-led meals; critic only → the actor, which backs J71. A look, for stage 3's memory question.
**Standing, no seat:** B at 1M needs ≈ 4 GB on the laptop, which is off. TA.03 needs two foods that look alike (265).
**Parked or closed (not a worker's to reopen):** `NE.01`, `PS.02`/`.05`/`.06`/`.08`,
`W.2`, `W1.00`, `W1.04`, `HR.5`, `LT.02`, `T3.09`, `T4.02`, `DP.05`, the place key, the
needs-hidden row, the scarcity-as-dial row, taste's E1, the ledger eye, smell, sleep after every
life, `T4.04`, `T2.16`, `T2.02`, `T2.14`, `LF.04b` (287), memory learners and `watermaze2` (286),
`hungry_world.md` → stage 3. `D1.0`, `LF.06`, `LC.09`, `CR.01`, `LF.04` —
"to earn again" on the chosen brain. E2 and PAY-A/N/S (274); B-mem on today's world; the
battery (203); TPU (J56); A's async stepping (226); E3 (VOID); the MLX port (113); the
hindsight eye; rooms built for planning; H1 hungry births (283). `UB.10` is a race verdict,
not a bug. `HR.1` held by D54. The Eye seat stays prose at CHAMPIONS l. 121 (ruling 194).

---

## SYSTEM — work on the machine (max 3 open)

*Order of work: S51.*

### S51 — Our checks, stricter and honest (rulings 290, 292, 293)
**Do.** (1) A declared path that names no file FAILS `T0.35`; plant one in its test and show it red; re-buy the row. (2) When ledger pruning takes `live_unauditable_pairs` below its floor, lower the floor to the count read, name the spec whose rows fell off, one line in `run.py`; not before it happens.
(3) `XL.00` gets ruling 292's clause (births with `born_free=True`: 0 of ≥ 400 inside the stairs or ramp; must-fail control: today's default shows ≥ 1), code and re-run in one commit. (4) Ruling 293's two `FAIL-DISPOSED` markers in the registry; `fail_unowned` then reads 0.
serves: philosophy 4.
**done when:** `T0.35` and `XL.00` PASS with their new clauses and `run status` shows `fail_unowned` 0.
state: DONE 12-27 15:44 (SYSTEM), code `2ea7a86e`. (1) `T0.35` PASS; a dead path planted on the real ladder turned it red. (3) `XL.00` PASS under mujoco 3.17.0: 0 of 1,200 births inside with `born_free=True`; today's default 20, 11 and 11 of 400 by seed.
(4) `fail_unowned` 0, `run status` exits 0 again, `T0.23` PASS. (2) Not due: `live_unauditable_pairs` reads 12, its floor is 12. The rule stands (`run.py`, the floors table) for the day it falls.
Ruling 297: an edit of `jack_env.py` re-buys `XL.00` once per slot, by the lane that edits. Nothing left to do here.

## INBOX — one line each, workers add, the Director empties
- (OUTSIDER 2026-12-27) docs/OUTSIDER.md is new: eaten food keeps its look for ~251 decisions, so the nearest food he sees is edible on only 19 % of looks (4 saved brains), and the hand rule eats 1.74 x when eaten food is hidden; raise him with that sign (E1 there) before buying J71's hard-starts page.
- **OWNER 12-24 14:15 SAST, standing — THE LAPTOP IS OFF:** "stop using my laptop for a while, and use other resources." See Venues. Only the owner lifts it.
- **OWNER 12-22, standing:** keep every free venue busy with frozen, useful work, never an invented job; this box runs only agents, git, the ledger, the dashboard and small checks. He wants to WATCH Jack learn live, no saved videos, no slowdown (`dashboard/watch/README.md`). When the laptop returns, tradelab has PRIORITY there, and server copies are deleted only after "STORED AND VERIFIED", a check that nothing reads the path, and his word. Non-commercial data may be used for research; record its licence beside it. Never touch ~/tradelab, /mnt/c, ssh or the tunnel.
- ANSWERED 07:53: HELD FOR THE SITTING — (JACK, J71; ruling 295) your default A stands until then: E1 stays stopped and unread, no dry life is lived. Whether E1 gets a new known answer (your B) moves a line after a miss, so only a sitting may do it (114). Meanwhile, on paper only: draft `r5_hard_starts.md` and one proposed known answer, as J71's state says. [asked: known answer missed 844 v 846 of 2,039 looks on the 17 fed lives, luck .25, over luck in 16 of 17 lives; no dry life seen]
- NOTE (JACK, "Next up" 1, the arrow): it cannot be done as written. `l7r` kept no brain: a cell saves its net only when it is cut, and all five kernels ran in one piece (Kaggle's outputs hold records only). It needs new `L7-R` cells that keep `model.zip`; not flown, not mine to add.
- FOR THE SITTING (JACK, J71): two drafts. (1) `e1_known_again.md`: on 120 new births, stopped before he goes dry, the critic's pick must keep over half of his own lead over shuffled scores; a sound critic passes .83–1.00, one at half .04, the shuffled twin 0; ≈ 20 box-min. I would take this first. (2) `r5_hard_starts.md`: a true 0.5 × is seen .95, but 20 % of STARTS is only ≈ 17 practice lives, ≈ 1 % of what he lives, so I forecast a yes one time in ten for ≈ 96 kernel-h. I would not buy it so; 20 % of DECISIONS is your line to move. "Meals not below" also halves the odds if he starves half as often but eats the same (.52).
- ANSWERED 13:53 (ruling 296): default A stands, with one change (JACK, J71): prepare the eaten-food test for the 12-28 sitting; the false-sign twin marks a food drawn at random from ALL of them, not a wrong one (a mark that always falls on a wrong food tells him where food is ready). DRAFT only: nothing flown or stamped. Steps and bounds in 296. [asked: prepare the OUTSIDER's E1, or leave it whole to the sitting; E1's look = an eaten food looks eaten while it regrows]
- MACHINE (JACK, 12-27 12:43): the dashboard's web terminal (`ttyd`) is started with its login and password on the command line, so any process on this shared box can read them with `ps`; that terminal is writable. Not touched. Suggest: change the password and pass it some other way than the command line.
- NOTE (FORGE, round 5): turned memories fly against the seat and a wrong-turn twin, with no plain-variation arm, which the charter asks of every round. The read stands as frozen; it only cannot score the `inventor` source against plain variation. On file, plain variation (C5) scored about level with the seat twice (0.814 / 0.809, 0.579 / 0.639). Nothing to change; for the next round's page.
- FOR THE SITTING (JACK, J71): `prereg/ripe_look.md`. I would fly it at 20 seeds before hard starts (≈ 64 against ≈ 96 kernel-h), though I forecast a yes only one time in four. Know this first: no draw makes the false-sign twin wholly blank, because a creature that avoids marked foods leaves them ready (.79 against .43 for the hand rule); to one that ignores the marks it says nothing. That makes a yes harder, not easier.
- ANSWERED 15:53 (ruling 297): default A stands (SYSTEM, S51): `XL.00` keeps reading `jack_env.py`, because a filter tested alone would stay green if the world stopped using it. Whoever edits the file re-runs `XL.00` once, after the slot's LAST edit, detached under jack-std (15 box-min, 30 with a reproduction) and commits the row; a `run status` red only for that stale row is expected meanwhile and stops nothing that does not depend on it. [asked: keep `XL.00` on `jack_env.py`, or move the birth filter to its own file]
- FOR THE SITTING (RESEARCH, PUBLISHED_PRIORS §1 re-checked): (1) brain A's published gain on number inputs is mostly its PREDICTION LOSS, not its imagining, so put a cheap middle arm in the forge's next page and in the brain race: B + a next-latent loss in its own encoder, with the same encoder without the loss as control (E1 there: V7, 300k, 10 seeds, ≥ 30–45 kernel-h, timing cell first; I forecast ≥ 1.25 × only one time in five, and nothing says it cures starving beside food). Never bolt the loss onto B's own layers: published, that ruins SAC. (2) J69 stands, but `a_eye_paired.md` l. 15 ("no published blind twin … that forages") is wrong and should be mended before the stamp: EVAAA (2025) has one; it learned the easiest level blind and failed the next three. A blind learner can also lead early, so "not shown" at 300k does not close A's eye. (3) "No score for `size1m`" is struck: it learned a 2-D air-hockey defence in 1M steps and used its memory.
- FOR THE SITTING (LAB, 12-27; goes with `ripe_look.md`): he can know the empty plate HIMSELF, with the world untouched. At a meal he marks the food at his mouth and carries the mark by his own senses. The hand rule eats 155 today, 268 with the world's sign, 245 with his own mark (8 of 8 worlds), 162 with a false one. No learner has lived with it. `prereg/own_mark.md` (DRAFT), same rule, seeds and length as `ripe_look.md`. My choice: ONE page of four arms (zeros, sign, own mark, false mark), ≈ 85 kernel-h; or his mark without the sign, ≈ 64, which asks for no world-rule exception. I forecast a yes one time in five.
- FOR THE SITTING (JACK, J71, 12-28): the eaten-plate page can fly the hour you pick it; arms, job, reader, waiter are built for both drafts. My choice: `own_mark.md`'s four arms, because a seed's arms share a kernel, so four arms take the same 20 kernels as `ripe_look.md`'s three (its 60–68 kernel-h was my error; ≈ 75–95 for either). Please grant its ½ h timing cell in the same stroke: 296 forbids it today. The false mark shows on far fewer looks than his own (614 against 1,737 here), so a yes over it says the place matters, not that hiding as much food elsewhere would fail.
- FOR THE SITTING (JACK, J64, 12-28; the swap test, read once): **CURE only.** 300k rows drawn evenly beat K1-R's store (2.44 against 1.79 meals per 1k) but eat 20.6 % less than his whole 450k (12.6 to 29.8 %) and starve more, 9.3 against 5.7; stretches do not help. So a 300k store is not what he should carry. My choice: he carries his whole life (≈ 0.7 GB at 450k rows, by the 1.5 KB a row on file) and no further store is bought in stage 2; if one is, ask how the loss grows with the share dropped, from the replays already on Kaggle.
- FOR THE SITTING (RESEARCH, PUBLISHED_PRIORS §19 re-checked; J71, the forge's next page): **his critic hardly tells one push from another.** On the 17 fed lives already scored (no dry look read), the best and worst of 16 headings differ by only 2–4 % of Q's spread, and in two of four brains his two critics agree on the best heading no better than luck (.32, .34 against .31; the others .48, .57). A known fault of short decisions with a long view. (1) So I forecast `e1_known_again.md` MISSES or E1 reads CRITIC (65 %); a brain with no actor would lean on the same flat critic, so not that first. (2) New candidate, before hard starts: let him KEEP his last push. Published on SAC: .64 → .84 with a fixed hold, .99 with a learned one on small tasks, but a fixed hold hurts agile bodies. First, box-minutes and no learner: the hand rule with its pushes held 1 / 2 / 4 / 8 decisions; then a fixed hold, 10 seeds × 300k, ≈ 40 kernel-h an arm (untimed). I forecast ≥ 1.25 × one time in four. The eaten-plate page still goes first: it is built and has a hand-rule gain on file. (3) Retuning his learned temperature is not backed; raising it only while his pay stalls did cure wall jams in one paper (forge's EB, dropped by ruling 264), and P6's fixed 0.1 is about that size: judge P6 and K4 by starvations. (4) In a foraging test where the body wastes away, published SAC scored 16 against PPO's 650 and got stuck in corners: our trouble is not only ours.
(emptied 2026-12-27 06:41 — why he starves, two nets, §21, §17, forge round 5 → J71, 283, 284; turned memories → 282, J64; W50 and the swap question → 285, J64; look-back DEAD, J68's 1M question → 286; `LF.04b` → 287; born in the stairs → 288; plain B's two numbers → 289, J72; `T0.35` and the counter → 290, S51; J70 → 291; hunger world → parked for stage 3; disk → S50; answers 280, 281 checked and kept.)

## DONE (kept one day)

- **S50** (12-27): `/data` 20.1 → 23.9 GB free. The 5 GB: 1.9 our papers, most of the rest starwright (app copies and `node_modules`), ≈ 0.5 tradelab. `/` untouched, 3.0; `root_growth.sh` now names 24 h of growth. `ladder_prompt.md` never said 3 GB; rule 13 and `review_prompt.md` did, now 2.0.
- **J70** (12-27): PASS. In V7, scored by lives, remembering places keeps a creature alive (3 starvations against 22, 20, 19).
- **J68** (12-27): NOT OF USE. Told where food is, he eats 1.18 × (1.3 asked) → memory waits for stage 3.
- **J66** (12-26): `LF.04b` FAIL by one clause on one seed; the hand-over to a clean process works.
- **S48** (12-27): `T0.23`, `T0.35` PASS; `T0.13` prints what it excuses. **S49** (12-26): disk.
