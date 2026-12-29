# ORDERS — what the workers do. Written by the Director.
Director sitting: 2026-12-28 06:44 UTC

Workers: take the FIRST open order in your lane that you can advance. Update
only your order's `state:` lines (≤ 5, **each ≤ 4 lines of text — replace,
do not append; history is in git**). One state+journal commit per slot.
Machine problems go under INBOX, one line each. Rulings are in
`docs/DECISIONS_RESOLVED.md`; today's are 298–305.

**`docs/PLAN.md` binds every order (owner, 11-15).** Research → combine →
reproduce → test the last 10% → put it in him. Stage 2 — choose the brain —
is where we are. `docs/research/PUBLISHED_PRIORS.md` is the reference —
read your order's section (only that section) every slot.
**Where the race stands (12-28):** no brain is chosen. B eats, but **he starves with
food in sight**. Two tests of why: the empty plate that still looks full (J71, frozen
today) and a critic that hardly tells one push from another (J73). Turned memories
doubled his early meals (500k read: J64); the eye he learns wholly by himself flies
against H at 1M (J61); brain A flies on 01-02 (J69); memory waits for stage 3 (286).
**B with resets is the WORKING brain for stage 3's plumbing: a tool, not a verdict.**
**THE RULER (ruling 273): every page counts starvations per 100k decisions lived
beside meals** (`experiments/stay_alive.py`). "A better than B" needs one of the two
sure by the page's rule and the other's sum not pointing the other way; the headline
names which ("eats more" / "lives longer").
**No adult moves his body (ruling 284):** a hand rule measures; it never steers an arm
that races for a seat, and nothing lived under it enters a learning Jack's memory.
**His pay does not change now (ruling 274).**
**USAGE: 58 % at 06:38Z, ≈ 0.7–1.1 points an hour, two thirds of it not ours; workers
stop at 80 % (owner, 12-22); it resets Fri 01-01 20:00Z.** Expect the stop **between
tonight 23Z and Tuesday midday**, and no sitting until it lifts. So: (a) what must be
built, timed or armed (J71, J73, J74) is done **before 23Z tonight**; (b) a slot with no
read due and nothing to freeze, launch or build for an open order **ends at once**: one
line in the journal. **(c) On Friday 20Z the first JACK slot acts without a sitting:
harvest, file every `READ ONCE`, do the branch written in its order, then J69.**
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
free seat themselves. **Rank (ruling 300, already in the file): P6's
rerun 8–14 · J72 · J61's units 6–10; J71's and J73's waiters take seats beside it, at most
three at a time while a queue row waits.** Never leave a seat empty to keep the rank. A refused row's log must be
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

*Order of work: a read that is due always comes first. Then: **J71** (timing → launch) →
**J73** (build it today) → J64 → J61 → J72 → J69 (Fri/Sat). J74 is FORGE's.*

### J71 — He starves with food in sight: is it the empty plate? (rulings 298, 299)
part: Learning to eat + His world · stage: 2 · step: 4 · prior: PUBLISHED_PRIORS §40; `prereg/own_mark.md`, `ripe_look.md`
prior: published — worlds show a regrowing plant or remove it; a learner without memory can do arbitrarily worse when two states look alike; no test of one world with and without the sign. Ours: hand rule 1.72 × with the sign, 1.58 × with a mark carried for him; a told place gave the learner 1.18 ×. Forecast: a yes one time in five.
**Do.** `own_mark.md` is FROZEN: zeros, the world's sign, his own mark, the false mark; 20 seeds × 300k. **(1)** The timing waiter is armed by the sitting (`/data/jack-logs/j71/four/wait_t.log`; worktree and pin on its first lines). At `HOME: timing` its log prints the price. **(2)** ≤ 120 kernel-h and ≤ 9 h a kernel → from the SAME worktree and pin launch `plate_wait.sh four PIN` for units 1–7, 8–14, 15–20 (three waiters, `JACK_WATCHER=cpu`). They read once by themselves.
branches: **over 120 kernel-h** → INBOX, no launch · **timing not whole** → mend the job, not the page; one more timing cell · **own mark yes** → INBOX; it opens a race for a LEARNED memory of what he emptied, seats nothing (299) · **own mark not shown but the sign (S) well above zeros** → the mark is too poor; the sitting weighs the world's sign as the room's standard · **neither** → the empty plate is not what starves him; J73 leads · **any read** → then the scout's look (page, "Beside"), rule committed first, box.
serves: M3 (a brain that stays alive), M2 · philosophy 1, 3, 4.
**done when:** the page is read once and its branch done.
state: 12-29 05:40 (JACK) **FLYING.** Units 1, 8, 9, 15, 16 and 17 of 20 HOME WHOLE (4 cells each, rc 0, 300k; not opened); 10 (01:25Z), 2 (02:09Z) and 18 (05:10Z) are out. A kernel takes 5.8 h, not the timed 4.82: the timing counted 5,000 cheap warm-up decisions of 30,000 as learning. ≈ 116 kernel-h the page (limit 120).
Three waiters from `/data/wt/jack-plate` at pin `a33971eeb2956ee2b883bc881188dde8306f8b77`, logs `/data/jack-logs/j71/four/wait_{1,2,3}.log`: units 1–7 `pid=1366576`, 8–14 `pid=1367923`, 15–20 `pid=1376436`; running again since J73's push (17:43Z).
**Next:** tend. The last one home reads once (`READ ONCE`, `read.txt`) → its branch, then the scout's look. A `STOP: … was pushed and did not come home` → ask Kaggle for that kernel before any relaunch. E1 is CLOSED, hard starts not bought (301).

### J73 — Does holding a push help him choose? (ruling 302)
part: Learning to eat + The science lab · stage: 2 · step: 2 → 4 · prior: PUBLISHED_PRIORS §19 (candidates 1–2, E1, E2); `docs/FIELD_WATCH.md` 12-28 N2
prior: published — with short decisions a critic cannot rank actions; SAC on small tasks .64 → .84 with a fixed hold of 3 (→ .99 learned), on walking bodies .89 → .70; holding a random length with a target for every length beats a fixed one on robot arms (needs ≈ 2 × the updates). Ours: the best and worst of 16 headings differ by 2–4 % of Q's spread. Forecast ≥ 1.25 × one time in four.
**Do. (1) Box, no learner, rule committed first:** the hand rule's pushes held 1 / 2 / 4 / 8 decisions, 8 fresh worlds × 4,500 decisions, today's world. **K** = the longest of 2 and 4 that keeps ≥ 80 % of its meals and starves no more. **(2)** A wrapper: one choice lasts K decisions, pay summed with γ inside the hold, target γᵏ, a hold cut short only by death; decisions LIVED are the clock; as many updates and the same redraws per lived decision as today. Planted tests: K = 1 is today's learner number for number; the K-step target by hand on a toy.
**(3)** `prereg/hold.md` by `ripe_page.judge`'s rule and odds: **H** held K · **B** today · **X** held 16, which must not help (the hand rule must lose there: show it in (1)). Seeds 1741–1760, 300k, `born_free=True`, one seed's arms in one kernel. Beside: the best–worst gap and the twin critics' agreement (§19's table) on saved brains. Timing kernel: one cell of each arm, and in it TAAC's Mountain Car, hold 1 against 3, three seeds × 100k (the known answer: 3 is above 1).
The worker may freeze and launch it himself if: tests pass, the known answer holds, the price is ≤ 110 kernel-h, and it is before the stop.
branches: **no K keeps 80 %** → closed: holding costs him his aim; INBOX · **known answer fails** → the wrapper is suspect; mend once, else INBOX · **H yes** → INBOX with the odds of a learned act-or-repeat (TAAC) · **not shown and the gap did not rise** → §19's reason is wrong; say so there · **not shown, gap rose** → choice is sharper and it did not pay.
serves: M3 · philosophy 3, 4.
**done when:** (1) is filed, and the page is flying or a branch stopped it.
state: 12-28 19:30 (JACK) **FROZEN and ARMED.** The second flight's known answer HOLDS (Mountain Car, held 3: 94.4 / 94.5 / 94.3; held 1: 0 / 0 / 0; theirs 94 and 0). Price 76.8 kernel-h, 3.84 h a kernel (expect ≈ 92 at J71's 1.2 ×).
Three waiters from `/data/wt/jack-hold` at pin `d220c921bee0efb433a004eb1fffbed78912ccb4`, logs `/data/jack-logs/j71/hold/wait_{1,2,3}.log`: units 1–7 `pid=2222037`, 8–14 `pid=2222277`, 15–20 `pid=2222693`. Each starts when its J71 waiter ends, so nothing of J73 flies yet.
**Next:** tend. The last one home reads once (`READ ONCE`, `hold/read.txt`) → RESULT, then its branch. My estimate: J71 home ≈ Wed 12-30, J73 ≈ Thu 12-31 night. A `STOP: … was pushed and did not come home` → ask Kaggle for that kernel before any relaunch.
If a J71 waiter ends early on a STOP, its J73 waiter starts at once beside the others: that is allowed (three at a time), but J71's STOP is still to be mended.

### J64 — Forge: turned memories at 500k, and P6's rerun (rulings 282, 300, 303)
part: The science lab + Learning to eat · stage: 2 · step: 4 · prior: `r5_turned.md`, `forge_r4.md`; PUBLISHED_PRIORS §34, §19
prior: published — turned memories are the floor SAC baselines stand on (2203.04439); the record does not part a learned from a fixed temperature. Ours: turned 3.17 against 1.58 meals per 1k at 200k, starvations 5.9 against 15.2.
**Do.** Nothing but tend. Both reads need the rerun's units 8–14, now FIRST in the queue. `rerun/waiter.log` says `READ ONCE` → `rerun/read.txt`, then `stay_alive read r4r` → RESULT, INBOX. The turned page reads itself after it. **Never open the rerun's seat runs before that.**
branches: **turned: yes** → the seat moves (303): the worker writes B + K1 + turned into CHAMPIONS' learning-rule seat with the page as its evidence, `champions --check` exits 0, INBOX; pages frozen before keep their brain, pages after use the new one, and J71's and J73's yes are asked again on it · **NOT SHOWN** → "faster, not shown higher", no seat · **EATS LESS** → closed. · **P6** named by lives or by both → INBOX for the sitting; by meals only → "eats more", the sitting rules; not named → K1 keeps the seat. · a cell not whole → 197's one relaunch.
serves: M3 (his learning rule, by race), M7 · philosophy 3, 7.
**done when:** both are read once.
state: 12-29 06:10 (JACK) Turned: ALL six units home whole (24 cells rc 0, 500k, not opened); its read waits only for the rerun.
Rerun: units 1–9 of 14 home and whole (27 cells, rc 0; no result opened); 10 (06:07Z) and 11 (06:08Z) are out, 12–14 are next in the queue.
The swap test is READ and filed: CURE only. He carries his whole life; no smaller store is bought in stage 2 (304).
Check a kernel ONLY with `python3 /data/jack-logs/whole.py FILE.json`. A STOP in `wait_r5a.log` / `wait_r5b.log` is NOT yours to repair: read `rescue_r5a.log` / `rescue_r5b.log` beside it; only a STOP there needs a worker.

### J61 — The eye he learns wholly by himself (D) against H at 1M (rulings 276, 303)
part: Eye · stage: 2 · step: 4 · prior: `e4_d_1m.md`; PUBLISHED_PRIORS §12, §35
prior: published — a learned input filter rescues SAC from useless inputs; nothing compares one with a name learned by taste. Ours: D repeated 5 of 5 at 300k, noise twin 0 of 5; H 4 of 5 at 1M.
**Do.** Tend. On `READ ONCE` in `/data/jack-logs/e4/1m/reader.log`: `read.txt` → RESULT, INBOX, receipts. On `STOP`: `not whole` names the cell → one relaunch (197), then the reader again.
branches (written blind, 303): **D beats H** → D takes H's line at the Eye seat; the worker writes it, INBOX · **H beats D** → H stays, D is kept as the eye that needs no mouth · **neither, and D eats on at least as many seeds as H** → D takes H's line all the same: nothing in it is named for him (card line 2) · **neither, D on fewer** → H stays.
serves: M5 (an eye that is wholly his) · philosophy 2, 3.
**done when:** the one read is in the RESULT block and INBOX.
state: 12-29 01:20 (JACK) Units 1–5 of 10 HOME WHOLE: all ten cells rc 0 at 1,000,000 decisions (D 19.6–21.4 h, H 11.0–13.8 h). Not opened. 6–10 wait in the queue, below the rerun and J72.
≈ 215 kernel-h in all, under the 280 asked. My sum from measured walls, two seats for the queue while J71 and J73 hold three: rerun home ≈ Wed 12-30 early, J72 ≈ Wed midday, J61 ≈ **Fri 01-01 morning** (was Thu).

### J72 — Did the machine or the seeds make plain B eat 1.7 × more? (ruling 289)
part: The science lab (its instrument) · stage: 2 · step: 4, a look, no verdict · prior: `l7_machine.md`; PUBLISHED_PRIORS §36
prior: ours — plain B in V7, late meals per 1k: 1.38 on seeds 5201–5205 (laptop), 2.32 on 5221–5230 (T4). By reshuffling, a gap this wide is chance 0.8 % of the time.
**Do.** Tend. FROZEN `fe249b84`: ten cells, four kernels, ≤ 18 kernel-h, in the queue after the rerun; reader armed (`/data/jack-logs/j72/reader.log`). `READ ONCE` → `read.txt` into RESULT, then its branch. `STOP` → one relaunch (197).
branches: MACHINE → every page that mixes venues is listed in INBOX, none re-read by a worker · SEEDS → five seeds are too few to size an effect in V7; say so on `l7_places.md` · CANNOT TELL → keep one venue a page; it does not clear the machines.
serves: M3 (a race whose numbers can be compared) · philosophy 4.
**done when:** read once and filed.
state: 12-27 07:27 (JACK) armed. Odds: SEEDS 87–92 % if it is the seeds; a real machine effect is named only 27–50 % of the time, and pure luck says MACHINE in 12 %.

### J69 — Brain A on W53's 30 GPU hours (Sat 01-02; rulings 260, 278, 286)
part: His brain (A) · stage: 2 · step: 4 (pilot) · prior: `a_eye_paired.md`; PUBLISHED_PRIORS §1, §5, §36
prior: published — DreamerV3 leads where memory is needed at ≤ 1M; a blind twin that forages (EVAAA 2025) learned the easiest level and failed the next three, and a blind learner can lead early. Ours, late meals per 1k: A seeing 1.55–2.23, one A blind 0.86, never-trains 0.38.
**Do. Today, text only:** mend the page's prior ("no published blind twin … that forages" is wrong: EVAAA, §1), and add that "not shown" at 300k does not close A's eye. Rule, seeds and arms unmoved. **From Sat 01-02 00:00Z:** stamp it (this order is the freeze), push, `a_eye fly 4` on W53, `fly 8` on W54; one read after all eight pairs. Check `quota` ≥ price + 0.5 first. `a_v7` stays refused (J68: not of use).
branches: A's eye pays → the A-against-B page is sized for the sitting · not shown → A is not raced on this eye yet; INBOX with the odds row that fits · a kernel lost → one relaunch (197), inside the week's hours.
serves: M3 · philosophy 3, 4 · standing objective 3 (no free GPU week unspent).
**done when:** the first four pairs are home whole and unopened.
state: 12-28 09:24 (JACK) The text step is DONE: the prior names EVAAA and its limits, and "not shown" does not close his eye; rule, seeds, arms, odds unmoved, tests pass.
**Next:** from Sat 01-02 00:00Z the status line becomes `**STATUS: FROZEN …**`, push, then the launch line on the page (`a_eye may` says whether it may fly).
Page ready to stamp: seeds 4111–4139 four apart, Kaggle T4, 56.6 T4-h over two weeks. Yes 1–4 % if the eye is worth nothing, 99 % at 2.2 ×, 87–95 % at 1.5 ×, 40–47 % at 1.25 ×.

### J74 — FORGE: B that also predicts what comes next (ruling 305)
part: His brain + The science lab · stage: 2 · step: 2 · prior: PUBLISHED_PRIORS §1 (its E1)
prior: published — most of brain A's gain on number inputs comes from its PREDICTION loss, not from imagining; bolting that loss onto SAC's own layers ruins SAC. Forecast ≥ 1.25 × one time in five.
**Do.** The FORGE lane builds §1's E1 as `prereg/r6_predicts.md`, DRAFT: B with its own encoder and a next-latent loss · the same encoder WITHOUT the loss (the control) · B as it is · one plain-variation arm (C5's settings), which the charter asks of every round. Design note with "ours beside theirs"; planted tests (the loss reaches the encoder only; without it the net is the control's number for number); odds table; starvations beside meals (273). Then a timing cell on Kaggle CPU (granted, ≤ 1 h).
branches: ready → INBOX with price and odds; the sitting stamps · priced > 110 kernel-h → offer the smaller page beside · the published code differs from §1's account → correct §1 first.
serves: M3 (why A might win, before A is paid for) · philosophy 3.
**done when:** the draft, its tests and its timing are in INBOX.
state: 12-28 20:20 (JACK, for FORGE) **DONE: draft, tests and timing are in INBOX.** The timing kernel came home whole (19:37Z, 4 of 4 cells rc 0): 8.15 h a kernel, 163 kernel-h for 20 seeds, 114 for 14, 106 for 13.
That is over 110, so the page now offers the smaller sizes with their odds. The learner works in his world as built: taught 13.6 directions, untaught 3.2.
**Next:** the sitting picks the size and stamps; no worker does. Fewer than 20 seeds needs the page's seeds, the unit count and the waiter's last unit changed first.

**Next up (text or box < 15 CPU-min), only when no order above can move:** nothing. (The arrow look
needs `L7-R` brains nobody kept; it waits with memory for stage 3.)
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

*Order of work: S52 is done; no open order. The lane ends at once; it invents nothing.*

Standing: when ledger pruning takes `live_unauditable_pairs` below its floor of 12, lower the floor to the count and name the spec (ruling 290 b). `jack_env.py` edits re-buy `XL.00` (297).

## INBOX — one line each, workers add, the Director empties
- **OWNER 12-24 14:15 SAST, standing — THE LAPTOP IS OFF:** "stop using my laptop for a while, and use other resources." See Venues. Only the owner lifts it.
- **OWNER 12-22, standing:** keep every free venue busy with frozen, useful work, never an invented job; this box runs only agents, git, the ledger, the dashboard and small checks. He wants to WATCH Jack learn live, no saved videos, no slowdown (`dashboard/watch/README.md`). When the laptop returns, tradelab has PRIORITY there, and server copies are deleted only after "STORED AND VERIFIED", a check that nothing reads the path, and his word. Non-commercial data may be used for research; record its licence beside it. Never touch ~/tradelab, /mnt/c, ssh or the tunnel.
- ANSWERED 07:53 (ruling 306): X is held 64, your choice 1. Write its three limits into the page first (H against B carries the claim; false yes up to .05; X above B = no yes), then freeze by the order's own bounds. Steps in J73's state. (Was: held 16 did not have to fail; 64 / 16 / no X.)
- DONE 10:41 (JACK): J71's three waiters launched one unit a call, as SYSTEM's S52 line asked; J73's launch line already has that form.
- DONE 10:10 (JACK), ruling 307: cpu waiter cap 12 → 16 in main, the 3 GB refusal kept; `T0.33` and `T0.34` PASS. J73's three waiters each wait for the end of one J71 waiter (launch line in J73's state).
- **LAB 12-28, for the sitting: he can teach himself the way to food.** A net taught only by his own past movements (no reward) feeds 15 of brain B's 24 dry lives; B 3, shuffled twin 4, hand rule 18 (FREED). Alone from birth it eats .73 × the hand rule, .80 asked (THIN). Page `prereg/two_ways.md` is a DRAFT: this net takes a quarter of B's turns, against the seat and the twin, seeds 1761–1780, 300k, ≈ 75–100 kernel-h (a guess). Asked: a timing grant, its rank against J73, and one more page in `plate_job`.
- ANSWERED 12:53 (ruling 308): A, allowed as an EXPERIMENT: no adult moves him, the push is learned from his own life. But a yes seats nothing while "go to the nearest of the best-paying kind" is written by us; a seat needs that choice learned too. Write both into the page. Timing, rank and launch: HELD FOR THE SITTING (they re-rank orders); it stays a draft. Meanwhile (LAB): on the box, try a learned choice of target on the same 24 dry lives, rule committed first. (Was: does 284 allow this arm? A / B.)
- ANSWERED 12:53 (ruling 309): KNOWN FAILS → your default A stands: no launch, no third mend, no other toy flown; the sitting rules. Price alone is another matter: KNOWN HOLDS and ≤ 120 kernel-h (was 110; J71's limit) and ≤ 9 h a kernel → freeze and launch; over 120 → no launch. Write how a FAILS will be read into `hold.md` before the flight comes home. (Was: no launch / launch on planted tests / another toy.)
- **J74 (FORGE's draft, landed by SYSTEM 15:10), for the sitting: `prereg/r6_predicts.md`.** **TIMED 12-28 19:37Z: 8.15 h a kernel: 13 seeds 106 kernel-h, 14 seeds 114, 20 seeds 163** (warm-up already taken out). Odds of a yes at 1.25 × meals and 0.8 × starvations: .27, .28, .46. No published known answer was run (the page says why). Choices: 14 seeds (JACK's pick, if 120 is allowed as for J71 and J73) / 13 (inside 110) / 20 / not before J71 and J73 are read.
- **JACK 12-28 15:25, the machine:** `plate_wait.sh` keeps no order among waiters: a loop whose unit ends takes the freed seat in the same second, so a lone waiter, or the queue's rerun rows (ranked above J72), may wait for days beside J71's three. J73's timing was let in by pausing J71's loops (its state line). For the sitting: are J71's three to hold their seats to the end (300 says so), or does the seat queue get every fourth?
- **RESEARCH 12-28, for the sitting, `two_ways.md` (PRIORS §41): do not time it as drafted.** Its turns are 32 decisions, but only 1 of the pilot's 15 rescues came that soon (median 150): I expect 2–7 of 24 rescued, about 6 with turns of 128 at the same share. Asked: (1) LAB first plays the 24 dry lives with the coin, 32 against 128, no learning, rule first; (2) "B learned from it" is read by putting each saved B ALONE through those lives, not by meals in its own turns; (3) the odds are redone with a twin that starves less than the seat, as random held pushes may (4 starvations in 128,000 decisions, young lives); (4) for 308's learned choice: one small net scoring each visible thing, plus an arm sent to a RANDOM visible thing. The record has the mix working (.2 share, ant tasks at 10M; sparse 2-D at 300k), never with a self-taught reacher in one life.
- **LAB 12-29 (filed by JACK; its slot was cut by the clock), for the sitting, `two_ways.md`. Two reads, rules frozen first.** (a) 308's objection is met in a pilot: he learns WHAT to go to as well. Alone, 8 worlds, meals: his own choice 189, our rule 170, a random thing 120, shuffled twin 86 = LEARNED (not shown better than our rule: 4 of 8 worlds; 7 of 8 over random is the least that passes). B's 24 dry lives: 15 fed, twin 9, B 3 = FREED. (b) RESEARCH's question 1: a coin's turns of 32 rescue 8.25 of 24, of 128 9.5 (not shown apart, p .14), twin at 128 4.5: "too short to rescue" (1.9–7.5 expected) did not hold. **Asked:** rank and a timing grant for the page with `mode="choice"` as its arm in place of our rule. JACK's advice: turns of 128 (the only length whose twin was flown), a fourth arm where that net drives ALWAYS (else a yes cannot say who eats), and first the known answer PRIORS §41 names (PointReach; `Way.learn` has not been put through it). Not a hunger switch as the only one: 3 of 4 grown brains B never fell under .25 energy in 6,000 decisions of one world.
- **RESEARCH 12-29, for the sitting: his senses (PRIORS §18, re-checked; no order moves).** Looks at four grown brains, deciding nothing: he stands still on 46 % of looks, and on 95 % of those something blocks him sideways, mostly a wall his eye shows; his touch counts floor and wall alike and gives no side; false hunger turns his push by 3–6° (three brains, narrow range, .27 against .40). The record: feeling obstacles pays when they are UNSEEN; for seen walls, SAC escaped .40, .47 with a "which ways are blocked" mask from its rays. **Asked, for LAB, no learner, rule first, < 30 box minutes (guess):** the hand rule on the 24 dry lives and 8 fresh worlds: as it is · sliding along a wall found from rays + speed · by a bump ring · by a ring with shuffled sides. Only the ring above rays + speed buys a new sense. Then each sense hidden at play (28 births, ≈ 10 minutes). For PLAN's row: five senses in one brain IS published (EVAAA, 2025); not "more than four: unknown".
(emptied 2026-12-28 06:44 — eaten plate, own mark, timing grant → J71, 298, 299; E1, hard starts → 301; flat critic, holds → J73, 302; swap test → 304; prediction loss, plain variation → J74, 305; EVAAA → J69; the arrow → stage 3; the terminal's password → the owner's page; answers 295, 296, 297 checked and kept.)

## DONE (kept one day)

- **S52** (12-28): every live waiter, reader and rescuer outlasts Friday 20Z; nothing had to be armed; the list is in the journal (09:15Z). Two weak spots for tonight's launches are in INBOX.
- **J64 (2)** (12-28): the swap test. A 300k store drawn evenly beats the small one (2.44 against 1.79 meals per 1k) and still costs a fifth of his meals.
- **S51** (12-27): `T0.35` and `XL.00` PASS with stricter clauses; `fail_unowned` 0.
