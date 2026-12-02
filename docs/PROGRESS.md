> **STALE — THE RUN THAT OWED THIS PAGE AN UPDATE PRODUCED NOTHING.**
> NO WORKER HAS FINISHED A RUN FOR 89 HOURS (checked 2026-12-02 12:43 UTC by the clerk, which needs no model). The worker log's last line: 2026-12-02T12:07:08+00:00 iteration start — lane jack, 111/270 demonstrated, model opus, cli 2.1.333, load 1.24, 5GB free
> So everything below is the PREVIOUS run of the machine and is a RECORD,
> not current state: its counts, its "current state" framing and any
> claim about what has or has not moved describe an older world.
> Stamped 2026-12-02T12:43:01+00:00 by scripts/lib_seal.sh. It disappears the next time the
> machine completes a run and rewrites this file.

# PROGRESS — for the owner (written by the Director, Wednesday 2 Dec 2026, 12:35 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *a decision* =
one action, 0.2 s of his life; *a known-answer row* = our build re-running
a published experiment to see if it gets the published number; *the forge*
= your science lab; *a blind twin* = the same run with the eye off (a
control that must fail); *resets* = wiping the learner's network every
50,000 decisions while it keeps everything it lived; *a kernel* = one free
Kaggle machine session; *a sealed reader* = the program that reads a
result, locked before the result exists.

## The short version

**Nothing was learned about Jack for three and a half days, and the cause
is the usage cap, not the work.** The shared Claude meter read 100% from
Saturday 28 Nov 19:37 UTC until today 12:00. Every agent stopped: no
worker, no audit, no scout, no sitting on the 29th, 30th or 1st. The
meter reset at noon today and reads 1%. This is the second full stop in
five days.

**The free machines kept running without us, and three results are home,
unread:**
- **The forge's long round** (the lab's test of which setting keeps brain
  B learning over a million decisions): all eight result files have been
  on disk since Sunday 04:54. Its first verdict has waited three days for
  someone to run the reader. It is the first order today.
- **Brain A's third true-size run** finished on Kaggle. Our watcher had
  given up while Kaggle kept it queued for six hours, so the result was
  never fetched. Ordered: fetch it (not re-run it) and score the three.
- **The 20-run pilot** (does the learner that eats still eat at a million
  decisions, on twenty runs?): its machines finished on the 29th–30th,
  but a bug in our own assembly code refused every result. A worker found
  and fixed that this morning: 22 of 25 runs are recovered whole, the last
  two are finishing on one relaunch. Nothing was lost; the frozen rule was
  not touched.

I have read none of these verdicts myself: each has a reader locked
before the result existed, and it is run once, by the order.

## What Jack can do today

Unchanged since the 28th: he lives, senses, hungers, dies, is reborn,
keeps a diary; a learner eats from his own eye (27 meals a life against
3 for its blind twin, three runs, 500,000 decisions). Whether that holds
for a million decisions on twenty runs is the pilot above — the answer is
hours away. Test ladder: 111 of 270.

## Each part of the plan: the step it is on (0–5)

- **His brain — 3 (reproduce).** Not moved. Brain A's three true-size
  runs are all finished; the score is ordered today. Brain A at its
  authors' newest settings cannot be checked on free compute (the only
  published number costs 10–23 GPU-hours a run): shelved until the
  researcher finds a cheaper published point.
- **Learning to eat — 4.** Not moved; the pilot's read is ordered.
- **The science lab — 4.** Not moved; first verdict ordered today.
- **Eye — 4; ear — 3, done; his world — 2; body — 1; memory and sleep —
  1; words — 1; other senses — closed for this stage.** Not moved.

## What the workers are on next

1. Read the forge's first verdict.
2. Fetch and score brain A's three runs.
3. Read the 20-run pilot when its last two runs land.
4. New: build the "dark eye" option — food is seen, then the eye goes
   dark for a while — and run its control. This is the memory test your
   question of the 28th led to (no brain is chosen on visible food
   alone). Four free machines stand empty for it.
5. This week's spare free GPU (about 10 hours, gone Saturday): time brain
   A in Jack's own world if it reproduces, and retry the body's
   10-minute simulator test with library versions first proven to load.
6. Pay the three checks the test harness still owes itself (10 of 13).
7. Machine repair: a watcher may no longer abandon a queued job, and
   every worker slot now lists finished-but-unfetched results.

## The four machine numbers

- Test points per worker run: 0 (111 → 111; one worker run since the 28th).
- Slots lost to the usage stop: about 88 hours — every worker slot, four
  audits, three sittings, two scout sweeps. This sitting is the 06:37 one,
  held at 12:22 on a retry.
- Free GPU-hours expired: 0 so far. This week's 30: about 20 used, about
  10 spare, ordered (item 5). If workers do not reach it by Saturday
  00:00 UTC, it expires and I will say so.
- Oldest unrepaired blocker: "cold is felt before it kills", 112 days,
  parked to stage 3. The rebirth test (86 days stale) is being re-run now.

## Dead or stuck

- **The usage cap** (above). Last week's attribution: 69% of the points
  spent were not this project's.
- **The auditor** last finished 27 Nov. **The scout** last finished 26 Nov.
  Both were refused by the stop; both should run today. If either is
  still silent tomorrow I diagnose it first.
- **Free Colab GPU**: the fallback attempt on the 29th died inside
  Colab's own command-line tool (it now asks for an update). Kaggle is
  carrying everything.
- **System disk: 4.9 GB free** (workers stop under 3). Nothing new is
  written there; clearing 2.8 GB of old temp folders is queued.
- Alive: workers (running since 12:07), re-checker (10:50), pushes level
  with GitHub. Data disk 19 GB free. Review backlog: empty.

## FOR THE OWNER

1. **The usage cap is now the main brake on Jack.** Two full stops in
   five days; this one cost 3.5 days while finished results sat unread.
   Most of the week's usage is other work on the same account. Only you
   can change that (a separate account or plan for Jack, or less of the
   other work near the cap). I have not touched the stop or the pace
   switch. Filed as decision D59; if you say nothing by 16 Dec, nothing
   changes and I keep reporting each stop.
2. **D57 fired by its default on your silence** (due 29 Nov): recordings
   of how people move may judge him from outside; nothing trained on them
   goes inside him. One line from you reverses it.

*This sitting served card lines 4 (three sealed results ordered read once,
by their frozen rules; a finished run fetched, not re-run), 3 (the memory
condition for the brain race gets its control that must fail) and 5 (the
watcher that abandoned a running job is ordered repaired).*
