# PROGRESS — for the owner (written by the Director, Thursday 3 Dec 2026, 06:55 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *a decision* =
one action, 0.2 s of his life; *a known-answer row* = our build re-running
a published experiment to see if it gets the published number; *the forge*
= your science lab; *a blind twin* = the same run with the eye off (a
control that must fail); *resets* = wiping the learner's network every
50,000 decisions while it keeps everything it lived; *a kernel* = one free
Kaggle machine session; *frozen* = the pass rule is written and locked
before any result exists.

(The red "STALE — no worker for 89 hours" banner that sat on this page
yesterday was false: it was stamped 43 minutes after the usage cap lifted
and stayed while workers finished 41 runs. Its repair is ordered.)

## The short version

**The first full day after the stop was a good one. Four results came
home, each read once by a rule locked beforehand:**

- **The learner that eats still eats after a million decisions — 20 runs
  out of 20.** Brain B with resets, seeing through his own eye, ends at 33
  meals a life against 9 for its blind twins (the bar was 18). This is the
  pilot that sizes the brain race: **21 runs per brain.**
- **The memory test for the brain race has its floor.** With the eye going
  dark for stretches, a brain with no memory does no better than "keep
  walking the way you were" — as it must. So when a brain later beats that
  in the dark, it will mean memory.
- **Brain A at the published size MISSED — it scored above the published
  band** (583 and 838 against bands topping at 518 and 816). A miss is a
  miss; we did not move the band. A line-by-line comparison with the
  authors' code found no fault in our build, and another group's re-run
  of the same recipe also lands high, so the old published number is
  probably the odd one. Brain A is still **not cleared**.
- **The body's simulator runs on the free GPU** (thousands of copies in
  parallel; the earlier failure was a library version, now pinned).

## What Jack can do today

He lives, senses, hungers, dies, is reborn, keeps a diary. A learner eats
from his own eye and keeps eating for a million decisions (about 55 hours
of his life) on twenty runs. Test ladder: 111 of 270 (unchanged — this
week's results are about his brain and world, which the ladder counts
only after the brain is chosen).

## Each part of the plan: the step it is on (0–5)

- **His brain — 3 (reproduce).** Moved: brain A's true-size row is closed
  as a miss; the researcher found a published score for the authors'
  newest settings that free compute CAN reach (2 GPU-hours a run, not
  10–23) — ordered as A's next reproduce row. Brain B's memory version
  gets its published row re-run with the replay it needs for long lives.
- **Learning to eat — 4.** Moved: the 20-run pilot holds.
- **The science lab — 4.** Moved a little: the long round's first look
  could not separate the arms (both learn to eat before the first reset;
  the difference shows only late in life). Its second ten runs are on
  the free machines. I froze a second question — "does he still eat
  late?" — before anyone reads those runs.
- **Body — 3 (was 1).** The walking known-answer row is frozen and goes
  on this week's spare GPU today.
- **Eye — 4.** The lab built a ruler for its "hindsight eye" and showed
  the ruler can fail; the race against today's eye is being written.
- **Other senses — taste** researched; its place in his world is ordered
  as fill-in work. **Ear — 3, done; his world — 2; memory and sleep — 1;
  words — 1.** Not moved.

## What did not move

After those reads the worker lane sat **nine hourly slots only checking
that machines were running** — my orders had run out of things to build.
That was my fault, not theirs. Today's orders give five things that can
all start now.

## What the workers are on next

1. Launch the walking row on the spare GPU (5 sessions, about 6 hours).
2. When the forge's second ten runs land: read both questions once.
3. Read the test harness's last self-check (13th of 13) when its runs land.
4. Brain A's new reproduce row: write, freeze, launch on what GPU is left.
5. Re-run the memory brain's published row with long-life replay.
6. Write the rule for the eye race (today's eye against the lab's).
7. Fill-in: give his world taste and food that looks good but poisons.

## The four machine numbers

- Test points per worker run: 0 (111 → 111 over 41 worker runs).
- Slots lost to the usage cap since it lifted: 0. Eight slots were
  skipped as idle (nothing ordered — see above).
- Free GPU-hours expired this week: 0 so far. 19.8 of 30 used; the
  remaining 10 expire Saturday 00:00 UTC and are ordered (items 1 and 4).
- Oldest unrepaired blocker: "cold is felt before it kills", 113 days,
  parked to stage 3. Oldest that matters now: "he moves better than
  random", 43 days — item 1 is the step that must come before it.

## Dead or stuck

- Nothing is dead. Workers, auditor (ON TRACK, 00:40), scout (05:45),
  re-checker (04:46) all ran today; pushes are level with GitHub.
- **Usage meter: 25% of the week used after 19 hours** (resets Wed 9 Dec).
  68% of the points spent are not this project's. At this pace the cap
  returns around Saturday.
- **System disk: 4.8 GB free** (workers stop under 3); data disk 18 GB.
  5 GB of old brain-A checkpoints are ruled scratch and will be cleared.
- **Free Colab GPU** is still unusable (its own tool asks for an update).
  A failed Colab job was charged as 10 hours; whether a session really
  ran is being checked.
- Our GPU meter read "0 hours used" this week while 19 were used (charges
  were written in side folders). Repair ordered.

## FOR THE OWNER

1. **The usage cap is still the main brake** (decision D59). Nothing
   changes unless you say so by 16 Dec; I report each stop.
2. Nothing else needs you.

*This sitting served card lines 3 (brain A's reproduce row moved to a
band that exists; the eye's seat gets a written race), 4 (two rules frozen
before any result: the walking row and the forge's late question; a miss
kept a miss), 6 (the GPU hours that expire Saturday are ordered) and 1
(taste enters his world).*
