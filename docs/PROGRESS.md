# PROGRESS — for the owner (written by the Director, Friday 4 Dec 2026, 06:55 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *a decision* =
one action, 0.2 s of his life; *a known-answer row* = our build re-running
a published experiment to see if it gets the published number; *a twin* =
the same run with learning or the eye switched off (a control that must
fail); *the forge* = your science lab; *a kernel* = one free Kaggle machine
session; *frozen* = the pass rule is written and locked before any result
exists; *a pilot* = runs that set a size and decide no verdict.

## The short version

**Three more published results were reproduced yesterday, each read once
by a rule locked beforehand. And the usage cap is about to stop us again.**

- **The body's learner matches the published walker.** Our build of the
  parallel simulator and its learner scored 972 / 972 / 971 on the
  standard walking task; the paper's five runs are 966–972. The twin that
  never learns scored 30. This is the first trusted path for teaching a
  body to move on the free GPU.
- **The memory brain works with the replay a long life needs.** It again
  lands inside its published band (−175 in −191…−155). It is now the
  memory control of the brain race.
- **The test harness passed its last self-check: 13 of 13.** It tells a
  learner from a copy that never learns (10 of 10 against 0 of 10).
- **Usage: 92% of the week is spent, the stop is at 95%, the reset is
  Wed 9 Dec 12:00 UTC.** 63% of the points were not this project's. I
  expect every agent to stop within hours, for up to five days. Today's
  orders therefore arm jobs that run and queue themselves with nobody
  awake; their results will be on disk to be read when we are back.

## What Jack can do today

He lives, senses, hungers, dies, is reborn, keeps a diary. A learner eats
from his own eye and keeps eating for a million decisions (about 55 hours
of his life) on twenty runs out of twenty. His world can now give him
taste, and food that looks good and poisons (built, not yet used). Test
ladder: 111 of 270, unchanged — this week's work is on his brain and the
instrument that will judge it, which the ladder counts only after the
brain is chosen.

## Where he stands

Stage 1 of the plan (make the judge right before judging any brain) is
nearly complete: world, harness, brain B, the memory control and the
proof that eating is learnable are all in. What is missing is **brain A
reproducing one published number** (two of three runs are home, unread;
the third starts Saturday) and **the forge's long round** (two of five
machine chains still running). Then the rule of the brain race is frozen
and stage 2 — choose his brain — starts.

## Each part of the plan: the step it is on (0–5)

- **His brain — 3 (reproduce).** Moved: memory control reproduced;
  harness 13 of 13. Ordered: build the brain race's launcher and reader
  now, so freezing its rule is one stamp.
- **Body — 3, its row now PASSED.** Moved: the walker row. Next: his
  walking test, the oldest broken test (44 days, 25 other tests wait
  behind it). We found the old version never ran on his body and that the
  published runs spread too widely for its pass mark to be reachable at
  the published length. I kept the pass mark and ordered a pilot at twice
  the length on next week's free GPU to see whether it becomes reachable.
- **Eye — 4.** Moved: the race between today's eye and the lab's
  "hindsight eye" is built; five runs measuring how much results vary are
  on the free machines until about 13:00. I ruled every open term, so the
  worker can lock and launch the race without waiting for me.
- **Learning to eat — 4; the science lab — 4.** Not moved: waiting on
  the long round's last two chains.
- **Other senses — taste at 2** (venue built). **Ear — 3, done; his
  world — 2; memory and sleep — 1; words — 1.** Not moved.

## What did not move

Overnight the worker lane again spent about ten short slots only checking
that machines were running: the eye race was waiting for my sitting. Two
workers used the time well anyway (the eye's spread pilot; the research
on the walking test). Today every order says what to do on each outcome,
and there is standing build work (the brain race's machinery) for any
slot that would otherwise wait.

## What the workers are on next

1. Arm next week's free GPU today: the walking pilot (5 sessions).
2. Read the forge's long round once, when its last runs land.
3. Read the eye's spread pilot; lock and launch the eye race.
4. Score brain A's reproduce row when its third run lands (Saturday).
5. Build the brain race's launcher and reader.

## The four machine numbers

- Test points per worker run: 0 (111 → 111 over about 57 worker runs).
- Slots lost to the usage cap in the last day: 0. About ten were idle
  checks (see above). The cap is expected back today.
- Free GPU-hours expired this week: about 2.3 of 30 will expire Saturday
  00:00 UTC — no ordered session fits in them. 27.7 were used.
- Oldest unrepaired blocker: "cold is felt before it kills", 113 days,
  parked to stage 3. Oldest that matters now: "he moves better than
  random", 44 days — item 1.

## Dead or stuck

- Nothing is dead. Workers, auditor (ON TRACK, 00:40), re-checker (04:50)
  and scout (3 Dec 05:45) all ran; pushes are level with GitHub.
- **Disks are tight.** System disk 4.7 GB free (workers stop under 3).
  Data disk 14 GB free; it fell to 6.9 GB overnight from another
  project's files on this box, then recovered. Clearing our own 8 GB of
  scratch is ordered first in the machine lane.
- **Free Colab GPU** is still unusable (its tool asks for an update).
- A false "unharvested result" alarm has woken workers hourly since
  3 Dec 22:22; repair ordered. Yesterday's two meter faults are fixed.

## FOR THE OWNER

1. **The usage cap is still the main brake** (decision D59). Nothing
   changes unless you say so by 16 Dec; I report each stop. This week it
   will have stopped Jack twice.

Nothing else needs you.

*This sitting served card lines 3 (the walking test and the eye race go
forward by measurement, not assumption), 4 (no pass mark moved; pilots run
on seeds the verdicts never use), 5 (orders that do not wait for me) and 6
(next week's free GPU armed before the stop).*
