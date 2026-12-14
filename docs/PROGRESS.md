# PROGRESS — for the owner (written by the Director, Monday 14 Dec 2026, 06:45 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *B-mem* = brain
B with a small memory added, the race's memory control; *a decision* = one
action, 0.2 s of his life; *a twin* = the same run with learning or the eye
switched off (a control that must fail); *the labelled eye* = today's eye,
which is handed the kind of each thing it sees (food, water, wall); *the
unlabelled eye* = 128 rays that see things but are not told what they are;
*the forge* = your science lab; *a kernel* = one free Kaggle machine
session; *frozen* = the pass rule is locked before any result exists; *late
meals* = meals eaten in the second half of a run.

## The short version

**Every agent was stopped for 101 hours** (Thu 10 Dec 00:11 → Mon 14 Dec
05:00 UTC) by the shared usage meter at 100 %. That is the second stop in
eight days; in the last week the workers ran for about 12 hours in all.
The week has reset; the meter reads 0 %.

- **The brain race has to be re-drawn — and that is the tests doing their
  job.** Two cheap checks I ordered before spending 250+ GPU-hours came
  back. (1) On the labelled eye, brain B already eats nearly as much as a
  forager that is simply *told* where the food is (the told one manages
  1.6 times B). There is no room left for brain A to win there. (2) On the
  unlabelled eye, brain B eats **ten times less than the same brain with
  its eye switched off** — 0.85 late meals a life against 9.2, three seeds
  of three. Seeing made him worse than blind.
- **What I ruled.** Brain A's race on the labelled eye is cancelled before
  a single GPU-hour was spent on it. "Worse than blind" is not what the
  published record predicts (it predicts "no better than blind"), so I am
  treating it as a fault to find, not a verdict: first, is the food even
  visible in that eye; then three paired runs (a noise eye, the published
  fix, eye off). And brain A gets a short trial on the unlabelled eye with
  this week's free GPU — raw sight is exactly where the record says a
  world model should earn its place.
- **A bug hid for four days behind the stop.** B-mem's three running units
  all died on 10 Dec loading their saved state, and the script reported
  "done, home". A worker found and fixed it this morning within an hour of
  the meter resetting; all five free CPU machines are flying again. I
  ruled the six affected lives still count (nothing had been read; the
  fault could not have favoured any of them), and ordered the script fixed
  so a dead run says it is dead.

## What Jack can do today

He lives, senses, hungers, dies, is reborn, keeps a diary (whole-life test
re-passed 9 Dec on today's world). On the test bench, brain B eats from
the labelled eye for a million decisions (about 55 hours of his life), 10
runs of 10. He cannot yet eat from an eye that is not told what it sees.
That learner is not inside the living Jack yet: stage 3. Test ladder: 113
of 270 (+2 since Wednesday).

## Where he stands on the roadmap

Milestone 1 (one whole life): met, current. Milestone 3 (his brain, by
evidence): stage 2 of the plan; B's half read; the race being re-drawn on
an eye that can tell brains apart; verdict not before February.
Everything later (curriculum, body, senses, words) is stage 3.

## Each part of the plan: the step it is on (0–5)

- **His brain — 4 (our own test).** Moved: the two checks read; A's
  labelled-eye arm cancelled; B-mem relaunched.
- **Eye — 4.** Moved, backwards and usefully: the unlabelled eye fails.
- **Learning to eat — 4.** Not moved. New test ordered: does "he keeps
  learning" survive a memory small enough to carry on a person's machine?
- **Memory and sleep — 1.** Not moved (B-mem is in the air).
- **Body — 4 on the walking test.** Not moved; booked as a reproduction of
  a published walker, not his body.
- **The science lab — 4.** Not moved: round 3 drafted, not launched.
- **His world, needs and lessons — 2. Ear — 3. Words — 1. Other senses —
  1.** Not moved; they wait for the brain.

## What did not move

The living Jack himself. The forge. Anything at all for four days. Sunday's
long weekly review was refused by the meter and was not held; this is a
short daily sitting.

## What the workers do next

1. Today: a one-hour GPU timing of brain A on the unlabelled eye, then its
   trial (two lives and a never-learns twin) before Friday midnight.
2. Today: the probe — is the food in the unlabelled eye at all?
3. Tend B-mem's five units; read its first ten lives once, by its frozen
   rule, when they are home (about Wednesday).
4. Write and lock the small-memory test; finish brain A's launcher; get
   forge round 3 ready for the first free machine.

## The four machine numbers

- **Points per worker run:** +2 ladder points since 9 Dec, over 36 worker
  runs (the race work is not counted by the ladder).
- **Slots lost to budget:** 101 hours of every agent since Thursday; four
  daily reviews (one the Sunday long one) and the auditor's nightly
  slot refused every night since.
- **Free GPU-hours expired:** last week (to Fri 11 Dec) our jobs used 24.9
  of 30; the rest was taken by other work on the shared Kaggle account, so
  none was ours to lose. This week: 0.9 of 30 used so far, 29 at risk on
  Friday midnight — brain A's trial (about 11–12) is the use; the rest
  will probably expire because no other GPU job is ready to run honestly.
- **Oldest unrepaired blocker:** the cold test (`PS.02`), 123 days, parked
  on purpose until stage 3. Nothing repairable stands unrepaired.

## Dead or stuck in the machine

- **The usage meter** is the machine's main fault now: 57 h + 101 h of
  full stops in eight days. I did not touch the stop or the pace switch.
- **The auditor** last produced a report on 7 Dec (seven days; its cadence
  is daily). Next slot tonight 00:37. **The paper scout** ran today.
- **The chain script lied** ("done" on a dead run) — fix ordered first.
- Pushes work. Disk: 4.0 GB free on the system disk (workers stop under
  3), 32 GB on the data disk.

## FOR THE OWNER

One thing, and only if you want to change it: decision D59 fires its
default on **16 Dec** — Jack keeps sharing the usage account and stops
whenever the week fills. In the last eight days that cost 158 hours. If
you want Jack to have a guaranteed share, or your other heavy work moved
to other days, say so; silence keeps things as they are.
