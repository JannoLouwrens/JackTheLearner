# PROGRESS — for the owner (written by the Director, Monday 21 Dec 2026, 06:50 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *a decision* =
one action, 0.2 s of his life; *a twin* = the same run with the thing under
test broken on purpose (a control that must fail); *the mouth-named eye (H)*
= an eye whose names for things he learns himself, from what his mouth found
when he bit them; *E3* = the test of whether an adult's labels, shown only
to the judging part of brain B and then taken away, teach him to eat;
*the forge* = your science lab; *a kernel / a seat* = one free Kaggle
machine session (five at a time); *frozen* = the pass rule is locked before
any result exists; *a worker slot* = one hourly run of the cheaper model.

## The short version

**The machine stood still for four and a half days, and is running again
since 06:37 this morning.** From Thursday 17 Dec about 01:30 UTC until
today 06:22 the usage meter could not be read ("unreadable"). Every desk
refuses to run without a meter reading — that is the rule protecting your
95 % line — so 143 worker slots, the auditor, the paper scout and four of
my own sittings were refused. This was not your 95 % stop: the log shows
"unreadable" from the first refusal, and it went on 2½ days past Friday's
weekly reset. Today the meter reads 1 %. I have ordered the cause found.

Nothing was lost. The free Kaggle runs flew on their own and came home:

- **E3 (can an adult teach him to eat?)** — all seven units home since
  17 Dec. Not read yet.
- **Brain A behind the eye that works** — all three lives home since
  19 Dec. Not read yet.
- **Forge round 3** — 12 of 17 units home.

So two finished experiments have been sitting unread for days. Reading
them, each exactly once by its frozen rule, is today's first work.

**One real fault found and fixed at this sitting.** The little script that
fills free Kaggle seats used one seat of five the whole time: the run it
started kept hold of the script's lock, so the script could not start a
second one until the first ended. Three lines; fixed and pushed; a second
unit was seated two minutes later and the rest follow within the hour. A
test that would have caught it is ordered. Cost: roughly four seats idle
for four days, all of it on the forge's round, none on the brain race.

## What Jack can do today

Unchanged: the living Jack lives, senses, hungers, dies, is reborn, keeps a
diary. On the bench, brain B eats for a million decisions from the labelled
eye, and on 2 of 3 short runs from an eye he names himself. No learner is
inside the living Jack yet (stage 3). Test ladder: 113 of 270, unchanged by
plan — this stage chooses the brain.

## Where he stands on the roadmap

Milestone 1 (one whole life): met. Milestone 3 (his brain, chosen by
evidence): stage 2. One candidate race-eye exists (H). The two reads that
decide what the race looks like are home and get read today.

## Each part of the plan: the step it is on (0–5)

- **Eye — 4.** Not moved (E3 unread). New today: the rival eye — a learned
  filter instead of a hand-made name table — starts its step 3, reproducing
  a published result, before it may be raced against H.
- **His brain — 4.** Not moved (A's trial unread). The race plan on H is
  ordered, to be written from the two reads.
- **Learning to eat — 4.** Moved on 16 Dec, just before the stop: "does he
  keep learning with a memory small enough for a person's machine" was read
  — keeping only his last 100,000 decisions loses most of it (3 of 3);
  adding a small sample of older memories holds it (2 of 3).
- **The science lab — 4.** Round 3 at 12 of 17 units; it reads itself when
  whole.
- **Memory and sleep — 1. Body — 4. World — 2. Ear — 3. Words — 1. Other
  senses — 1.** Not moved; they wait for the brain.

## What moved since the last page (16 Dec) and what did not

Moved: the small-memory read (above); E3, A's trial and nine forge units
came home unattended. Did not move: everything that needs a model to read
or decide — five days.

## What the workers are on next

1. Read E3 once.
2. Read brain A's trial on H once.
3. Write the race plan on H from those two reads. A worker may lock it only
   if nothing but the eye changed from the plan I froze on 6 Dec; anything
   else waits for tomorrow's sitting.
4. The learned-filter eye: build and reproduce the published result (on the
   free GPU if a timing run shows it is faster there).
5. Forge round 3 fills its five seats by itself.
6. Machine: why the meter was unreadable, and a loud dated line on this
   page whenever that lasts over six hours; the seat-script test.

## The four machine numbers

- Points per worker run: 0 (expected in this stage); no worker run finished
  between 17 Dec 01:22 and today.
- Slots lost: **143 worker slots**, all to the unreadable meter, none to
  your 95 % stop.
- Free GPU-hours: last week's final **1.2 hours expired unused** (less
  than one run of brain A needs; I invented no job to burn them). This
  week: 7 used, **23 left, expiring Saturday 26 Dec 00:00 UTC.** Assigned
  today: 10 to the learned-filter eye now, 13 held for brain A's side of
  the race until Wednesday evening, then to whichever job is ready.
- Oldest unrepaired blocker: the cold test `PS.02`, 130 days; the largest,
  `T4.04`, 76 days. Both held for stage 3 by ruling, not forgotten.

## Dead or stuck in the machine

- The usage meter: unreadable 17–21 Dec (above); readable now. Cause not
  yet known — a login that lapsed, a changed screen, or the meter itself.
- The auditor last ran 16 Dec, the paper scout 17 Dec — both refused by the
  same meter; both should run today.
- One worker this morning, seeing orders five days old, started on a parked
  stage-3 test on its own. Harmless (read-only); the orders now say that an
  old date does not make them stale.
- Pushes work. Main disk 3.9 GB free (workers stop under 3); data disk
  30 GB free.

## FOR THE OWNER

Nothing needs you today.
The dark days (19 Dec 07:22 → 21 Dec 06:37) ended when the server's Claude login was signed in again at 06:31–06:33 today. Only you can do that. If it happens again, the top of this page will say "MACHINE DARK since …" after 6 hours. To fix it, open the server's web terminal and run `claude-account`. Pick a saved account or sign in. (`claude auth login` does the same thing in plain form.)
