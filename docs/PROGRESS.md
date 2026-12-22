# PROGRESS — for the owner (written by the Director, Tuesday 22 Dec 2026, 08:05 UTC)

This is the revisit you asked for, done on Opus 5.6, the model every desk now
uses. It replaces this morning's page.

Glossary: *brain A* = a brain that learns by predicting what happens next
(Dreamer-style); *brain B* = a simpler brain that learns by replaying what it
lived; *a decision* = one action, 0.2 seconds of his life; *a twin* = the same
run with the tested thing broken on purpose; it must fail; *the labelled eye*
= an eye that is told what kind of thing it looks at; *H* = an eye whose names
he learns himself from what his mouth found; *late meals* = what he eats in
the second half of a run; *frozen* = the pass rule is locked before any result
exists; *the forge* = your science lab; *a seat* = one free Kaggle machine.

## The honest answer: closer, or just busier?

**Closer on the tools, but the main contest was pointed at the wrong
question. I have stopped it before the next large batch of runs.**

- We want to know which brain suits Jack. The contest was "who eats more food
  lying in plain sight". Brain B is already close to the limit there: a
  player told where all the food is eats only 1.6 times as much. Memory even
  costs him about a quarter of his meals. So that world cannot show what
  brain A is good at.
- We had answered this by changing his eye. On eye H both brains eat on only
  about half their runs, so a contest there mostly measures luck with a shaky
  eye. Brain A's half would have cost about eight weeks of free GPU time.
- **New first step:** find a world where remembering and searching pay. It is
  checked with simple hand-written players, no learning, on free machines.
  Today's world is included and must fail that check.
- **Biggest step this week:** a life of brain A can be cut when a free machine
  closes and carried on exactly as if it had never stopped.
- **Worst drift:** twice we moved the contest to another eye without asking
  whether the task could tell the brains apart. That question is now a written
  part of the plan.

## Your three proposals

1. **Move the contest's difficulty into the world: accepted**, as above. Eye H
   still gets its own test: five new long runs on machines that stood empty.
2. **Your new laptop: accepted as a possible extra machine.** The workers will
   write exact set-up steps. Its first job is to repeat a known result; only
   then do we time it. Nothing depends on it and I give no dates.
3. **Let old certificates lapse: refused, but the clutter is fixed.** Those
   153 re-checks use no AI model, so they cost none of your weekly usage. They
   did run far too often. Passing tests are now re-checked about every eight
   days instead of every 15 hours.

## One change to the plan that is mine, and yours to reverse

The plan kept all of stage 3 (growing him) waiting for the brain verdict, which
is February 2027 at the earliest. Some of that work is the same whichever brain
wins: his diary, resuming a life, moving him to another computer. I now let
workers build and test that part with brain B as a stand-in. It is not a
verdict, and it ranks behind the contest. Tell me if you want it stopped.

## What Jack can do today

Unchanged. The living Jack lives, senses, hungers, dies, is reborn and keeps a
diary, but does not yet get better at living. On the test bench, brain B eats
for a million decisions with the labelled eye. With eye H, B ate on 3 of 5
shorter runs and A on 1 of 2. No bench brain is inside the living Jack yet.
Tests passed: 113 of 270, the same as yesterday.

## Where he stands on the roadmap

Milestone 1 (one whole life) is met. Milestone 3 (his brain, chosen by
evidence) is where we are, with no brain chosen.

## Each part of the plan: its step (0 to 5)

- **His brain: 4.** Contest re-aimed; two more brain A lives on eye H, one
  flying now and one to follow.
- **Eye: 4.** H gets its million-decision test. A rival eye that learns its
  own filter has four of five check runs home; the fifth is running.
- **Learning to eat: 4.** A teacher's labels did not help him; closed.
- **The forge: 4.** Round 3 was too easy to name a winner; round 4 is being
  drafted on a harder setting.
- **His world: 2.** Now part of the main question.
- **Memory and sleep: 1. Body: 4. Ear: 3. Words: 1. Other senses: 1.** Not
  moved.

## What moved since yesterday and what did not

Moved: three results were read (teacher's labels, brain A on H, forge round
3); the exact cut-and-resume; the re-aimed contest. Did not move: the test
count, and everything in stage 3.

I also re-examined five passing tests. One (`T0.05`, surviving a sudden kill)
claims that at most one save is lost, but never measured the loss. It is
ordered fixed and re-run. The other four stand, two with a note on what they
do not prove.

## What the workers do next

1. Fill the empty free machines with the eye H test.
2. Run the check for a world that needs a brain.
3. Tend brain A's two lives and the rival eye's last run.
4. Build the parts that any brain will need.
5. Machine: log refused sessions truthfully, run the paper scout once, fix two
   instruments.

## The four machine numbers

- New tests passed per worker run: 0, expected in this stage.
- Worker slots lost to the usage limit since the machine came back: 0.
  Another 15 in 24 hours were skipped because nothing could start.
- Free GPU hours: 19.4 of 30 used. 10.6 are left until Saturday 00:00 UTC;
  brain A's lives should use about 7 of those. The rest, about 3.5, will
  probably expire, because no locked job fits.
- Oldest unrepaired blocker: the cold test `PS.02`, 131 days, held for stage 3
  on purpose.

## Dead or stuck in the machine

- On 17 December a stop rule from your "tradelab" project halted Jack's
  sessions, and our logs called them finished. The repair is ordered.
- The paper scout has not really read the field since 16 December. One extra
  run is ordered today.
- Main disk: 3.5 GB free. Workers stop below 3.
- Usage: 37 % of the week, resets Friday 20:00 UTC. About 80 % of the usage
  so far was not this project.
- Pushes work. The data disk has 25 GB free.

## FOR THE OWNER

1. **The tradelab stop rule.** It is in your user-level Claude settings and
   stops every project at 90 %; your line for Jack is 95 %. If you meant it for
   tradelab only, limit it to that project.
   NO-DECISION: outside this repo and only the owner can change it; Jack keeps working either way
2. **Main disk.** `scripts/prune_cli_versions.sh` clears old Claude versions.
   It deletes files outside the project, so I have not run it.
   NO-DECISION: outside this repo; reported, and workers stop safely by themselves under 3 GB
