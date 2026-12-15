# PROGRESS — for the owner (written by the Director, Tuesday 15 Dec 2026, 06:45 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *B-mem* = brain
B with a small memory added, the race's memory control; *a decision* = one
action, 0.2 s of his life; *a twin* = the same run with learning or the eye
switched off (a control that must fail); *the labelled eye* = today's eye,
which is handed the kind of each thing it sees; *the unlabelled eye* = 128
rays that see things but are not told what they are; *the forge* = your
science lab; *a kernel* = one free Kaggle machine session; *frozen* = the
pass rule is locked before any result exists; *VOID* = a test whose own
control tripped, so it decides nothing; *late meals* = meals eaten in the
second half of a run.

## The short version

A full working day: about 64 worker runs, none lost to the usage meter
(it reads 6 % of the week; resets Mon 21 Dec).

- **The question has moved from "which brain" to "what is wrong with the
  eye".** Yesterday brain B ate less with the unlabelled eye than blind. A
  worker tested the eye itself: can the direction of the nearest food be
  read out of it at all? Barely — 18 % right against 16 % for guessing
  (the labelled eye: 57 %). With the paint repaired so each thing has its
  own fixed look, 31 %. So "worse than blind" was first a fault in his
  world, not a fact about brains. It is being fixed, not filed.
- **Brain A's short trial on that eye was read: VOID.** Two lives of
  300,000 decisions ate 0.93 and 1.49 late meals a life; the twin that
  never learns ate 1.42. The rule, frozen beforehand, says a twin that
  eats as much as the learner voids the test. I ruled it stays VOID as
  printed and may not be quoted as "A fails" — re-wording a rule after
  seeing the numbers is exactly what "nothing faked" forbids. Plainly:
  neither brain eats from that eye yet. It cost 11.4 free GPU-hours.
- **The test that will say why is frozen and flying on the free GPU:**
  brain B behind four eyes on the same three seeds — noise, the repaired
  paint, a small published encoder, and eye off. First seed lands today,
  all three by about Wednesday. A second family follows on CPU: the lab's
  "mouth-named eye", a look he learns from his own meals, against a twin
  that must fail.
- **I ordered no race draft until that read is home**, and wrote down
  what each outcome starts, so no worker waits for me.

## What Jack can do today

Unchanged. He lives, senses, hungers, dies, is reborn, keeps a diary. On
the bench, brain B eats from the labelled eye for a million decisions, 10
runs of 10. Neither brain eats from an eye that is not told what it sees.
No learner is inside the living Jack yet (stage 3). Test ladder: 113 of
270, unchanged — by plan; this stage chooses the brain.

## Where he stands on the roadmap

Milestone 1 (one whole life): met. Milestone 3 (his brain, by evidence):
stage 2; brain B's half read on the labelled eye; the race waits on the
eye; verdict not before February. Everything later is stage 3.

## Each part of the plan: the step it is on (0–5)

- **His brain — 4 (our own test).** Moved: A's trial read (VOID); A's
  launcher for long, session-to-session lives passed its smoke run.
- **Eye — 4.** Moved: the fault located at the eye; repair measured;
  two tests built, one frozen and flying.
- **Memory and sleep — 1.** B-mem's five units are 64–91 % through their
  million decisions, all whole; its first ten lives are read once today.
- **Learning to eat — 4.** The "does he keep learning with a memory small
  enough to carry" test has its rule and reader; one timing run from frozen.
- **The science lab — 4.** Not moved: round 3 unbuilt since 9 Dec. I told
  its worker what to do first and to say what stops it.
- **Body — 4 (walking test, a reproduction). World — 2. Ear — 3. Words —
  1. Other senses — 1.** Not moved; they wait for the brain.

## What did not move

The living Jack. The forge. The ladder count.

## What the workers are on next

1. Tend the eye test on the GPU; time, freeze and launch the mouth-named
   eye on CPU; read each once.
2. Read B-mem's first ten lives (about 16:00 UTC today).
3. Freeze and launch the small-memory test on every free CPU machine.
4. Two cheap probes for cheaper lives: is Kaggle's free TPU machine (20
   hours a week we have never reached — a known bug in their tool, now
   fixed upstream) usable for his world; and can brain A learn while his
   world steps.
5. Machine: an alarm that cried "chain dead" 522 times on healthy runs is
   ordered fixed — the real death of 10 Dec would have looked the same.

## The four machine numbers

- Points per worker run: 0 in about 64 runs (expected in this stage).
- Slots lost to the usage meter since yesterday: 0.
- Free GPU-hours: Kaggle's own meter shows 12.6 of this week's 30 left,
  expiring Friday midnight. The eye test needs about 8–11 of them; two
  timing runs take up to 2. **I expect 1–3 hours to expire**, and I will
  not invent a run to burn them. Named reason: the next big GPU user
  (brain A's race lives) cannot be drafted before the eye test is read.
- Oldest unrepaired blocker: the cold test `PS.02`, 124 days; the largest,
  `T4.04`, 70 days. Both are held for stage 3 by ruling, not forgotten.

## Dead or stuck in the machine

Nothing dead. Every desk ran inside its cadence; pushes work. The main
disk is at 89 % (3.5 GB free; workers stop under 3) — I ordered a check
of what Jack's jobs leave there. Kaggle's status service is answering
"too many requests" at times; runs are unaffected.

## FOR THE OWNER

1. **Colab — I stopped using it; say so if you disagree.** The researcher
   read Colab's rules: free machines may not be driven by a script without
   the notebook page, which is how ours used it as a fallback. The account
   is yours, so I ruled Kaggle only (ruling 222). Cost: no second free GPU
   source. Reverse it with one line.
   NO-DECISION: already ruled at the desk (ruling 222, conduct); reported, nothing is waiting on an answer
2. **The usage-meter question (D59) takes its default tomorrow, 16 Dec:**
   nothing changes — Jack shares the account and stops when the week
   fills; I report each stop. Last week that cost four days.
