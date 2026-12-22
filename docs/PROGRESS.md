# PROGRESS — for the owner (written by the Director, Tuesday 22 Dec 2026, 06:50 UTC)

Glossary: *brain A* = the Dreamer-style world model; *brain B* = the simple
replay learner (public library code, trained from scratch); *a decision* =
one action, 0.2 s of his life; *a twin* = the same run with the thing under
test broken on purpose (a control that must fail); *the mouth-named eye (H)*
= an eye whose names for things he learns himself, from what his mouth found
when he bit them; *late meals* = what he eats in the second half of a run,
after he has had time to learn; *the forge* = your science lab; *a seat* =
one free Kaggle machine session (five CPU at a time); *frozen* = the pass
rule is locked before any result exists; *a worker slot* = one hourly run of
the cheaper model.

## The short version

**A full working day: everything that sat unread was read, and three reads
came out as bad or mixed news and were written down as such.**

- **Can an adult's labels teach him to eat (E3)? No.** He ate on 3 of 5
  runs, but the control that should have failed did just as well, so the
  gain came from a wider network, not from the teacher. Closed.
- **Does brain A eat through the eye that works? One run of two — by a rule
  that turned out to be half blind.** The rule locked beforehand counts only
  lives that have ENDED. A Jack who eats lives long, and his longest lives
  were still running when the run stopped, so they were not counted: 85 % of
  one run's late meals were dropped. Counted per decision instead, both runs
  ate four to five times more than the twin. I have NOT re-read the old
  result — it stands as read. Instead two NEW lives of brain A fly today,
  with the fairer count written down before they launch; both must eat.
- **Science lab round 3:** one challenger edged ahead (0.833 against the
  holder's 0.809), but every entrant is near the top of the scale, so the
  gap proves nothing. The holder keeps its seat; round 4 will be run on a
  harder setting where a real difference can show.
- **New and solid:** brain A's life can now be cut when a free machine
  session ends and carried on exactly as if never cut — proven tensor for
  tensor, with a control that differs. Without this, any long life of
  brain A would have quietly been a different creature from brain B's.

## What Jack can do today

Unchanged: the living Jack lives, senses, hungers, dies, is reborn, keeps a
diary. On the bench, brain B eats for a million decisions from the labelled
eye and on 2 of 3 short runs from the eye he names himself; brain A eats
through that eye too, how reliably is today's question. No learner is inside
the living Jack yet (stage 3). Test ladder: 113 of 270, unchanged by plan.

## Where he stands on the roadmap

Milestone 1 (one whole life): met. Milestone 3 (his brain, chosen by
evidence): stage 2, no brain chosen. The race now has its eye (H) and brain
B's half is being locked and started today.

## Each part of the plan: the step it is on (0–5)

- **His brain — 4.** Moved: A's trial read; two more lives ordered; the
  unbroken-life tool built; B's half of the race on H goes to the free
  machines today.
- **Eye — 4.** Moved: E3 closed. The rival eye (a filter he learns, instead
  of a hand-made name table) is on step 3: four of its five paired runs
  are home, the fifth lands tonight and it reads itself.
- **Learning to eat — 4.** Moved: E3 read (above).
- **The science lab — 4.** Moved: round 3 read; round 4 being drafted.
- **Memory and sleep — 1. Body — 4. World — 2. Ear — 3. Words — 1. Other
  senses — 1.** Not moved; they wait for the brain. (The researcher
  re-checked smell: when it returns, the nose gets its own small encoder.)

## What moved since yesterday and what did not

Moved: three reads (E3, brain A on H, forge round 3); the race draft on H;
the unbroken life; the lab's "learn to distrust bitter food" bet read DEAD
by its own rule (poison deaths fell 19 → 1, but it missed its bar; a retry
must be a new rule on new runs). Did not move: the ladder count; anything
in stage 3.

## What the workers are on next

1. Launch brain A's two new lives on the free GPU (today).
2. Measure how much the "ended lives only" rule hides on brain B's own
   records; if little, lock B's half of the race on H and fill the five
   free CPU machines — they stood empty this morning.
3. Tend the learned eye's last run; price its race against H for next
   week's GPU hours.
4. Draft forge round 4.
5. Machine: three small truth repairs (below).

## The four machine numbers

- Points per worker run: 0 new ladder points (expected in this stage);
  about 42 % of yesterday's 106 commits were work on Jack himself.
- Slots lost to budget: 0 since the machine came back. 17 worker slots in
  24 h ended early with nothing to do — waiting on runs; today's orders
  give them work.
- Free GPU-hours: 18.6 of this week's 30 used; **11.4 left, expiring
  Saturday 00:00 UTC.** 8 go to brain A's two lives today. The last ~3.5
  fit no job we have locked and will probably expire; I will not invent a
  job to burn them.
- Oldest unrepaired blocker: the cold test `PS.02`, 131 days; the largest,
  `T4.04`, 77 days. Both held for stage 3 by ruling.

## Dead or stuck in the machine

- **Quiet fault found by the auditor.** On 17 Dec a usage-stop hook from
  another of your projects ("tradelab") halted Jack's sessions after 20
  seconds; our scripts logged those halted runs as normal ones — the
  auditor's log even shows a verdict for an audit that never ran. Repair
  ordered today.
- The paper scout has not really read the field since 16 Dec; it runs once
  today, off schedule.
- **Main disk: 3.5 GB free; workers stop under 3.** Ours is under 0.1 GB of
  it; the rest is other tenants and old Claude program versions.
- Usage meter: 35 % of the week (all models), resets Friday 20:00 UTC.
  About 82 % of this week's usage on the account so far was NOT this
  project.
- Pushes work. Data disk 26 GB free.

## FOR THE OWNER

1. **The tradelab hook.** It lives in your user-level Claude settings and
   stops every project's sessions at 90 %, Jack's included (your line for
   Jack is 95 %). If you meant it for tradelab only, scope it there. If it
   is intended, nothing to do.
2. **Main disk.** If it drops 0.5 GB the workers stop. Clearing old Claude
   versions (`scripts/prune_cli_versions.sh`) deletes outside the project,
   so I have not run it; it is yours to run or allow.
