# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-23, 00:37 UTC.** HEAD `1817421c`, level with origin. Previous audit: 12-22 00:37.

## Verdict: DRIFTING

No recorded PASS is untrue, and I found no loosened threshold. The drift is in
what we say about his brain. Two headline statements, both told to the owner
yesterday, are not supported by the runs behind them (findings 1 and 2). The
next gate up for a ruling would find a room for a different question from the
one the race is for (finding 3).

## Findings, ranked

**1. "A learns through H" is not shown. Brain A eats no more on H than brain B
does with its eye zeroed.** INBOX (ORDERS.md:274) says "A learns through H".
The owner was told (OWNER_UPDATES.md:1079) that A "learned to find food through
the eye he trained himself".

A's only control on H is one never-trains twin (seed 4103, lr 0). That twin
tests whether he learned *something*. It cannot test whether he used the *eye*.
B's claim on the same eye is held to the harder control, its own blind twin.
Here are both in one unit: late meals per 1k decisions, 150k–300k, every life
prorated.

| run on H, 300k | per seed | mean |
|---|---|---|
| A sees (4103 / 4104 / 4105 / 4106) | 0.388 / 0.505 / 0.558 / 0.470 | 0.48 |
| **B blind** (3101 / 3102 / 3103) | 0.689 / 0.349 / 0.447 | **0.50** |
| B sees (3101 / 3102 / 3103) | 1.565 / 0.383 / 1.839 | 1.26 |
| A never trains (4103) | 0.094 | – |

Sources: `a_pilot_h2.md` (Rule and RESULT) and `python -m
experiments.b_late_rate_probe`, re-run today. The blind numbers were already in
`stage2_race_h.md:50`. The A-H2 RESULT prints B's blind row only in the *other*
unit (meals a life), so nobody saw the two side by side.

- **What this does not say.** It does not show A is blind. The seeds, machines
  and learners differ, and A runs four worlds at once where B runs one. It shows
  that the control which could have failed the claim was never run.
- **The frozen read stands.** "A eats on H at 300k (R2)" followed its rule, and
  the rule was committed before the seeds flew. The words "through H" were added
  afterwards.
- **It is wider than H.** A's earlier pilot on `bins16` (`a_pilot_s2.md`) also
  had only an lr-0 twin. `pilot_a.md:74` lists a blind twin that "must not beat
  sighted", but I found no record of it being flown. On the records I searched,
  A has never been compared with a blind A on any eye.
- **Knock-on:** ROADMAP M3's "on H … B 3/5 and A 1/2" sets two different bars
  side by side.

**2. "Memory costs him about a quarter of his meals" is not shown, but
PROGRESS.md still tells the owner so (line 22).** The worker found this
themselves at 19:27Z and said it plainly (ORDERS.md:260). All 15 B-mem cells ran
at discount 0.9, a leftover from Pendulum, while B ran at 0.995. The two brains
valued food about 2 s and about 40 s ahead, so the gap may not be about memory.

I confirmed `gamma=0.9` at `experiments/brain_b_mem.py:67`. The claim still
stands uncorrected in PROGRESS.md:22, PLAN.md:29, ruling 247
(DECISIONS_RESOLVED.md:5582) and J63's own prior line (ORDERS.md:149). Ruling
247's other leg, B at 1/1.62 of a told planner, is untouched, so the ruling can
stand on that. Its text cannot stay as it is.

**3. The V7 venue gate cannot find a world that shows what brain A is for, and
two of its changes make a pass easier.** V7 is a DRAFT awaiting your ruling.
- **It does not test planning.** The planner row, read 00:07Z, came out LITTLE:
  a told planner eats 1.10 × a told nearest-first walker in this room and 1.07 ×
  today's. In the toy with three equal foods, planning beats the best simple
  rule by 1.00–1.01 ×. By the line written first, an A-over-B win here "could
  not be put down to planning".
- **He cannot use the room today.** The memory forager is *told* where it is. On
  Jack's own senses the smoke gave 1.50, against 1.85 with no memory at all and
  4.45 told (two sizing seeds only).
- **It moves the ruler after a miss.** V6s failed on the scrambled control (3 of
  5). V7 reads that control on a sum instead of a vote, and counts all meals
  where V6 counted two foods. V6s's held cells were seen to clear the old
  clauses by the all-meals ruler.

The worker did this honestly: the draft names both changes, uses new seeds,
adds a stricter control, and was left for a sitting as ruling 114 requires. The
reasons given are sound. It must still be ruled as a moved line, not a repair.

**4. Free Kaggle machines stood empty behind our own limit on waiting
scripts.** H-at-1M unit 4 was refused from 09:37 to 13:53Z, and unit 5 from
14:07 to 15:22Z. That is about 10 free machine-hours by the queue's own count
(`seat_queue.log`). Of the 24 refusals in that log, 20 read "6 cpu pollers
waiting (max 6 per kind, ruling 5)". A poller uses almost no CPU: tonight's
billed 11–12 s each per heartbeat. The same limit left the planner job on the
laptop without a waiter (INBOX, SYSTEM line). The six places are still full, and
the E4 cook-off's six units come next.

**5. `/` has 3.5 GB free, 0.5 GB above the floor where workers stop** (3.7
yesterday). `/data` has 23 GB free (26 yesterday). Reported before; the margin
is shrinking.

## Is every PASS true?

- `run verify` exits 0. 113 PASSes were re-judged and 111 controls probed: 0 no
  longer re-derive, 0 ignore their control, 0 have a control that never ran.
- Two days of diffs over the registries and tests contain one changed gate:
  `T0.05`, and it got **stricter**. It now needs the lost steps read out of the
  weights (≤ 1), at least 6 kill depths, and a stale-writer control that must
  fail. The row agrees: 12 of 12 kills lose 1 step, the stale writer loses 3–4,
  and the naive writer corrupts 12 of 12.
- Both LAB reads re-derive from their cells. For the two-sided ledger I get
  excess poisoned meals of 150 → 21 with the placebo at 124. Mouthing's tally
  prints ALIVE. Both rules were committed before their judge seeds, and LAB says
  itself that taste earned nothing and that no learner was involved.
- Yesterday's finding 1 (a refused session logged as a finished run) is
  **fixed**: `43000f58`, all four wrappers.

## Is the work reaching Jack?

Yes. Of about 170 commits in 24 h, 85 are J-lane, LAB or forge work, 47 are
mechanical (meters, regate, skips) and 6 are SYSTEM. Eight reads landed, and bad
news was kept as bad news: two venue gates passed no world. Among the good news,
E4's sparse layer reproduces its published number (9670 against 9250).

The earliest unfinished milestone that is moving is M3, stage 2. The oldest
blockers (PS.02 132 d, HR.5 110 d, T4.04 77 d, NE.01 37 d) are unchanged. PS.02,
T4.04 and NE.01 are parked by ruling for stage 3. HR.5 has no named fate, which
S45's INBOX line already asks you to give it.

## Is the machine alive, and was free compute used?

- Every organ ran inside its cadence. The ladder logged 42 starts on 12-22: 40
  ended rc=0 and 2 timed out. The Director's stamp is 16 h old.
- Kaggle GPU: 25.72 of 30 h used, and 4.28 h expire Sat 12-26 00:00Z. All W51
  jobs were A lives or E4 runs that came home. The waste risk is those last
  4.28 h; finding 1 has a use for them.
- H-at-1M: s3201 is home whole. The other four units are flying their next
  segments, and the read-waiter is alive.
- Laptop: A2-off seeds 30 and 31 have finished, and 32 is running. Not judged.

## The four mandated checks

- `coverage` exits 2. It shows the same 4 CLAIM-DEAD commitments (shelter,
  advised, tree-fire-shelter world, thermal). S45's two reds are already in
  INBOX. The owner's 12-22 addition to GOAL.md (he can be asked, and may refuse)
  has no spec yet, and GOAL.md itself says so (stage 3–4, after words).
- `decisions --check` exits 0. Nothing is deadlocked or past its date.
- `champions --check` exits 0. ASR and Speaker ID still have no arena, World's
  verdict is still undeclared, and Learning core still rests on a VOID. All are
  known.
- `run verify` exits 0, as above.
- END-FIT: nothing adopted or ordered since yesterday closes a row, and I found
  no pretrained part entering him.

## FOR THE DIRECTOR

1. **Fly one blind life of brain A on H before Saturday, and withdraw "through
   H" until it is read.** The last two A lives billed 3.55 h each and 4.28 h are
   left. The price rule asks for 4.5 h, so the sitting must say the exception
   aloud. Write the rule first: same code, same window. One blind seed can sink
   the claim but cannot prove it, so A's arm should carry a blind twin per seed
   from here on, as B's does. If the build is not ready in time, let the hours
   expire and fly it in W52. Correct the INBOX line, ROADMAP M3 and the owner's
   line.
2. **Correct the 23 % sentence** in PROGRESS, PLAN, ruling 247 and J63's prior
   line. Rule B-mem's discount before it is seeded again.
3. **On V7: before freezing it, write down what an A win and an A loss in that
   room would mean.** If the race is meant to credit imagination, this room is
   the wrong one, however the gate reads. If the question is memory, his missing
   sense of turning comes first, because no learner can win there without it. I
   would hold the 120 cells until that is written.
4. **Rule on the poller limit** (ruling 5): count waiting scripts separately from
   computing ones. This changes a number and needs no new checker.

## FOR THE OWNER

Two things you were told yesterday were stated too strongly:
- **The second brain "learned to find food through the eye he trained
  himself".** He did learn to eat more than a copy that never learns. We have
  not shown that he uses his eyes to do it, because the test with his eye
  switched off was never run.
- **"Memory costs him about a quarter of his meals".** That comparison was
  unfair: the version with memory was also set to look much less far ahead.

You do not need to decide anything.
