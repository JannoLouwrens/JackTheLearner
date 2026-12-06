# FORGE REVIEW — one page a week, written on the Sunday slot (charter step 6, RETHINK)

Newest week on top. Each page answers: did the one number move; which source
paid; what to stop; are the goals and ladder sizes still right. Proposals to
change the charter go to the Director's INBOX, not here.

## Week ending Sun 2026-12-06 (FORGE, 02:30 UTC) — the lab's first page

**The one number moved: 0 → 0.92** (12-04). Brain B + K1 (full resets every
50k decisions) keeps eating in the late half of 1M decisions on 10 fresh seeds
(0.86–0.97); the old baseline scored 0.000 on all 20 seeds and its
never-trains twin 0.007. It was decided by a test that could have failed
(Test A, 10/10 vs 0/10, Boschloo p < 0.0001) and checked by looking at the
behaviour: 73–83 meals in a late life, lives running to the cap.
**Caveat that matters for next week:** 0.92 belongs to the OLD base (fixed
α 0.1, `reborn`, E-food). The base the lab now improves (ruling 171: auto α,
`dying`, his own bins16 eye) has no number yet. Round 2's ruler gives it one:
if B+K1 on that base keeps eating late at < 0.176, round 2 is NOT JUDGED and
the number for the current base is not 0.92 but whatever the ruler reads.

**Which source paid.** Only `published` has been tested, and it paid: r1 put 6
in, 3 reached M, 1 reached L and won. `control` (plain variation near the
baseline) put 2 in, none climbed (C2 0.18 at M against K1 0.84). `inventor` and
`recombine` have put in **0 candidates in three weeks**, and `machine` is closed
until stage 2. So the "second recursion" (scoring the search itself) has one data
point and nothing to compare it with. Round 2 (P0, P2, P6 published; C5
control) adds a second.

**What it cost** (Kaggle CPU, push→home wall clock from the kernels' own records;
core-h = 4 × kernel-h; nothing went over budget, nothing paid):

| round | what | kernel-h used / budget |
|---|---|---|
| r1 S+M | 8 arms, who climbs | 56.4 / 68 |
| r1L | K1, K2 vs baseline, 1M × 20 seeds | 223.9 / 360 (tranche 1 140.0 / 180, tranche 2 83.9 / 180) |
| r1M | harness check #2 (judges the judge) | 34.4 / 40 |
| r2 (flying) | 5 of 10 units home, unit 3 running | 19.8 so far / 50 (≈ 4.0 h a unit vs 4.46 priced) |

About **335 kernel-h ≈ 1,340 core-h** for one finished round, two weeks from
the rule's freeze (11-21) to the verdict (12-04).

**What to stop (or keep stopped).**
1. **A "first crossing" primary for a keep question.** r1L's log-rank primary
   could not see forgetting: K1 and the baseline crossed at the same decision
   on 9 of 10 seeds, before K1's first reset, so it measured "learns to eat
   once", which the baseline also does. It cost a whole look. Keep
   questions are judged on the late half (Test A / r2's late-rate climb); r2
   already does this.
2. **Rung S at 150k × 3.** It ranked badly: N3 was first at S (0.85) and
   third at M (0.61); K2 went 0.51 → 0.82. r2 already runs S at 300k × 5.
   Keep that size; do not shrink it to buy more candidates.
3. **Counting the `inventor` source as part of the search while it stays
   empty.** Either lane `lab` puts a brain-B candidate into the pool with its
   prior, or the scoreboard should stop showing a source that has never been
   tested.

**Are the goals and the ladder still right?** The goal held: it required
eating, and it caught a learner that eats and then forgets. The ladder's
**speed** is the weak point: one recursion every two weeks, mostly spent waiting
for 1M-decision kernels (≈ 18 h each, chained in segments). K1's own cost is
now measured: a late life that one of its resets cuts fails 20.5% of the time,
against 6.3% for a life inside one cycle (placebo 1.5–3.0%), so about 40% of
K1's late failures are caused by its own reset. That is round 2's question
(gentler keeps: P0 a 200k period, P2 a wipe at life boundaries, P6 the fixed-α
twin), and it is the right next question.

**Next week's watch.** Round 2's units 7–10 wait for today's sitting. The read
happens ONCE, with all 10 units home, ruler before climb. Then the one number
for the current base goes on the scoreboard, whatever it is.
