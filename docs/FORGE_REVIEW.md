# FORGE REVIEW — one page a week, written on the Sunday slot (charter step 6, RETHINK)

Newest week on top. Each page answers: did the one number move; which source
paid; what to stop; are the goals and ladder sizes still right. Proposals to
change the charter go to the Director's INBOX, not here.

## Weeks ending Sun 2026-12-13 and 12-20 (FORGE, written Mon 12-21 14:30 UTC — both Sunday pages missed)

**Missed, said plainly:** no page on 12-13 (no FORGE slot wrote it), and 12-20
fell inside the dark stretch (usage meter unreadable 12-17 01:30 → 12-21 06:22,
every organ refused). This page covers both weeks.

**Did the one number move? No — and the board's number is the wrong base.**
The board still shows 0.92, the OLD base (fixed α, `reborn`, E-food). The
base the lab now improves (auto α, `dying`, his own bins16 eye) reads
**0.795 at 1M** (J32's 20 runs, sd 0.055, range 0.68–0.88) and 0.239 at 300k
(round 2's ruler). Its floor at 1M — the never-trains twin — has never been
run; round 3 runs it on all 10 seeds. **So the board gets the current base's
row only from round 3's read, base and twin from the same 10 fresh seeds.**
Headroom finding (12-09): at 0.795 of a 1.0 ceiling with sd 0.055, a
candidate has ≤ 0.2 to show; round 2's +0.09 at 300k may not be visible at 1M.

**Which source paid.** Round 2 (read 12-06): `published` 3 in, 2 climbed S
(P2 0.335, P6 0.330); `control` C5 0.255 did not climb — but it sat exactly
on the cut and **above the base (0.239)**: plain variation beat the baseline
at rung S. Published beat control by +0.08, inside the ±0.2 seed swing; the
claim "published pays" rests on the rule, not on a separation. Round 3 (rung
M, 1M × 10) decides whether it survives length. **`inventor` and `recombine`:
still 0 candidates — five weeks.** New pool lines this fortnight were both
`published` by origin (P7 from the field watch; K1-R from lane jack's k1b
read). The lab has never scored a source other than `published` against
`control`, so "which way of searching pays" has no second data point.

**What it cost** (kernel receipts in `gpu_submissions.jsonl`, matched to each
chain log's pushed slugs; core-h = 4 × kernel-h):

| round | state | kernel-h used / budget |
|---|---|---|
| r2 | closed, read 12-06 | 40.23 / 50 |
| r3 rung M | units 1–12 home | 176.3 (14.69 a unit vs 14.88 priced) |
| r3 rung M | 13–14 segment 0 home, 13–17 flying | +14.7 so far; projected M ≈ 250 → round ≈ 290 / 310 |
| r3 side (P7) | r3s 1–2 not yet seated | 0 |

**What to stop.**
1. **Letting a round run on one seat.** Units 7–12 landed one at a time,
   12-18 02:30 → 12-21 04:46, ≈ 14 h apart: the seat queue seated one unit
   at a time (its chain inherited the queue's lock; fixed `7bb43fdb` 12-21).
   About four days at one seat of five. The price held; the calendar did not
   (freeze 12-16 → read ≈ 12-22, not ≈ 12-19). Nothing in the lab watches
   for an idle seat while a frozen round waits; the Director caught it.
2. **Pricing a round on rate alone when the base is near the ceiling.** Round
   4's rule should name an outcome with headroom at 1M before any seed — e.g.
   late meals a life (today only round 3's tiebreak, 25.9–39.1 for the base)
   — or a harder rung. A proposal for the sitting, not a changed line.
3. **The empty-source item from 12-06, still open.** Either a non-published
   candidate enters with its prior, or the board stops implying the lab
   compares sources.

**Are the goals and the ladder still right?** The goal (late eating) is
right; the scale is running out of room on the current base. The ladder
works but is slow: ~6 days a 1M rung even with five seats.

**Next watch.** `r3_waiter` reads rung M once when unit 17 is home (≈ 12-21
late / 12-22); it gives up 12-23 14:10Z. Then: append the read, put the
current base's row (base + twin, 1M) on the one-number table, and draft
round 4 with an outcome that has headroom.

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
