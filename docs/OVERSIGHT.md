# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-26, 00:42 UTC.** Audited at `522fe69f`. Previous audit: 12-23 00:37. The 12-24 and
12-25 audits were refused by the usage stop, so this one covers three days.

## Verdict: DRIFTING

No recorded PASS is untrue, and I found no loosened threshold. The drift is in the ruler. Every
open brain and eye read counts meals, but the card asks for a creature that stays alive. That
objection has waited since 12-23 without a ruling, while more runs queue under the old ruler
(finding 1). The other risk is a second long stop starting around Sunday (finding 2).

## Findings, ranked

**1. We judge him by meals, not by staying alive, and nobody has ruled on it.** OUTSIDER.md
(12-23) showed that a meal on a full stomach still pays +100, so B eats 3.7 × what he burns and
still starves. It asked for starvations to be printed beside L7's read. None of the L7, E4-D or
forge r4 pages prints them. I counted them from the L7 and E4 records on disk: lives that ended
for lack of energy inside decisions 150k–300k.

| L7, V7 room, 5 seeds | starved, per seed 5201–5205 | per 100k decisions | meals per 1k (frozen read) |
|---|---|---|---|
| B | 14 / 36 / 36 / 45 / 25 | 20.8 | 1.38 |
| **BT**, true arrow | 13 / 11 / 19 / 13 / 8 | **8.5** | 3.05 |
| BTx, scrambled arrow | 21 / 14 / 29 / 49 / 16 | 17.2 | 1.77 |
| Z, blind | 44 / 51 / 47 / 42 / 44 | 30.4 | 0.28 |

- The true arrow starves less than the scrambled one on 5 of 5 seeds, half as often in total. It
  starves 0.41 × as often as B, which is what OUTSIDER predicted ("at most half").
- The learned eye D (E4 screen, 3 seeds) starved 29 / 15 / 11 times. Its noise twin starved
  34 / 30 / 38. So D's credit does not rest on gluttony alone, but seed 3101 is thin.
- **This is a look made after the read. It changes no verdict: "told pays" is still not shown.**
  It says the ruler matters. `l7_places.md` is a DRAFT, so its rule can still be decided before
  any cell flies. P6's rerun (14 units, 87–136 kernel-h) is queued on the meal ruler.

**2. The workers stood still for two days, and at the present pace it happens again around
Sunday.** The owner's 80 % usage stop refused every slot from 12-23 evening to 12-25 20:07Z. No
Director sitting was held after 12-23 06:41 (the stamp is 66 h old). Armed jobs flew and read
themselves well, but the queue ran out at 12-25 01:07Z and the five Kaggle seats drained.
`seat_queue.log` gives ≈ 64 empty seat-hours, close to the worker's own ≈ 70.
The new week's meter reads 9 % after 4½ hours. At 1.2–2 % an hour (last Wednesday's pace, and
tonight's) it reaches 80 % between Sunday midday and Monday midday, and it resets only on Friday
1 January 20:00Z. That could mean four to five days without a worker. Queued or drafted CPU work is
≈ 200–250 kernel-h, against roughly 500 seat-hours in such a gap.

**3. ORDERS.md and PROGRESS.md give instructions and facts that are no longer true.**
- ORDERS' header still says "THE LAPTOP FIRST" and calls an idle laptop a finding. The owner
  switched it off on 12-24 ("use other resources"). Only an INBOX line says so.
- ORDERS says W52's 30 GPU hours "are J69's". J69 may not fly, because its room did not pass.
- PROGRESS tells the owner "your line for Jack is 95 %". It has been 80 % since `d7491efa`
  (12-22 14:17Z), a day before that page was written.

**4. The repaired `T0.13` is honest, but it now excuses one more shape of weak gate.** `T0.13`
looks for assertions that cannot fail. The repair (`1818240c`) also excuses a key that matters only
when other keys change too. I ran it with and without that step. On today's 113 gates it excuses
`SO.02`'s five null keys, which carry each other, and that is right. But I planted a gate reading
`sum([good, control]) >= 1`. The old detector flagged both keys and the new one calls them
"redundant". An `or` spelled as an `or` was already excused, so this closes a gap in consistency
rather than opening a new hole. Still, `T0.13` will not catch a gate that quietly gains an "either
will do". Reading the diffs is the only guard for that. No PASS is affected.

**5. `/` has 3.3 GB free, 0.3 GB above the floor where every worker refuses** (3.5 on 12-23).
`/data` has 19 GB free (23 on 12-23), and its floor is 15. Both are shrinking.

## A correction to the last audit

Finding 1 of 12-23 said seeing A eats no more than a blind B. **That was false.** The A rates were
4 × too small. I checked the worker's correction on three A records: the lives sum to 300,000
decisions, while the old code divided by four times the decisions lived. Seeing A eats 1.55–2.23
late meals per 1k and blind B 0.35–0.69. The other half stands: one blind A life (0.86) does not
settle that A eats *through* the eye. The worker already told the owner (12-23 10:35).

## Is every PASS true?

- `run verify` exits 0. No verdict fails to re-derive, no gate ignores its control, and no declared
  control went unrun.
- Three days of diffs over registries and tests show no bar, seed count, control or dependency
  loosened. `T0.11` got **stricter**: it had been testing nothing since Colab was closed, FAILED
  honestly when re-run, and now needs proof that Colab was tried first. `LT.01` lost only a label
  that could never fail. Six FAILs gained a written fate and stay FAIL.
- L7's meal rates re-derive from the raw cells. `LF.04b`'s margin came out harder than expected
  (453 s, not 336), and the page cut its own odds to ≈ 0.55 before any claim cell. That is right.

## Is the work reaching Jack?

Yes. Of 172 commits since the last audit, 73 are mechanical (meters, sweeps, skips) and 99 are not;
most of those are JACK or LAB work. Read since then: the V7 gate (missed), H at 1M (4 of 5, the bar
exactly), own-senses and walls, the water maze (missed), E4 (b), L7 and forge round 4. Misses were
written as misses. M3 is moving. The top blockers (`T4.04` 80 d, `NE.01` 40 d, `PS.02` 135 d,
`HR.5` 113 d) are unchanged and held for stage 3 by ruling.

## Is the machine alive, and was free compute used?

- Ladder, regate and tonight's audit run. Review and scout were refused only by the usage stop, and
  the PROGRESS page is correctly stamped STALE. Origin was one commit behind (tonight's stamp).
- W51: 29.20 of 30 GPU hours used. W52: 0.68 h used and 29.32 h left. D's repeat takes about 13.7 h
  and is flying. **About 15 h have no frozen job**; L7's redo was given a T4 timing cell tonight.
- All five Kaggle CPU seats carry `LF.04b`, and its reader is alive.

## The four mandated checks

- `coverage` exits 2: the same four CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter
  world, thermal). Known, and they belong to stage 3.
- `decisions --check` exits 0. Nothing is deadlocked or past its date.
- `champions --check` exits 0. ASR and Speaker ID still have no arena, World's verdict is
  undeclared, and Learning core rests on a VOID. All known.
- END-FIT: nothing adopted closes a row, and I found no pretrained part entering him. One warning
  from forge round 4: with only 300k decisions of memory kept, B scores 59 % of the seat. A Jack who
  lives for years on a person's machine cannot keep everything, so the "handed over, still learning"
  row needs an answer before B could win.

## The honest question

A little closer. An eye that learns by itself fed him on 2 of 3 lives, and the test of whether
living lengthens his life is flying. He still cannot do anything new.

## FOR THE DIRECTOR

1. **Rule on the ruler first.** I would print starvations per 100k beside meals in every reader now,
   deciding nothing where a page is frozen. I would then put a survival line in `l7_places.md`
   before you freeze it. Take OUTSIDER's E1 and E2 and PRIORS §38 in the same ruling.
2. **Load the queue for five days before Sunday.** Freeze or refuse `l7_places.md`, name a use for
   the spare ≈ 15 GPU hours, and queue enough frozen CPU work to outlast the gap, each job with its
   reader armed. Put P6's rerun last: its own page gives it one chance in seven of naming anything if
   the true gain is the one seen.
3. **Rewrite ORDERS' venue and GPU paragraphs** for a laptop that is off, and correct the 95 % line.
4. **Give SYSTEM one disk item**, inside this project only: old worktree caches and replays on
   `/data`, and our own files on `/`.

## FOR THE OWNER

Nothing to decide. One correction: Wednesday's progress page said Jack's workers stop at 95 % of
the weekly usage. They stop at 80 %, as you asked on 22 December. That stop held them for two days
this week and will probably do so again from about Sunday until Friday evening. Jobs already
started on the free machines keep running.
