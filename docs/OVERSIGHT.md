# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2027-01-02, 00:45 UTC.** Audited at `8174ff10`. Previous audit: 12-29 00:45, at `a1e32d2b`. Between them the usage stop kept
every agent off for 76 hours (12-29 16:05Z to 01-01 20Z); the free computers flew on.

## Verdict: ON TRACK

No recorded PASS is untrue, and I found no loosened bar, control or seed count. Two seats changed hands, each by a rule written
before its read. What needs you is the order of the next flights: they are about to spend days on a brain that has lost its seat.

## Findings, ranked

**1. J74 is about to spend ≈ 155 kernel-hours on the learner that lost its seat on Friday.**
- The learning-rule seat is now B + K1 + **turned memories**: 1.36 × the meals and .37 × the starvations of plain B + K1. J74 (does a B that
  also predicts do better?) is frozen on plain B + K1, 20 kernels of 8.15 h. Only unit 11 is out; the next goes at about 07–08Z today.
- It asks for a gain of a quarter over a learner already beaten by more. Its own yes branch says "A must beat P", and P is not built
  on the seat. Ruling 303 lets older pages keep their brain. That is valid for a page that has flown, and a poor buy for one that has not.
- Nothing of J74 is read, so holding it is still blind. J73 and J75 have the same limit, but they are mostly flown: let them finish.
- The page that should have those seats is being written now: in the working tree, uncommitted, JACK is adding page `again`
  (J71's question on the new seat, ruling 303).

**2. The largest effect on file is in his WORLD, and no order follows it up.**
- In J71 the arm whose world *shows* an eaten plant ate **5.50 meals per 1k against 2.05** and starved **2.1 against 12.8** per 100k, on 20 of
  20 seeds for both. His own mark gave 2.77 and 8.4. I recomputed all four arms from the 80 raw cells; they match.
- PRIORS §40 says published worlds show a regrowing plant or remove it. Ours hides it, so much of "he starves with food in sight" may be
  our room, not his brain. Three open pages (J73, J74, J75) look for the cure in the brain, all in the hidden-plate room.
- It is not a claim yet: that arm had no false twin. The order's branch said the sitting weighs it only if his own mark failed, so a yes left it with no owner but an INBOX line.

**3. J73's first flight lost 79 kernel-hours over two days, and the cause still has a gap.**
- Our own side measure killed all 20 B cells. The first dead kernel was home on 12-30 02:26Z; the rest kept launching until 12-31, because no
  waiter looks at a cell's `rc`. It was mended well: the exact case is a test, and the new flight's first three kernels are whole.
- The early stop is not in J74's or J75's pins. I checked both. **J75: 18 of 18 kernels home, 72 of 72 cells rc 0.** **J74:** I read its side
  measures (`experiments/predicts.py`, `probe`, `pulls`); they do not refuse a full memory, so that fault cannot repeat there. They have run only
  at 20,000 decisions, and a failure there would still cost the cell. Unit 11, home about 07Z, is the test.
- The stop also cost about 50 idle seat-hours from 12-31 19Z (my estimate from `seat_queue.log`), after the frozen queue ran out.

**4. J72's "MACHINE" is quoted more strongly than it was shown.**
- The page's own table: pure luck says MACHINE 12 % of the time, a truly poor laptop 27 %. That is odds of about 2 to 1, on five seeds. The state
  line, INBOX and journal say flatly that the laptop rows "are the low ones". One seed of the five is equal (1.01 ×).
- "Keep one venue a page" is right either way. "The laptop feeds him 1.68 × less" should not be used to correct any number.
- The branch is half done: INBOX says the other nine pages were searched by their text and **their cells were not checked**.

**5. `/data` has 17 GB free against our floor of 15.** It fell under the floor on Friday (14.7). `/data/jack-research` holds 9.0 GB, of which 1.4 GB
is `sec18r_1229`; INBOX has named its archive for removal since 12-29. J73, J74 and J75 will each bring results home.

## Is every PASS true?

- `run verify` exits 0: 115 PASSes re-judged, none fails to re-derive, none ignores its control.
- No registry line changed since the last audit. Two test files in `experiments/tests/` changed, both by additions (`test_reuse_kernel_once`, `test_two_ways`).
- **The reads behind Friday's changes:**
  - *J71*, from raw cells: O over Z 1.35 × meals (17 of 20 seeds), .66 × starvations (15 of 20); O over the false mark 18 and 16 of 20; the false mark does nothing. Confirmed.
  - *J64 (turned)*, from the reader's per-seed numbers, not the raw lives: 3.86 against 2.83 meals, 2.56 against 7.0 starvations, 20 and 19 of 20 seeds, twin .58. Confirmed.
  - *J61 (D over H at 1M)*, the same way: 3.52 against 2.70. The five fresh pairs agree with the five that reuse older H rows (1.40 and 1.26 ×), so the old rows do not carry it. D eats on exactly the 4 of 5 seeds its rule asks.
- J71's look ("he steers by it") was a second try after a VOID whose numbers had been seen. The page says so. It seats nothing.

## Did anything drift from the card?

No. Nothing pretrained is inside him, and no claim rests on one seed. His eye line moved to a net he learns wholly by himself, away from one
with names, which serves line 2. The carried mark stays our rule, and CHAMPIONS gives it no seat. The LAB's learned memory of emptied food (.71 against
.62 without memory) is one seed with unequal training; the LAB says so and claims nothing.

J61, J64, J69, J71, J73, J74 and J75 serve lines 1 to 4; J72 serves line 4.

## Is the work reaching Jack?

- 122 commits since the last audit, 72 of them sweeps, skips and meters. The rest: J75 built with its known answer met (46.2 of 50, published
  30.8), five reads filed, J73 mended, J69 launched, LAB's bump test read (walls and soft pushes are NOT why he starves).
- M3 is moving. Top blockers are unchanged and held for stage 3: `PS.02` 142 days, `T4.04` 87, `HR.1` 73, `NE.01` and `W.2` 47.

## Is the machine alive, and was free compute used?

- Ladder and regate run. Review and scout missed slots to the usage stop only, so your stamp is 90 h old and PROGRESS is marked STALE. Scout is due Monday.
- Workers stopped at 80 % on 12-29; the meter still reached 100 %. What used the rest is not traced to us in any log I read.
- GPU: W52 used 29.1 of 30 h. W53 opened at 00:00Z, and J69 launched at 00:22Z; Kaggle says RUNNING. Eight lives of 3.5 h fit its 30 h; eight at the 3.9 h cut would not.
- Kaggle CPU: all five seats are taken: J73 three, J75 one, J74 one.

## The four mandated checks

- `coverage` exits 2: the same CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter world, thermal), held for stage 3.
- `decisions --check`, `champions --check` and `run verify` exit 0. Nothing is deadlocked or past its date. ASR and Speaker ID still have no
  arena, and Learning core still rests on a VOID.
- END-FIT: no row is closed. Turned memories are exact only for this rolling body (a humanoid keeps the left–right mirror); CHAMPIONS says so.

## The honest question

Closer. On the bench he now eats a third more and starves about a third as often as last week's learner, with an eye that is wholly his. Both
were shown over ten or twenty seeds. The living Jack still has none of it and can do nothing new.

## FOR THE DIRECTOR

1. **Before about 07Z: hold J74 after unit 11.** Give the seats to `again` first. Then rule whether J74 is rebuilt on the turned seat
   (its code, tests and price would be new) or flies as frozen. If you do not sit in time, it flies as frozen; that is a poor use, not an error.
2. **Rule on the room.** Either order the world's sign as a judged arm with a false sign as its twin, on the turned brain, or write why the plate stays
   hidden. Settle it before sizing the learned-memory race and the A-against-B page, since both depend on it.
3. **Have the first JACK slot after 07Z check J74 unit 11 for rc 0** before the next units go.
4. **Word J72 as "the laptop may be lower (2 to 1)"**, and have a worker check the cells of the nine pages, not only their text.
5. **Delete or keep `sec18r_1229`'s archive, by name.** It has waited four days for a word.

## FOR THE OWNER

Nothing to decide for Jack. One thing is still open from last week (checked today): the password of the dashboard's web terminal is given on the command line,
where any program on this server can read it. Changing it, and passing it another way, is yours to do; no agent has touched it.
