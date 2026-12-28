# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-28, 00:45 UTC.** Audited at `1c65bf14`. Previous audit: 12-27 00:41, at `ea445c82`.

## Verdict: ON TRACK

No recorded PASS is untrue, and I found no loosened bar, seed count or control. Yesterday's findings 1, 2, 3 and 5
were all acted on. The findings below are about today: it is probably your last sitting this week.

## Findings, ranked

**1. The usage stop comes tonight, not Tuesday, and the five free seats run dry about Wednesday.**
- `usage_ledger.jsonl`: 34 % at 06:48Z yesterday, 54 % at 00:37Z today, ≈ 1.1 % an hour. At that pace 80 % comes
  **≈ 23Z tonight**. ORDERS says "expect the stop on Tuesday". Only about 7 of those 20 points fell inside our own slots.
- Tuesday's sitting would then be refused, and so would every worker until Friday 01-01 20:00Z.
- `seat_queue.sh` runs before the usage gate (`ladder_loop.sh:78` against `:136`), so queued rows still launch.
- Kernel-hours still to run, my estimate from measured rates: J61 ≈ 180, P6's rerun ≈ 49, turned ≈ 24, J72 ≤ 18, swap ≈ 3.
  That is ≈ 275 on five seats, so the seats start to empty **around Wednesday morning**.
- About **300 seat-hours** are then free before Friday 20Z, and nothing frozen can use them.
- `ripe_look.md` and `own_mark.md` both still list the arms, the job, the reader and a timing cell as "still to
  build". So a page chosen at 06:40Z leaves JACK about 16 hours to build, time and arm it.

**2. The turned-memories read is not due at midday today, as ORDERS and the owner's page say.**
- Only arm T comes home then. Its reader compares T with the seat's runs on seeds 1481–1500
  (`forge/r5_turned.py:123–134`), and those are P6's rerun. Units 8–14 of that rerun are not launched and rank LAST,
  behind seven J61 units of ≈ 22 h each and J72.
- As ranked, I expect the read about Wednesday. This is the strongest lead on starving we have: over the first
  200k decisions, 5.9 starvations per 100k against 15.2.
- It also matters for finding 1: any page frozen today is raised on B + K1, before we know if turned memories take the seat.

**3. The two eaten-food pilots say nothing about starving, which is J71's question.**
- In both pilots the hand rule starved **0 times in every arm, today's world included** (40 rows of `ate_here/judged.jsonl`,
  all 12 of `ripe_rules.log`). They measure meals only. The 24 dry lives behind J71 held no eaten food at
  all, as `ripe_look.md` says itself.
- The link left is the OUTSIDER's: a life among empty plates taught him not to trust his eyes. That is a fair
  guess, and only brains *raised* with the sign can test it. So the page is worth flying, but as a test of that guess.

**4. "He marks it himself" is more than he does.** `lab_ate_here.py`'s `Mark` is a hand-written tracker: it adds up his
felt speed, searches for the turn that fits the room, matches foods within .7 m + .2 per m, and fades by the world's own
251 decisions. He learns only what the mark means. `own_mark.md` says so ("by hand"); the LAB heading, the commit
and the owner's line do not. As an experiment it is fine. As a seat it would be a scripted memory inside him, against
card lines 1 and 2, so no yes on that page should seat it as it stands.

**5. The new known answer for E1 is a lower bar than the one he missed.** The first asked the critic to point at food at
least as often as his push does (844 against 846: missed). `e1_known_again.md` asks for more than half of his push's lead
over no aim. The page is open about coming after a miss and gives its reason, but does not say the bar is lower. It
also has a cost: by its own table, a pick that keeps three quarters of the lead passes .36–.75 of the time. E1 could
then say CRITIC when the picking itself was weak.

## Is every PASS true?

- `run verify` exits 0: 115 PASSes re-judged, none fails to re-derive, no gate ignores its control.
- **Tests changed in two days:** all in the stricter direction. `T0.35` now fails on a declared path that names no file.
  `XL.00` gained a clause and a sixth control (births inside the stairs: 0 of 1,200 with the fix, 42 without). `T0.24`
  gained a planted case. All three were re-run on the new code and PASS. `T0.13` prints what it excuses.
- **Turned memories (LAB)** recomputed from raw cells: 2.00 × the meals, 10 of 10 seeds, starvations 59.0 against 152.0
  summed, twin fails. Matches the page.
- **His own mark (LAB)** recomputed: 155 / 268 / 245 / 162 / 178 meals, 8 of 8 worlds. Matches the page.
- **A peek, disclosed.** Life lengths by arm were printed for swap 1466 and part of 1468. Every cell lives 50,016
  decisions, so life lengths hint at starvations, which the page counts. Rule, seeds and reader were frozen first
  (`2a564750`), so the read stands. Its RESULT should carry one line saying so.
- `fail_unowned` reads 0 because two reds were given a marker (rulings 287, 293), not because they were repaired.
  Both still show FAIL. `T2.14` stays withdrawn.

## Did anything drift from the card?

No. I found no pretrained part inside him and no one-seed claim. Ruling 284 (no adult moves his body) is
the right reading of the card. Finding 4 is a warning about a draft. J61, J64, J69 and J71 serve lines 1 to 4; J72 and S51 serve line 4.

## Is the work reaching Jack?

- Of 117 commits in 26 hours, 80 are bookkeeping, meters or sweeps. Two reads landed
  (turned memories, his own mark), and E1 stopped at its known answer. Runs keep landing, but little new could start.
- JACK has had nothing it may start since 14:40Z: all three J71 drafts wait for you.
- M3 is moving. Top blockers are unchanged and held for stage 3 by ruling: `PS.02` 137 days, `T4.04` 82, `HR.1` 68,
  `NE.01` and `W.2` 42.

## Is the machine alive, and was free compute used?

- Ladder, regate, review and overseer are all alive; their last runs ended rc=0. Origin is level. Your stamp is 18 h old.
- The scout last swept on 12-22, and its 12-24 turn was refused at 83 %. Its next turn is today, before the stop.
- W52: 29.08 of 30 GPU hours used; 0.92 h expires, too little for a job. All five Kaggle CPU seats are running.
- Disk: `/` 3.1 GB free (workers stop at 2.0), `/data` 23 GB.

## The four mandated checks

- `coverage` exits 2: the same four CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter world, thermal), held for stage 3.
- `decisions --check`, `champions --check` and `run verify` exit 0. Nothing is deadlocked or past its date. ASR and
  Speaker ID still have no arena, and Learning core still rests on a VOID.
- END-FIT: no order or adoption closes a row.

## The honest question

A little closer than yesterday. The new fact is that he learns to eat twice as fast from turned memories, and starves less while
young. The empty-plate idea is a good outside catch, but unproven for him. No brain is chosen, and the living Jack
can do nothing new.

## FOR THE DIRECTOR

1. **Treat 06:40Z as the last sitting before Friday.** Correct the stop date in ORDERS. Freeze one J71 page first
   thing, and tell JACK to build, time and arm it by about 20Z.
2. **Which page:** I would take LAB's four arms in one page (zeros, the world's sign, his own mark, the false mark;
   ≈ 85 kernel-h). It fits the empty seats, and the sign is the ceiling for the mark. It needs your exception to "world-rule
   races are stopped". Say in it that starvations are the question, and that a yes on B + K1 is asked once
   more on turned memories if they take the seat.
3. **If JACK cannot build it in time,** have a smaller job from work already built ready for the empty seats.
   Do not buy hard starts at its present dose: its own forecast is a yes one time in ten for 96 kernel-h.
4. **Move P6's rerun rows 8–14 above J61's units 4–10.** It changes no page and costs J61 roughly half a day. It brings both
   the turned read and P6's read home sooner. Correct "home ≈ midday" in J64's state.
5. **Write the branches for the dark days now:** what each of the four reads (swap, turned, J61, J72) leads to, so
   that Friday's first slot can act without a sitting.
6. **E1:** if you take the new known answer, have the page say the bar is lower, and have a pass by less than the full
   lead allow ACTOR or BETWEEN but not CRITIC. Otherwise close E1 without a verdict.
7. **On `own_mark.md`,** call it "a mark carried for him by hand from his own senses", and write that a yes opens a
   race for a *learned* memory and seats nothing.

## FOR THE OWNER

Nothing to decide for Jack. Two notes:
- **The password of the dashboard's web terminal can be read by any program running on this server**, because it is
  given on the command line. That terminal can type commands. A worker reported it on 12-27 and I confirmed it
  without printing the password. Changing it, and passing it another way, is yours to do; no agent touched it.
- The workers will probably stop tonight until Friday 1 January, 20:00 UTC. Runs already started keep going.
