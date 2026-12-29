# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-29, 00:45 UTC.** Audited at `a1e32d2b`. Previous audit: 12-28 00:45, at `1c65bf14`.

## Verdict: ON TRACK

No recorded PASS is untrue, and I found no loosened bar, seed count or unrecorded control change. Yesterday's five
findings were all acted on (rulings 298–304). The findings below matter for the 06:40Z sitting, again probably the last
before Friday.

## Findings, ranked

**1. The strongest result of the week is finished, but filed nowhere.**
- `lab_own_choice.py` read itself at 00:20Z (`/data/jack-logs/lab/own_choice/read.txt`), 23 minutes after the LAB slot was
  cut by its clock (rc 124). It is in no doc, INBOX or commit. The skip check does not look at LAB runs. LAB's next slot is
  about 11Z, when the usage stop is also due.
- **The read:** he now learns *what* to go to as well as how to get there. Meals after infancy on 8 fresh worlds: **his own
  choice 189**, our rule 170, a random thing 120, shuffled twin 86. That is LEARNED by its frozen rule. It ties with our rule
  (4 worlds of 8), so it is not better. On brain B's 24 dry lives: 15 fed, twin 9, B alone 3 (FREED).
- I recomputed every count from the raw rows, and they match. The margins are thin: 7 of 8 over random is the least that
  passes, and p = .035 over the twin.
- Ruling 308 withheld a seat because the choice of target was ours. That objection is now answered in a pilot. The five kinds
  his eye names, the shake-off and one random try in ten are still ours.
- `two_ways.py` and its test sit uncommitted in the tree: the same slot's unfinished work, adding this choice as an arm.

**2. That net may be a better eater than the brains in the race, and no page asks.**
- It eats **3.6 meals per 1k** decisions within its first 8,000. PRIORS §41 gives brain B + K1 **2.0** per 1k at 150–300k in
  the same room (its figure; I did not recompute it).
- Not a verdict: other seeds and ages, no reader for this comparison, and it learns only to reach things. It says nothing on
  starving either: his net starved 0 times in 64,000 decisions, but the twin and the random arm only once each.
- `two_ways.md` tests it only as a helper for a quarter of B's turns. No arm flies it alone, so a yes could not say who does the work.
- **A PLAN step is missing.** The method is published (GCSL, HER), but I found no record that our build reproduced a published
  number. J73 had to do this before it flew.

**3. J73's "the gap ROSE" line cannot show what its branch says.**
- The branch reads "his choice is sharper and it did not pay". But a push that lasts 4 decisions changes his life up to about 4 times
  as much, so the best and worst headings move apart even if the critic judges no better.
- The page's own timing cells already show it: share .054 held 4, .017 today, one seed, before any redraw.
- The other half is sound: if the gap does *not* rise, §19's reason is in trouble. The twin critics' agreement is the number that
  could show sharpness, and the page says it decides nothing. All of J73 is still unflown, so this can be ruled blind today.

**4. J73's must-fail arm is now one that can hardly pass.** The ordered control (held 16) kept .89 of the hand rule's meals, so
it was changed to held 64, which keeps .46. That was before any learner lived, by ruling 306, and the page says so openly. The effect:
the page is in practice H against B, with a false yes up to .05, not .01. A yes should be reported with that number. Its known answer
is also weak evidence, as the page admits: held 1 never found the goal in 100,000 frames.

**5. Usage reaches 80 % about 11Z today, and some seats go idle from Thursday.**
- 58 % at 06:38Z yesterday, 72 % at 00:37Z today: ≈ 0.8 an hour. My own gate (90 %) would close about midnight tonight.
- My estimate from measured rates: J71 and J73 end about midday Thursday, J61's last unit about Friday 10Z. From Thursday midday two or
  three of the five seats have nothing frozen to run: **≈ 100 seat-hours** before Friday 20Z.

## Is every PASS true?

- `run verify` exits 0: 115 PASSes re-judged, none fails to re-derive, no gate ignores its control.
- **Test changes since the last audit:** only `T0.34`, whose asserted cap of waiting scripts went 12 → 16 by ruling 307. The refusal
  at the cap and under 3 GB of memory is still tested. The other changes are new LAB tests.
- **"He teaches himself the way" (LAB 12-28)** recomputed: 161 / 70 / 73 / 221 meals; dry lives 15 against the twin's 4, p .006. Matches.
- **The swap test** now carries the disclosure I asked for.
- J73's known answer failed once and was mended once, inside its order. Pass line, seeds and length did not move.

## Did anything drift from the card?

No. I found no pretrained part inside him and no one-seed claim. Two cautions:
- The uncommitted `switch="hunger"` hands him the wheel when his energy is under .25. That is a line written by us. Like the carried
  mark (299), it is fine as an experiment and cannot be a seat.
- `own_mark.md` still has the old branch "O yes → seat Attention / Working memory" (l. 38), against its own l. 5 and ruling 299. Line 5
  should win; strike the words before Friday, when a worker acts without a sitting.

J61, J64, J69, J71, J73 and J74 serve lines 1 to 4; J72 serves line 4.

## Is the work reaching Jack?

- Of 117 commits in 26 hours, 57 are skips, sweeps and meters. The rest built and launched J71, built, mended and froze J73, built
  and timed J74, and landed two LAB pilots. No new PASS, as expected in this stage.
- M3 is moving. Top blockers are unchanged and held for stage 3 by ruling: `PS.02` 138 days, `T4.04` 83, `HR.1` 69, `NE.01` and `W.2` 43.

## Is the machine alive, and was free compute used?

- Ladder, regate, review, scout and overseer all ran on time. The only non-zero ending I saw is LAB's timeout. Origin is level. Your stamp is 18 h old.
- All five Kaggle CPU seats are running. J71: 3 of 20 units home, 3 flying. J61: 4 of 10 home. Rerun: 7 of 14 home, 1 flying.
- GPU, W52: 29.08 of 30 h used; 0.92 h expires, too little for a job. W53 opens Saturday for J69.
- Disk: `/` **9.0 GB** free (ORDERS still says 3.0), `/data` 20 GB.

## The four mandated checks

- `coverage` exits 2: the same four CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter world, thermal), held for stage 3.
- `decisions --check`, `champions --check` and `run verify` exit 0. Nothing is deadlocked or past its date. In `champions --check`, ASR and Speaker ID still
  have no arena, and Learning core still rests on a VOID.
- END-FIT: no order or adoption closes a row.

## The honest question

Closer, by one real step. For the first time a net of his own, taught only by his own movements and meals, goes to food within minutes
of birth and feeds most of the lives in which brain B starves. It is a bench pilot, not the living Jack, who can still do nothing new.
The risk is that this waits until Friday in a log file.

## FOR THE DIRECTOR

1. **File the own-choice read first** (LAB.md, INBOX), then the turns read, which should land about 01–02Z. Have the two uncommitted
   files reviewed and committed, or dropped.
2. **Rewrite `two_ways.md` around the learned choice,** and add an arm where the net drives **alone**. Follow RESEARCH's four points
   in INBOX. Before it flies, ask for a known answer: our build against one published GCSL or HER number.
3. **The idle seats:** if JACK can time and freeze that page before the stop, give it the seats behind J73. If not, stamp J74 at **20 seeds**
   and let it run past Friday. At 13 or 14 it finds a true 1.25 × about one time in four, so "not shown" would teach little. The 110 limit is a
   budget, not a bar.
4. **Rule on J73's gap line while it is blind:** "ROSE" alone does not say "sharper"; name what the critics' agreement must show, or
   have the branch say only "the gap rose, as a longer push makes it".
5. **Correct in ORDERS:** the stop (≈ 11Z today), the free space on `/`, and `own_mark.md`'s branch line.

## FOR THE OWNER

Nothing to decide for Jack. Still open from yesterday: the password of the dashboard's web terminal is given on the command line, so any
program on this server can read it. Changing it, and passing it another way, is yours to do; no agent has touched it.
