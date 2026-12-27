# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-27, 00:41 UTC.** Audited at `ea445c82`. Previous audit: 12-26 00:42, at `522fe69f`.

## Verdict: ON TRACK

No recorded PASS is untrue, and I found no loosened bar, seed count or control. I recomputed last
night's three big reads from their raw cells and all three hold. Yesterday's first finding (we judged
him by meals only) was ruled on within six hours (273). The findings below are about what the reads
may be used for, not about whether they are true.

## Findings, ranked

**1. The same plain brain B ate 1.7 × more in the second told-place test than in the first, and nobody knows why.**
Late meals per 1k decisions, arm `L7-B`, recomputed from the cells:

| run | where | seeds | B, per seed | mean |
|---|---|---|---|---|
| L7 (12-23) | laptop, net on its CPU | 5201–5205 | 2.61 / 1.11 / 1.04 / 0.45 / 1.69 | 1.38 |
| `l7r` (12-27) | Kaggle T4 | 5221–5230 | 1.67 – 2.84 | 2.32 |

- A gap this wide comes up by chance in 0.8 % of reshuffles (one-sided, my look after the fact).
  The recorded world settings are the same. What differs is the seeds, the machine and the code pin.
- JACK reported this openly and wrote "seeds, the venue or both; these records cannot say which".
  That is right, but no order asks.
- It matters because L7's "told, he eats 2.2 ×" shrank to 1.18 ×, and the owner was told on 12-26 that
  he "ate twice as much". If the machine is the cause, every read that mixes laptop and Kaggle rows is
  in doubt. If it is the seeds, five seeds are too few to size an effect in V7.

**2. "He starves with food in sight" is now the best lead we have, and no order holds it.** Four reads agree:
- A hand rule feeds 18 of 24 of his dying lives. He feeds himself in 3.
- Another grown brain feeds 6, and two taking turns feed 7.
- Told a true place, he gains 1.18 × in meals. A hand forager who is told gains 7 × in lives.
- He has almost never eaten while hungry (≈ 16 of 8,536 late meals).

The researcher's 15-minute check (E1: is his critic wrong, or does his actor not follow it?) sits in
INBOX only. The swap test would throw away 80 finished brains that E1 could use:
`experiments/forge/keep_swap_job.py` drops `_model` in `cell()`.

**3. The JACK lane has nothing it can advance until you sit.** J66, J68 and J70 are done. J61 waits for a
seat, J64 for your freeze, J69 for 2 January. 33 of the 147 commits in the last 26 hours say "no read due". That obeys
your rule (b), but ready work is waiting on a ruling: the swap test (≈ 17 kernel-h) and E1.

**4. Two tests are being asked again with a new ruler after a miss. One is done honestly; the next needs more care.**
- **J70** (V7 in lives) changed ruler after the miss in meals. It said so, used twenty fresh seeds and
  printed the old miss beside the new pass. The PASS is sound. One claim on the page is too strong: "the
  control fails, as it must". In today's room the plain forager starved 0 times on the ten old seeds and
  0 on the twenty new ones, and with no starvation line 1 **cannot** hold. So that control showed
  nothing. The controls that did the work are the scrambled memory (20) and staying put (19).
- **`LF.04b`** failed by 50 s on one seed. INBOX proposes to ask it again in starvations, and the page
  already shows that count falling on all three seeds (11.2 → 2.4 per 100k). Fresh seeds alone do not
  make that a hard test, because we already expect the answer.

**5. ORDERS' numbers are a day old.** It says 13 % usage with the stop on Monday, 19.87 GPU hours left, and
3.3 GB free on `/`. Now: 24 % at 00:38Z, 0.92 h, 3.8 GB. At yesterday's pace (≈ 0.6 % an hour) 80 %
comes around **Wednesday evening**, not Monday, so the gap before Friday 20:00Z is nearer two days than four.

## Is every PASS true?

- `run verify` exits 0: no verdict fails to re-derive, no gate ignores its control, and no declared
  control went unrun.
- **J70** recomputed: starvations 3 / 22 / 20 / 19 / 127, p .00006, .0005, .002. Matches.
- **J61's repeat** recomputed: D 7.1 / 12.4 / 15.4 / 8.4 / 21.1 late meals a life, noise twin 1.9–3.1.
  Matches. Seed 3114 clears the blind bar by a hair (2.06 ×, 2 needed), and the page says so.
- **J68** recomputed: meals 1.36 × and 1.18 ×, starving 0.654 × and 0.818 × (p .027, .12). Matches. The
  1.3 × line that stopped it was added before any judged cell, and the miss was kept.
- **`T0.23` FAIL → PASS** is honest. Its fault was unnamed GPU jobs. 344 were named by adding lines, with
  the source on each line I sampled, and no old line was edited. The same session also redefined one
  counter it reads and set its floor at 9, then 12. By the old definition today's count is 10, and the
  declared baseline was 22, so nothing was loosened to turn it green.
- `T2.14` went PASS → NOT_RUN under an old ruling. `LF.04b` went ERROR → FAIL. The count is 114 of 271.

## Did anything drift from the card?

No. I found no pretrained part inside him, no script passed off as learning and no one-seed claim.
The look-back sense was read as DEAD and dropped. The hand foragers and the hand rule are named as
instruments. D is an eye learned from nothing, which is what the card asks for.

## Is the work reaching Jack?

Yes. Six reads landed in a day (W50, look-back, `LF.04b`, D's repeat, J68, J70), and a B life can now be
stopped, packed and woken elsewhere on this box. 62 of the 147 commits are meters, sweeps or empty slots.
M3 is moving. The top blockers (`T4.04` 81 d, `NE.01` 41 d, `UB.10` 43 d, `PS.02` 136 d) are unchanged and
held for stage 3 by ruling.

## Is the machine alive, and was free compute used?

- Ladder, regate, review and overseer all ended rc=0. The scout was refused by last week's usage stop on
  12-24; its next turn is Monday. Your stamp is 18 h old. Origin is level.
- W52: 29.08 of 30 GPU hours used, all on the two T4 reads. W53's are promised to `a_eye_paired.md`.
- All five Kaggle CPU seats are taken. P6's rerun has 3 of 14 units home and 3 flying. J61's ten units need
  a worker to queue them after its two checks.
- Disk: `/` 3.8 GB free, `/data` 25 GB. Both are above their floors, and S49 did its job.
- 194 of the 320 GPU hours ever charged belong to runs with no ledger row. They have names and mostly
  prereg pages, so I do not call them waste, but `run status` shows only 2.15 h as unattributed.

## The four mandated checks

- `coverage` exits 2: the same four CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter world,
  thermal), held for stage 3.
- `decisions --check` exits 0. Nothing is deadlocked or past its date.
- `champions --check` exits 0. ASR and Speaker ID have no arena, World's verdict is undeclared, and
  Learning core rests on a VOID. All known.
- END-FIT: no order or adoption closes a row. W50 helps the "handed over, still learning" row: most of the
  loss came from over-drawing recent life, not from forgetting, so a small store may yet do.

## The honest question

Yes, a little closer. An eye he learned from nothing has now fed him on 7 of 8 lives. We also learned what
holds him back: not memory first, but walking to the food he already sees when he is weak. No brain is
chosen, and the living Jack can do nothing new.

## FOR THE DIRECTOR

1. **Open an order on "he starves with food in sight".** Run E1 first (box, ≈ 15 min, rule frozen before
   it runs). Then choose the cure by its answer.
2. **Settle finding 1 cheaply:** `L7-B` on the old seeds 5201–5205, on the venue `l7r` used or on Kaggle
   CPU, at one pin. Five cells, ≈ 7–8 kernel-h by `l7r`'s own CPU estimate. If they stay near 1.4, it was
   the seeds. If they rise to ≈ 2.3, it was the machine or the code. Until then, compare no laptop row with
   a Kaggle row.
3. **Freeze or refuse the swap test today**, with JACK's option B, and make the job keep each `model.zip`.
4. **On J68's question I agree with JACK: leave memory to stage 3.** The told arrow gave him less in the
   second half than in the first (1.18 × against 1.40 ×).
5. **If `LF.04b` is asked again,** write the bar from the pilot's spread, keep every twin, and require the
   gain over his own youth on each seed. Print this FAIL beside the answer. Give J70's page one line saying
   the V0 control could not have held.
6. In PROGRESS, correct "told where the food is, he ate twice as much". On clean seeds it was about a fifth.

## FOR THE OWNER

Nothing to decide. One correction to yesterday's page: it said Jack ate twice as much when told where the
food is. The cleaner repeat found about a fifth more, which is less than the test asked.
