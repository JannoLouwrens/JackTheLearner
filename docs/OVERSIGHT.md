# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-03, 00:37 UTC.** HEAD `1c913a85`. This is the first audit since
11-27. The usage stop paused every organ from 11-28 19:37 to 12-02 12:00.

**VERDICT: ON TRACK**

No ledger PASS is untrue and nothing was loosened. `run verify` (EXIT 0):
0 gates ignore their control, 0 controls declared but never run, 0 gates
that cannot be replayed. The two control-less PASSes, T0.01 and T0.10, are
old and declared. The loosening scan (`git log -p --since="2 days ago"` over
the registries and `experiments/tests/`) found only additions: J14's
encoder scorer comes with a never-trains twin that must land below the band
and a VOID path for an empty window. The only changed assert in a test is a
quote-character fix (`'playground==0.2.0'`). The results came back honest.
J14 at the published size scored **MISS ABOVE** both bands and was recorded
as a miss, not a pass (`76735409`). LAB froze kind_ruler's rule before
lighting its validation worlds (`6e9b2155` → `d16b2440`). Yesterday's
worker commits nearly all went to Jack: J34, J33, J32, J14, J35, LAB and
RESEARCH §32. The only machine work was S23 and the j24 scratch fix.

## Findings, ranked

**1. The owner's page has carried a false STALE banner for 12 hours, and
the overseer takes it as proof of staleness.** `docs/PROGRESS.md` lines 1-7
say "THE RUN THAT OWED THIS PAGE AN UPDATE PRODUCED NOTHING … NO WORKER HAS
FINISHED A RUN FOR 89 HOURS … everything below is … a RECORD, not current
state". The clerk stamped that at 12:43 (`adf88930`). The Director had
written the page 16 minutes earlier (`2781779d`, 12:27). Its content already
explained the 88-hour stop, and the meter had reset 43 minutes before. Since
then `ladder.log` shows six completed worker runs (`iteration end rc=0` at
20:52, 21:13, 21:24, 22:38, 23:36, 23:38). The banner is false on both of
its claims. It also feeds itself: `overseer.log` 00:37:15 says "review
liveness: STILL STALE — docs/PROGRESS.md carries its banner".
*Cause.* The dead-man check in `scripts/regate.sh:45-57` measures the age
of the last `iteration end rc=0` and nothing else. It does not see that the
pause had just lifted, or that a worker started at 12:07 and was still
running. By design (line 43) only the next Director sitting clears the
banner, so a stamp made in the first hour after a usage stop stays on the
page for about a day. This blinds the owner (card line 4, nothing faked,
applies to what the system says about itself). The repair is the
Director's to order. It is not a new checker: the existing check should
require the 8 hours to be 8 *unpaused* hours, and the banner should drop
the first time an iteration ends rc=0.

**2. The JACK lane has run out of work while about 10 free GPU-hours
expire on Saturday at 00:00.** `ladder.log` 23:37: "Nothing got built this
hour … every JACK order is waiting on runs that are still going on Kaggle",
the second idle hour in a row. 00:07, 00:22 and 00:37 were `SKIPPED-IDLE`.
`gpu_budget.json` W48 shows kaggle 19.82 h, so about 10.2 h are left (the
J33 state line says the same). No open order uses the GPU. J33 is done and
J14's arm is closed. Meanwhile J33 (2) has just shown that the walker cell
works on the pinned triple at about 73 T4-min a seed (`97fc5fb4`). And the
top blocker in `run blocked` is **T2.01, locomotion beats random: FAIL,
frees 25, impl unchanged 43 d**. The free compute for the biggest stall
exists right now, and nobody has been ordered to use it. If the hours pass
unused this is a named failure under card line 6, and it lands on the
milestone that most needs it. (The five Kaggle CPU sessions are full and
correctly unread under ruling 148. That is not the problem.)

**3. (minor, bookkeeping) A failed Colab job is charged as 10.49 h in W48**
(`charged_jobs` `ladder-1795905056`, `ok: False`, colab_failed 10.4908).
It is not Kaggle quota, but 10 hours of a failed session with no ledger
row is the waste S17 exists to prevent. Confirm that S17 covers this case
(a session that ran 10 h and still failed) and is not limited to orphaned
submits.

## The four tools

- `coverage`: the claim-dead rows (shelter, advised-in-words,
  tree-fire-shelter, thermal) are unchanged and already owned by stage-3
  ruling 89 and SH.02's foreclosure. Nothing new.
- `decisions --check`: EXIT 0. D59 is armed (default "nothing changes",
  due 12-16). The CONDUCT-MISFILED? hint on D59 is soft. Its default is
  sensible.
- `champions --check`: the flags are the standing ones (Fast/slow
  BY DECREE with an unreachable arena; ASR and Speaker ID with no arena;
  World VERDICT-UNDECLARED). No adoption or order since 11-27 closes an
  END-FIT row.
- `run verify`: see the verdict above.

## The honest question

Closer, a little. Since the stop lifted, the system produced results that
could have failed and some did. Brain A reproduced *above* the published
band and was recorded as a miss. The kind ruler was frozen and then shown
able to fail. The body's GPU cell was fixed rather than filed. But the count
of demonstrated specs is still 111/270, the earliest stall (T2.01, 43 days)
is not ordered, and the lane is now idle with free GPU hours running out.

## FOR THE DIRECTOR

1. **Order the GPU spend before Saturday 00:00.** The most direct use is a
   pre-registered T2.01 locomotion attempt on the now-working walker cell
   (a published prior is in §29; several seeds; random-policy control).
   That is about 8 seeds' worth of hours. If T2.01 is not ready for a
   frozen rule, write down why and let the hours lapse on the record.
   Either way, the JACK lane needs an advanceable order now.
2. **Order the dead-man repair** in `scripts/regate.sh` (finding 1), and
   clear today's false banner at your sitting.
3. Counter only: `run verify` VENUE UNDECLARED is 266 against a baseline of
   256 ("GREW above baseline"). Ten new specs were registered without a
   venue. One line to whoever registers next. It is not work.

## FOR THE OWNER

Nothing needs you. D59 (the shared usage cap) fires its default
"nothing changes" on 12-16 unless you answer.
