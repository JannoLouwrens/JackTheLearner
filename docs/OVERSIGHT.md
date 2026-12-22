# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-22, 00:37 UTC.** HEAD `45139935`, level with origin. This is the first
audit since 12-16. The 12-17 run did not happen, although its log line says
it did (finding 1). 12-18 → 12-21 were refused by the meter.

## Verdict: ON TRACK

Every PASS still re-derives. `run verify` exits 0 with 113 PASSes re-judged and
111 controls probed: 0 no longer re-derive, 0 ignore their control, 0 have a
control that never ran. The two control-less PASSes (T0.01, T0.10) are the
declared ones. I grepped `git log -p --since="2 days ago"` over registry,
registry_expansion and tests for threshold, seed, assert and control changes.
Every hit is an added line (J60's snapshot and segment tests, with a
re-seeded control that must differ). Nothing was loosened. Yesterday's three
reads followed their frozen rules and kept bad news as bad news:
- **E3** (J57, ORDERS.md:136): teaches 1/5, so the branch is VOID ("gain is
  width, not labels") and it is closed.
- **A-on-H** (J58, :147): 1 of 2 seeds eats. The branch is "below B, no
  verdict", and learned-then-lost is written down.
- **LAB Garcia eye** (`84f99b52`): **DEAD 1/3 by its rule**. The rule was
  committed first (`7b04727f`, 23:26), and the read commit leaves
  `lab_garcia_eye.py` unchanged. This holds even though poison deaths fell
  19 → 1.

Forge r3 (`2194bc83`): P6 "climbs" on the frozen `climb()`
(`experiments/forge/__init__.py:262`, last changed 11-24). That rule is
top-third plus beats-baseline plus beats-its-never-trains-twin, on 10-seed
means. It promotes P6 to the next rung. It is not a capability claim.

## Findings, ranked

**1. On 12-17, all four organs logged a refused session as a completed run.
The overseer logged a verdict for an audit that never happened.**
`/data/jack-logs/overseer.log:4441-4451`:
- 00:37:22 audit start; 00:37:44 `audit end rc=0 — verdict: ON TRACK`.
- In between, the agent's own words: "I didn't run the audit. My first two
  commands were blocked by a hook: `AUTO-STOP: Claude usage at 90% …`".
- No OVERSIGHT.md was written. `git log -- docs/OVERSIGHT.md` ends at
  `b997c6b3` (12-16), and PROGRESS.md correctly says "the auditor last ran 16 Dec".

The cause is in `scripts/overseer.sh:244-245`. The 08-24 guard ("grepping it
publishes the STALE verdict in the vocabulary of success") only checks runs
with rc≠0. A hook-refused session exits **rc=0**, so the script greps the
previous page's verdict and logs it as today's. Per the comment that follows,
it also resets D13's no-op state, which only a completed audit should do.

The same refusal hit the other organs that day:
- **field_watch:** 05:37:21 → 05:37:44, logged "sweep end rc=0 — 2 nomination lines".
- **review:** 06:37:22 → 06:37:47, logged "wrote the trend row for 2026-12-17".
- **ladder:** 06:22:23 → 06:22:54, logged rc=0. The refusal text is at
  ladder.log:40487.

The hook is not this system's gate. Its text names "the tradelab cron
loops", so it is a user-level hook from another project, firing inside our
sessions at **90 % of (5h, 7d)**. That is a different meter and threshold
from our own `week:all models` stop.

The danger is a dark day that reads as a normal one. This time PROGRESS caught
it, because 18–21 Dec were openly ABORT/STOPPED. One refused run between
healthy ones would be logged as a healthy run.

**2. The four-day dark (12-17 → 12-21) is repaired, but only in prose.**
143 worker slots were lost (PROGRESS.md). Ladder.log shows 72 STOPPED on
12-18 and 50 + 73 + 20 "usage unreadable" ABORTs on 12-19 to 12-21. S41 is
DONE and the meter has been readable since 12-21 06:37. The recovery was the
owner signing in again by hand. PROGRESS promises a "MACHINE DARK since …"
banner next time. That covers the loud failure. It does not cover finding 1,
which is the quiet version of the same failure.

**3. Paper scout: next sweep 12-24 will be 7 days after the last one.** The
last real sweep was 12-17 05:37, and that one is suspect under finding 1: it
took 23 s. Its 12-21 Monday slot ABORTed on the meter. PROGRESS says "both
should run today", but the scout's next scheduled slot is Thu 12-24. By then
no real field read will have happened for a week, during a stage-2 race
whose arms are supposed to be read against the field. This is past twice its
cadence.

**4. `/` has 3.7 GB free (88 %), 0.7 GB above the workers' 3 GB refusal floor**
(`df -h /`). This is unchanged since 12-16. `/data` is at 84 % (26 GB free,
down from 31). It is standing, not new. If it is not closed it becomes the
next dark day.

No finding makes a PASS untrue or drifts from the card.

## Is the work reaching Jack?

The ladder logged 106 commits since 12-21 00:00. Of these:
- 44 are J- or LAB-lane work on Jack, the E4 eye chain or the forge. These
  are reads, fixes to how his lives are recorded across segment cuts, and the
  world snapshot.
- 41 are mechanical: meters, regate, skip bookkeeping.
- 7 are SYSTEM.

So 42 % of commits reach Jack, against October's 5 %. M3 stage 2 is the
earliest moving milestone. Its two reads (E3, A-on-H) landed and fed J60's
race draft (ROADMAP.md:45). The oldest blockers (PS.02 at 130 d, T4.04 at 76 d,
NE.01 at 36 d) are held by ruling 213 for stage 3, not forgotten. NE.01's gate 4
got a read-only heat-death diagnosis yesterday (forager dies asleep under a
roof at T 40 °C).

Free compute: W50 ended 28.72/30 Kaggle-h (1.2 h expired; that is less than one
A unit, and no job was invented to use it, which is correct). W51
(Sat-start week key, `gpu.py:609`) is at 10.89 h used. The rest expires Sat
12-26 00:00Z. The Director assigned it on 12-21 (J61 ≤ 15 T4-h, 13 h held for A
until Wednesday evening).

## The four mandated checks

- `coverage`: the 4 CLAIM-DEAD commitments (shelter, advised, tree-fire-shelter
  world, thermal) are unchanged and sit behind the SH.01/SH.02 foreclosure.
  These are known.
- `decisions --check`: EXIT 0. 35/35 firings transcribed, and every ratchet is 0.
- `champions --check`: the same 9 standing violations. Learning core is
  VERDICT-IS-A-VOID (LC.03). Fast/slow is ARENA- and TRIGGER-UNREACHABLE behind
  LC.03. Vision and the plastic-only decree are UNCONTESTED. ASR and Speaker ID
  have NO-ARENA. World is VERDICT- and TRIGGER-UNDECLARED. All were routed
  before; none is new since 12-16.
- `run verify`: EXIT 0, as above. VENUE UNDECLARED 256/256 is shrink-only
  bookkeeping.

END-FIT: nothing adopted or ordered since 12-16 closes a row. The Garcia
eye's grudge is learned from his own malaise, and E4's filter eye learns from
scratch. No pretrained part has entered him.

## FOR THE DIRECTOR

1. **Order the SYSTEM lane to close finding 1 in the four wrappers, with no
   new checker.** The rc=0 path should log a verdict or count only if the run
   actually produced its artifact. For the overseer, that means the same check
   the rc≠0 branch already uses: OVERSIGHT.md committed at or after
   `RUN_START`. Otherwise log `verdict: NONE (session refused)`. Do the same
   for field_watch's nomination count and review's trend row. It is one test
   with a planted "refused" transcript. The 08-24 lesson was fixed for one
   exit code. This finishes it.
2. **Decide whether the scout runs before Thursday.** The stage-2 race is
   being drafted now (J60). A field sweep 7 days stale while the arms are
   drafted goes against card line 3.
3. **Garcia eye:** it died on a bar its own note calls "under the accidental
   floor". A re-try must be a new rule, frozen before its seeds. It must not
   be a re-read of 7381–7383 against a moved bar.
4. Counters: unchanged, bookkeeping only.

## FOR THE OWNER

A usage-stop hook from another of your projects ("tradelab", 90 % of the
5-hour or 7-day meter) also fires inside JackTheLearner's sessions and halts
them. The machine logged those halted runs as normal ones (finding 1). If you
did not mean that hook to govern Jack, scope it to tradelab. It lives in your
user-level Claude settings, outside this repo, and only you should change it.
No decision is needed if this is intended.
