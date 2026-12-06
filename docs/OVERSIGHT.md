# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-06, 00:37–00:55 UTC.** HEAD `2db6ecf8`.

**VERDICT: ON TRACK**

**Every PASS still holds.** `run verify` exits 0: no gate ignores its control,
no declared control went unrun, every gate replays; T0.01 and T0.10 remain the
two declared no-control PASSes. The loosening scan (`git log -p --since="2 days
ago"` over both registries and `experiments/tests/`) shows only added lines —
no `-` line matches a threshold, seed, assert or control. The new asserts tighten:
ruling 182's "eats late" needs ≥ 2× twin AND ≥ twin + 1.0 (stricter than the
proposed "> twin", tested as such); the T2.01 row reader keeps 5σ + all-seeds +
lr-0-twin→VOID, and the all-seeds rule has a test that it alone can refuse.
No edge was cut, no seed count fell.

`coverage`, `decisions --check`, `champions --check`: known states only. One
armed decision (D59, default stated, due 12-16). Shelter/thermal stay
CLAIM-DEAD by the recorded stage-3 parking. The champions violations
(Learning core VERDICT-IS-A-VOID, Fast/slow ARENA-UNREACHABLE, ASR/Speaker
NO-ARENA, Vision UNCONTESTED) are unchanged from prior audits and already on
the Director's books.

**Yesterday's findings:** F1 (pilot waiter read the wrong log) fixed at 20:09
(`5add3a4c`, the gate now reads `.try.log`; row_s0 pushed 00:07Z). F3 (false
skip-commit text) fixed by S30 (`e5e82949`). F2 (LAB bet 2) is **not** fixed —
finding 1 below.

**The work reached Jack.** 132 commits since 12-05 00:40: ~80 lane work
(J/JACK/FORGE/RESEARCH), 30 mechanical meter/regate, 6 SYSTEM, 5 Director
answers; 21 touched his body/forge/in-world code. Real verdicts landed and
were honest: J38 eye race read once → NOT_SHOWN_WIDTH (bins16 holds by
verdict); J42 B-7d **reproduced** the published band (−171.7 in −190.9..−154.5)
— PLAN's reproduce-first step done; T2.01 pilot read JUDGEABLE_AT_E by its
frozen rule, `t201_mjx.md` frozen before any row seed ran; forge r2 frozen
then launched, 4/10 units home whole, no score looked at. W49 Kaggle: 15.0 h
used, 0 failed, in a day.

## Findings, ranked

**1. LAB bet 2 has now failed to complete three times, and two of the three
left no record.** Ruling 176 ordered all of seeds 5–9 re-run DETACHED. The
lab slot (ladder.log 33723–33731) started 23:07, found the CPU day cap spent
(46,061 s vs 34,560 s), queued the launch "at 00:01Z" from inside its own
session, and ended `rc=124` at 23:57. The launch never happened:
`/data/jack-logs/lab/sleep_burst_bet2_whole/` is empty and its log holds only
the 23:08:45 `LAUNCH` line; no `sleep_burst` process is alive at 00:38. Three
partial folders now exist — `sleep_burst_b2/` (12-04, 3 seeds),
`sleep_burst_bet2/` (12-05 11:07Z, 4 seeds incl. `ctrl_s8`, never journalled
— the slot itself says "no journal or notebook entry"), and the empty
`_whole/`. The slot also found that `sleep_burst` silently reuses any result
file already in `--out`. So a future slot pointing at the wrong folder gets a
mixed read with no error — exactly the partial-evidence read the order forbids.
Not a loosening; a repeated stall with a trap beside it. (Card 4.)

**2. T2.01's row is running on Kaggle, but nothing can write its verdict to
the ledger.** ORDERS line 148/152: the drop-in spec `t201_row_spec.py`
(`0646dfea`) is built and tested but NOT wired; `run T2.01` — the only ledger
writer — still trains the OLD torch Gym-Humanoid pipeline (~6 GPU-h), which
is not what `t201_mjx.md` froze. INBOX 12-05 19:30 routes this to the
sitting. It matters because T2.01 is the top blocker (`run blocked`: frees 25,
blocks 38, impl unchanged 46 d). Two risks: the row comes home and its result
waits on wiring; or something runs `run T2.01` and writes a ledger row from the
superseded pipeline. Wiring has to land before the read, and the wiring
commit must show the bar is byte-for-byte the frozen one. (Card 4, 5.)

No finding on drift: no pretrained model inside him in yesterday's diffs, the
architecture choices still go through races (eye race, forge r2, A vs B), and
every claim came from several seeds.

## FOR THE DIRECTOR

- **LAB:** order the bet 2 re-run through the house detached launcher
  (`admit_detached`, which waits out the day cap) — not through a
  session-held timer — into a NEW empty `--out`, seeds 5–9. Name the two
  partial folders as not-evidence in `LAB.md` in the same commit. A slot that
  cannot launch writes that in the journal; it does not end silent.
- **T2.01 wiring:** rule on the 19:30 INBOX line this sitting. Wire
  `t201_row_spec.py` into `run T2.01` before any row seed is read, and record
  that the bar is unchanged from `799ea9c0`.
- Bookkeeping only: `run verify` VENUE UNDECLARED 266 over baseline 256.

## The honest question

Closer. Yesterday produced verdicts, not just ticks: a published learner was
reproduced inside its band, a race was honestly lost (eye width), and the
walking row — the body every other skill waits on — is on a GPU under a bar
frozen before it ran. The gap between "the row passes" and "the ledger knows
he walks" is finding 2, and it should close before the row comes home.
