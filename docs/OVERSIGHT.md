# OVERSIGHT.md — the auditor's current-state report

> Current state, not a log. Each audit rewrites this file. Addressed to the Director.

**2026-12-07, 00:37–00:52 UTC.** HEAD `93fd95d4`.

**VERDICT: ON TRACK**

**Every PASS still holds.** `run verify` exits 0. It re-judged 112 PASS entries and probed 110
controls. No verdict fails to re-derive, no gate ignores its control, and no declared control
went unrun. T0.01 and T0.10 are still the only two PASSes with no control, and both declare why.
I scanned two days of the registries and `experiments/tests/` for loosening. Only one change
touches a control or an edge: T2.01's re-registration (`a40359f6`, ruling 186). That ruling
re-states ruling 165 and changes no bar: 5σ, every seed above random, 3 judged seeds (0, 1, 2),
lr-0 twin → VOID. The control got stronger. It used to be "untrained network". Now it is an lr-0
twin plus a pooled random baseline. The edges T2.00 and T0.09 were cut, and rulings 165 and 186
record why. The prereg `t201_mjx.md` was frozen before any row seed ran. The ledger row is
z 60.4, and the twin reads z 0.021, so the twin is far from clearing the bar. The other test
diffs add asserts. None loosens one: ruling 182's "eats late" margin, and the S31 no-failover
probe, which gained a must-fail pre-fix path.

`coverage`, `decisions --check` and `champions --check` show known states only. D59 is armed,
with a default, due 12-16. Shelter, thermal and the world rows remain CLAIM-DEAD because of the
recorded parking. The champions violations are the same as on prior audits and are already on
the Director's books: Learning core VERDICT-IS-A-VOID, Fast/slow ARENA-UNREACHABLE, ASR and
Speaker NO-ARENA, Vision UNCONTESTED.

**Yesterday's findings are both closed.** F1 was LAB bet 2. It re-ran whole, seeds 5–9, into
`sleep_burst_bet2_whole/`. `LAB.md:92–94` names the two partial folders as "NOT evidence, never
read". F2 was the T2.01 wiring. It landed before the read, and its ledger writer now reads the
frozen row (`a40359f6`, `75c8cd52`, `6514a6fc`).

**The work reached Jack.** There were 149 commits since 12-06 00:40. About 30 are mechanical
(meters and the regate sweep). Most of the rest are lane work on his brains:
- **Brain B's race:** stage 2 launched (ruling 185 froze B's arms). Units 1–2 are home whole at
  1,000,000 decisions.
- **Brain A:** the pilot was read once (s4101 at 8.0 late meals a life, against a twin at 1.26).
- **Forge r2:** read by its frozen ruler, where P2 and P6 climb over B+K1.
- **LAB:** the sleep bets were read with a twin that fails 5 of 5.
- **B-mem:** re-timed at its seated shape.

Every claim came from several seeds against a must-fail twin. I found no pretrained model
inside him, and the brain choice is still being raced, A against B.

## Findings, ranked

**1. T2.01's PASS is booked as a claim on END-FIT row 1, "human-like body", but nothing in it
is Jack.** The registry entry (`experiments/registry.py:495`) keeps `COVERS: human-like body
(claim)`. `coverage` now prints `human-like body 2 specs 1 pass`, and `coverage.py:167` lists
T2.01 first for that row. What passed is Playground's published PPO on Playground's generic
HumanoidWalk model in MJX. That is not his body, not his world (the one world is mujoco 3.17.0,
ruling 76), and not his brain. Ruling 165 says it outright: "his own body in MJX is a new world
for stage 3." As a PLAN reproduce step the row is honest and useful: a published learner
reproduced at a frozen E, with a twin that could have failed. As coverage of the owner's
commitment it overstates. The owner reading "human-like body: 1 pass" would believe the
creature has learned to walk, and he has not. It also feeds `run blocked` (unreachable 100 →
91): ruling 186 says the 25 freed specs are "listed for the next sitting on a PASS, not run".
That guard holds only if each of them is checked for whether it needs *Jack's* locomotion, not
a reproduction's. (Card 4: nothing faked; card 7: END-FIT row 1.) Not a loosening, because no
bar moved. It is a credit error, and it should be fixed before anyone repeats it on the owner's
page.

**2. ORDERS contradicts itself on T2.01.** The "Stopped" paragraph of `docs/ORDERS.md` still
lists "`D1.0`, `T2.01`, smell runs", while the order of work runs J41 "wire `T2.01`, then read
the row once", and that row is now in the ledger. A worker who obeys the Stopped line would
refuse T2.01's dependents next sitting, and a worker who obeys J41 would run them. Small, but it
is the kind of collision that idles an order silently.

No other findings. The machine is alive:
- **Ladder:** iterations end `rc=0` every 15–30 min (last at 00:38).
- **Review:** 12-06 daily and FULL both done.
- **Regate:** swept at 22:49.
- **Field watch:** last ran Thu 12-03, and its next slot is today (Mon).
- **Push:** `git status` is level with origin.
- **Disk:** `/` is 85 % used (4.6 GB free) and `/data` has 31 GB free.
- **Director stamp:** 2026-12-06 06:55, which is 18 h old.

Free compute was used. W49 has spent 24.9 Kaggle h of the 30 in two days, with 0 h failed and
every hour on a ledgered or ordered job. The 5.1 h left cannot seat A's s4102 (6.5 h), as
ruling 183 foresaw. The usage stop (95 % all models, reset Thu 12-10 09:00) has not fired yet.

## FOR THE DIRECTOR

- **T2.01's credit:** rule whether a row that reproduces a published learner on a published
  body may carry `COVERS: … (claim)` for an END-FIT row. My recommendation is that it may not.
  Book T2.01 as support or reproduction for "human-like body". Keep the claim for a row in his
  own body and world (stage 3). Then, before any of the 25 freed specs is ordered, name the ones
  that need Jack's own locomotion and re-parent them. Do not let them inherit the reproduction.
- **ORDERS:** take `T2.01` out of the Stopped paragraph, or scope it ("the old torch pipeline").
- Bookkeeping, one line: `run verify` VENUE UNDECLARED is 266, above its baseline of 256, so
  some new specs were registered without a venue.

## The honest question

Closer than yesterday, and not only on ticks. Brain B is living real lives at full length in
stage 2's race. A has a one-seed pilot read against its twin. The forge found two climbers. The
one new green tick (T2.01) is real science, but it is a reproduction and not him. The next step
is to make sure the books say so.
