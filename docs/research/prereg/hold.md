# One choice lasts four decisions (`experiments/hold.py`, `hold_look.py`; J73, ruling 302; plan part: Learning to eat; seat Learning core)

**STATUS: DRAFT 2026-12-28 (JACK). Built and tested; not frozen, because its control as ordered does not have to fail (below).**
**TIMING GRANTED by order J73 (ruling 302): one kernel, one 30,000-decision cell of each arm (seed 1740, judged by no page) and TAAC's Mountain Car as the known answer.**

**Question.** His critic rates the best and the worst of 16 headings only 2–4 % of Q's spread apart. If a push lasts four decisions, a wrong one costs more, so the critic has more to tell apart. Does he then eat more or starve less?

**Prior** (PRIORS §19). With short decisions a critic cannot rank actions (Tallec 2019). SAC with every push held 3: small tasks .64 → .84, walking bodies .89 → .70 (TAAC, 2104.06521).
A hold of random length with a target for every length beats a fixed one on robot arms (SEAR, 2603.01891); it is not built here. **Forecast: ≥ 1.25 × one time in four.**

**Step 1, no learner** (`hold_look.py`, rule committed first at `00922370`, read once; 8 fresh worlds × 4,500 decisions; the hand rule looks every decision, its push is taken every H-th).
| held for | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| meals | 153 | 163 | 157 | 156 | 136 |
| kept | | 1.07 | **1.03** | 1.02 | **.89** |
| starved | 1 | 1 | 1 | 1 | 1 |

**K = 4**: holding does not cost him his aim. But **held 16 he keeps .89, not < .80: arm X as ordered is no must-fail arm.** If X also helps, the rule below says "helps, but not shown" and H is lost for no reason.
**Is there a hold that must fail?** (second look, its rule committed after that read and before its lives, 8 other fresh worlds): held 32 he keeps **.81** (125 of 155), held 64 **.46** (71; under H 1 in 8 of 8 worlds). By that look's own rule 32 does not stand.

**Choices for the control (mine first; not a worker's to take, ruling 114).** 1. **X held 64**: the one hold shown to cost aim. Built: one choice, then 64 updates, so updates a decision stay equal.
2. X held 16 as ordered: it may well help too, and then a true H is read "helps, but not shown". 3. No X, H against B alone: cheaper by a third, but nothing in the page has to fail.

**Arms** (all new; `born_free=True`; brain B + K1, round 4's room; 300,000 decisions LIVED; seeds 1741–1760; one seed's three arms in one kernel).
| arm | one choice lasts |
|---|---|
| **H** | 4 decisions |
| **B**, today | 1 |
| **X**, must not help | 16 as ordered, 64 proposed: OPEN |

**What is the same per decision lived:** the clock, the warm-up (5,000), the five redraws, 32 updates per 32 decisions, how long one noise draw is kept (32), life's cap.
**What a hold changes:** pay is summed with γ inside the hold and the next value is taken times γ to the power of the decisions really lived, so a hold cut by death or by the cap is exact.

| ours beside theirs | TAAC's SAC-Nrep | ours |
|---|---|---|
| hold | 3 (5 on terrain and driving) | 4 |
| updates | one a frame; not said for held frames | one a decision lived, so 4 on each choice: a row is drawn 4 × as often as today |
| discount in the hold | not said | γ^i, exact |
| γ, learning rate | .99, 1e-4 (small tasks) | .995, 3e-4 (his) |
| redraws, critic LayerNorm, held noise | none | his, unchanged |
| entropy target | log(.2) a push number | −1 a push number for each CHOICE: a quarter as much a decision |

**Known answer, in the timing kernel** (`hold.known`): Mountain Car, TAAC's Tables 5–6 settings, 3 seeds × 100k. Theirs (Figure 9): hold 1 stays at 0, hold 3 is at 94 on all three seeds from 70k on.
HOLDS iff hold 3 ends ≥ 80 on at least 2 of 3 seeds and its mean is ≥ 30 above hold 1's. Ours, not theirs: 1,000 random frames first; an update for each frame lived.

**Rule.** `ripe_page.judge` unchanged (H for its sign, B for its today, X for its twin): late half, 150–300k, paired by seed, exact sign-flip, .025 for each of meals and starvations; a yes only over BOTH on the SAME number (ruling 273). Read once.
**Odds:** `ripe_look.md`'s table holds (same rule, seat, length and 20 seeds): .01 if nothing helps, .29 at 1.2 / 0.8, .63 at 1.3 / 0.67, .98 at 1.5 / 0.5. If X helps as much as H: ≈ .02.
**Beside, but the branch needs it** (`plate_job.critics`, fixed here): on each brain's last 20,000 decisions, looks with food in sight, his own pushes turned to 16 headings: share = (best − worst) / (Q's P95 − P5), median look.
"The gap ROSE" iff log share is higher in H than in B, paired by seed, p ≤ .05. The two critics' agreement within 45° (luck .31) is printed and decides nothing.

**Branches.** known answer FAILS → the wrapper is suspect; mend once, else INBOX · **H yes** → INBOX with the odds of a learned act-or-repeat (TAAC) · **not shown, the gap did not rise** → §19's reason is wrong, say so there ·
**not shown, the gap rose** → his choice is sharper and it did not pay · **holding costs him** → closed for brain B · a cell not whole → its kernel once more (197).
**END-FIT:** a fixed hold is an option of this rolling body: TAAC's walking bodies lost by it. A yes points to a hold he learns to keep or drop, not to this one.

**Price:** guess ≈ 70–95 kernel-h (20 kernels of three cells); the timing kernel settles it. Limit 110 (ruling 302). Flies by `scripts/plate_wait.sh hold PIN UNIT...` (`/data/jack-logs/j71/hold/`).
**Tests** (`tests/test_hold.py`, `tests/test_plate_job.py`, `tests/test_hold_look.py`): hold 1 through this code is today's brain B number for number (lives and nets, 5,600 decisions); a life's worth comes out as counted by hand
at hold 1 and 4, dying or cut (8.52 and 8.47 of 8.50; 10.0 of 10), and a memory that forgets how long a hold was is caught.

## RESULT
(empty)
