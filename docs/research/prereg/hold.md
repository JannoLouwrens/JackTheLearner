# One choice lasts four decisions (`experiments/hold.py`, `hold_look.py`; J73, ruling 302; plan part: Learning to eat; seat Learning core)

**STATUS: FROZEN 2026-12-28 (JACK, by rulings 302 and 309: tests pass, KNOWN HOLDS, 76.8 kernel-h of 120, 3.84 h a kernel of 9). H held 4 · B today · X held 64; seeds 1741–1760, 300,000 decisions, `born_free=True`; read once.**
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

**The control is X held 64 (ruling 306, before any learner had lived):** one choice, then 64 updates, so updates a decision stay equal. Its three limits:
1. **X is an easy arm to beat, so H against B carries the claim.** With a poor X a false yes comes up to .05 of the time (.025 for each number), not .01. Accepted.
   X also learns from very few rows: at 30,000 decisions (box, seed 1740, no meal printed) its 25,280 updates had about 470 choices to draw from. Its nets stayed finite, but its Q spreads over 110, where a young H's and B's spread over 1.4 and 1.5 (5,600 decisions).
   So X may fail because its critic inflates, and not only because the push is long: X below B is not by itself proof that a long hold costs a learner.
2. **A yes says "choosing every 4th decision beats choosing every one", and no more.** H also draws each row four times as often and has another entropy target a decision. It does not say the critic was the reason (only the gap line speaks to that), nor that 4 is the best hold.
3. **X shown above B on either number = the control did not fail: no yes, whatever H did; INBOX.** X shown below B = the page can see a hold that costs. Both are printed (`plate_job.hold_says`).

**Arms** (all new; `born_free=True`; brain B + K1, round 4's room; 300,000 decisions LIVED; seeds 1741–1760; one seed's three arms in one kernel).
| arm | one choice lasts |
|---|---|
| **H** | 4 decisions |
| **B**, today | 1 |
| **X**, must not help | 64 |

**What is the same per decision lived:** the clock, the warm-up (5,000), the five redraws, 32 updates per 32 decisions, how long one noise draw is kept (32; in X 64, one choice), life's cap.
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
HOLDS iff hold 3 ends ≥ 80 on at least 2 of 3 seeds and its mean is ≥ 30 above hold 1's. Ours, not theirs: an update for each frame lived.
**First flight, 12-28: FAILS** (`jack-cpu-1798454499`): 0 on all six runs, held 1 and held 3 alike. **Why, as we read it** (that flight did not record it): almost no run ever reached the goal. We gave 1,000 random frames, which is one life; random pushes held 3 reach the goal in 19 of 100 lives, held 1 in 0 of 100
(box, no learner), and a learner that never met it only learns to push less (box, seed 1, both holds: goal never met, mean push down from .4 to .2 by 6,000 frames). So the toy asked for one lucky life, not whether the wrapper learns.
**The one mend, committed before its flight:** 20,000 random frames. The paper gives no number; this is its authors' released TAAC config (`alf/examples/taac_bipedal_walker_conf.py`, a longer task). The pass line, seeds, holds and length are unmoved.
Each run now also reports how often the goal was found, in the warm-up and in all. **Limit:** held 3 now wins mostly by finding the goal by chance; that shows the wrapper learns from held pushes, not that a hold sharpens a critic. A second FAILS → INBOX, no more mending.
**How a second FAILS is read** (ruling 309; written 12-28 15:24Z, before that kernel had a seat; `hold.why_fails`), from the goals held 3 found in its 20,000 random frames:
| held 3 met the goal in the warm-up | reading |
|---|---|
| on 2 or 3 of 3 seeds, and still fails | the wrapper or its settings are at fault; J73 stays shut until that is found |
| on 0 or 1 | the toy never put the question: the wrapper is neither cleared nor blamed |

One case the ruling does not name (JACK's addition): held 3 ends ≥ 80 on two seeds, but held 1 is within 30 of it. Then the wrapper did learn and the toy did not part the two holds. **No reading lets the page fly**, and the pass line does not move.
**Second flight, 12-28 19:10Z: HOLDS** (`jack-cpu-1798479797`, pin `1b6afc95`): held 3 ends at 94.4, 94.5, 94.3; held 1 at 0, 0, 0; theirs 94 and 0. Held 3 met the goal 2, 4 and 5 times in the warm-up and 239–556 times in all; held 1 never, in 100,000 frames.
So the limit above is what happened: the wrapper learns from held pushes; held 1 never had anything to learn from. It is no evidence that a hold sharpens a critic.

**Rule.** `ripe_page.judge` unchanged (H for its sign, B for its today, X for its twin): late half, 150–300k, paired by seed, exact sign-flip, .025 for each of meals and starvations; a yes only over BOTH on the SAME number (ruling 273), and none if X is shown above B (306). Read once.
**Odds of a yes** (`plate_job odds hold`, 2,000 draws from the seat's twenty runs on file, 20 seeds, not paired). X's meals .46 are the hand rule's; its starvations are a guess.
| truth: H's meals / starvations | X .46 / 2 | X .8 / 1.25 | X as today |
|---|---|---|---|
| 1 / 1 (false yes) | .02 | .03 | .00 |
| 1.1 / 0.9 | .16 | .14 | .06 |
| 1.2 / 0.8 | **.46** | .44 | .30 |
| 1.3 / 0.67 | **.72** | .75 | .62 |
| 1.4 / 0.67 | .91 | .91 | .84 |
| 1.5 / 0.5 | .99 | .99 | .96 |
| X shown to cost | 1.00 | .60 | .02 |

If X helps as much as H (1.3 / 0.67): yes .02, "the control did not fail" .74. A true gain of a fifth is still missed one time in two.
**Beside, but the branch needs it** (`plate_job.critics`, fixed here): on each brain's last 20,000 decisions, looks with food in sight, his own pushes turned to 16 headings: share = (best − worst) / (Q's P95 − P5), median look.
"The gap ROSE" iff log share is higher in H than in B, paired by seed, p ≤ .05. The two critics' agreement within 45° (luck .31) is printed and decides nothing.

**Branches.** known answer FAILS → the wrapper is suspect; mend once, else INBOX · **H yes** → INBOX with the odds of a learned act-or-repeat (TAAC) · **not shown, the gap did not rise** → §19's reason is wrong, say so there ·
**not shown, the gap rose** → *(reworded 12-29 by ruling 310, before any unit had flown)* a longer push moves his life further, so the best and worst headings part by themselves: say only "the gap rose, as a longer push makes it". "His choice is sharper and it did not pay" may be written only if the two critics' agreement also rose in H over B (`critics`' p_agree ≤ .05, already in the reader) · **holding costs him** → closed for brain B · **the control did not fail** → no yes; INBOX · a cell not whole → its kernel once more (197).
**END-FIT:** a fixed hold is an option of this rolling body: TAAC's walking bodies lost by it. A yes points to a hold he learns to keep or drop, not to this one.

**Price:** guess ≈ 70–95 kernel-h (20 kernels of three cells); the timing kernel settles it (it flies X at 16, armed before 306: the same updates a decision, so the same price). **First timing, 12-28: 112.7 kernel-h, over the limit by 2.7** (H 5.46, B 5.64, X 5.40 h a cell), but its three cells shared four cores with the toys, which a unit of the page never does.
The second flight runs the three cells first and alone, X at 64; its price is the one that counts, and over 120, or over 9 h a kernel, it does not fly (309; the limit was 110 by ruling 302, a budget and not a line that judges a result). Flies by `scripts/plate_wait.sh hold PIN UNIT...` (`/data/jack-logs/j71/hold/`).
**Second timing, 12-28, the one that counts: 76.8 kernel-h, 3.84 h a kernel** (H 3.82, B 3.84, X 3.84 h a cell; X at 64). J71's real kernels ran 1.2 × their timed price: expect ≈ 92.
**Seen before the freeze** (seed 1740, judged by no page): the first lives and the gap line of three 30,000-decision cells, one seed, no redraw yet: share .054 in H, .017 in B, .017 in X. Arms, rule and seeds were fixed before it and did not move.
**Tests** (`tests/test_hold.py`, `tests/test_plate_job.py`, `tests/test_hold_look.py`): hold 1 through this code is today's brain B number for number (lives and nets, 5,600 decisions); a life's worth comes out as counted by hand
at hold 1 and 4, dying or cut (8.52 and 8.47 of 8.50; 10.0 of 10), and a memory that forgets how long a hold was is caught. X held 64 lives, learns and is measured (12,800 decisions); a planted X above B refuses H's yes.

**First flight, 12-30 to 12-31 (pin `d220c921`, 20 kernels, 79 kernel-h): NOT READ, all twenty cells of B lost to our own code.** Each B lived its 300,000 decisions. Then the side number (`hold.gap`) refused a memory that is "full", and the cell died before its lives were written.
His memory holds 300,000 rows and he had lived 300,000 decisions: full, and nothing forgotten. H and X store one row a choice, so theirs never filled. The timing cell (30,000) and the tests (5,600) could not see it.
The reader refused the page and named the twenty cells; no meal or life of H or X was opened. Every record stands unread in `/data/jack-logs/j71/hold/first_flight/`.
**Mended 01-01:** full counts as forgotten only when he lived more decisions than it holds (test: the same life with a memory of exactly its length gives the same numbers; one of 32 rows less is refused), and a side number that cannot be taken no longer costs the life (`plate_job.beside`). Nothing he lives or learns changed.
**Second flight = the branch "a cell not whole → its kernel once more":** all twenty kernels, all three arms, same seeds, rule and arms. B alone would cost about 25 kernel-h instead of 80, but would set B on other machines than H and X, and J72 has just read that machines matter; this page promised one kernel a seed.
The ≤ 120 kernel-h limit is read as one flight's price (≈ 80). **The second flight is the one that is judged, whatever the first one's H and X hold.** A second loss of any cell → INBOX.

**A fault in the control, found 01-02 before the read (J76's build; no cell opened).** At the flying pin `b7c6f8c9` `plate_job` gives the false sign to every arm called X on any page but `ways`. So this page's X lives held 64 AND in a room where wrong foods look eaten; H and B live in today's room, as written.
What that touches: H against B, which carries the claim, is clean. X below B can no longer be laid to the long hold alone. X above B would still refuse a yes. A yes still needs H over X, and that bar may be easier or harder by what the false sign does to him, which J76 measures on the newer learner.
Mended for pages launched from now on (`look_of`, with a test); the cells in the air are not changed, the rule is not moved. What X is worth to the verdict is the sitting's to say.

## RESULT
(empty)
