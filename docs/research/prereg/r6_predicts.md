# Forge round 6: brain B that also predicts what comes next (`experiments/predicts.py`, page `predicts` of `experiments/forge/plate_job.py`; J74, ruling 305; plan part: His brain; seat Learning core)

**STATUS: HELD 2027-01-02 by the Director (ruling 319), blind: two of its twenty units flew (11 home, 12 in the air), none was opened.** It asks for a gain over a learner that lost its seat on 01-01 (turned memories: 1.36 × meals, .37 × starvations). The two units are kept and never read as a result. The question is asked again on the new seat (J77).
(was: **STATUS FROZEN 2026-12-29 by the Director (ruling 311): choice 3, all TWENTY seeds (1781–1800), four arms, 300,000 decisions, `born_free=True`; read once.** The price limit for this page is 170 kernel-h; a gain of a quarter is still missed about one time in two, so NOT SHOWN is never written as "no better".)
**TIMING GRANTED by order J74 (ruling 305): one kernel, one 20,000-decision cell of each arm (seed 1801, judged by no page), at most an hour.**

**Question.** Does teaching brain B's own encoder to predict his next moment make him eat more or starve less? If yes, brain A must beat THIS arm, not plain B.

**Prior** (PRIORS §1). On vectors most of a world model's gain comes from the prediction loss, not from planning (MR.Q 2501.16142; Ni 2401.08898). Bolted onto SAC's own layers it ruins SAC (2606.18469); in an encoder of its own it works.
None of this was tested with needs, or with a brain redrawn every 50,000 decisions. **Forecast: P(≥ 1.25 ×) = one in five.**

**Arms** (all new; `born_free=True`; round 4's room and B + K1; 300,000 decisions; seeds 1781–1800; one seed's four arms in one kernel).
| arm | what it is |
|---|---|
| **P** | B on one shared encoder that also learns to predict its own next latent |
| **E**, the control | the same encoder, net, draws and updates, without that loss |
| **B**, today | the seat as it is |
| **C**, plain variation | C5's settings (lr 4.27e-4, tau 3.67e-3, warm-up 2,500), as the charter asks of every round |

**Ours beside theirs** (theirs = Ni's "ZP, l2, slow-copy target", read in their code, `twni2016/self-predictive-rl` @ `dcf9fc7c`)
| | theirs | ours |
|---|---|---|
| learner | TD3, 500k steps, one update a step | SAC, 300k, one update a decision, K1's redraws |
| heads / encoder / next-latent net | 512 / 2 × 512 → 50 / 2 × 1024 | 256 / 2 × 256 → 50 / 2 × 512: the same proportions at B's width |
| loss | 10 × squared miss, SUMMED over the 50 | the same |
| target | slow copy, tau .005 | the same (the critic's own slow copy) |
| who else teaches the encoder | the critic AND the actor | the critic only; the actor reads it (SAC-AE, DrQ) |
| learning rate, batch | 1e-4, 512; the loss has its own batch and step | 3e-4, 256; one batch, one step |
| activations, weights | ELU, orthogonal | the same in the encoder and the next-latent net; the heads are B's own |
| size of the reward | MuJoCo's, returns in the thousands | his: Q spreads over 2–6 while he is young |

Half size because of the machine: one core of this box needs 46 ms an update for B, 65 for E, 82 for P; at their full size 88 and 147, which would put a 300k cell past a kernel's 11 hours.
**The last row matters.** The same weight 10 stands beside a far smaller critic loss here, so I looked before proposing it: box, one unjudged seed (1802), 12,800 decisions, no meal or life printed.
| | P, taught | E, untaught |
|---|---|---|
| pull on the encoder: critic's / prediction's | 8.4 / 52 | 5.1 / – |
| directions the 50 numbers use (1 = collapsed) | 13.9 | 2.5 |
| miss of the guess, over that of "nothing changes" | .38 | (never taught) |
| Q's spread; best less worst heading, as a share of it | 5.6; .047 | 2.4; .023 |

The loss pulls six times as hard as the critic, does not silence it, and does what it should: a richer inner picture that foresees. One seed, young nets: no word on meals. Weight 10 stays, as published; no other weight was tried in his world.

**Rule.** `ripe_page.judge` unchanged (P for its sign, B for its today, E for its twin): late half, 150–300k, paired by seed, exact sign-flip, .025 for each of meals and starvations.
A yes only over BOTH B and E on the SAME number (273), and only if P's sum on that number is also better than C's (charter). Read once.
Beside, deciding nothing: E over B (what the extra layers alone do); how many directions the latent uses; whether P's guess beats "nothing changes".

**Odds of a yes** (`plate_job odds predicts`, 2,000 draws from the seat's twenty runs on file, not paired; C as the seat).
| truth: P's meals / starvations | E's | 20 seeds | 14 | 13 | 10 |
|---|---|---|---|---|---|
| 1 / 1 (false yes) | 1 / 1 | .00 | .00 | .00 | .00 |
| 1.1 / 0.9 | 1 / 1 | .06 | .04 | .04 | .03 |
| 1.25 / 0.8 | 1 / 1 | **.46** | .28 | .27 | .17 |
| 1.25 / 0.8 | .9 / 1.1 | .60 | .40 | .38 | .26 |
| 1.4 / 0.67 | 1 / 1 | **.86** | .65 | .60 | .44 |
| 1.5 / 0.5 | 1 / 1 | .98 | .93 | .90 | .76 |
| 1.4 / 0.67 | 1.4 / 0.67 (the layers, not the loss) | .03 | .03 | .03 | .02 |
| 0.7 / 1.4: "predicting costs him" | 1 / 1 | .94 | .82 | .77 | .62 |

So NOT SHOWN will not mean "no better": a gain of a quarter is missed about one time in two at 20 seeds.

**Price, timed 12-28 (Kaggle, seed 1801, four cells of 20,000, all whole): 8.15 h a kernel, 163 kernel-h for 20 seeds: over 110.** Hours a cell: P 8.15, E 7.67, C 7.35, B 6.74.
The 5,000 decisions of warm-up are already taken out. J71's real kernels ran 1.2 × their timed price because its timing left them in (30,000 / 25,000 = 1.2): do not add that 1.2 × here.
Same kernel, his inner picture (one seed, judged by no page; the slot that checked the records also saw some of its lives and meals, and no choice here rests on them): P uses 13.6 directions and misses .38 of "nothing changes"; E uses 3.2. The loss now pulls about as hard as the critic (76 against 61), where the box's younger net had 52 against 8.4.
**Choice for the sitting:** 1. **14 seeds, 114 kernel-h** (over 110, under the 120 that J71 and J73 were given). 2. 13 seeds, 106: the largest page inside 110. 3. 20 seeds, 163: the only size that sees a gain of a quarter about half the time. 4. Not before J71 and J73 are read. Fewer seeds need the page's seeds, the unit count and the waiter's last unit changed before the stamp.
Dropping C saves nothing: a kernel lasts as long as P.

**Known answer: NOT RUN, and the sitting should know it.** The published one (hopper-stand 951 with the losses, 365 without) is MR.Q's: another learner, with reward and ending losses beside the prediction.
Ni's own (Walker with 256 useless numbers, 0.5k → 3.6k) needs 1.5M steps a run. What stands instead is a planted world: four numbers moved by his push among 118 of noise, no pay. The taught net foresees better than "nothing changes", the untaught one does not.
That shows the loss works, not that this learner gains from it anywhere. **NOT SHOWN or a cost therefore says "this build did not help him", not "prediction does not help".**

**Branches.** yes → INBOX: A must beat P; the Learning core is asked again at 500k beside turned memories · ABOVE TODAY, NOT SHOWN TO BE THE LOSS → the extra layers may be the gain; INBOX · ABOVE BOTH, NOT ABOVE PLAIN VARIATION → no yes ·
NOT SHOWN → A's case stands as it was; no seat · PREDICTING COSTS HIM → closed at this weight; the look above says whether the critic was drowned · a cell not whole → its kernel once more (197).
**END-FIT:** closes no row. An encoder taught by prediction needs no words, names or adults, and carries to any body.

**Tests** (`tests/test_predicts.py`): P with weight 0 is E number for number · the loss moves the encoder and its own net, never the heads, never the slow copy · the actor cannot move the encoder and always acts through the critic's ·
a redraw takes all of it · it learns to foresee the planted world · each arm lives through `cell()`, and a record of another learner is refused · planted reads give each verdict.

Added 01-02, page flying and unread, nothing in it moved: at the flying pin all four arms lived 5,600 decisions, learning on, in a memory exactly full at the end (P once more with a third forgotten and a redraw). Every record was whole, side numbers too.
So what cost J73 its first flight does not happen here. Not covered: 300,000 decisions, their hours and memory on the kernel.

**Launch, after the stamp is pushed:** `scripts/plate_wait.sh predicts PIN UNIT`, one unit a call, from a clean worktree at the pin; results in `/data/jack-logs/j71/predicts/`.

## RESULT
(empty)
