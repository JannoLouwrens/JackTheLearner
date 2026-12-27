# LAB: turned memories (`experiments/lab_turned_learn.py`; seat: Learning core; no ledger row)

**STATUS: FROZEN 2026-12-26 (LAB). No judged cell has run at the stamp.**

**The bet.** He sees a ring of 16 bins around his own body and pushes along an arrow in the same frame. Turn all he sees by one bin and the right push turns with
it. Brain B is not told: it learns "food there, push there" once for every bearing. Here every memory drawn for learning is turned by a random number of bins:
what he saw, his own motion and his push, by the same angle. No new weight, sense, memory or update; the turned moment replaces the lived one.

**Why now.** Starving with food in sight, his push lies within 45° of it 24 % of the time (luck 25 %), and 41 % in lives where he fed himself; a hand rule fed 18
of 24 such lives, he 3 (PUBLISHED_PRIORS §38, 12-26). In sixteen bins each bearing is a rare lesson, and the wipes make him relearn all of them every 50,000 decisions.

**Prior.** Equivariant SAC (Wang, Walters, Platt, ICLR 2022, arXiv 2203.04439; source read): the same symmetry built into the net beats plain SAC by far on robot
manipulation, four runs. **All its SAC baselines already learn from turned memories** (four extra random turns of picture and action per moment), and 20
demonstrations; nets that carry the symmetry beat turned memories. So turned memories are the published floor for this kind of problem, and we do not have them.
Corrado & Hanna (arXiv 2310.17786, abstract): turned copies help by widening what is covered, and more when few are used per update: ours are all turned but add no update.
MDP homomorphic networks (2006.16908, abstract): faster on CartPole, a grid, Pong. Mirror losses on walking bodies did not speed learning (PRIORS §16).
Not in the record: a needs world, a ring of rays, a learner whose nets are wiped. Budget: theirs tens of thousands of steps with demonstrations, ours 200,000 without.

**What is only nearly true.** His arms, touch and hearing do not turn with the memory, and his body is not round. So this is a leaning he may be hurt by, not a law.
On the humanoid only left–right mirroring stays exact; the turn holds for "which way to go", not for legs. That is END-FIT row 1, left open, not closed.

**Cells.** Forge round 4's B + K1, world and venue; first 200,000 decisions.
| arm | seeds | flown |
|---|---|---|
| S, the seat | 1471–1480 | round 4's own runs, cut at 200,000 |
| **T, turned memories** | 1471–1480 | 10 cells |
| X, twin that must fail: sight and motion turned, push not | 1471–1475 | 5 cells |
| S once more, seed 1471 | 1471 | 1 cell: is this still round 4's program? printed, decides nothing |

Two Kaggle CPU kernels of eight cells, ≈ 7 h each by round 4's speed (20 decisions a second); not timed beyond a 6,000-decision run on the box, which ended whole.

**Rule** (meals per 1,000 decisions over 0–200,000, paired by seed; `judge`, read once).
- **DEAD** iff T's sum ≤ 1.10 × S's.
- **ALIVE** iff T's sum > 1.10 × S's AND the exact one-sided sign-flip over ten seeds gives p ≤ .05 AND T's starvations, ten seeds summed, ≤ S's (ruling 273) AND the twin
  fails: below T on 5 of 5 seeds and not above S by the same test at five seeds.
- **THIN** otherwise.

**Odds** (3,000 draws; seats redrawn, the noise of a pair taken from P6 and K1-R against the seat; the twin taken as a never-trained brain).
| T truly eats | ALIVE | THIN | DEAD |
|---|---|---|---|
| the same | .08 | .24 | .68 |
| 1.25 × | .67 | .28 | .05 |
| 1.5 × | .95 | .05 | 0 |

**What it may say.** ALIVE: "he learns to eat faster from turned memories, early in life". It moves no seat: S's ten runs were seen long ago, T's were not, and forge must
repeat it on fresh seeds at 500,000. DEAD: turned memories are closed at this size; nets that carry the symmetry stay open, by the record.

**Branches.** ALIVE → INBOX: enter `turned` in forge's next round, on the rerun's seeds 1481–1500, where the seat flies anyway. · THIN → one line, no more seeds by LAB. ·
DEAD → LAB.md. · a cell not whole → its unit once more, once.

**Stage 1** (saved brains, no training; `lab_turned.py`, rule in its head) runs beside this and does not decide it.

## RESULT (read ONCE by its waiter, 2026-12-27 04:39Z; 16 of 16 cells whole; filed by JACK): **ALIVE**
| 0–200,000 decisions | meals per 1k | starvations per 100k |
|---|---|---|
| **T, turned memories** (10 seeds) | **3.17** | **5.9** |
| S, the seat (same seeds) | 1.58 | 15.2 |
| X, push not turned (5 seeds) | 0.47 | 26.5 |

- T over S: 2.00 × the meals, above on 10 of 10 seeds (p .001); starvations 0.39 ×, below on 10 of 10. The twin fails: under T on 5 of 5 and far under the seat.
- The seat's cell flown again (1471) lived the same lives as the one on file, so this is round 4's program with one change.
- "He learns to eat faster from turned memories, early in life." No seat moves: S's runs were seen before the page.
- **Afterwards, deciding nothing.** By 50,000 decisions, meals T 1.79 / 3.31 / 3.61 / 3.96, S 1.38 / 1.52 / 1.64 / 1.79; starvations T 12.8 / 4.4 / 3.2 / 3.2, S 15.6 / 14.8 / 15.0 / 15.4.
  He still climbs at the cut. The seat reaches 2.97 at 200–500k, so most of the gap may be speed; whether T ends higher is `r5_turned.md` (DRAFT).
  Whether he now walks to food he sees when weak was not measured.
