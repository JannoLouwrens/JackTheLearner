# LAB: a brain born knowing that a turn is a turn (`experiments/lab_ringborn.py`; seat: Learning core; no ledger row)

**STATUS: DRAFT 2026-12-27 (LAB). Stamped only if the box pilot says LIVES; no judged cell has run.**

**The bet.** Turned memories (T) doubled his early meals. T must still learn that the sixteen bearings are one lesson, and again after every wipe. Here the weights of the
seat's own net (256 + 256, LayerNorm in the critic) are tied so that turning what he sees and how he moves turns his push, and leaves his value alone, from the first weight on.
Same sizes and arithmetic; 6,333 free weights in the actor. All of them learned by living.

**Prior.** Wang, Walters, Platt (2203.04439, SAC, robot arms): the turn built in beats SAC shown turned memories. Against it: Park (2411.04225, abstract): where a symmetry is only near,
a relaxed net beats an exact one; Chang (2512.00915, abstract): a locally broken symmetry spreads wrong values everywhere. Neither has a needs world, a ring of rays or wiped nets.
Here the turn is only near: arms, touch and ears do not turn with him (nor do they in T).

**Cells.** Round 4's B + K1, world and venue (Kaggle CPU), 200,000 decisions, as `lab_turned.md`.
| arm | seeds | flown |
|---|---|---|
| **E, the turn built in** | 1471–1480 | 10 cells |
| Y, twin that must fail: sight and motion turn, the push does not | 1471–1475 | 5 cells |
| T, turned memories | 1471–1480 | on file, already read; 1471 once more (same program? printed, decides nothing) |
| S, the seat | 1471–1480 | on file, already read |

**Rule** (meals per 1,000 decisions, starvations per 100k, 0–200,000, paired by seed, exact one-sided sign-flip; read once).
- **NOT READ** unless the twin fails: Y under E on 5 of 5 and Y's meals, summed, not above S's.
- **ALIVE** iff E's meals ≥ 1.10 × T's, p ≤ .05, and E's starvations, summed, ≤ T's. · **DEAD** iff E's meals ≤ T's. · **THIN** otherwise.

**Odds** (`odds`, 1,000 draws from T's ten runs; seeds not paired, so slightly careful).
| E's truth against T: meals / starvations | ALIVE | THIN | DEAD |
|---|---|---|---|
| 0.9 × / 1.1 × | 0 | .02 | .98 |
| the same | .02 | .48 | .49 |
| 1.1 × / 0.9 × | .46 | .53 | .01 |
| 1.2 × / 0.9 × | .84 | .16 | 0 |
| 1.3 × / 0.8 × | .98 | .02 | 0 |

**What it may say.** ALIVE: "built in, the turn feeds him faster than shown turned memories do, early in life". It moves no seat: T's and S's runs were seen first, so forge must repeat it on
fresh seeds at 500,000. DEAD: this exact form is closed, a relaxed one stays open by the record. **END-FIT:** serves "still learning on their machines" (fewer weights, no turned copies);
the human-like body is left open: there only left–right is exact, and the same code form ties two sides instead of sixteen. It closes no row.

**Branches.** ALIVE → INBOX: arm E in the forge's next round. · THIN or DEAD → LAB.md, one line. · a cell not whole → its unit once more, once.

**Price.** Two kernels of eight cells, ≈ 7 h each by `lab_turned`'s, 14 kernel-h. **Behind the ordered work:** its waiter asks for a seat only after round 5's six units are home and the swap test is read.
```
JACK_REPO=<clean worktree at PIN> JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/lab_ringborn/wait.log scripts/turned_wait.sh PIN rb
```

## PILOT
(flying)

## RESULT
(empty)
