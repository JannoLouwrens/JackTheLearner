# Forge round 5, arm H: some lives begin in his own stored hungry moments (`experiments/forge/r5_hard.py`; seat: Learning core)

**STATUS: DRAFT 2026-12-27 (J71; ruling 295: paper only). E1 has no verdict, so nothing yet says this is the right cure. Nothing is flown, and the world option is not built.**

**Question.** He starves with food in sight. Does living more of those moments teach him the way out, seen in ordinary lives?

**Prior.** Published (PRIORS §17, §21): restarts from a learner's own stored states help about half the time (.36 → .99 on one arm task, level on two; SAC
helped in an ant maze, worse in Fetch). Share of starts .1–.3 harmless, .5 worse (p .044); drilling one narrow moment lost games. No survival agent, and
nobody with nets redrawn every 50k. Ours: dry, he feeds himself in 3 of 24 lives.

**Cells.** All new: `born_free=True` (288), today's room, 500,000 decisions, the working brain of the stamp day (B + K1 today; if turned memories take the seat, B + K1 + T in all three arms).
| arm | seeds | 
|---|---|
| **H**: 20 % of starts, drawn by a stream of its own, begin in a stored hungry moment | 1501–1520 |
| **F**, the twin: the same share begins in a stored FED moment (the decision after a meal), energy lowered to the same number | 1501–1520 |
| **S**, the seat: no practice | 1501–1520 |

- **Stored:** the whole state of body and room (places, speeds, food clocks, health) as his energy falls through the band, once a life, from ordinary lives only; the last 64; drawn evenly. One a life, so no near-copies. Until one is stored, starts are ordinary.
- **The band is measured first** (box, ≤ 15 CPU-min, no training): saved brains play on from their own moments at energy .5, .4, .3, .2; the one he survives nearest to half the time is used, a tie takes the lower. Not run: it waits for the sitting.
- **A practice life ends at his first meal, his death or the 9,000 cap.** A meal cuts it, it does not kill him: the learner is told "cut", as at the cap. Nobody steers (284).

**Rule** (late half, 250–500k, ORDINARY lives only: practice lives leave the counts and the decisions; paired by seed, exact one-sided sign-flip; read once).
"Longer" = starvations per 100k lower at p ≤ .05, summed ≤ 0.67 ×, meals per 1k, summed, not below.
- **HARD STARTS KEEP HIM ALIVE** iff H is longer than S, and H's starvations are under F's at p ≤ .05.
- **PRACTICE KEEPS HIM ALIVE, WHICH KIND NOT SHOWN** iff only the first holds.
- **HARD STARTS COST LIVES** iff H starves more than S, p ≤ .05. Else **NOT SHOWN**.
- Beside, deciding nothing: whether F is longer than S; how often practice lives were fed, by 50k; practice starts per seed; how many decisions they took.

**Odds** (`r5_hard odds`, 400 draws from the seat's twenty late halves on file; seeds not paired, so slightly careful).
| truth: H, then F, against the seat (meals / starvations) | hard starts | kind not shown | not shown |
|---|---|---|---|
| nothing helps | .00 | .01 | .95 (.04 "cost lives") |
| H 1.05 / 0.8; F 1 / 1 | .10 | .07 | .83 |
| H 1.1 / 0.67; F 1 / 1 | .43 | .09 | .48 |
| H 1.2 / 0.5; F 1 / 1 | **.95** | .02 | .04 |
| H 1.2 / 0.5; F 1.1 / 0.75 | .70 | .25 | .05 |
| both 1.2 / 0.5 | .06 | .90 | .04 |
| H 1.0 / 0.5; F 1 / 1 | .52 | .01 | .48 |

The last row: if he starves half as often but eats the same, "meals not below" is a coin toss. The order fixed that clause; only a sitting may move it.

**The weak point is the dose** (`r5_hard dose`; inferred from the seat's files and `hand_over`'s dry lives, at one start in two fed).
| share of starts | practice lives in 500k | hungry meals | of all he lives |
|---|---|---|---|
| 10 % | 9 | 4 | 0.6 % |
| **20 %** | **17** | **9** | **1.2 %** |
| 30 % | 26 | 13 | 1.8 % |

He lives only about 86 lives in 500k, and already starves about 56 times in them. Seventeen more hungry moments, half of them spent before the late half begins, are few.
**My forecast, before any cell: starvations 0.85–1.0 ×, so a yes about one time in ten.** The published share is of starts; ours are long lives and short practice, so 20 % of
starts is about 1 % of what he lives. Whether starts or decisions is the unit that counts, the record does not say.

**Price.** 60 cells, 15 Kaggle CPU kernels of four, one arm set of a seed never split. A seat cell's kernel took 6.4 h (r4, one read off file), so ≈ 96 kernel-h; cap 10 h, so 150 at worst.

**Choices for the sitting (my pick first).**
1. **Do not buy it at this dose.** Measure the band, then ask it at 20 % of DECISIONS (≥ 150 starts; §17), F at the same dose. That is outside J71's "of STARTS", so it is not the worker's.
2. Buy it as written: 96 kernel-h for a one-in-ten yes.
3. Wait for E1 (`e1_known_again.md`, ≈ 20 box-minutes): if his critic knows the way, this page is the wrong cure.

**Branches.** hard starts → INBOX, the sitting rules the seat. · kind not shown → practice helps; the cheaper twin (needs lowered after a meal) is asked next. · NOT SHOWN → at this dose no large gain; a gain of a fifth would be missed four times in five. · cost lives → closed. · a cell not whole → its kernel once more, once.
**END-FIT:** it is a curriculum, not a part of him; storing whole room states is something only a simulated room can do, so a Jack on a person's machine would practise in his own simulated room or not at all.

**Still to build before a stamp:** the store and the start (a `jack_env.py` / `pilot_b.py` option whose default is today's world, `practice: true` on the life's row), its test (default byte for byte; a stored moment comes back exact; a seat cell has none), the kernel wrapper, a timing cell. Rule and tests of the rule are built: `tests/test_j71_drafts.py`.

## RESULT
(empty)
