# Forge pool line P3: his new nets study his memories before they act (`experiments/forge/r8_study.py`; plan part: Learning to eat; seat: Learning core)

**STATUS: DRAFT, 2027-01-02 (FORGE). Nothing flown, no kernel job built, not timed.** It follows round 7 (`r7_nowipe.md`) on its branches WORSE, COLLAPSED and NOT SHOWN; on a yes there it is not needed.

**Why.** K1 redraws his actor and critics every 50,000 decisions, and the newborn nets go straight into the world. Of the seat's 128 late starvations 49 fall in the next 5,000 decisions; an even spread would put 13 there.

**Prior.** Nikishin 2022 (2205.07802) §7 names training on the kept memories before acting as a remedy for the dip after a reset, and did not test it. Direction only, no size.
Against: nets that only study never see their own mistakes, and a critic can think too well of pushes his memories do not hold.

**Arms** (on the seat, B + K1 + turned memories)
| arm | after each redraw |
|---|---|
| T | nothing: the seat |
| S | G updates on his kept memories before the next push |
| E, the control | the same number of extra updates, spread evenly over the next 50,000 decisions. If S is only "more updates", E does as well |

**What it can buy at the most** (`r8_study most`, round 5's twenty read seeds; each seed's first tenth made as good as its other nine)
- Starvations 0.68 ×, meals 1.03 ×. His meals are booked by whole lives, so the true gain in meals may be larger.
- **Round 7's rule would miss a perfect cure more often than not.** LIVES LONGER asks for 0.67 × and the ceiling is 0.68 ×. So the page must ask about the hole itself:

| a yes is seen | 12 seeds | 16 | 20 |
|---|---|---|---|
| perfect cure, LIVES LONGER (round 7's rule) | .34 | .42 | .43 |
| perfect cure, EATS MORE (round 7's rule) | .15 | .18 | .27 |
| **perfect cure, HOLE CLOSED (below)** | **.97** | **.99** | **.99** |
| half a cure, HOLE CLOSED | .21 | .20 | .17 |
| no cure, HOLE CLOSED | .00 | .00 | .00 |

(400 draws a row, both arms drawn afresh, so not paired and a little careful. HOLE CLOSED was written knowing where the 49 fell, on these same seeds: if they were partly luck, the cure is worth less. Hence fresh seeds for every arm.)

**Rule proposed, not frozen.** HOLE CLOSED iff S's late starvations in the first 5,000 decisions after a redraw are fewer than T's (paired by seed, exact one-sided sign-flip, p ≤ .025) and at most half of T's in sum,
and his late starvations in all are not above T's, and his meals not under .95 × T's. The claim "because he studied FIRST" needs the same against E.
It says the redraw stops hurting him. It does not say "S better than T" by ruling 273, and moves no seat on its own.

**First, the probe** (box, rule in the module's head, committed at `d0867653` before any life). Two newborn nets study the memories of lives 1463 and 1464 and then live 4,000 decisions without learning, after 1,024, 5,120 and 20,480 updates.
They must eat half of what those two lives ate. The smallest size that does is G; none does → the page is not proposed on this prior.
**Not run:** refused 01-02 14:17Z, the day's share for detached jobs is spent (34,502 of 34,560 s). Under ruling 181 it waits for 00:05Z. The memories are on the box (`/data/jack-logs/forge/r8/probe/dl`, 2 GB).
Command: `PYTHONPATH=. JACK_DETACHED_EST_S=800 scripts/launch_detached.sh /data/jack-logs/forge/r8/probe/play.log nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r8_study probe /data/jack-logs/forge/r8/probe/out 1463 1464`, then once `r8_study look` on that folder; delete `dl` afterwards.

**Open, for a sitting:** is HOLE CLOSED the question; the size (12 seeds × 3 arms = 36 cells, 9 kernels, a guess of ≈ 90 kernel-h from round 7's 9.7 h a kernel plus the extra updates); the room (after J76); the timing grant.
