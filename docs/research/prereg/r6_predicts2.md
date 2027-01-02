# Brain B that also predicts, asked on the new seat (`experiments/predicts.py`, `plate_job` page `predicts2`; J77, ruling 319; plan part: His brain; seat Learning core)

**STATUS: DRAFT 2027-01-02 (JACK). Not frozen: the sitting stamps it, in the room that J76 chooses.**
**TIMING GRANTED by order J77 (ruling 319), after J76's: one kernel, one 20,000-decision cell of each arm (seed 1918, judged by no page).**

**Question.** Does teaching brain B's own encoder to predict his next moment make him eat more or starve less, now that he already learns from turned memories? If yes, brain A must beat THIS arm.

**Prior** (PRIORS §1, and `r6_predicts.md`, whose build this is). On numbers most of a world model's gain comes from its prediction loss (MR.Q 2501.16142; Ni 2401.08898). Bolted onto SAC's own layers it ruins SAC (2606.18469); in an encoder of its own it works.
Nobody has published it with turned memories, with needs, or with a brain redrawn every 50,000 decisions. Turning already tells him that the world is the same in every direction, which may be part of what prediction would have taught. **Forecast for ≥ 1.25 × meals: one in six.**

**Arms**, all on B + K1 + turned memories, 300,000 decisions, `born_free=True`, 17 new seeds 1901–1917, one seed's four arms in one Kaggle CPU kernel:
| arm | what it is |
|---|---|
| **P** | B on one shared encoder that also learns to predict its own next latent, weight 10 |
| **E**, the control | the same encoder, draws and updates, without that loss |
| **B**, today | the seat as it is |
| **C**, plain variation | C5's settings (lr 4.27e-4, tau 3.67e-3, warm-up 2,500), also on turned memories |

**What is new beside `r6_predicts.md`:** only the memory. Each drawn row is turned by one angle: his look, his push and his next look together. So the encoder learns from the turned look and its target is the next look after the same turn. Sizes, loss, weight and the list "ours beside theirs" stand there unchanged.

**Rule:** as there. `ripe_page.judge` (P over B and over E; late half, paired by seed, sign-flip, .025 for each of meals and starvations); a yes only over BOTH on the SAME number, and only if P's sum there is also better than C's. Read once.

**Odds** (`plate_job odds predicts2`, 2,000 draws from the seat's twenty runs on file over 150–300k, 3.68 meals per 1k and 2.9 starvations per 100k; not paired; C as the seat).
| truth: P's meals / starvations | E's | yes at 17 seeds | at 14 |
|---|---|---|---|
| 1 / 1 (false yes) | 1 / 1 | .003 | .003 |
| 1.1 / .9 | 1 / 1 | .62 | .52 |
| **1.25 / .8** | 1 / 1 | **.87** | .83 |
| 1.25 / .8 | .9 / 1.1 | .90 | .89 |
| 1.4 / .67 | 1 / 1 | .99 | .98 |
| 1.4 / .67 | just as good (the layers, not the loss) | .03 | .03 |
| .7 / 1.4: "predicting costs him" | 1 / 1 | .98 | .98 |

Far above the order's floor of .4: the new seat's twenty runs differ much less from each other than the old one's, where the same gain was seen .46 of the time at 20 seeds. These odds are for today's room; another room needs its own.

**Price, measured 01-02 13:08Z** (one kernel, seed 1918, four arms whole, nets and scales kept; no meal looked at): hours a cell P 8.3, C 7.62, E 7.8, B 7.06, so **8.3 h a kernel; 17 seeds = 141.1 kernel-h, over the order's 140: REFUSED.**
16 seeds = 132.8 (1.25 × / .8 seen .86 of the time, false yes .003, 1.1 × / .9 .58) · 14 seeds = 116.2 (.83, .002, .53). The size is the sitting's: no seed has been flown, and the limit was not moved.

**Tests** (`tests/test_predicts.py`, `tests/test_plate_job.py`), 01-02: on turned memories P with weight 0 is E number for number, and with the loss it is not · look, push and next look of each row fit one and the same turn, and the rows are not all turned alike · planted reads, and a cell that did not learn on turned memories is refused.
Full memory in his world, learning on, 5,600 decisions, seed 1918: P, E, B and C all whole by the reader's own check, and each refused when it is another learner. His inner picture there, one young net: P uses 11.0 directions and misses .73 of "nothing changes", E uses 2.0 (the critic pulls 8.2 on P's encoder, the prediction 14.7). Not covered: 300,000 decisions.
Mended 01-02 before any kernel (S53): P and E crashed while saving their nets, after every decision was lived; the tests had not saved any. All four arms now keep nets and scales in that test.

**Branches, written blind.** **yes** → INBOX: P is the arm brain A must beat, and a candidate for the Learning core seat · **above today, not above E** → the extra layers, not the loss · **above both, not above plain variation** → no yes · **predicting costs him** → closed for brain B · **not shown** → "this build did not help him", not "prediction does not help" · a cell not whole → its kernel once more (197).
**END-FIT:** as `r6_predicts.md`; the turn holds for a ring eye, not for legs (`r5_turned.md`).
**Known answer: not run**, as there; a planted world shows that the loss foresees, not that this learner gains by it anywhere.

## RESULT
(empty)
