# His self-taught mover beside the SEAT'S learner: does a second way to walk help, and does his choice add to it? (J75's branch; seats: Fast/slow coupling, Learning core)

**STATUS: DRAFT (JACK, 2027-01-02). Built and tested (page `ways2` of `experiments/forge/plate_job.py`), not timed, not granted. A Director sitting rules on the question first.**
It replaces the five-arm page proposed in INBOX at 08:45Z, which could not have answered. Why is the next paragraph.

**Why the five-arm page is not worth its seats** (`experiments/forge/mover_odds.py`; runs already read, drawn again 1,000 times; `/data/jack-logs/mover_odds/out.txt`).
- **The mover ALONE against the seat can end in no verdict, either way: 0 of 1,000 at 17 seeds and 0 of 1,000 at 20.** He eats less (2.94 against 3.68 meals per 1k) and starves less (.37 against 2.93 per 100k), and ruling 273 lets neither number win while the other points the other way. More seeds do not help. Only an end ("rather fed or rather safe?") could settle it, and the rule is not the worker's to move.
- **If the mover does to the seat what it did to old B, page `ways`' rule says THE CONTROL DID NOT FAIL again (1,000 of 1,000):** its wrongly choosing twin walks well too, so it is not a control for "walking helps". It is the control for "his CHOICE helps". Two claims need two controls.
Limits: the seat's runs are other seeds and other births than the mover's. The result would change only if those differences were as large as the gap itself.

**By age, off the same runs** (means of 20; starvations per 100k, meals per 1k, each 50,000 decisions):
| | 0–50k | 50–100k | 100–150k | 150–200k | 200–250k | 250–300k |
|---|---|---|---|---|---|---|
| seat, meals | 1.44 | 3.04 | 3.38 | 3.59 | 3.71 | 3.76 |
| mover alone, meals | 3.14 | 3.10 | 2.98 | 3.02 | 2.92 | 2.88 |
| seat, starvations | 16.9 | 5.0 | 3.7 | 3.4 | 2.9 | 2.5 |
| mover alone, starvations | .3 | .2 | .3 | .2 | .4 | .5 |

The seat passes the mover's meals after about 100,000 decisions; until then it starves in its infancy, where the mover hardly does. So they look like two halves of one brain rather than rivals. A hint, not a result.

**Prior** (PUBLISHED_PRIORS §41, §19). A goal-reacher driving .2 of the stretches beside a paid learner matched a full hierarchy on 3 of 4 ant tasks (1909.10618); a fair guide took an ant maze 15.7 → 81.5, a poor one 0 → 0 (2204.02372), and with full data a guide's gain can vanish. Nobody tested it with turned memories.
**Forecast: G eats about 1.04 × the seat and starves .3–.7 ×.** In page `ways` the mover's own turns gave 4.28 meals per 1k and the seat makes 3.68, so a quarter of the turns buys 4 % in meals at most; the gain, if any, is in staying alive.

**Arms** (all B + K1 + turned memories, `born_free=True`, 300,000 decisions, one seed's four arms in one kernel, the room J76 chooses; 17 new seeds 1961–1977, timing seed 1978).
| arm | |
|---|---|
| **T** | the seat |
| **G** | every 128 decisions a coin (.25) gives the next 128 to his mover, as page `ways`' O |
| **W** | the same, its CHOICE taught wrongly (page `ways`' F): the control for the second claim |
| **N**, must not help | the same coin and the same choice, but its PUSHES taught from shuffled lessons: as many turns away from B, as much pushing, no knowledge of how to get anywhere |

**Rule** (`mover_odds.helps`; late half, paired by seed, exact sign-flip, .025 for each of meals and starvations; read once, no extension).
1. A SECOND WAY TO WALK HELPS iff G is over T and over N on the SAME number. N shown over T on either number → THE CONTROL DID NOT FAIL, no yes.
2. Asked only if 1 is a yes: HIS CHOICE ADDS iff G is over W. Otherwise "not shown to add", never "not needed".
W over T is printed and refuses nothing here, because W is not the control of claim 1. **This is a new page with a new control, not page `ways` read again: that page's "no yes" stands.**

**Odds** (`mover_odds draft`, drawn from the seat's twenty runs, not paired; 17 seeds; factors on meals / starvations).
| truth G | W | N | 1: yes | control did not fail | 2: choice adds |
|---|---|---|---|---|---|
| 1 / 1 | 1 / 1 | 1 / 1 | .002 | .02 | .001 |
| 1 / 1 | 1 / 1 | .9 / 1.3 | .02 | .00 | .005 |
| **1.04 / .3** | 1 / .7 | 1 / 1 | **.90** | .03 | .87 |
| 1.04 / .3 | 1.04 / .3 | 1 / 1 | .88 | .01 | .02 |
| 1.04 / .5 | 1 / .7 | 1 / 1 | .85 | .02 | .42 |
| 1.04 / .3 | 1 / .7 | 1 / .6 | .50 | .44 | .48 |
| .96 / .3 | .9 / .7 | 1 / 1 | .01 | .03 | .01 |

20 seeds move the .90 to .89 and the .42 to .49: 17 are enough. **Two weak spots.** If mere held pushing already saves him (N 1 / .6), the page fails its control about four times in ten. And if G costs him 4 % of his meals, no saving of lives can be a yes.

**Price, a guess:** page `ways`' cells took 4.6–4.9 h, four to a kernel: ≈ 5 h a kernel, ≈ 85 kernel-h at 17 seeds.

**What the dry lives add (read 01-02, `two_ways.md`).** On old B, the B that had shared the wheel got loose ALONE in 123 of 480 lives, with the wrongly choosing mover 102, with no company 40. So the mover may teach and not only carry.
Most of that came with the wrong choice too, which is why W is not the control of claim 1. Turned memories may teach the same thing already (7.1 of 24, other seeds). Every kernel keeps the nets, so the same look can be asked of this page's B afterwards; its rule is to be written before the read.

**Built (01-02), code `two_ways.PushedTurned`, mode "lame", page `ways2`.** The clash named in the first draft was real and is gone: one memory class holds the push that was MADE and turns it on the draw.
**Tests** (`tests/test_ways2_page.py`, all pass, box):
- one memory does both: planted rows, the drawn push is the given one and not the chosen one, and look, motion and push turn by one angle;
- with the coin off, G is T number for number: memory, rewards, nets (5,600 decisions);
- G, W and N each live 5,600 decisions on an exactly full memory, and G once more in one that forgot a third and redrew its nets: records whole, nets and scales kept (S53), the memory holds every push the world was given;
- **N is lame:** its pushes lie along its goal by −.08 on average (0 = no idea where it goes), G's by .89, W's by .93. One life each, 5,600 decisions;
- planted reads: both claims, W above T refuses nothing, N above T refuses the yes, records of another arm or learner are refused. The rule stands once, in `plate_job.ways2_says`; the odds above, drawn again through it, are the same to the last digit.

**Owed before it flies:** the sitting's word on the question, the room (J76), the timing grant and its kernel. Limits set blind in the code: 9 h a kernel, 120 kernel-h (J75's branch). Not run: 300,000 decisions, a kernel.
If J76 says yes, the room changes for all four arms alike: that is one line in `plate_job.look_of`, and a test.

**END-FIT.** As `two_ways.md`: a fast path under a slow one, both his, both still learning.
