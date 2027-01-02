# Can the eye he learns himself replace the eye we label for him, on the seat's learner? (`experiments/own_eye.py`, `plate_job` page `eyes`; ORDERS "Next up: D's repeat on turned memories"; plan part: Eye; seat: Eye)

**STATUS: DRAFT (JACK, 2027-01-02). Built and tested on the box; not timed, not granted. The sitting stamps it, in the room J76 chooses.**

**Why.** The seat's eye (`bins16`) tells him WHICH KIND of thing lies in each direction: food, water, wall. We hand him those names. His own eye **D** gets 128 rays, each a distance and eight numbers that mean nothing until
he learns them, and one small net shared by all rays, taught only by his own losses. D beat the other unlabelled eye (H) at 1M (`e4_d_1m.md`), on the old learner. D has never met the labelled eye, nor turned memories.

**A look at runs already read** (`python -m experiments.own_eye look`; the old learner in the same room, settings equal but for the eye; 10 seeds of D against 40 of the labelled eye, 10 in the last row; **other seeds, not paired, no verdict**; p = two-sided regrouping):
| decisions | meals per 1k: own / labelled | | starvations per 100k: own / labelled | |
|---|---|---|---|---|
| 0–50k | 0.48 / 1.27 | .38 ×, p .0002 | 25.8 / 17.0 | 1.52 ×, p .0001 |
| 50–150k | 0.77 / 1.36 | .57 ×, p .006 | 24.6 / 17.5 | 1.41 ×, p .003 |
| 150–300k | 1.76 / 1.98 | .89 ×, p .33 | 14.5 / 12.9 | 1.12 ×, p .44 |
| 250–500k | 2.78 / 2.85 | .97 ×, p .70 | 7.2 / 7.0 | 1.03 ×, p .89 |
| 500k–1M | 3.52 / 3.83 | .92 ×, p .08 | 4.1 / 2.3 | **1.78 ×, p .006** |

He pays for learning to see in his first 150,000 decisions, then is not told apart from the labelled eye on meals. Late in a long life his own eye starves more. "Not told apart" with ten seeds is weak.

**Prior.** Published: a net shared by points and then pooled (PointNet, 1612.00593); raw wide sight under SAC needs a learned encoder or augmentation (1910.01741, 2004.14990; PRIORS §5), and turning is an augmentation. Nobody has compared labelled bins with a learned eye on unlabelled rays.
PRIORS §12 expected the learned one below the labelled. **Forecast for a yes: two in five.** For: turning gives each rare meal sixteen bearings, which is what an eye learned from meals lacks. Against: the labelled eye gains from it too, and had its gain by 50,000 decisions; the early deficit may not be over at 150,000.

**Arms**, all B + K1, 300,000 decisions, `born_free=True`, 12 new seeds 1941–1952, one seed's three arms in one Kaggle CPU kernel.
| arm | eye | memories |
|---|---|---|
| **D** | his own: 128 rays, learned | turned |
| **B**, the seat | labelled, 16 bins | turned |
| **U**, must not keep up | his own | as lived |

The turn is the seat's: one of the same 16 angles, look, motion and push together. His 128 rays could be turned sixteen times finer; that is not done here, so that only the eye differs.

**Rule** (`own_eye.says`; late half, 150–300k, paired by seed, exact one-sided sign-flip; read once, no extension).
1. **HIS OWN EYE KEEPS UP** iff D's meals beat .9 × B's at p ≤ .025 AND D's starvations, summed, are at most 1.5 × B's. If U also keeps up, THE CONTROL DID NOT FAIL and there is no yes.
2. **HIS OWN EYE IS BEHIND** iff B is over D by the standing rule (`ripe_page.over`, .025 each on meals and starvations). Otherwise NOT SHOWN.
3. Beside, each its own sentence: does turning serve his own eye (D over U by the standing rule); is D over B.
The two margins (.9 and 1.5) are this draft's proposal and **the sitting's to set before the stamp**: how much may an eye of his own cost him and still be preferred?

**Odds** (`own_eye odds`, 2,000 draws from the seat's twenty runs on file, not paired; factors on meals / starvations).
| truth D | U | yes at 12 seeds | behind at 12 | yes at 17 | behind at 17 |
|---|---|---|---|---|---|
| **1 / 1** | .55 / 4 | **.90** | .02 | .98 | .01 |
| 1 / 1.25 | .55 / 4 | .78 | .10 | .86 | .10 |
| 1.1 / .9 | .55 / 4 | 1.00 | .00 | 1.00 | .00 |
| .95 / 1.1 | .55 / 4 | .36 | .29 | .53 | .31 |
| .9 / 1 (false yes) | .55 / 4 | .03 | .46 | .03 | .50 |
| .9 / 1.25 | .55 / 4 | .03 | .81 | .03 | .90 |
| 1 / 1 | .8 / 1.5 | .88 | .02 | .97 | .01 |
| 1 / 1 | 1 / 1 | .08 (no yes .89) | .01 | .03 (no yes .97) | .00 |

U's .55 / 4 is the look above (old learner over the seat's late numbers). These odds take D's spread between seeds to be the seat's; an eye learned from nothing may scatter more, and then a yes is seen less often. D eating 5 % less is a toss-up at either size.

**Price, a guess:** page `sign`'s kernel of three labelled-eye arms was timed at 4.8 h, and D flew at .6 of its neighbour's speed (15.6 against 25.3 decisions a second): ≈ 8 h a kernel, **≈ 95 kernel-h**; beside two wide
neighbours D once made only 7–9 a second (`e4_d_1m.md`), which would be 9–11 h and too dear. `plate_job may eyes` refuses above 9 h a kernel or 108 kernel-h. Owed: the timing kernel (seed 1953, 20,000 decisions an arm).

**Tests** (`tests/test_own_eye.py`, 01-02, box).
- One life lived twice by the same pushes: behind the look both eyes' numbers are equal and the rays are the same rays. Turning his rays and making bins of them gives exactly the bins the seat's turn gives, on 400 looks of 400.
- Every drawn row is turned by one angle: look, push and next look. The settings differ from the seat's in `eye`, `paint` and `critic` only.
- Real lives of 5,600 decisions, learning on, each memory exactly full, and D once more with a memory that forgot and nets redrawn: whole by the reader's own check, refused when they claim to be another arm, nets and scales kept.
- D with every turn set to zero lives U's life number for number (every look and push), and D does not: so turning is all that parts D from U.
- Planted reads: each half of the rule refuses alone; a cell that learned another way is no cell.
Not covered: 300,000 decisions (one such cell holds about 2.9 GB of memories, two to a kernel).

**If J76 says yes: the room that shows the empty plate now works for his own eye too (built 01-02 14:40Z; until then `jack_env` refused it).**
- What he sees: an eaten `obj0` changes its eight numbers for eight others, a hash of "obj0 eaten" made as every other look is, until it feeds again. So he has three new looks to learn, one a food, where the labelled eye is told one word, "obstacle", that it knows already. That is against D, and stands as it is: telling him that the three mean one thing would be a label of ours.
- To use it: `plate_job.SHOWN = ("eyes",)` before the timing, all three arms; a cell from the other room is refused either way. `SHOWN` is empty today. It takes any page (`ways2`, `predicts2`), but only page `eyes` was lived in it.
- Measured: one life of 3,000 decisions lived twice by the hand rule's pushes, ray by ray: each ray on a food shows the eaten look exactly while that food regrows, when the labelled eye says "obstacle"; no other thing in the room has either look. Rewards, deaths and his other 42 numbers are equal in both eyes.
- His real learner there: D and the seat each lived 5,600 decisions, learning on, memory exactly full, whole by the reader's check. Not tried: U, 300,000 decisions, a kernel.
- The odds above are today's room's; nothing says they hold in the other.

**Branches, written blind.**
- **keeps up** → INBOX: D is proposed for the Eye seat and our labels leave him; then the same question at 1M, because the look above says he starves more there.
- **behind** → `bins16` keeps the seat; what D costs is stated in meals and starvations; next candidate: turns as fine as his rays.
- **not shown** → the seat does not move; no more seeds without a sitting. · **the control did not fail** → his own eye keeps up even without turning: read beside 3, and INBOX.
- turning does not serve his own eye → the seat's gain came from the labelled bins; `r5_turned.md` is told so. · a cell not whole → its kernel once more (197).

**END-FIT.** An eye of his own has no list of kinds, so it can meet a thing nobody named, in another home. The turn holds for a ring eye on this rolling body, not for legs (`r5_turned.md`).

## RESULT
(empty)
