# Pre-registration — L7: told the way to the food, does the learner use it? (ORDERS J68, ruling 260)

**STATUS: FROZEN 2026-12-23 (JACK worker; ruling 260 is the freeze). It flies only if J67's gate (`stage2_venue_v7.md`) names V7: the launcher checks
the gate's own read, and that read had not been taken at the stamp.** No L7 cell had run. A learnability check: no race, no seat, no brain named.
Launch condition changed 12-23 by ruling 269, after J67's gate had missed on headroom and before any L7 cell: it flies as a learner check; its branches launch nothing.

## Why

In this room a hand memory that is TOLD where he is eats 2.5 × one without memory (`stage2_venue_own.md` RESULT). If a learner handed the answer cannot use
it in 300,000 decisions, no memory learner can win here, and brain A's and B-mem's hours would be wasted.

## Prior

- Published (PUBLISHED_PRIORS §37): navigators told place and heading reach the goal 95 % of the time, untold ones 10 % (Datta 2020, ≤ 60M steps, another task).
  On a small grid an LSTM scored 95.0, a memoryless net with a clock 91.7, a wiped LSTM 67.0. No published row gives a learner an arrow to regrowing
  food at ≤ 1M steps.
- Ours: B+K1 eats 10 of 10 at 1M in today's room, where food is in plain sight. Nothing has learned in this room.

## Arms (`pilot_b2.PILOT_L7_ARMS`; `experiments/told_place.py`)

World, body, eye (`bins16`), needs, motor and dark spells are the gate's own V7, byte for byte (`tests/test_l7.py`): 18 m, anchored food, food seen at 1.5 m, walls and
water at 8 m. Learner: B+K1 as seated, wiped every 50k.

| arm | what he gets |
|---|---|
| **B** | his senses |
| **BT** | + 4 numbers: cos and sin (body frame) and distance / 18 m of the place the hand memory M would walk to now, and "I have one" |
| **BTx** | the same with M-x's scrambled places |
| **Z** | B with the eye zeroed |

Read so by the builder, said before any cell:
- "Would walk to now" includes food in sight, as M does: the arrow points at the nearest food in sight that M thinks is worth walking to, else at its nearest ripe
  remembered place, else it is off. BTx's arrow is true for food in sight and false for remembered places, as M-x behaves.
- So BTx is not a harmless blank. If a plain arrow to food in sight already helps B, BTx rises, and "told pays" can fail for that reason. The read says so when it
  happens. M-x also cannot tell which food in sight is eaten (its places are elsewhere), so BTx's arrow points at bare spots more often.
- M's two "I am stuck, leave it for 50 s" rules are held off: they watch M's own walking, and here the learner walks.
- M knows how long food takes to grow back. That is part of what is told.
- **M is told where HE is, not where unseen food is.** His table is empty at each birth, so the arrow is off until he has come within 1.5 m of a food in this life (off for
  all of the first 577 decisions of a newborn learner in the test). If BT = B because the arrow was hardly ever on, the read says that, not "he cannot use it".

## Seeds, size, venue

300,000 decisions; seeds **5201–5205** (never used); 4 × 5 = 20 cells, one seed's four arms together, three cells side by side on the laptop. First a timing cell: 3 arms × 20,000
decisions on seed 976, speed only, no meals; more than 14 h for the 20 cells → it stops and says so. `JACK_LEAN_REPLAY=1` (the same memory bit for bit in less room).

## The number and the lines (read once, `experiments.l7 read`, when all 20 cells are whole)

All meals per 1k decisions lived in 150,000–300,000, every life prorated, unfinished ones too.

- **eats** ⇔ B ≥ 2 × Z on ≥ 4 of 5 seeds.
- **told pays** ⇔ BT ≥ 1.5 × B on ≥ 4 of 5 AND BTx summed < 1.2 × B summed.
- A cell is refused if its arrow is not its arm's: over the whole run at least 90 % of BT's remembered places must have a food within 1 m, and at most 20 % of
  BTx's (smoke, M steering: 584 of 584 and 0 of 354).

Beside, deciding nothing: the curve by 50k, BT against 2 × Z, BT against 1.5 × BTx, how often each arrow was on.

## Branches (ruling 260)

- **told pays** → B-mem at discount 0.995, B-mem wiped each decision, and B + clock on the same seeds, iff the water maze reproduced; page first, bars as here. J69 may launch.
- **eats, told does not pay** → the learner cannot use a place at this length; no memory learner flies; INBOX. J69 may still launch.
- **does not eat** → J69 does not launch; INBOX with the curve; the sitting picks length or room.
- A cell not whole → the same command flies it once more, same seed; nothing is read until all are whole.

## What it would NOT show

That he can learn to remember; that he can know where he is; anything about brain A. The arrow is an answer from the simulator, never a part of him.

## RESULT

**Read ONCE 2026-12-24 01:46Z, 20 whole cells. By the page's lines: EATS, TOLD DOES NOT PAY.** The "told pays" line needed two things and got one.

| all meals per 1k decisions, 150k–300k | 5201 | 5202 | 5203 | 5204 | 5205 | mean |
|---|---|---|---|---|---|---|
| B | 2.61 | 1.11 | 1.04 | 0.45 | 1.69 | 1.38 |
| **BT**, true arrow | 2.83 | 3.24 | 2.40 | 3.44 | 3.33 | **3.05** |
| BTx, scrambled remembered places | 2.11 | 2.57 | 1.34 | 0.29 | 2.55 | 1.77 |
| Z, blind | 0.34 | 0.13 | 0.24 | 0.41 | 0.27 | 0.28 |

- **B eats** by his eye in this room: ≥ 2 × blind on 4 of 5 (needed 4).
- BT ≥ 1.5 × B on 4 of 5 (needed 4), but BTx sums to **1.29 × B** (needed < 1.2). So by the rule it is not shown that the PLACES are what pays.
- The page named this case before any cell: BTx's arrow is true for food in sight, so a plain arrow to visible food may help B by itself. It was on for 22k–146k of
  300k decisions in BTx, 4k–13k in BT.
- Beside, deciding nothing: BT beats BTx on 5 of 5 seeds, 1.7 × in the mean, ≥ 1.5 × on only 2 of 5; the steadiest arm (2.4–3.4 where B ranges 0.4–2.6).

**What it does not say.** Not "he cannot use a place": the true arrow gave the most food on every seed, and the control was not a blank. The control was at fault as much as the
claim, and a cleaner one (the sight part of the arrow removed from both arms) would need fresh seeds and a sitting's word. No line is moved. Ruling 269: this read launches nothing.

**Added 12-25 21:50Z (JACK), from the same records.** The "on for" counts above are the arrow lit at food IN SIGHT; at remembered places both arms' were lit alike (65k–73k, 53k–89k). So the
control was worse than one fault: it was lit at other times and did not know which food was eaten. The clean redo, with a twin false in the place alone, is `l7_places.md` (DRAFT).
