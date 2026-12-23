# Pre-registration — an eye that also remembers what a food COST him: the two-sided ledger against eye H (ORDERS Next-up 1, ruling 265)

**STATUS: DRAFT 2026-12-23 (JACK worker). Not frozen, not built, nothing flown. It cannot be frozen as ordered: see "What stops it".**

## The question

Eye H (`experiments/mouth_eye.py`) names a look by how often it was before him when he ate. It counts every meal as good, so a food that
makes him ill gets the same name as one that does not. The LAB's hand creature with a table that also subtracts what a look cost him ate
far less poison (`docs/LAB.md`, 12-22, ALIVE). Does brain B, seeing through such a table, eat the safe food and leave the poison?

## Prior

- **Ours, a hand creature** (8 seeds, 20k decisions, no learner): poison eaten beyond the told forager's accidents 150 → 21 with the cost
  side, 124 with the same losses moved in time; safe meals 0.86 of the told forager's; deaths 55 → 4. Taste earned nothing.
- **Published, the nearest agent** (Sokoloski, Majnik & Berens 2024, arXiv 2402.05266, read today in its text): from scratch, by PPO, an
  agent in a 3-D field tells five foods that feed from five that harm, by sight alone, and lives longer for it. But the harm is
  **immediate** (−5 to −25 of a 100-point satiety), its **reward is the satiety itself**, and training was **8 × 10⁹ frames** a model.
- **Published, harm that comes late:** no learner found that ties a food to an illness 150 decisions later at our size (PRIORS §32: Ni 2023
  fails at 250 in a few million steps; RUDDER on a small grid needs thousands of episodes). So B alone is not expected to learn it, and a
  table that binds the loss to the look is the part the record lacks.
- **Published, a table of values given to the policy as something he sees:** none found (PRIORS §26; two searches today). In people, looks
  that were paid for hold the eye afterwards (PRIORS §26, Anderson 2011).
- **Predicted:** nothing, until the next section is settled.

## What stops it

1. **In today's world the cost side never moves.** No food there harms him; the table would be H's to the last digit. The row needs the
   poisoned world (`JackEnv(toxic=("obj1", 0.15), taste=True)`, built and tested, used so far only by the LAB). J67's room, the one the
   order names if it passes, did not pass its gate, and has no poison either.
2. **His pay still rewards the poison.** B is paid a flat 100 for every meal, poisoned or not. What the illness takes back, discounted to the
   moment he eats, is **0.1 to 10** (computed today from `drives.drive`: loss 0.2017 spread over decisions 150–250, discount 0.995, energy 0.5–0.9,
   integrity 0.4–1.0). Even dying costs him only about 66, the value of living on at 3.3 meals per 1,000 decisions. So a B that learns its reward perfectly eats both foods, whatever his eye says, and a row that finds "the
   ledger does not help" would be measuring the pay. The hand creature had no such trouble: its reflex obeyed the table, not a reward.
   OUTSIDER 12-23 names the same term for another reason (a meal on a full stomach also pays 100).

The second is the Director's: what he is paid for is no worker's choice. Two ways out, neither chosen here:
- **(a)** Wait for a ruling on OUTSIDER's E2 (pay for food his body really absorbed). It does not settle this by itself: a poisoned meal
  feeds as well as a safe one. It would need the illness counted too, so that a meal is worth what it did for him in all.
- **(b)** Fly it at today's pay and score only what the eye can be held to: does the table name the foods rightly while a LEARNER, not a
  reflex, is living the life? That is a cheap look (no arm needed beyond H's and its placebo), and it seats nothing.

## The row, if the pay is settled

World: S2-B as e2c's, plus `toxic` and `taste` on for every arm. Brain B + K1, 300,000 decisions, laptop, all arms on one venue.
Seeds: five fresh ones, spaced, grepped at the freeze.

| arm | his eye | role |
|---|---|---|
| **H** | `MouthEye` unchanged | the holder: names the poison as food |
| **L** | H with one change: each felt loss of integrity is charged to the looks he ate in the last 500 decisions, at one meal per 0.08; the table may go below zero | the candidate |
| **LP** | L, its own losses moved in time by one offset | **must fail** |
| **Z** | blind | the floor |

- **One change from H.** The LAB's creature also gave untried looks a head start and divided by the time spent chasing. A learner has no "look
  he is chasing", so L keeps H's own count and adds the cost alone. The LAB's number is therefore not a forecast for L.
- **Taste** goes to every arm as a sense and to no table (BN did as well as B without it), so nothing here can seat taste (ruling 265).
- **Proposed lines, for the sitting:** late half, per 1k decisions, every life prorated. L's poisoned meals ≤ half of H's on ≥ 4 of 5; L's safe
  meals ≥ 0.8 × H's by sum; LP's poisoned meals > 0.75 × H's by sum. **VOID** if H eats under 2 × Z, or if H's poison is too rare to halve.
  Printed beside, deciding nothing: deaths by illness and by hunger per 100k decisions.
- **Owed before a freeze:** L and LP with a test that L with no losses equals H to the last digit; a test that a mutant charging the wrong
  look is caught; how often this rule says yes to an arm no better than H; a timing cell.
- **Price:** H ran at 23–25 and Z at 17 decisions a second on Kaggle, three a kernel; 20 cells ≈ 75–80 cell-hours. The laptop runs L7's
  cells at ≈ 68; H's wider eye has not been timed there.

## What it would not show

That a learned network can do this (L's table is a count); that taste matters; anything in a world whose two foods look alike.
