# THE OUTSIDER: a cold read, 2026-12-23

Nothing was flown. "Mine" = my arithmetic today on life records already on disk, chosen after seeing them: grounds for a test, not a verdict.

## 1. The one thing most likely wrong: you reward and judge gluttony, not living

**The pay ignores hunger.** `jack_env.py:1357` adds a flat +100 for every meal, on an empty or a full stomach. `drives.py:387` clips energy at 1, so a meal eaten full does nothing for him and still pays 100. The hunger part of the same meal (0.31 of a bar) is worth 0 when full, 21 at half, 40 at one fifth. Both brains train on this reward (`pilot_b.py:145`, `brain_a/in_world.py:18`).

**The score ignores it too.** Resting costs one bar per 600 s, so he needs about 1.1 meals per 1,000 decisions. Late halves of the 1M runs (mine):

| runs | food eaten / food burned | starvations per 100k decisions |
|---|---|---|
| B, labelled eye (21 seeds) | 3.7 × | 2.4 |
| B, eye H (5) | 2.8 × | 6.0 |
| blind twins of H (5) | 1.3 × | 11.6 |
| forge P6 / K1 (10 each) | 4.2 × / 3.6 × | 1.9 / 2.3 |

B takes in 3.7 times what he burns, wastes most of it, and still starves in 20 % of his late lives. "Meals" cannot see that. Two readings change:
- **Eye H "eats" on 4 of 5 seeds** by twice the blind twin's meals. It *halves starvation* on only 2 of 5 (3203, 3204).
- **V7 failed on headroom, in meals.** There the plain forager eats 2.3 per 1k, already twice his need. Starvations in 400,000 decisions: plain 11, scrambled memory 9, stays put 5, **true memory 0, told 0**. Memory looks like what keeps him alive there. The gate never asked. Its miss stands; its ruler is wrong.

**Plan against record.** `PLAN.md:30` lists "Pay him when he eats" as known. `PUBLISHED_PRIORS.md` §13 says the worlds with needs that taught agents paid the *change in need*, and that EVAAA's +100 branch is off by default. If I am right, the brain race, the forge and the eye trials all pick the best glutton, and hunger, his first need, may not be used at all.

## 2. Is the first job the right job?

Half. Asking whether a room can reward memory before racing brains is what a strong group would do. Asking it in meals is not. I would stop looking for rooms, fix the pay and the score, then re-ask in V7.

`LF.04b` (does living lengthen life?) is the right question and deserves the first seat. But lives are cut at 9,000 decisions (`pilot_b.py:146`), and 79 % of B's late lives reach the cut (mine): its ruler is nearly full. Print starvations per 100k beside it.

## 3. Three experiments next (28 decisions/s; 1M = 10 h)

**E1. Does he use his hunger?** Take 3 saved, trained B brains. Play each frozen with the energy inputs (energy, drive, energy change) true, held at "full", held at "nearly empty". 3 × 3 × 40k = 360k decisions, **3.6 h**.
*Predict:* meals per 1k move by less than 15 %.
*If so:* hunger is not load-bearing; no claim about needs may rest on this brain. *If meals drop when he feels full:* section 1 is weaker than I think; keep the pay, change only the score.

**E2. Pay for food his body absorbed.** Replace the flat 100 by 100 × (energy really gained / 0.31). A full stomach then earns 0, a hungry meal the same as today. B+K1, 1M, seeds 1461–1465, against the flat-pay runs already on file. 5M decisions, **50 h** (about 10 h on five kernels). Judge: starvations per 100k late, then waste.
*Predict:* meals fall by a third or more; starvations fall on at least 4 of 5.
*If so:* this becomes the reward for both brains before any race. *If he learns to eat later or not at all:* flat pay is a useful first lesson; try fading it out. *If starvations do not move:* the limit is finding food or the 40 s horizon (`pilot_b.py:148`), which cannot see a death 600 s away; test discount 0.999 next.

**E3. V7 again, judged by staying alive.** L7's arms B and BT (told the way to food), with E2's pay if it won, 5 new seeds, 300k. 3M decisions, **30 h**. Judge: starvations summed over the late halves. Bar written first; add the scrambled-arrow arm (+15 h) before claiming anything.
*Predict:* BT starves at most half as often as B.
*If so:* the room can test memory; memory learners may fly. *If not:* he cannot use a place even when handed one, and no memory learner or brain A should fly there. Free today: print starvations beside L7's own read.

## 4. What the field knows that this code ignores

- **Drive reduction as the reward** (Keramati & Gutkin, eLife 2014): food is worth what it does for the body *now*. Your code has this term, then drowns it with the bonus.
- **Shaping that cannot change the goal** (Ng, Harada & Russell 1999): only bonuses built as a difference of potentials are safe. A flat pay per meal is not one. If it is needed to get started, fade it out.
- **Too much can hurt.** Your own §3 and §13 cite Yoshida's two-resource ant, where being overfull also ends a life (`jack_env.py:151`). Here gorging is free.
- **Place is not learned from reward cheaply.** Datta 2020 (your §37): 10 % success untold, 95 % told. He has no sense of turning (`w0.py:303`). An inner ear that reports the whole turn since the last look is a human sense he is owed; build it before racing memory.

## 5. What they are doing right

Blind, never-trained and scrambled twins, rules frozen before seeds, and public withdrawals of their own claims: better discipline than most published work.
The life records are complete enough that an outsider could re-ask the question in minutes.
