# A world where hunger matters: which rule of the world makes his pay a matter of life and death? (ruling 274, Next-up 1)

**STATUS: DRAFT 2026-12-26 (JACK). An exact sum, no learner, no life flown, no world file changed.** Stage-3 preparation; a sitting chooses.

Plan: part Learning to eat, stage 3 preparation. Serves M3; philosophy 1 (real needs), 3.

## Prior
PUBLISHED_PRIORS §13, §38. Yoshida's two-resource world (`trp_env`, code read): two foods, each fills its own need by 0.1; both needs drain 0.00015 a step; either need
more than 1 away from its set point, **empty or over-full, kills**. There, paid for the change in need an ant lived ≈ 50k steps, paid +1 a food < 1k. Walking that burns:
Kanagawa & Doya 2024, 1–2 × resting is livable, a little more kills all. In ours a full stomach is harmless and walking is free at rung 0.75;
`pay_eater.py` found every pay then asks for nearly the same plan. It had food always D decisions off, so nobody could starve by bad luck.

## The sum (`experiments/hungry_world.py`)
- His numbers: a decision burns 1/3000, a meal holds 0.31, discount 0.995, born 0.83–1 full. One step of the sum = 30 decisions = 0.01 of a store.
- Each step he rests or walks. Walking meets food by luck, 1 in 200 decisions on average; what he touches he eats. With two needs he chooses which food to seek and touches the other a quarter as often.
- **Dry spells:** while walking he can get stuck; no food until it ends (2,000 decisions on average). How often is fitted once, so that today's eater (one need, harmless fullness, free walking, flat pay) starves 2.27 per 100k, as B+K1 does (§38).
- The best plan for each pay is found exactly; then deaths per 100k decisions lived, by cause, from the steady flow of lives. No dice.
- Worlds: needs 1 or 2 × over-full kills never / 1.0 above full (Yoshida) / 0.5 above × walking burns 1, 2, 3 × resting. Pays: flat 100 + need (today), taken up + need, need alone.

## Rule, written before the first table
**Hunger matters in a world** ⇔ all three:
1. one of flat / need alone dies ≤ 0.67 × as often as the other, and the worse one ≥ 0.5 per 100k (else ten seeds could not see it);
2. the better one dies ≤ 4.5 per 100k (twice today's): the world can be lived in;
3. the better one walks ≥ 10 % of his life: not a statue.

**Control that must fail:** today's world, one need, harmless fullness, free walking. If the rule says yes there, the sum measures nothing.
**Known answer:** Yoshida's own numbers (one need stands for both, discount 0.99, food each 50 or 100 steps): flat must die over-full, within thousands of steps; need alone must outlive it ≥ 5 ×.
A world that passes is asked again with spells of 1,000 and with discount 0.999. It is recommended only if the rule holds in all.

## RESULT (12-26, `/data/jack-logs/hungry_world/main.txt`, `again.txt`; rule committed first, `0b9ad787`)
**Control:** today's world says no: all three pays give the same plan, 2.27 starvations per 100k each. **Known answer:** in Yoshida's numbers the flat eater dies over-full after ≈ 800 / 1,500 steps
(published plot: < 1k); the need eater was not seen to die. `tests/test_hungry_world.py`: plain dice agree with the sum, food eaten = food burned, no "walk below x" rule beats the plan.

Deaths per 100k decisions lived (over-full + hunger), spells 2,000, discount 0.995. "Holds" = the rule says yes here AND with spells of 1,000 AND with discount 0.999.
| needs | over-full kills at | walking burns | flat (today) | taken up (E2) | need alone | need walks | hunger matters? |
|---|---|---|---|---|---|---|---|
| 1 | never | 1 × | 2.27 | 2.27 | 2.27 | 88 % | no (today's world) |
| 1 | never | 2 × | 3.42 | 3.42 | 2.30 | 52 % | no (0.672 against 0.67; yes on one re-ask, no on the other) |
| 1 | never | 3 × | 10.2 | 10.2 | 7.2 | 41 % | no |
| **1** | **+1.0 (Yoshida)** | **1 ×** | **77.7** | **0.60** | **0.67** | 23 % | **holds** |
| 1 | +1.0 | 2 × | 56.0 | 1.14 | 1.45 | 29 % | holds |
| 1 | +0.5 | 1 × | 132.7 | 0.60 | 0.67 | 23 % | holds |
| 1 | +0.5 | 2 × | 97.3 | 1.14 | 1.45 | 29 % | holds |
| 1 | either | 3 × | 39–69 | 4.0 | 6.3 | 36 % | no: cannot be lived in |
| 2 | never | 1, 2, 3 × | 2.6, 6.7, 30.7 | same | 2.6, 6.0, 32.1 | 88–42 % | no |
| **2** | **+1.0 (Yoshida)** | **1 ×** | **49.1** | 1.64 | **1.28** | 36 % | **holds** |
| 2 | +1.0 | 2 × | 24.5 | 3.56 | 4.52 | 53 % | no, by a hair (4.52 against 4.5; no / yes on the re-asks) |
| 2 | +0.5 | 1 × | 97.5 | 8.4 | 4.94 | 37 % | no (no / yes on the re-asks) |
| 2 | the rest | 2, 3 × | 24–51 | 11–29 | 7–32 | – | no |

**What it says**
1. **Hunger matters only where too much food kills.** Walking that burns does not do it alone: no world with harmless fullness holds.
2. **What parts the pays is bursting, not starving.** A flat-paid eater always takes the next 100 and dies of it, because the danger is further off than he weighs.
   With discount 0.999 he still dies 23 per 100k. Such a world makes today's pay wrong; it is not a cure for his starving.
3. **Walking at 3 × is too dear** (Kanagawa's narrow band again); at 2 × one need still lives, two needs are at the edge.
4. **E2 comes back in such a world:** pay for food taken up lives about as long as need alone (0.60 against 0.67; 1.64 against 1.28). The choice would be flat against either.
5. The hungry eater rests about three quarters of his life with one need. That is an animal with nothing else to want; it also means less practice for a learner.

**What it cannot say**
- How a LEARNER fares. Published: at 3M steps all of Yoshida's pays were alike, the winner showed at 27M. **A race of pays at ≤ 1M would probably show nothing.** Check that before flying one.
- That he would starve less than today. Here spells begin only while walking, so an eater who rests more is stuck less: that is my assumption, not a finding.
- Dry spells and the 1-in-200 finding rate are fitted or chosen, not measured in his room. A perfect plan sees his spells coming to an end as well as the sum does.

## My advice to the sitting (DRAFT, nothing built)
- Stage 3's hunger world: **Yoshida's rule, dead at one full store above full, walking free first**; one need while the room is food-only, two when water is in. Then walking up to 2 × with one need, never 3 ×.
- It needs one option in `jack_env.py` (energy may rise to 2, death there, he feels how over-full he is), default off.
- It must come WITH a new pay (E2 or need alone). With today's pay it is a trap.
- Not before a brain is chosen, and not as a race of pays under a few million decisions.
