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
