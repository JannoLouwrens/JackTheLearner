# THE OUTSIDER — 27 December 2026

A cold read. Numbers marked † are mine, from today: short runs of saved brains on the box, a look and not a verdict.

## 1. The one thing most likely wrong

**The assumption that "food in sight" means food. In his world it usually does not, and nothing tells him.**

- When he eats, the food stays where it is, looks the same, and feeds nobody for about 251 decisions (`drives.py:354`; 0.75 × 66.9 s). `fast_sim.py:248` says so: "a food that has been eaten and is regrowing keeps its look". No sense reports it, and brain B has no memory.
- † Four grown B+K1 brains (1463, 1464, 1467, 1470), 26,164 looks with food in sight: **the nearest food seen was edible on 19 % of them** (8–28 % by brain). The other 81 % he was looking at an empty plate.
- So "push at the food you see" fails four times in five in the life he learns from. A critic with no memory must average the full and the empty plate, and the heading then carries little value.
- That could explain three puzzles: his push lies within 45° of food only 41 % of the time even in lives that go well; his critic's best heading does no better than his actor's (.4139 against .4149); and he ignores food when dry. In those 24 test lives nothing had been eaten yet, so all the food was real: the hand rule was right to trust its eyes, and his life had taught him not to.
- † What the missing sign is worth: the same hand rule, four worlds, 4,500 decisions each. Today's eye: 78 meals. Eaten food hidden until it is back: **136 meals, 1.74 ×, 4 of 4 worlds.**

**Against me.** Hiding eaten food from the four *grown* brains did not help them (none clearly ate more, single runs). They were raised without the sign, so this does not settle it. J68's arrow, which skips food it remembers as eaten, gave a learner only 1.18 ×. The cause is unproven until brains are *raised* with the sign.

**Ruled out †.** I suspected his sticky hands (`w0.py:373`: hunger weakens his push but not his grip). Letting go freed 1 more life in the 10 pairs that finished. Not the cause.

## 2. Is the first job the right job?

Right symptom, wrong suspect. "Critic or actor?" (J71) assumes the lesson was there to learn. A strong group would first ask whether the observation holds the answer. On most looks it does not.

I would **not** buy the hard-starts page (~96 kernel-hours; its own forecast is a yes 1 time in 10) before experiment 1 is read. Let what is flying land (J61, J64), but open no new contest in this room: its rankings may partly measure who copes best with empty plates.

## 3. Three experiments

**E1. Raise him where an eaten food looks eaten.** While a food regrows, its rays stop reading "food". Three arms: today; the true sign; a twin where the sign falls on a *wrong* food for equally long. B+K1, 10 paired seeds, 300,000 decisions.
- Cost: 9M decisions, about 90 run-hours at 28/s, ≈ 30 kernel-hours with several runs a kernel.
- Predict: meals ≥ 1.4 ×, starvations ≤ 0.67 ×, aim at food above 60 %; the twin no better than today.
- Yes → it becomes the room's standard, and eye, memory-size and turned-memory results are checked once each in it. No → I am wrong, J71 goes on, and the empty plate is struck off with a number.

**E2. Tell him only how long ago he ate.** `clock_sense.py` is built and no run uses it. Same seeds and length as E1, one extra arm, ≈ 10 kernel-hours.
- Predict: 1.1–1.3 ×, less than E1, because it does not say *which* food is empty.
- If it matches E1, the world can stay as it is and he needs a feeling of a full stomach. If it does nothing while E1 works, the sign must be on the food, or he needs memory.

**E3. Find where the time goes.** `PLAN.md` says the simulator is the bottleneck. † World plus actor cost 9 ms a decision here, about 110 a second; training runs at 20–28. So learning probably takes most of the time now (Kaggle cores may be slower; that is the test).
- Cost: one kernel, about 1 hour, 100,000 decisions: time split into world, update and the rest, at 1, 0.5 and 0.25 updates a decision.
- Predict: the world is under 40 %, and half the updates give ≥ 1.4 × the speed.
- Yes → race 0.5 against 1 once, since a win makes every later test cheaper. No → go back to the simulator.

## 4. What the field already knows

- **Published worlds show it or remove it.** Crafter draws a ripe plant differently from an unripe one (`objects.py`, `Plant.texture`). Yoshida's two-resource ant world, your nearest twin, removes the eaten food and puts a new one elsewhere (`two_resource_env.py`). I read both files today. `PUBLISHED_PRIORS` §3's "ours beside theirs" table compares meal size, resets and heat, not this.
- **Perceptual aliasing** (Whitehead & Ballard 1991; Singh, Jaakkola & Jordan 1994): when two states look alike, a learner without memory settles on a compromise that can be poor in both. The known cures are a sign, a memory, or a history of looks.
- **Asymmetric critics** (Pinto et al. 2017): the critic may be told the hidden state during training while the actor sees only his senses. If you want the plate to stay ambiguous, this is the cheap way to teach it. The told number is a teacher, not a part of him.
- **Order of work:** give a learner the hidden variable *first*. If it does not help, stop. If it does, make him earn it by memory. The hidden variable here is "is it ripe", not only "where is it".

## 5. What they are doing right

- Twins that must fail, rules frozen before runs, and misses kept on the page: that is why I could test my idea in 15 minutes from saved brains.
- `hand_over.py` is an excellent experiment. It proved a meal was in reach, which is what made the empty plate visible.
