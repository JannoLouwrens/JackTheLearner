# OUTSIDER — 2026-12-16 (cold read)

## 1. The one thing most likely wrong

**The assumption is that his learner will find out *what food looks like* from the value
error alone, and that the fix is a better eye.** Each time he has eaten from sight, something
outside the learner had already linked how things look to food:
- the labelled eye: the world hands him each object's kind;
- the mouth-named eye H: a hand-written count table, P(meal|code)/P(code)
  (`mouth_eye.py:1-12`), in front of SAC;
- the taxis reflex: 55–78 meals against random's 4–14.

Without such a link he does worse than blind: unlabelled eyes give 10–48 % of blind
(PROGRESS). In the forager race, all learners ate about half of random's floor meals over 60
lives, 13–17 against 22–27 (`FORAGER_RACE.md`).

The eye gives him little to grip. A ray's "material" is one number hashed from the geom
index, `(gid*0.37 % 0.8)+0.1` (`w0.py:225`), so foods share no visual feature. The flat MLP
shares no weights across 128 rays, so it must learn a narrow "≈0.47 = food" bump on each ray
separately. The only signal is a TD error from a meal about every 500 decisions.

Your priors put raw-sight learning near 5e7 decisions; you run 3e5 (ROADMAP M3). At 28/s,
5e7 is about 500 Kaggle CPU-hours per seed. So the eye races (E2, e2b, e2c, the
learned-filter rival) mostly measure which hand-made front end does the linking — no brain
can be picked from them. H proves the link can be learned from his own meals. **What learns
it belongs inside him, as a trained head,** not as a count table on his eye.

## 2. Is the first job the right job?

Partly. E3 (labels to the critic only, Pinto/Baisero) is sound, and its twin is good. But it
still asks "how do we get kind information to him". A strong group would spend this week on:
- **(a)** a self-supervised "will I eat soon" head inside B (E-a);
- **(b)** a world fast enough to reach the published budgets (E-c).

Brain A on H is the right instinct, because Dreamer's reward head is itself a meal predictor.
But behind H, A is handed what that head should have to earn.

## 3. Three experiments

**E-a: a meal-prediction head in B (UNREAL-style).**
- *Setup:* a head on the critic's input predicts "a meal within 25 decisions". Batches are
  half windows before a meal, half other windows. Input is the raw row128 eye only.
- *Arms:* B+aux, plain B, and a yoked twin whose targets come from random decisions
  (`YokedMouthEye` logic; it must fail).
- *Cost:* 3 arms × 3 seeds × 300k = 2.7M decisions, about 27 CPU-h (9 kernels of ~3 h).
- *Prediction:* B+aux eats late on ≥2/3 seeds, within 2× of H; twin and plain B stay below
  blind.
- *If it holds:* H moves inside him, and A vs B is raced on a raw eye.
- *If it fails:* the link is out of reach at 3e5, and E-c decides.

**E-b: the shared-weight conv eye, without the roll.**
- *Why:* the conv eye was read NOT SHOWN on one seed at 100k (`conv_eye.py:50-53`), with a
  roll that turns the view but not the action. You diagnosed this yourselves; it was never
  re-run.
- *Setup:* conv1d with no roll (or the drive rotated with the view) against flat. Same raw eye.
- *Cost:* 2 × 3 × 300k = 1.8M decisions, about 18 CPU-h.
- *Prediction:* conv wins ≥2/3 seeds, since one detector shared by 128 rays is 128× less to
  learn.
- *If it holds:* "wide eyes hurt" becomes "unshared wide eyes hurt", and the learned-filter
  rival is the wrong rival.

**E-c: a known-answer JAX port of the forage task.**
- *Setup:* a JAX copy of the forage task (point-mass rover, row128 eye, `drives.py` energy,
  floor food, no arms or audio), with PureJaxRL PPO on 1–4k copies on the free T4.
- *Known answer first:* on seeds 241–250 the port's `HandForager2` must eat within ±15 % of
  what it eats in W0.
- *Cost:* about 2 days of building, 0 W0 decisions, 1–2 T4-h.
- *Prediction:* ≥1e5 decisions/s, so 5e7 in under 10 minutes; PPO on the raw eye eats by
  1e7–5e7.
- *If it does:* the unlabelled-eye failures were a budget artefact. MuJoCo becomes the
  transfer target, not where brain and curriculum questions are first asked.
- *If it does not:* `w0.py:225` is the defect, and materials need real visual features.
- *END-FIT:* untouched; the same weights keep learning on a person's machine.

## 4. What the field already knows that this code ignores

- **UNREAL** (Jaderberg 2016, arXiv 1611.05397): reward prediction from a balanced replay;
  about 10× faster on 3D Labyrinth. It is `MouthEye`, learned and inside him.
- **Horde / general value functions** (Sutton 2011): many small learned predictions ("will I
  eat / be hurt / get warm this way"), one per need, from scratch.
- **Craftax** (Matthews, ICML 2024, arXiv 2402.16801): 1e9 PPO steps in under an hour on one
  GPU; PureJaxRL and MJX do the same for control. The record's results come from 1e7–1e9
  steps, not from smarter learners at 1e6.
- **Retina equivariance:** DrQ's shift works because it leaves the best action unchanged
  (Kostrikov 2020). For a ring of rays, use a circular conv, or rotate the action with the
  view.
- **Biology:** conditioned taste aversion (Garcia & Koelling 1966) gives a cue its meaning
  through an association learned inside the animal, not through a labelled front end.

## 5. What they are doing right

Rules are frozen first, with must-fail twins (yoked mouth, deranged labels), and B had to
reproduce published SAC numbers before it was trusted. That is stricter than most RL papers.
Nulls are reported plainly ("learners eat less than random"), which is why this finding
could be read off your own files.
