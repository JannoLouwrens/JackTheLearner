# OUTSIDER — 2026-12-16 (cold read, 40 min; written without LESSONS/DECISIONS/OVERSIGHT)

## 1. The one thing most likely wrong

**The assumption is that his learner will find out *what food looks like* from the value
error alone, and that the fix is a better eye.** Every time he has eaten from sight, something
outside the learner had already made the link between what he sees and what he eats:
- the labelled eye: the world gives him each object's kind (`teacher_labels.py`, bins16);
- the mouth-named eye H: a hand-written count table, P(meal | code) / P(code)
  (`mouth_eye.py:1-12`), sitting in front of SAC;
- the mouth-taxis reflex: 55–78 meals against random's 4–14 (PROGRESS).

When nothing makes that link for him, he does worse than having no eye: unlabelled eyes give
10–48 % of blind (PROGRESS). Over 60 lives, every learner in the forager race ate about half
of random's floor meals, 13–17 against 22–27 (`FORAGER_RACE.md`).

The eye gives him nothing to grip. Each ray's "material" is one number made from the geom's
index, `(gid*0.37 % 0.8)+0.1` (`w0.py:225`). Food has no visual feature it shares with other
food. Unlike the conv eye, the flat MLP shares no weights across the 128 rays, so it would
have to learn a narrow "≈0.47 means food" bump on each ray separately. The only signal for
that is a TD error from a meal about every 500 decisions, even for the hand forager. Your own
priors put learning food from raw sight at about 5e7 decisions; you run 3e5 (ROADMAP M3). At
~28 decisions/s, 5e7 is about 500 Kaggle CPU-hours per seed.

So the eye races (E2, e2b, e2c, the learned-filter rival) mostly measure **which hand-made
front end solves the association**. They do not measure a brain that solves it. That is
months of work that cannot pick a brain. H's tables already work. That shows the link is
learnable from his own meals, but **the thing that learns it belongs inside him, as a trained
head**, not as a count table bolted onto his eye.

## 2. Is the first job the right job?

Partly. E3 (the teacher's labels go only to the critic, à la Pinto/Baisero) is sound field
practice. Its must-fail twin is good. But it still answers "how do we get kind information
to him". A strong group would spend this week on two other things:
- **(a)** A self-supervised "will I eat soon" predictor inside B, trained from scratch on his
  own meals (§3, E-a).
- **(b)** A world fast enough to reach the published budgets (E-c).

Brain A on H is the right instinct: Dreamer's reward head *is* a learned meal predictor. But
running it behind H hands A an answer its own reward head should have to earn.

## 3. Three experiments

**E-a: meal prediction as an auxiliary head in B (UNREAL-style).**
- *Setup:* a small head on the critic's input predicts "a meal within k=25 decisions".
  Training batches are drawn half from windows before a meal and half from other windows
  (Jaderberg 2016's balanced sampling). It reads the raw unlabelled row128 eye and nothing
  else.
- *Arms:* B+aux, plain B, and a yoked twin whose targets are the meal times of a random
  decision. The twin reuses the `YokedMouthEye` logic and must fail.
- *Cost:* 3 arms × 3 seeds × 300k = 2.7M decisions, about 27 Kaggle CPU-h, or 9 kernels of
  about 3 h each.
- *Prediction:* B+aux eats late on ≥2/3 seeds and gets within 2× of H; the twin and plain B
  stay below blind.
- *If it holds:* H's job moves inside him, the eye seat stops racing front ends, and A vs B is
  raced on a raw eye.
- *If it fails:* the association itself is out of reach at 3e5, and E-c is what decides.

**E-b: the shared-weight conv eye, re-run without the roll.**
- *Why:* `conv_eye.py:50-53` was read NOT SHOWN on one seed at 100k. That run used a ±6-ray
  roll, which turns the view while leaving the action unchanged. You found this yourselves,
  and the arm was never re-run without it.
- *Setup:* the conv1d encoder with no augmentation, or with the roll applied to the drive
  vector too, against the flat MLP. Same raw eye.
- *Cost:* 2 arms × 3 seeds × 300k = 1.8M decisions, about 18 CPU-h.
- *Prediction:* the conv eye beats flat on ≥2/3 seeds, because sharing one detector across
  128 rays divides what must be learned by about 128.
- *If it holds:* the "wide eyes hurt" finding becomes "unshared wide eyes hurt", and the
  learned-filter rival is the wrong rival.

**E-c: a known-answer JAX port of the forage task.**
- *Setup:* port the forage task to JAX (point-mass rover, the row128 ray eye, `drives.py`'s
  energy law, floor food, no arms or audio) and run PureJaxRL PPO with 1–4k parallel copies
  on the free T4.
- *Known answer first:* on seeds 241–250, the ported `HandForager2` must eat within ±15 % of
  its meals per life in W0.
- *Cost:* about 2 days of building. It uses 0 W0 decisions and about 1–2 T4-h.
- *Prediction:* ≥1e5 decisions/s, so 5e7 takes under 10 minutes. I expect PPO from scratch
  on the raw hashed eye to eat at 1e7–5e7.
- *If it does:* every "unlabelled eye" result so far was a budget artefact. The MuJoCo body
  becomes a transfer target, not the place where curriculum and brain questions are first
  asked.
- *If it does not:* encoding (`w0.py:225`) is the real defect, and the world should give
  materials real visual features.
- *END-FIT:* this does not close "still learning on a person's machine". The same weights
  keep learning there, just slower.

## 4. What the field already knows that this code ignores

- **Auxiliary reward prediction:** UNREAL (Jaderberg et al. 2016, arXiv 1611.05397). With a
  balanced replay of rewarding and non-rewarding histories it learned about 10× faster on 3D
  Labyrinth. It is the learned, inside-him form of `MouthEye`.
- **General value functions / Horde:** Sutton et al. 2011. Many small learned predictions of
  the form "will I eat / be hurt / get warm if I go this way" are how a creature builds kind
  knowledge from its own body. Each need gets its own prediction, all learned from scratch.
- **Speed is what makes the record reachable:** Craftax (Matthews et al., ICML 2024, arXiv
  2402.16801) runs 1e9 PPO steps in under an hour on one GPU; PureJaxRL and MJX do the same
  for control. Your priors cite their scores but not their method: the record's results come
  from 1e7–1e9 steps, not from smarter learners at 1e6.
- **Weight sharing and equivariance on a retina:** DrQ's shift works only because it leaves
  the best action unchanged (Kostrikov 2020). For a ring of rays, the right step is a circular
  conv with no augmentation, or rotating the drive together with the view.
- **Biology:** conditioned taste aversion (Garcia & Koelling 1966) attaches meaning to a
  *cue* through a learned association inside the animal. It does not come from a
  pre-labelled sensory front end.

## 5. What they are doing right

Rules are frozen before results, with must-fail twins (yoked mouth, deranged labels), and
brain B had to reproduce published SAC numbers before it was trusted. That is stricter than
most published RL.

The team reports its own nulls plainly, e.g. "learners eat less than random". That honesty
is why the finding above could be read off your own files.
