# OUTSIDER — 2026-12-09 (cold read: code, PLAN, PRIORS, PROGRESS, results)

## 1. The one thing most likely wrong

**"He keeps learning" is credited on a replay buffer that never forgets.**
`pilot_b.py:372` sets `buffer_size=max(int(T), 50_000)`: at T = 1M the buffer
holds every decision of the run. K1 (`forge/r1.py:21`, resets every 50k; S2-B's
`param_resets` stop at 950k, `pilot_b2.py:661`) wipes the network and relearns
from that whole record. So the 10/10 and 20/20 "keeps eating late" results test
*retraining on everything ever seen*, not learning that keeps going. The record
is not in doubt: Continual-Dreamer (FIFO forgets by 2–4M) and AltNet ("a 400k
FIFO worse") are already in PRIORS §6 and §31. END-FIT row 2 ("collapse guard
has a verdict") and M7 lean on a regime that ends at 55 h of life. His life on
an owner's machine runs past that, and with a pixel eye a whole-life buffer
cannot be stored. Past 1M, either resets continue and each one erases whatever
has scrolled out of the buffer, or they stop and the learn-then-lose that K1
was seated to cure comes back. Neither case has been measured. Stage 3 and
every later seat are being built on this keep.

A related point: `GAMMA = 0.995` (`pilot_b.py:148`) is a horizon of 200
decisions, about 40 s. That works today only because `dr100-eat` pays +100 at
the moment of eating. Basal drain alone empties him in 3,000 decisions
(`drives.py:66`), and sleep and temperature (`needs.py`) run on hours. Nothing
in the seated learner can value those needs.

## 2. Is the first job the right job?

Partly. Check 2 (B without handed kinds) is exactly right. The `bins16`/kind
eye hands him "this is food", and a learner beating the hand forager (33.1 vs
29.4) shows the ceiling was never a ceiling. But the race world itself is
wrong for choosing a brain. It has one need (food_floor_only, energy), an
immediate +100 meal reward, full visibility of labelled kinds, a rover with 8
actions, and a buffer the size of the whole life. Model-free SAC is known to
win in exactly that setting, and the prereg says so (B ≥ A predicted). A strong
group would not spend 250–430 GPU-h, two to three months of quota, to confirm
a predicted tie on a task Jack has already outgrown. They would (a) finish
check 2, (b) add a bounded memory and a second need to the race world, and
only then (c) price A, on a world where planning and memory could actually
matter.

## 3. Three experiments

**E1 — bounded-buffer keep (stationary).** S2-B unchanged except
`buffer_size` = 100k, 1M decisions, 3 seeds (3001–3003). The existing 1M-buffer
runs serve as the arm it is compared with. Cost: 3 × 1M = 3M decisions ≈ 30
kernel-h at 28/s (about 47 at the 15.6 h/unit price). Prediction: late meals
stay near 30 but dip after each reset. In a stationary world, recent data from
a competent forager is enough to relearn from. If it holds, K1 stands for
stationary worlds only. If it falls, K1 is not a keep, and END-FIT row 2 is
reopened.

**E2 — the swap test (non-stationary, the real question).** Same world, but
at 300k the kind paint swaps which kind is food, and at 600k it swaps back.
Arms: K1 + 100k buffer; K1 + 1M buffer; no resets + 100k; continual backprop
(Dohare 2024) or L2-init (Kumar 2023) + 100k, with no resets. Read meals in
the first 20k decisions after the swap back (savings). Cost: 4 arms × 3
seeds × 900k ≈ 107 kernel-h, about a third of A's GPU price, all on free CPU.
Prediction: K1 + 100k shows no savings at the swap back (it relearns from
nothing), the 1M arm does, and the unit-level methods sit between them. The
winner becomes the keep for stage 3. This is T5.03 / LF.06 in miniature,
run before they are built on top of the keep.

**E3 — a second need in the race world.** Add a drink event: a second floor
kind that refills a second need (needs.py's `w` already exists as a
substrate; `jack_env` says no drinking event exists). Run S2-B at γ 0.995 and
γ 0.999, 3 seeds × 1M. Cost: one build day plus ≈ 60 kernel-h. Prediction: at
0.995 B over-serves whichever need pays sooner and dies of the other more
often than its single-need run. 0.999 does better but learns slower. If B
handles two needs, the current race world is fair; if not, A's race should be
run there, where a world model's longer horizon is what is being tested.

## 4. What the field already knows that this code ignores

- **Replay that keeps a lifetime within bounded memory:** reservoir and
  distribution-matching replay (Isele & Cosgun 2018, AAAI); CLEAR (Rolnick et
  al. 2019, NeurIPS), which mixes old replay with behaviour cloning of its own
  past policy. Both are cited for A (§31 A-M1) but never applied to the seated
  B.
- **Plasticity without wiping:** continual backprop (Dohare et al., Nature
  2024), Shrink & Perturb (Ash & Adams 2020), L2-init (Kumar et al. 2023).
  Each keeps the skill in the weights instead of relearning from a replay
  that must be kept forever. They are cited in PRIORS §6 but never raced
  against K1.
- **Homeostatic RL across many needs:** Keramati & Gutkin 2014 (eLife) and
  Yoshida et al. 2024 (Neural Networks), whose agent integrates several
  needs from a drive-reduction reward alone, with no eat bonus. Here the
  `dr100-eat` +100 is a hand-shaped meal bonus that will not carry over to
  sleep or warmth.
- **Crafter (Hafner 2021):** food, water, sleep and health in one world, with
  published DreamerV3 and model-free numbers. It is an outside known answer
  for multi-need survival that would cost no GPU here.

## 5. What they are doing right

Rules are frozen before any data, every claim has a twin that must fail, and
a failure is diagnosed in numbers (LF_04_FAIL.md is exemplary). The Director
caught the handed-kinds problem on their own and re-ordered the work before
spending A's quota. That is the right reflex; this note asks the same
question of the buffer.
