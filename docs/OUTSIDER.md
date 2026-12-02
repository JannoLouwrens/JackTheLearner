# OUTSIDER — 2026-12-02 (cold read, 40 min; the off-limits pages were not read)

## 1. The one thing most likely wrong

**The living brain's harness can't remember a meal long enough to learn from it, so the races run on it ruled out learners for a reason that may lie in the harness.** CHAMPIONS END-FIT names `wm-latent` on the survival stack as today's living brain. In `experiments/survival.py`:

- `:63` `GAMMA = 0.95` gives a horizon of 1/(1−γ) = 20 decisions, which is 4 s. FORAGER_RACE step 3: random ate 22–27 floor meals in 60 lives of about 290 s each, so a meal comes about once every **3,500 decisions**. At that spacing a meal is discounted by 0.95^3500 ≈ 0. The movement drain, by contrast, is charged on every decision (`drives.py:382`, drain up to 3× basal).
- `:68` `REPLAY_CAP = 256`. The comment says it was "kept so the timed shape holds", so it is a timing-test artifact, not a learning choice. With `LC_BATCH = 16` (`cores.py:515`) and `train_ratio = 0.25` (`:146`), a meal's transition is drawn about **4 times** in expectation. Then it is gone, and ~875 updates follow on meal-free data before the next meal.
- `:130` advantages are normalised over each 64-decision segment. In a segment with no meal, critic noise of size ~1e-5 is stretched to unit variance. AWR then weights it exp(z), about 11 for the best of 64 draws (`cores.py:560`). A real meal's z ≈ 7.9 is clipped at `AWR_WMAX = 20`. **So a meal counts at most about twice as much as the luckiest noise action.** DreamerV3 normalises returns by max(1, P95−P5) to stop exactly this.

All three point toward lying still, and that is what was measured: every learner ate *half* what random ate (13–17 against 22–27 meals). The forager race's NONE CLEARS and the LC.09 arms it ruled out (wm-dyn, wm-efe, dreamer-xs) were decided on this harness. On a harness that drops the reward, those are **verdicts on the harness, not on the arms.** The SAC pilot that eats (pilot_b: γ 0.995, a 1M buffer, +100 per meal) fits this reading. The fault is the stack, not the idea of a home-made brain.

## 2. Is the first job the right job?

Partly. Reading sealed results honestly is right. The wrong part is choosing the brain (A against B, a verdict "Jan–Feb 2027") at **28 decisions/s** in a 40-substep RK4 world, with 2–3 seeds a cell. The record's homeostatic forager (Yoshida et al. 2024, Neural Networks 177:106379; PRIORS §13) took **150M steps** at γ 0.99. Jack's budgets are 40k to 1M. A strong group would spend this week on throughput: a JAX twin of the foraging task (same rays, needs, food constants and respawns) on the free T4, then race brains on 10–100M decisions × 10 seeds there, and use MuJoCo only to confirm winners. The seat decided on one seed (POLICY_LOSS_RACE: tanh-awr beats awr on s152 alone) is a symptom of a starved sample budget.

## 3. Three experiments

**E1. Harness repair, same arm** (≈ 0.5M decisions, ≈ 5 CPU-h, one Kaggle session with 6 cells in parallel). `wm-latent`, 60 lives, seeds 153/154/155, two arms. *As-is* against *patched*: γ 0.995, a ring of 50k, advantages normalised over the batch with a max(1, ·) floor. Nothing else changes. Control: the random floor. **Predict:** patched eats at least as much as random on ≥ 2 of 3 seeds; as-is repeats 13–17. If patched beats random: re-open FORAGER_RACE's verdicts with the patched harness. If patched is still below random: I am wrong, and the deficit is in the representation (the J3 lead), not the harness.

**E2. A JAX twin for brain screening** (about a day to build; then 1 T4-hour ≈ 1e8–1e9 decisions with PureJaxRL PPO over 1,024 copies). Cross-check it first: random's meal rate in the twin must match MuJoCo's 1 per ~3,500 decisions within 20%, or the twin is void. **Predict:** PPO-GRU at γ ≥ 0.99 forages within 10–50M decisions, and at γ 0.95 it never does. This changes stage 2. A and B, and every LC.09 arm, get pre-screened at 10 seeds for the cost of one MuJoCo cell.

**E3. Switch on the speed options already built** (≈ 30k decisions, under 2 minutes on the box). `implicitfast` + `lazy_contact_audio` + `native_substep` against today's defaults (`jack_env.py:420-525`, all off by default), random policy, same seed. **Predict:** 3–10× the decisions/s. PRIORS §4 itself predicts 500–2,000/s. If the gain is ≥ 3× and the identity tests hold, make it the default for every new cell. Each later run then costs less than a third as much.

## 4. What the field knows that this code ignores

- **Return/advantage scale:** DreamerV3's percentile return normalisation with a max(1, ·) floor (Hafner 2023); PopArt (van Hasselt 2016). Do not normalise per segment.
- **Rare-event replay:** prioritised experience replay (Schaul 2016). Large buffers are the default for SAC/DQN; 256 is not a replay buffer.
- **Horizon matched to the task:** Yoshida 2024 used γ 0.99 and 150M steps; average-reward RL (Wan, Naik & Sutton 2021) suits one endless life better than γ < 1.
- **Throughput as method:** PureJaxRL (Lu 2022), Craftax (Matthews 2024), XLand-MiniGrid (Nikulin 2024). These are tools for screening; none of them goes inside him.
- **Keep learning:** continual backprop / L2 (Dohare 2024, Nature) is in PRIORS §20. Race it in the twin at 100M, where loss of plasticity actually shows.

## 5. What they are doing right

Readers are sealed before results exist, every claim has a control that must fail, and the reasons for failures are written down (LF_04_FAIL §2 says plainly what a pass needs). The research pages are unusually honest about what was "not verified". That is why the arithmetic above can be checked against their own numbers.
