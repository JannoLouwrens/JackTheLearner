# FIELD_WATCH.md — the scout's current-state report

> Rewritten each sweep (Mon, Thu), ≤ 12 KB; history in `FIELD_WATCH_LOG.md`.
> Nominates arms; adopts nothing, changes no spec, threshold or decision.

**Sweep:** 2026-12-14 (Mon). Window: papers submitted 12-03 → 12-14. The log
has no lines for Mon 12-07 or Thu 12-10. This desk cannot tell why. It is the
third and fourth missed sweep since 11-23, so the window was widened to cover them.

**Marks.** [V] relayed from the page's own text, quotes ≤ 120 chars ·
[S] a fetch summariser's extraction of an HTML page cut at ~40k chars (weak:
check the PDF table before citing) · [c] title or listing only · [R] read in
this repo today. No abstract was read whole.

## Coverage

| Front | Queries (arXiv API, 12-03→12-14) | Rows | Opened |
|---|---|---|---|
| 1 Cores | "world model" cs.LG/AI (40 of **88**; 24 of the 40 from summary) · active inference / loss of plasticity / continual RL | 45 | 3 |
| 2 Fusion, senses | multisensory / tactile / olfaction / interoception / homeostatic (30 of **38**) | 30 | 2 |
| 3 Memory | "episodic memory" + agent | 2 | 0 |
| 4 Curriculum, curiosity | curiosity / intrinsic motivation / learning progress / autotelic · UED / open-ended / curriculum | 23 | 1 |
| 5 Worlds | survival / Crafter / Craftax / MuJoCo + agent; MuJoCo changelog (web search) | 24 | 1 |
| 6 Adults, ears | KWS / vocal learning / language acquisition · VLM reward / LLM teacher (**0 rows**) | 6 | 1 |
| Biology | q-bio.NC + learning / replay / critical period / infant | 12 | 0 |

**Gaps (not "nothing found").** 48 world-model rows and 8 multisensory rows
were never seen (page caps). The VLM-reward / LLM-teacher query returned zero,
which is probably a query too narrow rather than an empty field. No ASR/TTS/LLM
model-release check was run this sweep. MuJoCo: web search found no release
after 3.11.0 (07-27), and GitHub was not fetched, so the 11-16
`mujoco>=3.1.0` hazard is still un-rechecked (third sweep). dreamerv3 / MLX /
Craftax repos were not checked. The export API returned **no 429s** this
time, so front 6's 12-03 gap was a rate limit and not a pattern.

---

## NOMINATIONS

### N1 — Weight decay in place of the wipe: a round-2 line on `B+K1`, with a measured prior (Learning core; Death & persistence)

**Source.** *Do Dead Units Stay Dead? A Unit-Level Study of Loss of
Plasticity*, arXiv:2612.17786 (12-10). An analysis paper with no code. Its
pre-registration scorecard is reported as 33 of 53 predictions held and 13 failed [V].

**Verified.** Continual ImageNet, 2,000 two-class tasks, 3,000 updates each,
3 conv + 2×128 ReLU + linear head, SGD momentum 0.9 lr 0.01, 40 runs [V].
- "after 98% of switch-offs, the unit is active again within ten tasks" [V]. Strictly dead units come back 61–71% within 100 tasks [V].
- **Weight decay 1e-5: none of 10 runs fell in 2,000 tasks.** Under the original protocol, 38 of 40 fell (first fall at task 1,238–1,801) [V].
- **Head never reset:** first fall at task 48–250, more than ten times sooner. A head redrawn each task falls at 481–1,109 [V].
- A step-size ramp **halves switch-offs but does not delay the fall** (median −126 tasks, 99% CI −225 to +163). The predicted delay is excluded [V].
- Under Adam, 2 of 10 fell and recovered, and none ended at chance [V].

**Seat / arena.** Learning core (LC.03 holder) through the forge's round 2 on
`B+K1` (`FORGE_POOL.md:41–71` [R]). That page lists "weight decay / spectral
norm on the critic" under **"No prior in the files yet — a RESEARCH question"**
(`FORGE_POOL.md:98–101` [R]). This supplies a prior, with a value, though
weak in transfer. Proposed line, one change: **AdamW weight decay on actor
and critics, no wipes**, judged beside P0–P6 and C5 on the late half. END-FIT 2
(a Jack in people's hands cannot be wiped every 50k decisions,
`FORGE_POOL.md:48` [R]) is the reason to want a guard that never fires. It
also feeds `LF.06`, the hand-over gate.

**Two readings for lines already in the pool:**
- **P1 (ReDo):** the step-size result is a measured instance of LESSONS 8. Fewer dead units did not mean a later collapse, so dormancy is a proxy for plasticity. This supports §5's prediction, already on file, that P1 sits **below** K1.
- **P5 (injection, fresh head):** a reset head buys ten times the life. That is direct support for P5's mechanism.

**Cost.** One more P-line at round 2's rung (S ≥ 150k, the same seeds as the
others). That is the price of any other P-line, CPU or Kaggle CPU. SBX's optimiser is optax.
Swapping in `adamw` is likely a small code change rather than a knob [c, not checked].

**Might win:** it is the only guard in the pool that is continuous, cheap and
zero-event, so no life can straddle it. That attacks the measured 20.5%
straddle-failure rate (`FORGE_POOL.md:46` [R]) at its root. The record's
"layer normalization and weight decay together" (Lyle 2024,
`PUBLISHED_PRIORS.md:972` [R]) points the same way.

**Might lose:**
1. Supervised continual ImageNet with SGD, not replay SAC with Adam. Under Adam the paper's own collapse dynamics differ.
2. §5 says K1's rescue is a *collapse*, not dormancy, and Lyle 2023 finds plasticity loss "often occurs in the absence of saturated units" [R].
3. J17's h1 (LN + weight decay) failed a *different* cure rule (eye runaway, one seed; ruling 77/92 [R]). That is not this question, but it is a loss on file.
4. The value 1e-5 is SGD-coupled. AdamW's decoupled decay needs its own value, and none is on file.
5. ≤ 10 runs per setting, medians and ranges, no CIs on the headline.

---

## EVIDENCE ON LIVE NOMINATIONS

- **12-03 N1 (EFE known-answer for `wm-efe`)** and **12-03 N2 (CORA / fixed-rotation twin for `WM.02`):** no repo hit outside these two files [R]. Unentered. No new paper.
- **11-26 N1 (stability gap → `LF.06`, ruling 129):** still held [R]. SPM 2612.08289 (below) is a *lifelong* plasticity method whose oracle needs the task boundary, so it does not answer the hand-over question.
- **11-26 N2:** in the pool as K9/C4 [R]. The dead-units paper's "head never reset → ten times sooner" fits the K-family's premise that resets work, but it measures supervised learning, not SAC.
- Still unentered, no repo hit [R]: 11-19 N1–N3, 11-12 N2, 11-11 N1–N3.

---

## WATCHLIST

| Item | What it is | Promote on |
|---|---|---|
| **BodyFutures** 2612.17733 | An interoceptive world model predicts future body state and "Future Action Capacity" (FeverAnt: MuJoCo Ant with heat, wear, energy). PPO from scratch with a preservation reward. 5 seeds × 50 episodes, hierarchical CIs: task reward 0.919 vs 0.824 (Δ 0.095 [0.065, 0.124]), effort/contact −0.060 [V]. Two confounds: the arms use **different learning rates** (1e-4 vs 3e-4), and **there is no component ablation**. The authors say the result "does not establish that the forecast term alone … causes the gains" [V]. The IWM is frozen after fitting, which would be ineligible inside him. The only interoception-in-an-agent paper in three sweeps (Interoception and Body schema seats, `NE.02` / `UB.14`). | An equal-LR rerun plus a forecast-term ablation; code. Then it becomes an arm: his own plastic forecast of his needs as an auxiliary target. |
| **KWS-M33** 2612.18764 | A streaming, causal ear of **39,847 weights**: GSC v2 official test 94.27% on 3 seeds at 3.83 MMAC/s; DS-CNN-40K 92.53, BC-ResNet-causal-40K 93.41 [V/S]. It is a student distilled from a 583K teacher and a frozen openWakeWord teacher (an adult's outputs as targets, weights not inside the student). Runs on a Cortex-M33 MCU, hardware unlike ours. Sole author with patents pending, no code URL. Our N7-kws-2 BC-ResNet-1 row PASSED at 96.3–97.5 *non-streaming* [R], so this is a streaming reference, not a better ear. | A repro kit URL; an undistilled student number (what the adult's teaching buys). |
| **Hear the Contact** 2612.09437 | An acoustic world model predicts the sound of the robot's contacts. Contact rate 13% (motion only) → 91% (with sound) [V]. Pretrained on ObjectFolder sim, 3 seeds, labelled "Preliminary". The idea of sound as a teacher of touch is a fusion arm idea (`UB.10`, Touch). | A from-scratch variant; anything beyond one demonstrator and one room. |
| **SPM** 2612.08289 | Revives dead units and rescales gradients in rank-deficient layers. Tested on JellyBeanWorld, CW10, CartPole. Uses a task-boundary **oracle that baselines lack**. CW10 583.7 ± 163 vs 431.2 ± 120, **p = 0.135** [S]. The repo README describes a differently named method (PALR) [S]. | A boundary-free run; the dead-only / rank-only controls the authors list as "not yet run". |
| Carried from 12-03 | ZeroHero 2611.34635; JEP-AV 2611.37579; M-TaSA 2612.00827; Stone Island 2612.03487; Tartar 2611.38733 [c]; VIBES; context encoders 2610.06651v2; RSSM uncertainty 2611.34830; spectral successor features 2611.26504; HaM-World 2605.05951. Not re-checked this sweep. | As 12-03. |

**Biology, one line.** 2612.09229: nine numbers per neuron predict fly wiring
(AUC 0.925 / 0.932), and the same rule defines a recurrent net that learns [c].
2612.12218: a backprop-free local online rule with O(1) memory and a NumPy
reference [c]. Neither is opened. They are plasticity rules, not learners.

---

## NO-ACTION

- **Learning core:** all 88 world-model rows are video/robot/LLM-scale or frozen (V-JEPA 2, Wan2.1). AMODE 2612.15008 (Atari100K/DMC, AAAI'27) gives no code or sizes [c]. ContactWM 2612.12429 reports 80.3% vs PPO 26.4% at equal steps [S], but it is manipulation, not a needs world.
- **Deliberation / Fast-slow:** nothing at our size. Planners over frozen JEPAs (2612.11606, 2612.16738) are ineligible inside him.
- **Sensory fusion:** WorldTriage 2612.18338 repairs frozen video+audio models, so it is ineligible. GUAVA 2612.10961 adapts foundation models to olfaction, also ineligible.
- **Episodic retrieval:** 2 rows, both LLM harnesses.
- **Curiosity:** empowerment through contacts 2612.09137 has no learning (greedy 16-action lookahead, walker summit 10/10 vs 0/10 [S]). `CURIOSITY_BAKEOFF.md:166` already skips empowerment for estimator cost [R], and this is not new evidence against that.
- **Curriculum / UED:** 17 rows, all LLM / GNN / quantum. CoGrow 2612.18192 (Craftax +76.9%) uses an LLM planner, so it is a reference only.
- **World:** NetHack+ 2612.06161 is an LLM harness that needs hosted credentials, and NLE is already priced in `SURVIVAL_WORLD.md` §1.4 [R].
- **Smell, taste, voice, pain, temperature:** no from-scratch agent paper.
- **Adults:** no release checked. HumanoidDojo 2612.11989 (40 tasks) [c] is a body benchmark to recheck when the rover gives way.

**Philosophy served:** 3 (a research hole the forge named is answered with a
dated prior, and two pool lines' priors are sharpened by measurement), 7
(END-FIT 2: a guard a handed-over Jack can carry without being wiped), 4
(a step-size ramp that moved the proxy and not the outcome is flagged as a
LESSONS 8 instance), 2 (frozen IWMs, frozen JEPAs and distilled teachers are
kept outside him).
