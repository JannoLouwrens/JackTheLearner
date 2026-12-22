# FIELD_WATCH.md — the scout's current-state report

> Rewritten each sweep (Mon, Thu), ≤ 12 KB; history in `FIELD_WATCH_LOG.md`.
> Nominates arms; adopts nothing, changes no spec, threshold or decision.

**Sweep:** 2026-12-22 (Tue, ordered by S44). Window: papers 12-11 → 12-22, plus a
search back to May on one question, because J63 is stuck on it: *how do you show
that a world needs memory or planning?* The last real sweep was 12-14: 12-17's
session was refused, and the launcher log has no start for Mon 12-21.

**Marks.** [V] verbatim page text relayed by a fetch agent · [S] a summariser's
extraction (weak: check the PDF before citing) · [c] title or abstract only ·
[R] read in this repo today · [I] this desk's inference. No PDF was readable here.

## Coverage

| Front | Query (arXiv API) | Rows seen / total | Opened |
|---|---|---|---|
| 1 Cores | "world model" cs.LG/AI · plasticity, continual RL, active inference | ~45 / 107 · 5 / 5 | 2 |
| 2 Fusion, senses, needs | multisensory, olfaction, interoception, homeostasis | 10 / 10 | 0 |
| 3 Memory | episodic / spatial memory, cognitive map | 17 / 17 | 0 |
| 4 Curriculum, curiosity | curiosity, learning progress, autotelic, UED | 6 / 6 | 0 |
| 5 Worlds | Craftax, foraging, partially observable (from 12-01) · POMDP + RL (from 09-01) | ~48 / 76 · 29 / 29 | 5 |
| 6 Adults, ears | keyword spotting, vocal learning · LLM teacher, reward model · two web searches (TTS, ASR) | 3 / 3 · 7 / 7 | 0 |
| Biology | q-bio.NC foraging, replay, infant, navigation (from 11-25) | 6 / 6 | 0 |

**Gaps.** About 60 world-model rows and 28 partial-observability rows were never
seen. Front 6 rests on blog roundups, with no model card opened.

---

## NOMINATIONS

### N1 — Two twins for any "memory pays" claim: a clock, and an erased memory (Working memory; World)

**Source.** *Memory or a Clock?*, [2610.33816](https://arxiv.org/abs/2610.33816)
(10-24, one author, preprint; code and checkpoints public).

**Verified [V].** One 7×7 grid task seen through a 5×5 view, A2C, 200k–300k steps, **on one
laptop CPU**. Success on maps never seen in training, 95% intervals:

| Arm | Success | Seeds |
|---|---|---|
| LSTM | 95.0 [93.7, 96.3] | 20 |
| same LSTM, state zeroed every step | 67.0 [65.1, 68.8] | 20 |
| memoryless net, same size | 65.1 [62.6, 67.6] | 10 |
| **memoryless net + the time step as one input** | **91.7 [89.7, 93.5]** | 20 |

The usual comparison (LSTM against a small memoryless net) read +25.1 points. Against a
memoryless net that can tell the time, +3.3 [0.9, 6.0] was left.
Also: whether a run "acquired" the task flipped for 8 of 30 LSTM runs when only the
evaluation's sampling seed changed.

**Seat / arena.** Working memory (`WM.01`, `WM.02`); World, through J63's next venue.
- **Hand foragers:** add **T**, which is R plus a timer since his last meal, with no
  places. The gate already hints at the need: in V3, where remembered places are useless
  by construction, M still made 1.28 × R and M-x 1.18 × R (`stage2_venue.md` [R]).
  M-x scrambles *where* but keeps *when*. T asks whether *when* alone pays.
- **Learners** (J63's owed check: B+K1, B-mem, blind twin): add **B + clock**
  (decisions since birth and since the last meal) and **B-mem with its state zeroed each
  decision**. "The world pays for memory" should need B-mem to beat both.

**Cost.** T: 5 cells on one world. The gate's 100 cells took 5.2 kernel-h [R], so about
0.3 kernel-h. B + clock at 300k × 5 seeds: about 15–25 core-h on Kaggle CPU at the
forge's 3–5 h a run [R]. The erased twin costs what B-mem costs. No GPU.

**Might win:** food that regrows on a fixed delay is the kind of world where timing can pass
for memory. A venue passed without this twin could send GPU weeks into a race a timer wins.
**Might lose:**
1. Jack feels his hunger, and hunger is already a rough clock since the last meal [I]. B + clock may add nothing. That would be a clean, cheap null.
2. Their reward falls with time (1 − 0.9t/32), which favours a clock. The authors did not test a reward that ignores time [V].
3. One task, one algorithm, 32-step episodes; his lives run thousands of decisions.

### N2 — Split the headroom clause: add a "told, but greedy" forager; let spacing exceed sight (World)

**Source.** *Forager*, [2605.01131](https://arxiv.org/abs/2605.01131) (RLJ 2026, v2
10-17; White lab; [CPU](https://github.com/steventango/forager) and
[JAX](https://github.com/steventango/continual-foragax) code, licence not seen).

**Verified [V].** A gridworld with two food patches and a dial on how far the agent sees.
Two told references: **Search Oracle** (full state) and **Search Nearest** (goes to the
closest food; definition [S]). DQN, 30 trials:
- widest sight: DQN "performed similarly to the Search Oracle";
- sight 7: it "resembled Search Nearest in behavior";
- sight 3 and 5: "do not allow the agents to see across the gap", and it does worse than both.

The scores exist only in a figure this desk could not read. Slow-returning food is worth +30,
fast-returning food +1. Food returns to its old place or a random one, by option.

**Seat / arena.** World (`W.1`–`W.8`), as a design prior for J63's **V5**. Two changes:
1. **Add forager N:** told where every food is, walks to the nearest one that is up, plans nothing. Then P against N is what *planning* pays and N against R is what *seeing or remembering* pays. Today P ≥ 3 × R mixes the two, so a pass could not say which brain it favours.
2. **Set the gap between foods by sight:** each food out of view from the others. This is published support for J63's own sizing: spacing is the dial, not short sight alone [R].

**Cost.** N is 5 cells a world, about 0.3 kernel-h. Spacing is the build V5 already needs.
Smoke P / W first, as the sizing note asks.

**Might win:** if P ≈ N everywhere, his world pays for finding food and not for thinking
ahead. That is worth knowing before brain A's arm is priced.
**Might lose:**
1. A grid with no body, needs or death; only the design idea transfers (LESSONS 4). Forager itself is not nominated as a venue.
2. The sight sweep ran only DQN, no memory agent. It shows that short sight hurts, not that memory cures it.
3. Foods of unequal worth would open planning headroom, but the gate counts meals, not worth. That is a new ruler, for a sitting to decide.

### N3 — A frozen random memory core beside B-mem: does *learning* to remember pay? (Working memory) — SCORED, INELIGIBLE

**Source.** *Does Learning Recurrent Networks Matter in Partially Observable RL?*,
[2610.13197](https://arxiv.org/abs/2610.13197) (10-09,
[code](https://github.com/Aphlios/FRN-POMDP), not opened).

**Verified [V].** The recurrent core is random and never trained; the layers around it learn.
- POPGym (18 settings, 10 seeds, 20M steps): frozen LRU 0.464, trained LRU 0.458; frozen GRU reaches 88.7% of the trained GRU.
- Masked MuJoCo control (10 seeds, 60M steps): frozen LRU 791.8 against 831.9; frozen GRU 772.9 against 842.8.
- One-bit recall: frozen LRU 100% up to 256 steps, trained LRU up to 512.

**Seat / arena.** Working memory, beside B-mem. Plastic-only bars it from being a part of
him, so it is a yardstick: B-mem must beat it or its learned core has not earned its
place. It also tests a named fault. B-mem at chunk 64/32 gets gradient through ≤ 31 steps,
too few for the 32- and 64-step dark spells (PRIORS §6 [R]). A frozen core needs no such
gradient, and its stored states never go stale [I].

**Cost.** One arm beside B-mem, on `B-7d`'s row first (9.89 core-h in all [R]). Likely
cheaper per update, as the core needs no backward pass [I, unmeasured].

**Might win:** a tie says the memory recipe (window, learning rate) is what is broken.
**Might lose:** PPO and PQN at 10–60M steps, never SAC at 1M; no intervals in the text; no
clock or erased-state control, so N1's objection applies to this paper too.
---

## EVIDENCE ON LIVE NOMINATIONS

- **12-14 N1 (weight decay, no wipes): raced and LOST.** P7 scored 0.005 against B+K1's 0.809 in forge round 3 (`2194bc83` [R]). Closed. PRIORS §34 explains it: the source's win was supervised learning with SGD.
- **11-26 N1 (stability gap → `LF.06`):** new evidence on *what* forgets. [2612.22921](https://arxiv.org/abs/2612.22921) (PPO, 10 seeds, [code](https://github.com/KisungShin-SNU/compass)): protecting only the actor kept 0.98–1.17 of past-task return, only the critic −0.10–0.61, nothing −0.12–0.69 [V]. When `LF.06` is re-earned, print actor drift and critic error separately. It also leans towards A-M4 (actor-only) in `FORGE_POOL.md`. SAC was only a side test [S].
- **Unentered, no new evidence:** 12-03 N1 and N2, 11-19 N1–N3, 11-12 N2, 11-11 N1–N3.

**CORRECTION (front 5).** 12-14 said no MuJoCo release existed after 3.11.0. That was wrong,
and this desk's own log already held 4.0.1. The changelog now shows **4.2.0 (12-16)** [V].
`requirements.txt:23` is still `mujoco>=3.1.0`, unbounded [R]. Rows about his world are
safe (pinned to 3.17.0, ruling 76); a fresh install from `requirements.txt` is not.

**Records.** dreamerv3 head still `e01491f`; SBX 0.28.0; Craftax 1.7.0; MLX now 0.33.0, date unread.

---

## WATCHLIST

| Item | What it is | Promote on |
|---|---|---|
| **ShiftBench** [2612.33029](https://arxiv.org/abs/2612.33029) | Continual RL on Craftax and MinAtar streams. "Method rankings do not transfer reliably across shift types" [V]. Replay leads on both Craftax streams scored. 20M frames a phase, L40S GPUs [S]. | A version at ≤ 1M steps. Then it informs `GEN.06` and `LF.06`: name the kind of change first. |
| **Belief geometry** 2612.32546 | Reads an agent's beliefs out of its activations, and editing them changes its behaviour as aimed [c]. A causal test for memory. | The full text: tasks, seeds, sizes. |
| **Pathwise vs REINFORCE** 2612.28750 | Claims the gradient estimator matters less than noise and coverage in imagination [c]. Bears on brain A. One author, 4–8 seeds [S]. | Code and a DMC table. |
| **Stiefel plasticity** 2612.31800 | An optimiser that keeps PPO plastic over 100M frames; real robot 62% vs 37% for AdamW [V]. | SAC evidence, or code. |
| **SlotWorld** 2612.32619 | A fast object-centric world model [S]. | Sizes and scores. |
| **Phonon 31M** (Gradium) | An adult's voice: 64 MB, Apache-2.0 English, 30–100 ms to first audio on one M2 core [S]. | The model card, and a timing on ARM. |
| Carried, not re-checked | BodyFutures 2612.17733; KWS-M33 2612.18764; Hear the Contact 2612.09437; SPM 2612.08289; ZeroHero 2611.34635; JEP-AV 2611.37579; M-TaSA 2612.00827; VIBES 2611.34641. | As 12-14 and 12-03. |

**Biology.** Marmoset and human infants develop their calls in stages, shaped by a
parent who adapts too (2612.21430) [c]. A prior for Voice and for how the talkative
parent should answer; not opened.

---

## NO-ACTION

- **Learning core:** nothing from scratch at our size in a needs world, in the rows seen. Moonwalk (2612.34362) and NavLWM (2612.27870) plan over frozen DINO features: ineligible inside him.
- **Deliberation, Fast/slow:** no arm. N2 asks first whether his world pays for planning.
- **Fusion, Smell, Taste, Touch, Pain, Temperature, Interoception:** 10 rows, no learning agent.
- **Episodic retrieval:** 17 rows: robot imitation, video models, LLM agents.
- **Curiosity, Curriculum:** 6 rows, none embodied from scratch. A thin window, not proof of an empty field.
- **Vision encoder, Audio encoder, ASR, Speaker ID:** nothing from scratch. The search's December ASR lead named no model.
- **Language, Person model, Told world:** no paper found on a small learner taught by a talking adult.

**Philosophy served:** 3 (published controls for the race's open question), 4 (twins that can
catch a false "he remembers"), 5 (the world is tested before the brain), 2 (the frozen
core stays outside him).
