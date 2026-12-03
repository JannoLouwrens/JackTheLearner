# FIELD_WATCH.md — the scout's current-state report

> Rewritten each sweep (Mon, Thu), ≤ 12 KB; history in `FIELD_WATCH_LOG.md`.
> Nominates arms; adopts nothing, changes no spec, threshold or decision.

**Sweep:** 2026-12-03 (Thu). New papers 11-24 → 12-02. The log has no line for
Mon 11-30; why is not knowable from this desk (second missed Monday in a row, after 11-23).

**Marks.** [V] short quote relayed from the page text · [V†] a summariser's
extraction (HTML cut at ~40k chars; it contradicted the verbatim text on
2611.34635 and 2611.40967, so [V†] numbers are weak) · [c] source not opened ·
[R] read in this repo today. Fetch agents cap quotes at ~120 characters: no
abstract was read whole.

## Coverage

| Front | Enumerated (in-window rows) | Opened |
|---|---|---|
| 1 Cores | world model cs.LG (≥30, ~10 more past the cut unseen), model-based RL (11), plasticity+RL (2), active inference (2), continual RL (0) | 3 |
| 2 Fusion, senses | modality+world model (8), tactile RL (2), olfaction (5), homeostatic/interoception (2), body schema/proprioception (17), multimodal from-scratch RL (0) | 2 |
| 3 Memory | episodic memory + agent (8) | 1 |
| 4 Curriculum | UED/open-ended (30, nearly all LLM-agent), curriculum+RL (12), Crafter/Craftax (3), learning progress/autotelic (5), intrinsic motivation/curiosity (**0**) | 1 |
| 5 Worlds | survival+agent (3), MuJoCo benchmark (6) | none |
| 6 Adults, ears | cs.SD past week (97 titles; 1–43 verbatim, 44–97 summary only); 2 web searches | none |
| Biology | q-bio.NC + learning (18) | none |

**Gaps (not "nothing found").** The export.arxiv.org API returned **HTTP 429 on
13 of 13** front-6 queries (keyword spotting, vocal learning, grounded language,
VLM reward, language feedback, TTS), in two tries. Front 6 rests on one cs.SD
listing and web searches, which is a thin net. MuJoCo / dreamerv3 / MLX / Craftax record checks
**not done** this sweep (search found no 4.x notes; GitHub not fetched), so the
11-16 `mujoco>=3.1.0` hazard is carried forward without being re-checked. PDFs of 2611.36588 and
2611.37737 not read (no HTML version).

---

## NOMINATIONS

### N1 — A published known-answer for the `wm-efe` arm: EFE planning from scratch (Learning core; Deliberation)

**Source.** *Planning with Expected Free Energy in Learned World Models*,
arXiv:2611.36588 (11-26). Abstract only; no code, no HTML.

**Verified [V].** Gradient-descent planning on expected free energy through a
learned world model with neural features and a Bayesian last layer; "The agent
has no value function or learned policy", "starting from scratch", one fixed
configuration. Tenth episode: pendulum upright "in 75% of the steps",
cart-pole 89%, acrobot 21%, beating PETS, PETS + a per-problem tuned
exploration bonus, MBPO and SAC (baseline numbers not in the abstract).
**Built-in must-fail:** "Without the epistemic terms, the same agent does not
reach the goal in its tenth episode" on pendulum, mountain car and acrobot.
Sizes, seeds, steps and hardware not stated.

**Seat / arena.** Learning core (`LC.*`, its `wm-efe` arm) and Deliberation
(VACANT, `DP.00`). `wm-efe` (the same world model plus a K=5 ensemble
epistemic term [R]) ate 0 / 0 meals in the forager race
(`FORAGER_RACE.md:17`), and OUTSIDER calls that race a verdict on the harness,
not on the arms [R]. LESSONS 17 says a learner should reproduce a published number before it
races. This paper gives one at our size: pendulum at episode 10, with the
epistemic-off twin as the control that must fail. No repo hit for the paper [R].

**Cost.** Classic control on CPU. Ten episodes × 4 tasks × ≥3 seeds × 2 arms
(epistemic on/off). Likely CPU-hours, but per-step gradient planning is of
unknown cost: pilot one pendulum episode first.

**Might win:** it separates "the epistemic term does nothing" (the arm dies
on pendulum too) from "the harness starved it" (the arm reproduces 75% and
the ablation fails as published). Either outcome is a finding the forager race could not
give. **Might lose:** (i) abstract only, with no sizes, seeds or code, so the
reproduction target may be under-specified; (ii) our `wm-efe` may not
plan by gradient on EFE, so a miss could be a method mismatch; (iii) four
dense-dynamics toy tasks with no needs and no death; (iv) planning per step may
not fit 9,000-step lives.

### N2 — Published kin for the seated ring: a fixed circulant memory as a scored-and-ineligible twin, and MemoryS11 as its known-answer (Working memory)

**Source.** *CORA: Cognitive Representations for Recurrent Episodic Memory in
RL*, arXiv:2611.40967 (11-30); code
`git.cai.simtech.uni-stuttgart.de/public-projects/CORA` [V].

**Verified [V].** The memory update is m_{t+1} = x_t + γ·circulant(φ(1))·m_t:
a fixed rotation-like binding by circular convolution, "fixed during the
lifetime of the model". The encoder uses fixed random vectors; the linear layer,
actor and critic are trained with PPO. MiniGrid DynamicObstacles / DoorKey /
MemoryS11 at 0.5M / 2.5M / 5M steps, **5 seeds**. Parameters: CORA 296,968 vs
PPO-TrXL 2,629,160 and PPO-Mamba 2,362,456. A probe on MemoryS11 (1,000 episodes) decodes
the cue at **98.8% (1.5)** vs Mamba2 **79.3% (16.2)**, majority 51.6% (the text
says 80.2%, the table says 79.3%). Memoryless PPO-CNN sits at 0.5 reward (chance). The
final-reward curves are in figures only; hardware is not stated; γ is given
as 0.95 in the text and 0.995 in the table.

**Seat / arena.** Working memory, BY VERDICT (`WM.02`, ring 0.902 ± 0.196,
1,031 params, with no-rotation −0.047 failing [R]). CORA is an independent published
instance of the same mechanism: a decaying rotating register. Two uses:
(a) a **BY RECORD** anchor. Run the seated ring on MemoryS11 through CORA's
harness and reproduce its reward and probe. (b) A twin with the rotation
**fixed**, not learned (CORA's form). The plastic-only decree makes it
scored-and-ineligible, but if it ties the learned ring, the ring's learned
angles have not earned their parameters (GOAL: "components must EARN their
parameters"). Enters `WM.01` / `WM.02` as an arm. Their thresholds stay untouched.

**Cost.** 5M PPO steps × 5 seeds on MiniGrid on CPU; Kaggle CPU kernels at
~600 steps/s (their SPS, hardware unknown) is ~2.3 h a seed per arm.

**Might win:** a one-bit cue held across a corridor is exactly what the ring
claims, a public harness with a published probe is cheap, and LAB already lists
"angle init ×4 (0.106)" as dead [R], so whether learned angles matter is an open
question. **Might lose:** (i) CORA's encoder only works on grid observations (the
authors' stated limit), so only the recurrence transfers; (ii) MemoryS11 is
easy, so ring, CORA and TrXL may all hit the ceiling and the race separates nothing;
(iii) no in-text final rewards; (iv) `WM.02` already PASSES, so this buys
evidence and nothing else.

---

## EVIDENCE ON LIVE NOMINATIONS

- **11-26 N1 (stability gap, held for `LF.06` by ruling 129 [R]).**
  SpireZero, arXiv:2611.37737 (code `github.com/void-echo/sls2-rl`): a small
  agent learning Slay the Spire 2 from its own play, followed through real game
  patches. A single-card patch was "repaired within hours without loss of earlier
  skill". A patch spread over 40 cards was repaired "only slowly", and "abandoned
  options are rarely found again" [V]. This adds a third failure beside the dip:
  he can **stop looking** for what a change made good again. A hand-over gate
  should probe for re-discovery, not only retention. Abstract only; size and
  seeds not stated.
- **11-26 N2 (resets without LN):** entered as forge K9 with control C4
  (`FORGE_POOL.md:35–36`, ruling 129) [R]. No new paper.
- **Load-balancing neurons** (watchlist): now also Rainbow on Atari, "matches
  or exceeds reset-based methods" [V]. Compute is still unknown, so it stays.
- Still unentered, no repo hit [R]: 11-19 N1–N3, 11-12 N2, 11-11 N1–N3.

---

## WATCHLIST

| Item | What it is | Promote on |
|---|---|---|
| **ZeroHero** 2611.34635 | Agents under 50M params, randomly initialised, first trained on an LLM adult's trajectories (Crafter: 85,074 transitions across 384 worlds), then PPO. SFT reaches 8.61–8.74 achievements vs the adult's ~12, and PPO + alignment 15.4 vs plain PPO 14.3 [V]. Sizes disagree (abstract under 50M, intro under 10M), the teacher's name disagrees, and there are no seeds or spread. **No PPO-from-scratch at equal steps.** The "adult demonstrates" form of a Curriculum arm (`CR.01`). | A PPO-from-scratch control at equal steps; seeds; code. |
| **JEP-AV / AVJ-WM** 2611.37579 | One transformer over video, audio or both on a shared time axis with 500 ms chunk targets. It plans to sound goals at 19.1% vs ≤ 5.1% for diffusion world models [V]. Frozen-encoder evaluation, sizes not stated. The first fusion paper in eleven sweeps with a shared-state planning result (`UB.10`). | Sizes; a from-scratch small variant; code. |
| **M-TaSA** 2612.00827 | Learns to predict self-touch from proprioception plus tactile history (a learned body reference), then freezes it for the policy. Allegro hand, 46 → 70% overall, 41 → 64% on unseen objects, 10 trials per object [V]. Body schema (`UB.14`, VACANT). | Kept plastic; seeds; a simulator result. |
| **Stone Island** 2612.03487 | A multi-agent common-pool world with hidden collapse thresholds and survival deadlines. "Conscience" agents reach 81% success with 4% collapse after 6M steps [V]. No code. Other minds (GEN.02). | Code; a single-agent needs variant. |
| **Tartar** 2611.38733 [c] | "A Lightweight Raw-Waveform Keyword Spotting Model". Title from a summary only. Candidate for a small ear of his own. | Abstract read: params, trained from scratch? |
| Carried | VIBES 2611.34641 (now also "SOTA on DCS", no number); context encoders 2610.06651v2; RSSM uncertainty 2611.34830; spectral successor features 2611.26504; HaM-World 2605.05951. | As 11-26. |

**Biology, one line.** Nothing on development, replay or critical periods in
the window. The nearest: a local learning rule that writes to short-term synapses
solves delayed XOR at 0.96 (BPTT 0.99), where e-prop stays at chance
(2611.41080, code) [V†]. This is a plasticity rule, not a learner.

---

## NO-ACTION

- **Cores:** nothing at our size in a needs world. LION (52–123× fewer steps) is multi-agent StarCraft; TGI and SWAN are GPU locomotion.
- **Fusion:** no from-scratch multi-sense agent. SniffQA 2612.02438 (e-nose + images) is a VLM QA benchmark.
- **Episodic retrieval:** nothing for a from-scratch store. CogArch 2612.02741 finds episodic recall *lowers* accuracy when a similar past problem is recalled (1.5B LLM) [V†], a caution, not an arm.
- **Curiosity:** zero rows in window. Dark-Zero 2611.41583 uses a learning-progress reward for a generator, but for image enhancement. FEAST 2611.33827 warns that allocation by progress can starve weak skills.
- **Curriculum / UED:** no embodied UED paper. 2612.01350 (more practice on failed references) is musculoskeletal tracking with no numbers.
- **Worlds:** no cheap survival or crafting simulator. LiveCraft 2611.40397 and EviCraft 2611.32765 are Minecraft for frontier agents. Subterra 2611.38817 (MuJoCo tunnel, 5 seeds) has no needs.
- **Smell, taste, needs, interoception:** no agent paper. The homeostasis hits are an LLM analogy and a loss term.
- **Voice:** no self-learned vocalisation in the cs.SD titles.
- **Adults:** Rumble-2-Flash (500M, Apache-2.0, 11-18) [c]; CPU speed unknown. TranscribePsy-250M 2612.01891 [c]. Neither was checked for CPU use as a listener.

**Philosophy served:** 3 (a dead arm given a fair, published re-test; a seated
winner given a published rival and a fixed-twin challenge), 4 (both
nominations carry a control that must fail), 7 (re-discovery after a change
added to the hand-over gate's evidence), 2 (adults kept outside: ZeroHero's
teacher is data, a frozen encoder is a reference).
