# PUBLISHED PRIORS — what other groups' tests already tell us

> `SYSTEM.md` law 3a (owner, 2026-11-15): read before you race. This is the
> standing reference for the PRIOR every race order must carry. One section per
> question; the Researcher (`scripts/research_prompt.md`) adds and refreshes
> them. One section per question, each ≤ 6 KB. First long form of §1 (11-15):
> `docs/research/PUBLISHED_EVIDENCE_2026-11-15.md` (six-part review, 2026-11-15;
> its raw notes are in `/data/jack-research/research_notes/`).
> **(inf)** = arithmetic or reasoning from published numbers, measured by nobody.
> `$N` = `/data/jack-research/research_notes/Published evidence for building Jack`.

## 1. Which whole brain, and how to test brains fairly (re-checked 2026-12-27 against 2024–26 work; written 11-15; serves M3 stage 2, J69 / `prereg/a_eye_paired.md`, the forge's next page)

Long form: `/data/jack-research/sec1r_1227/{A,B,C}/report.md`; earlier text whole: `/data/jack-research/sec1_as_of_2026-11-26.md` (stands unless struck here). Numbers = arXiv ids. [E] = read off a figure by eye; (inf) = ours.

**Question.** World model A or replay learner B, when food is sparse and senses miss things, at ≤ 1M steps? Does A win by imagining, or by the prediction loss that B could simply be given?

**Already known**
- **All state seen: B's class wins.** All DMC, 1M, IQM: BRO .846, SimbaV2 .845, MR.Q .830, TD-MPC2 .696, plain SAC .326, DreamerV3 .286 (2602.14351 T2–3; rivals' numbers copied, no re-run). The best world-model row is SAC plus an ensemble, .871.
- **STRUCK: "A against a memory learner: published by nobody."** Once, dense reward, 12 DMC tasks with 1–8 numbers seen (2612.02247 Fig. 7) [E]: at 1M a split, 4 : 4 : 4; Dreamer leads later. Its decoder was taught the FULL state; the recurrent SAC was plain. Roboschool, part hidden, 1M, 5 seeds (2212.07946 T3): the 2020 Dreamer beats recurrent model-free on 7 of 8; a model-free learner on a learned belief beats Dreamer on 8 of 8.
- **STRUCK: "no score for `size1m`."** Air hockey, 19 numbers, 2-D push, 1M steps (2609.39151 §5): saves 99.6 %, memoryless PPO 90.7; puck hidden 400 ms, 96.9 against 33.3; memory wiped, 50.2. One Dreamer seed, no recurrent rival. A's size can learn and does use its memory.
- **Most of the gain on vectors is the prediction loss, not planning.** MR.Q without its losses: hopper-stand 951 → 365, dog-run 569 → 68; easy tasks unmoved (DMC median −.05) (2501.16142). Adding a planner to MR.Q hurts, .84 → .65, unless ten critics vote by their minimum (.81) (2601.21306). Exception: Humanoid, loss alone .8k, model used 6.3k (2401.08898) [E].
- **Bolted on carelessly it destroys SAC.** Next-state, reward or reconstruction loss beside a [256, 256] SAC: ≈ 0 on Lift where plain SAC learns; next-LATENT ≈ plain (2606.18469, 10 seeds) [E]. A separate feature net works: Walker 3402 → 5237 (OFENet, 2003.01629).
- **With 256 useless numbers added:** TD3 .5k, + next-observation .7k, + next-latent 3.6k (Walker); Ant 0 for all (2401.08898) [E]. That noise is random each step; ours is structured, where no loss clearly wins (2406.17718).
- **Eating moving food early: model-free leads.** Crafter's files, 150–300k, cows per 1k steps: Rainbow 1.13 ± .28, DreamerV2 .68 ± .12, PPO .67 ± .34, random .01. Dreamer leads on drinking (79 % of lives against 22). Life length hardly differs (168–189). Craftax-classic: DreamerV3 trails model-free at 100k–1M (2502.01591 Fig. 1).
- **A blind world model that forages EXISTS** (EVAAA, NeurIPS 2025 D&B, sheeprl DreamerV3-S, ratio 1): it learns the easiest level (last life ≈ 22k steps, seeing ≈ 43k) and stays flat on the next three [E]; food choice .09 against .42. It still smelled food; seeds not stated. Without a curriculum the SEEING one also failed every later level.
- **Blind can lead early.** PointGoal PPO: blind above RGB at first, then saturates; .62 / .64 / depth .89 at 75M (1904.01201).

**Candidates**
- **B (SAC class + resets).** Proven at ≤ 1M on dozens of tasks; weak when something is hidden. Working brain today.
- **B + a next-latent loss in its OWN encoder: the cheap middle arm, never raced here.** MR.Q class, 4.1M params, 1 update a step; smallest recipe (Ni): encoder 2×512, latent 50, latent model 2×1024, weight 10, slow-copy target. (Code read 12-28, `dcf9fc7c`: the 10 stands on the squared miss SUMMED over the 50 numbers; critic AND actor also teach the encoder; heads are 512 wide; it is TD3.) Strength: hard bodies, useless inputs. Weak: little on easy tasks; no published test with resets on vectors, or on hunger. At our budget: a small gain, more likely under 1.25 × than over (inf).
- **A (DreamerV3 `size1m`).** Strength: hidden things, long memory. Weak: dear, slow to eat, seed spread .7–.9 of the mean on sparse tasks at 100–300k (their files). At 300k: about level with B (inf).
- **B with memory**, stage 3 (ruling 286): the fair rival wherever A's edge would be memory.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| A | 1M steps, size1m (hockey) | 300k, ratio 1, 4 rooms (`in_world.py:89,99`) | read at a third of the steps |
| B's loss | encoder taught by prediction | critic only, SAC, no encoder loss (`pilot_b2.py:666`) | unknown: E1 |
| B's memory | GRU | none | A over B would not say why |
| spread, meals | .18–.50 (Crafter) | A .15 (4 lives), B .16 (10) (inf) | 8–10 seeds see 1.5 ×, not 1.25 × |

**Known-answer check.** B + loss: hopper-stand, 500k agent steps, loss on 951 / off 365 (MR.Q). CPU time unmeasured: a timing cell first. A: §2.

**What the record does NOT answer**
- **E1. Does the loss alone feed him?** V7, 300k, 10 seeds × {B, encoder with loss, same encoder without it}. Plain B alone is ≈ 3–4.5 h per 3 cells, so ≥ 30–45 kernel-h, the encoder's extra unmeasured (inf). Predict: loss over no-loss < 1.25 ×; P(≥ 1.25 ×) ≈ .2. If it wins, A must beat THIS arm, not plain B.
- **E2 = J69.** Predict "seeing eats more", ≈ 1.5–2 ×, P(yes) ≈ .8 (inf). Trust meals over starvations. A "not shown" at 300k may be only early.
- **E3. A against B on hunger, equal senses:** still nobody. Predict level at 300k.

**Not verified:** every [E]; EVAAA's ablation (its text says the blind "fail to learn", its own Fig. 25 shows level 1-1 learned); why SAC + loss fails; 2602.14351's copied rows (BRO's hard tasks .864 there, .772 in 2502.15280). **Not found:** Dreamer without imagination; the loss crossed with resets on vectors; a blind forager with no smell.

## 2. Building brain A (a Dreamer-style world model) correctly (re-checked 2026-11-27 against 2024–26 work and our rows A1–A3, A2-v1S; written 11-15; serves J14, J28 cell 2+3, M3; plan part "His brain")

Long form: `$N/dreamer_engineering.md` (108 KB); the 11-15 text whole: `/data/jack-research/sec2_as_of_2026-11-15.md` (every finding there stands unless struck below); re-check notes `/data/jack-research/scratch_sec2r_{A,B,C}/notes.md` (configs, TeX, score files, PDFs under `dl/`). Nothing below was measured by us unless it says "ours".

**Already known (new or corrected 11-27)**
- **Our bands are the 2023 v1 agent, not v2.** The official proprio score file (`423291a9` 2023 → `2411f7d1` 2024, renamed) is the same 90 runs, max difference 5e-11 over 4,165 points; v1 TeX says those runs used backprop through dynamics for continuous actions, size S 18M, 4 envs, V100. The author's "all results use reinforce" (dreamerv3 #168, 2024-12) does not fit the proprio file; the vision file WAS re-run. The 11-15 "unresolved" is resolved: v1 recipe.
- **An independent re-run of the v2 code scores lower.** MR.Q (Fujimoto, ICLR 2025, arXiv 2501.16142, Table 5; official code `251910d`, 10 seeds, 500K agent steps = 1M frames): cartpole_swingup **736 [591, 838]** (v1 file 853 ± 13), walker_walk 898, ball_in_cup 968, reacher_easy 966, swingup_sparse 702, balance 998; dog 4–22, humanoid 0–5; 28-task mean 530 (TD-MPC2 783, MR.Q 835).
- **The official preset moved.** Since `f8817c4` (2024-12-07) `dmc_proprio` = **size1m, train_ratio 1024, dmc repeat 1** = 1.0 gradient step per env frame; the paper and ours (512, repeat 2) = 0.25. Ours pairs the 1m size with the paper's ratio: a hybrid nobody published. No score exists for size1m at any ratio; smallest published DreamerV3 score is 8M (v1 XS, not DMC). `e01491f` (2026-10-04) is still the head: no default changed after our pin.
- **No train-ratio ablation exists on DMC/proprio.** v1/v2 scaling figures sweep ratio 1–64 on Atari, Crafter, DMLab only (more = better). One user report (#140, 2024-06, 12M): walker_walk at 32 → 200–300 at 500K vs 900–1000 (unverified as a measurement). DreamerV2 port, 20 DMC tasks, 1M (2310.15017 app. C.1): raising the model update ratio HURT, IQM 687 → 617 (5×) → 534 (10×).
- **Resets: the world model, not the actor.** Same paper: resetting MBPO's actor/critic hurts; an EMA reset of DreamerV2's dynamics layer (α 0.8, every 2e5 steps) lifts IQM 762 → 783 at the best ratio but LOWERS it at default (687 → 633). 2607.19749 (abstract only): Dreamer agents across tasks keep the world model and lose the **actor**. No paper shows single-task late collapse of DreamerV3.
- **Survival with needs:** EVAAA (NeurIPS 2025 D&B) ran sheeprl `dreamerv3S` (v1, S), termination when a need leaves range: Dreamer survived longest, falls from level 3-2, and **learned to end the episode after failed search** (confirms 11-15). Craftax-Classic 1M: DreamerV3 re-run 47.2 ± 3.9% (2502.01591).
- **Compute, published:** v1 proprio < 1 V100-day a run (S); v2 0.3 A100-day (12M, 16 envs). sheeprl #336 (A100, S, one gradient step): fp32 214 ms, +compile 114, **bf16-mixed+compile 32 ms**; uncompiled bf16 is SLOWER than fp32 (249). No T4/P100 timing anywhere. Official precision: float16 in 2023 (Atari100k forced float32), **bfloat16 since 2024-04**; fp16 NaNs reported with images (#91). sheeprl 0.8.5 carries the low-precision resume fix (#392).

**Candidates** (unchanged): official `e01491f` as reference; sheeprl 0.8.5 `dreamer_v3` (v1, the agent the bands come from) and `dreamer_v3_5` (v2). sheeprl is maintained (0.8.5 2026-10-27; Oct fixes "match official"); dreamerv3-torch is self-declared outdated → NM512/r2dreamer (no score table). No port has published DMC proprio scores.

**Ours beside theirs**
| setting | published | ours | costs |
|---|---|---|---|
| agent behind the bands | v1, backprop actor | A1–A3: v2 REINFORCE (`rows.py:3`); A2-v1S: v1 | A1–A3 compare a different actor to the band; v2 re-run reads swingup 736, so A2-1m's 100K miss (393) is not proof of a bug |
| size | S 18M (v1); 1m only with ratio 1024, repeat 1 | 1m at 512, repeat 2 (`rows.py:74-78`) | unpublished pairing; ¼ the official 1m preset's gradient work |
| gradient steps by 200K frames | 50,000 (512) | A1-r64: 6,250 (`ratio64.py:26`) | = ratio-512 at 25K frames, where balance reads 227–371 |
| precision | fp16 2023 / bf16 now | 32-true; cell 2 tests 16-mixed (`fp16_timing.py:26`) | fp16 = the 2023 choice; speed gain needs compile |
| speed | none for T4 | ours: 1m 25.9 grad-steps/s compiled, S 2.76, box CPU 0.19 | first T4 numbers anywhere |

**Known-answer check** — unchanged rows (A1–A3 bands); add beside, deciding nothing, MR.Q's v2 per-task numbers as the v2 agent's independent reference.

**What the record does NOT answer**
1. **A1-r64 (J28 cell 3, frozen).** Prediction: **MISSES at both points**; 3-seed mean ~420 (340–540) at 100K, ~500 (370–630) at 200K; P(3/3 in band) ≤ 10% / ≤ 15%. Basis: gradient-matched point 227–371, #140 read 10–20% of the way to data-matched. A hold = balance is data-limited at 1m (new).
2. **The official 1m preset as published** (ratio 1024, repeat 1) on A2: is the 100K miss the pairing? ~4× A2's gradient cost ≈ 2–3 T4-h a seed (inf). Prediction: in band or above at 100K.
3. **fp16 on a T4** (cell 2): prediction ≤ 1.5× and only compiled (inf from #336; T4 has fp16 tensor cores, not bf16). NaNs possible.
4. Dynamics-only reset if brain A collapses in his world; never copy B's actor reset.

**Not verified:** #140 (one user, seeds unknown); the Nature methods text (arXiv v2 read instead); 2607.19749 beyond its abstract; 2310.15017 read via a summariser; EVAAA step budgets; r2dreamer's "5× faster"; sheeprl #336's date stamp.

## 3. His world, needs and staging: how worlds that taught agents were built (re-checked 2026-12-03 against 2024–26 work; written 11-15; serves M2, J5, J7; need clocks, fire, cooking, shelter)

Long form: `/data/jack-research/sec3r_long.md` (the 11-15 text verbatim + three part notes, sources in `sec3r_{A,B,C}/`); older parameters `$N/world_needs_curriculum.md`.

**Already known** (NEW = 12-03)
- First meal big and near: 44–100% of the bar in Crafter, Avalon, Neural MMO, Animal-AI. Lives capped ~30× passive death; every life a new layout. **Ours is the outlier:** floor meal 8% (`drives.py:68`), supply only ~1/5-time activity; at our learning rung d=0.75 a meal is 31% (`jack_env.py:446`).
- NEW, tiny meals do work, but only expensively: Yoshida 2024 PNAS Nexus (pgae540), ant, 20 rays/food type, meal 10%, passive death 6,667 steps, PPO, **≈1.5×10^8 steps**, episodic resets (Figs 3–4).
- NEW, the nearest twin to ours: Yoshida 2024 bioRxiv 10.1101/2024.06.03.597087, RealAnt + 20 rays + energy and motor temperature, PPO 3×10^8 steps, 20 seeds; rests to cool after heat shock, regulates heat before foraging (Fig 4b–c); **never found cooling without a handed "cooling posture" action**.
- NEW, a persistent world defeated all three learner kinds: AgarCL 2025 ([2505.18347](https://arxiv.org/abs/2505.18347)), no reset, respawn in the same world, DQN/PPO/SAC 160M frames: full game learned by none; passive decay halved scores and **SAC learned nothing non-trivial under decay**; halving food hurt all; S&P / ReDo / CBP no consistent gain (exploration, credit).
- NEW, continuing SAC with no resets: most runs fail from too little exploration; an entropy "α-toggle" when 100-step reward is flat recovered it (CoLLAs 2025, [2512.06252](https://arxiv.org/abs/2512.06252), Reacher, 1M steps, Figs 4, 9–11).
- Dial, CORRECTED: Avalon eat 0.716 vs 0.001 (IMPALA 50M, Tab. 1) is human-normalised score, and the 0.001 arm drew U[0,1] over worlds a beginner cannot score in — mostly "never train where reward is impossible", which d0 = 0.75 already does. **Do not expect Avalon-sized effects from adding the gate.**
- Regret-based designers ≈ uniform, re-confirmed: Craftax 1B (PLR ≥ DR ≈ ACCEL, Fig 7); Kinetix 5B (App. L); SFL learnability p(1−p) ([2408.15099](https://arxiv.org/abs/2408.15099)) ≈ DR on average, wins only on the hardest 1–10% (Figs 3a, 7a); PLR/ACCEL replay levels already 84–97% solved (Tab. 5).
- NEW, at our 1M scale curricula can hurt: EnvGen Crafter PPO ([2403.12014](https://arxiv.org/abs/2403.12014), Tab. 2): none 29.9, hand easy→hard 26.8, adversarial 26.8, LLM-adapted 32.2; world change every 0.012M steps < every 0.12M.
- Ecological RL: 0→70% one grid task, +resets 95%; change p 0.5 < 0.1 (Fig 6).
- Craftax-Classic at 1M steps, NEW: best transformer world model 69.66% reward (Dedieu 2025, [2502.01591](https://arxiv.org/abs/2502.01591), 58.5M params, Tab. 1); model-free 55.5%; DreamerV3 re-run 47.2% (the quoted 53.2% is Crafter). Full Craftax 7.2%.
- Chains, NEW: DreamerV3 v2 ([2301.04104](https://arxiv.org/abs/2301.04104)): diamonds in 10/10 seeds by 1×10^8 steps, 200M params, includes furnace + iron ingot — smelting from scratch, but crafting is one abstract action and blocks break faster. Full Craftax 1B: no progress past floor 2; eat-plant ignored by PPO-RNN. **Still: no from-scratch agent makes fire, cooks for its own hunger, or uses shelter for warmth**. Fort 6×10^9, shelter 3–12×10^9, meat-on-heat ≤2M, tree 1M: not re-read.

**Candidates** (staging; 11-15's "take as-is" designs and rung order stand: long form)
1. *Fixed entry rung (today).* Proven here (J30, J32). Expect: holds; no growth past 0.75.
2. *Per-food success gate* (`dial_curriculum.py`, Avalon adapted to one life): each spawn d~U[0.75, c], c ±0.005 on eaten-before-25% / not. Expect: c climbs slowly; modest gain over 1; mainly a safe step-down when starving.
3. *Learnability sampler* (light SFL): 5 bins of d in [0.75, 1], weight p(1−p)+0.02, 50/50 with uniform. Expect: ≈ uniform on average, gain only near d=1.
4. *Abundance that wears off + rare self-relocating food* (Ecological RL): taper to target over ~300k decisions, relocation p kept low. Expect: best no-reset record; untested in physics.

**Ours beside theirs**
| Setting | Published | Ours | Cost |
|---|---|---|---|
| Meal | 10–100% | 31% at d=0.75; 8% at d=1 | small meals priced at 10^8 PPO steps |
| Reset | new world per life | same room (`jack_env.py` "lives persist") | AgarCL: SAC fails under decay |
| Dial | per episode, success-gated | fixed per run (`j24_bins_forager.py:81`) | lose step-down when stuck |
| Food sense | ray per food type | 16 rays, kind paint | §28 |
| Heat | own motor heat, handed cooling posture | wetness/temp channel (`drives.py:103-123`), parked | discovery without the handed action failed |
| Change rate | ≥0.12M steps per world change | — | sets any gate's step size |

**Known-answer check:** Craftax-Classic symbolic PPO (Craftax_Baselines `ppo.py`, lr 7e-4, 256 envs, γ 0.97) at 5M steps: score 24.8±5.7%, reward 11.9±1.1 (SGRL [2509.22008](https://arxiv.org/abs/2509.22008), Tab. 1, 5 seeds); est. < 2 h on a free CPU, unmeasured. trp_env (49,700/60,000 after 41.7M) stays the physics check, > 2 h.

**What the record does NOT answer** (worth our compute)
- Scarcity as the dial in one persistent life: nobody. Gate (2) vs fixed (1) vs uniform U[0.75,1], B + K1, 1M decisions, 10 seeds ≈ 30 kernel-h. Predict: gate ≥ fixed by a small margin, uniform lowest.
- Does α-toggle (or K1 resets) carry B past AgarCL's decay failure at d=1? 3 seeds ≈ 9 kernel-h; predict resets suffice, d=1 still unsustained at 1M.
- Fire, cooking, shelter for his own needs: unpublished at any budget; predict each link ≈ 10× steps (inferred from Craftax plateaus).

**Not verified:** Nature 2025 DreamerV3 text (paywalled; v2 arXiv read); EVAAA staged curriculum and need rates; SGRL PPO observation type; Moon et al., Simulus numbers; OMNI-EPIC; PPO 100B on Craftax-Classic ([2610.14186](https://arxiv.org/abs/2610.14186), snippet only); 5M-step CPU wall-clock.

## 4. Body, movement and simulation speed (re-checked 2026-12-04 against 2025–26 work and our rows W-1, J10-1/2, HumanoidStand s0; written 11-15; serves `T2.01` / `prereg/t201_mjx.md`, paused `D1.0`, M4; plan part "Body and movement")

Long form: the 11-15 text whole at `/data/jack-research/sec4_as_of_2026-11-15.md`; re-check notes `/data/jack-research/sec4r_A/` (one world), `sec4r_B/` (GPU copies, MJX, Playground issues), `sec4r_C/` (slow brain, hands, curricula). GPU-walker detail: §29/§30.

**Question.** What does a humanoid learned from scratch cost: in one world, with thousands of copies, under a slow brain, with hands? What changed since 11-15?

**Already known**
- **The one-world ceiling moved. At 1M env steps:** DMC humanoid-walk 925 [918,932], run 465, stand 938 (DR.Q, [2605.11711](https://arxiv.org/abs/2605.11711), 10 seeds). SimbaV2 651/916/194, TD-MPC2 754/658/181, SAC 273/352/116, **PPO and DreamerV3 1/5/0** ([2502.15280](https://arxiv.org/abs/2502.15280), appendix). **Action repeat 2, so "1M" = 500k decisions at 20 Hz.**
- Gym Humanoid-v4 at 1M: PPO 477 (random 120), DreamerV3 4,217, SimbaV2 10,546, DR.Q 11,239 ([2501.16142](https://arxiv.org/abs/2501.16142)). The old PPO's 2.67 σ is the record's floor.
- **Actor vs critic (D1): no new ablation.** All 2025–26 methods keep the actor 128–256 wide and grow only the critic. BRC ([2505.23150](https://arxiv.org/abs/2505.23150)) uses a ~256M-param critic; the critic gives 60% of its gain. XQC ([2509.25174](https://arxiv.org/abs/2509.25174)) matches SimbaV2 at about 1/4.5 the parameters.
- **About 40k samples to walk, with priors** (STRIDE [2611.08857](https://arxiv.org/abs/2611.08857)): XQC, G1 legs only, PD at 50 Hz, symmetry. 2 seeds. Without symmetry or tuned gains, 4/7 and 1/3 runs walk.
- **With thousands of copies, off-policy beats PPO on wall-clock.** FastTD3 [2505.22642](https://arxiv.org/abs/2505.22642): under 3 A100-h. FastSAC [2512.01996](https://arxiv.org/abs/2512.01996): G1 in 15 min on a 4090. Figures only, 3 seeds. A PPO-tuned reward gave FastTD3 a gait that could not be deployed.
- **Playground humanoid PPO is contested:**
  - Issue #171: the maintainer says the paper used `learner.py` and that it "repros", but gives no number.
  - Issue #265: HumanoidWalk reaches ~20 (run at discount 0.9995).
  - NaN critic: fixed in main 2026-10-07.
  - **Ours is the first outside number above ~50:** `ppo.train` with the config unchanged (`experiments/body/w1_walker.py:126,149`), HumanoidStand s0 = 531.3 at 88.47M.
- **MJX supports RK4; PGS is in neither backend.** Warp runs on a T4 (sm_75). No published T4 speed for Warp, Genesis or Isaac.
- **Slow brain:** 2025–26 deciders run at 2–5 Hz over a 50 Hz low level (HierKick [2603.00948](https://arxiv.org/abs/2603.00948): 5 over 50 Hz, 89.8%; 2601.03607: balance 50 Hz, mode 3.1 Hz). **Every low level is pre-trained or follows a reference. No study sweeps the rate. No hierarchy learned from scratch walks and also does a second task.**
- **Hands still miss at 1M** (2605.11711 Tab. 10, best of 7 methods): door 320/600, bookshelf 838/2,000, basketball 182/1,200, walk-with-hands 512/700; only sit passes. FastTD3 claims more at 100M+ (figures).
- **Curricula:**
  - Growing body: a muscle biped learned to run only on a child body switched to an adult one, ~3,000 over 6e7 steps, 10 seeds. With no curriculum or a task-only one it only stood. Too fast a schedule failed (Commun. Eng. 2025, PMC12181307, *via summariser*).
  - Withdrawn assist force (A2CF [2506.23125](https://arxiv.org/abs/2506.23125)): ~2.5× fewer PPO iterations on G1.
  - Energy alone chooses a gait only on a quadruped so far.
- **Unchanged from 11-15:** Yu 2018 CPU walk; mocap buys style; our loop is the bottleneck. **Ours:** Gym floor REPRODUCES (J10-1). SBX SAC on Humanoid-v4 PASSES 4/5 on Kaggle CPU (J10-2). WalkerWalk scored 972/972/971 (W-1).

**Candidates**
1. **One-world SAC family**. Proven at 1M steps with 10 seeds; CPU-sized; one life. Weak: shaped rewards at 20 Hz. Ours: 1M env steps ≈ 4–10 h on a 4-core kernel **(inf)**.
2. **Parallel PPO on MJX (reproduced, W-1).** About 1 T4-h a seed. Humanoid jumps late, seed-dependent. Needs 2,048 copies, not one life.
3. **Parallel off-policy on MJX (FastTD3).** Fastest; figures only; nothing to check against.
4. **His 5 Hz brain over a ≥ 50 Hz learned reflex layer.** How every balancing humanoid works; never both levels from scratch.

**Ours beside theirs**

| Setting | Published | Ours | Cost |
|---|---|---|---|
| Body | 12–61 actuators | 59 torque motors (`assets/humanoid_full.xml`) | zero action does not stand |
| Solver | Newton/CG; RK4 works in MJX | RK4 + PGS, 50 iterations (`humanoid_full.xml:24`) | a GPU body needs a new solver |
| Decision rate | 20 Hz; 50 Hz PD; 2–5 Hz only over 50 Hz | 5 Hz (`w0.py:91-92`) | a reflex layer is owed |
| Learner | DR.Q/TD-MPC2 | SBX SAC (`humanoid_sac_row.py`) | SAC 273 vs 925 on walk |
| Actor/critic | 128–256 actor, wide critic | 0.5M controller vs 57M trunk (`D1.0`) | same as the record |
| HumanoidStand PPO | 795.5, seeds 626–851 | 531.3, 1 seed | below all published seeds |

**Known-answer check.**
- (a) DMC humanoid-stand, SAC with the SimbaV2 net, UTD 2, 1M env steps: **916 [886,945]**. Plain SAC: 352 [225,479]. One to two Kaggle CPU sessions **(inf)**.
- (b) HumanoidStand via `learner.py` with #171's flags, 60M steps, about 40 T4-min **(inf)**.

**What the record does NOT answer**
- **The seed spread of our PPO path:** 2 more seeds ≈ 2 T4-h. Prediction: at least one jumps past 600; the mean stays below 795.
- **Command rate:** a 1/2/5/10 Hz brain over a frozen walker, 3 seeds each, ≈ 10–12 T4-h. Prediction: flat from 2 to 10 Hz, falls at 1 Hz.
- **Growth vs assist vs none on HIS body:** 3 seeds each ≈ 15 T4-h. Prediction: growth reaches a stable gait 1.5–2.5× sooner.
- **XQC/DR.Q shrunk to CPU size on his 59 motors:** 1M steps. Prediction: stands, but no walk without PD or symmetry.

**Not verified.** DR.Q's code and CPU cost; XQC, BRC and Fast* per-task numbers (figures only); #171's "repros"; HierKick's rate and A2CF's seeds (abstract only); STRIDE's 40k (our arithmetic); the growth paper (read via a summariser). Unsearched: PQN, SAPG, PQL.

## 5. Building brain B (the replay learner) correctly (re-checked 2026-12-04 vs 2022–26; written 11-15; serves J31/S17, FORGE F6 proposal, M3, M7)

Long form: `/data/jack-research/s5_recheck_1204/` (notes, papers; 11-15 body: `section5_as_of_1115.md`) (+ `$N/control_arm_engineering.md`). Its rows 1–7 stand (verdicts: `KNOWN_ANSWERS.md`).

**Already known (new since 11-15)**
- **At replay ratio 1, full resets did NOT help SAC on DMC: IQM 401 [308,497] with resets vs 500 [389,609] without** (Nikishin 2022, [2205.07802](https://arxiv.org/abs/2205.07802) Tab. 6, ~15 tasks, 10 seeds, reset /2e5; read). Resets pay from ratio 9 (628 vs 459). §7: "brief collapses in performance induced by resetting"; its remedies (offline post-training, mixing pre/post actions) never tested.
- So **K1's 0.86–0.97 vs 0.00 (J18) is not the record's high-ratio overfitting**: at ratio 1 the record predicts little gain. What K1 rescues here is a collapse (F3: baseline below its lr-0 twin, actions saturated) — not primacy bias.
- **ReDo (Sokar 2023, [2302.12902](https://arxiv.org/abs/2302.12902))**, SAC 2×256 at our lr/batch/τ, 1M steps, ratio 1–8, recycle every 2e5, MuJoCo ×4, 10 seeds: "ReDo is the only method that does not suffer a performance degradation" vs full reset and WD 1e-5 (Fig. 14, figure only). Against: below resets at high ratio (Nauman [2403.00514](https://arxiv.org/abs/2403.00514) C.3).
- **Normalised nets that never reset:** SimbaV2 ([2502.15280](https://arxiv.org/abs/2502.15280)) 0.848 normalised at ratio 1 (Simba 0.818, BRO 0.807 at ratio 8; SAC 0.554), adding resets "slightly degrades" it (Fig. 7, sub-agent's reading). BRO ([2405.16158](https://arxiv.org/abs/2405.16158)): its largest model without resets "nearly matches" with resets.
- **Two agents reset in turn (RDE, [2310.20287](https://arxiv.org/abs/2310.20287))**: resets "ineffective" at low ratio; the fresh net acts only by Q-softmax; 2× compute.
- **Long-horizon plasticity is shown only on-policy:** continual backprop / shrink-and-perturb / L2 hold PPO on slippery-Ant over 100M ([2306.13812](https://arxiv.org/abs/2306.13812) App. C, figure). Nothing tests replay SAC past ~4M.
- **Memory cost (S17):** POPGym ([2303.01859](https://arxiv.org/abs/2303.01859) §6) "little reason to use LSTM — GRUs are more efficient and perform better"; FFM ([2310.04128](https://arxiv.org/abs/2310.04128)) drops into Ni's SAC code, POPGym best 0.399; Ni 2023 ([2307.03864](https://arxiv.org/abs/2307.03864) App. C.4) trains all memory tasks at **0.25 updates/step** and says time ∝ ratio. RESeL ([2405.15384](https://arxiv.org/abs/2405.15384)): encoder lr 1e-5, else NaN on two tasks.
- **Box timing (one run, 96 steps × 32 × 128):** encoder pass LSTM 115.8 ms, GRU 65.2, diagonal linear recurrence 28–30, 4-stack MLP 11.5. ≈ 0.35 of B-mem's 0.384 s is the LSTM.
- **Every 2024–26 off-policy learner uses a LEARNED temperature**; none supports our fixed 0.1 + gSDE (ours is §19's, in his world). CrossQ (in SBX, [1902.05605](https://arxiv.org/abs/1902.05605)) at a 256 critic still beats SAC, ≈ SAC's time.
-Stream-AC (no replay) 0.73 of best batch, 50 tasks, 5M ([2410.14606](https://arxiv.org/abs/2410.14606)).

**Candidates (for F6 and S17; priors, not verdicts)**
- **P1 ReDo every 50k, no wipe** (keep K1 as control). SAC at our shape, 1M; cost ≈ 0. Rescues our COLLAPSE? unknown (it targets dormancy).
- **P2 K1 softened**: reset at a life boundary, or RDE twin-act, or offline post-training on replay before the fresh net acts. Expect: straddle-failure 20.5 % → near 6.3 %; RDE doubles cost.
- **P3 normalised critic + actor LN + weight decay / projection (SimbaV2/XQC class) without resets.** 57 tasks, 1M, ratio 1–2; ~5M params (smallest 0.3M); CPU cost unmeasured.
- **M1 (S17) B-mem with a GRU or diagonal linear recurrence at 0.25 updates/decision**: est. ≈ 0.03 s/decision → ≈ 9 core-h a 1M life, ≈ 190 for 21 (LSTM at 0.25: ≈ 28 / 590). Inferred, not measured end to end.

**Ours beside theirs**

| setting | published | ours | cost of the gap |
|---|---|---|---|
| replay ratio | resets studied at 1–256; pay ≥ 9 | ≈ 1 (`pilot_b.py:149`) | K1's win is off the record's map |
| reset | every 2e5, full | every 50k (`forge/r1.py:21`), replay + α kept | 4× more wipes; 40 % of late failures |
| temperature | learned, all 2024–26 | fixed 0.1 + gSDE (`pilot_b.py:331`) | unsupported off-world |
| norm | LN/BRN/hypersphere, actor too | LN critic only (`forge/r1_run.py:161`) | actor bare |
| memory | GRU/linear, 0.25 upd/step | LSTM-128, 1 upd/decision (`s2_mem.py:14`) | ≈ 4×–12× cost |
| DMC rows 5/6 protocol | SimBa repo: repeat 2, γ .99, auto α, 2 upd | same (`brain_b_dmc.py:12–51,143,213`) | none: misses B-5/6a are the learner's |

**Known-answer check.** P1/P3: Hopper/Walker2d at 1M, SAC 2×256 ratio 1, ReDo curve (Sokar Fig. 14; figure only, no table); better, our B-6a band (776.5) with P1. M1: velocity-only Pendulum (our B-7c −175.3 in −190.9…−154.5) with GRU/linear at 0.25 — must stay in band; < 1 core-h a seed.

**What the record does NOT answer (worth our compute)**
1. Does ReDo or a softened reset keep K1's 0.9 late rate without the straddle failures? F6 rung S, ≤ 8 arms × 5 seeds at 300k ≈ the round-1 rung-M price (≈ 145 core-h). Predict: P2 (life-boundary) ≥ K1 with straddle ≈ in-cycle; P1 below K1.
2. Does B-mem stay in its band at 0.25 updates with a GRU/linear encoder? ≤ 5 core-h on Pendulum-V. Predict: GRU in band; linear unknown.
3. Learned vs fixed temperature in his world under K1 — §19's 300k arm, never run with resets.

**Raw sight under a replay learner (added 2026-12-14, J53 step 2; serves `prereg/e2b_why_blind.md`, M3, M5).** The record: plain SAC on raw high-dimensional input fails or collapses unless a LEARNED encoder and/or augmentation is added — SAC-AE ([1910.01741](https://arxiv.org/abs/1910.01741)), RAD ([2004.14990](https://arxiv.org/abs/2004.14990)), DrQ ([2004.13649](https://arxiv.org/abs/2004.13649); walker 42 → 921 with a 4-px shift, §12), DrQ-v2 ([2107.09645](https://arxiv.org/abs/2107.09645)); wide unscaled inputs destabilise the critic and SimBa ([2410.09754](https://arxiv.org/abs/2410.09754)) makes running-statistics input norm (RSNorm) a necessary part. That predicts "no better than blind" on a raw eye — NOT E2's "ten times worse" (E2-B 0.69 / 0.57 / 1.30 late meals a life vs eye-zeroed twin 5.84 / 9.55 / 12.20). J53 step 1 found the cause was the eye, not the learner: E2's `paint="name"` row128 carries food bearing at chance (ridge 0.180 vs chance 0.160; `e2_diagnosis.md`); `namebits` lifts it to 0.308 (bins16 0.566).

| setting the authors call necessary | published | ours, arm `E2B-S` (`conv_eye_s.py`) | gap |
|---|---|---|---|
| encoder | conv, 4 layers × 32 ch, 3×3, on 84×84 pixels, critic-trained (DrQ-v2; SAC-AE: actor's gradient detached) | circular 2×Conv1d(16, k5) over 128 azimuths × 9 ch; actor and critic each own an encoder, both trained | 1-D ring, not 2-D image; smaller; actor encoder not detached |
| augmentation | random shift ±4 px (DrQ, DrQ-v2); random crop (RAD) | none (a ring is roll-equivariant by construction; a shift aug is not raced) | the record's main repair is absent — said in the prereg |
| returns | n-step 3 (DrQ-v2) | 1-step (sbx SAC) | not matched |
| learner | DDPG + scheduled exploration noise (DrQ-v2); SAC (DrQ, RAD, SAC-AE) | sbx SAC, learned temperature (`ent_coef` auto), K1 full resets every 50k, terminal obs "dying" (as E2-B; `pilot_b2.arm_cfg('E2B-S')`) | DrQ/RAD class, not DrQ-v2; resets are ours, not theirs |
| input norm | RSNorm on inputs (SimBa) | VecNormalize running mean/var, clip 10 (= RSNorm in kind) | none of substance |
| replay / ratio | 1M, 1 update a step (DrQ-v2 action repeat 2) | whole life, 1 update a decision | — |

So arm S is "DrQ-class encoder without its augmentation" — if S falls, the missing shift (and n-step 3) are the first published settings to add, before any verdict that raw sight needs a world model.

**Not verified (this paragraph):** the DrQ-v2 encoder shape, n-step and DDPG settings and SAC-AE's actor-detach are from the papers as previously read, not re-read this slot (arXiv API returned nothing at 12-14 ~09:50Z); SimBa's "necessary" is the 11-22 reading (§24), its ablation table not re-read.

**Labels as a teacher, not an eye: asymmetric actor-critic (added 2026-12-14, ORDERS Next-up 2 / OUTSIDER 12-06 E3; serves `prereg/e3_teacher_labels.md`, M3, M5, rule 2).** The record: train the CRITIC on privileged simulator state while the ACTOR sees only raw senses, and deploy the actor alone. Pinto et al. 2017 ([1710.06542](https://arxiv.org/abs/1710.06542), abstract re-read 12-14 via the arXiv API): critic on full state, actor on RGBD images, DDPG-based; "using these asymmetric inputs significantly improves performance" on simulated pick/push/move-block, then sim-to-real with domain randomisation. Chen et al. 2019 ("Learning by Cheating", CoRL) do the same by a privileged TEACHER policy distilled into a sensorimotor student. The necessary setting the field later found: a critic fed ONLY the state is biased under partial observability (the policy-gradient theorem fails); Baisero & Amato 2022 ([2105.11674](https://arxiv.org/abs/2105.11674), abstract re-read 12-14) give the unbiased variant — the critic takes the actor's observation/history AND the state — and it "converges to better policies and/or faster than symmetric and biased asymmetric baselines". So the published recipe for us: critic input = the actor's input (row128 `namebits` + body/needs) PLUS the `bins16` kind channels; the actor never sees a label; SAC's actor loss through Q(o, s, a) needs the labels only at TRAINING time.
Ours (none yet): E2 showed the unlabelled eye fell 3/3, J53's four-eye race is drafted (`e2b_why_blind.md`). No asymmetric row has run here. **END-FIT cost the record does not price:** the critic is used every update, so a Jack that "keeps learning on a person's machine" with an asymmetric critic needs that world to hand it labels too — a teacher that must come home with him. A pilot must say whether the actor's skill SURVIVES the critic losing its labels (a label-free critic continuing from the trained one), or E3 cannot pass END-FIT row 2.
**Not verified:** Pinto 2017's per-task numbers and its critic exact inputs (abstract only); LBC's numbers (from memory, not re-read); whether any published asymmetric SAC (not DDPG/PPO) row exists with an unbiased critic — searched none this slot.

**How many decisions raw egocentric sight costs (added 2026-12-15; answers INBOX `RESEARCH:` Director 12-15 for J53's "nothing eats" branch and the race re-draft; serves `prereg/e2b_why_blind.md`, M3, M5).** Read from the papers' own LaTeX sources (`arxiv.org/e-print`, kept in `/data/jack-research/j53_rawsight_1215/`), not summaries.
- **ViZDoom health gathering (DFP, Dosovitskiy & Koltun 2017, [1611.01779](https://arxiv.org/abs/1611.01779) Tab. 1, 84×84×1 grey, frame-skip 4, health given as a measurement and its change as reward — the closest published twin of his needs + eye).** D1 (square room, kits everywhere; "as long as the agent learns to avoid walls and keep traversing the room, performance is good") and D2 (maze; must tell kits from poison vials BY SIGHT — no kinds handed over). All trained **50M decisions** (= 200M frames; DFP 800k batches × 64 = 51.2M). End-of-episode health, D1 / D2: DQN 89.1 / **25.4**, A3C 97.5 / 59.3, DFP 97.7 / 84.1; DSR (≈1M decisions a day) 4.6 on D1 only. Replay DQN at 50M decisions is still poor where food must be told apart by sight. When each reached its level is in a figure only (not read).
- **Avalon eat (Albrecht 2022, [2210.13417](https://arxiv.org/abs/2210.13417) Tab. 2, egocentric 96×96×4 RGBD + 23 body numbers, human-normalised, multi-task over all 20 tasks):** PPO 0.708, DreamerV2 0.664, IMPALA 0.716 at **50M steps with curriculum**; IMPALA 0.731 at 500M; IMPALA **0.001 at 50M without the difficulty curriculum** ("no better than random"). Eat worlds put the fruit in view after turning in place.
- **Crafter (Hafner 2021, [2109.06780](https://arxiv.org/abs/2109.06780) table `success_reward`, 64×64 TOP-DOWN local view — not egocentric, 1M steps, 10 seeds):** Eat Cow 26.1 % of episodes (Rainbow, a replay learner), 12.0 % (PPO), 17.1 % (DreamerV2); Collect Drink 24.0 / 30.3 / 80.0 %; humans 89 / 92 %. So at 1M even a top-down eye eats in a minority of episodes.
- **DreamerV3 (Hafner 2023, [2301.04104](https://arxiv.org/abs/2301.04104) v2 source, `tables/scores_dmlab.tex` + `tables/benchmarks.tex`, added 12-15 12:20Z — the DreamerV3 half of the question):** egocentric 3D DMLab, 30 tasks, **100M env steps at action repeat 4 = 25M decisions**, replay ratio 32, 200M-param model, 2.9 A100-days per run; no augmentation named. The foraging twins: *Natlab Varying Map Regrowth* (mushrooms, egocentric, map varies) Dreamer **16.7** vs IMPALA 15.3 / PPO 16.3 at the same 100M and IMPALA 34.0 at 10B; *Natlab Varying Map Randomized* 31.2 vs IMPALA 35.3 / 47.0 at 10B; *Rooms Collect Good Objects* (tell good from bad objects by sight) 9.9 — at the ~10 ceiling for EVERY agent, so that task separates nothing. Human-capped mean 71.4 % vs IMPALA 31.0 % at 100M. The paper's own claim is a >10× data gain over IMPALA — and even so, egocentric foraging at 25M decisions is about half of IMPALA at 2.5B. Its Crafter runs appear only in a scaling figure (not read). So the world-model arm needs **~10⁷ decisions** on record for egocentric foraging too — ≈ 80× our 300k. DMLab learning curves are in `figures/curves_dmlab/curves_dmlab.pdf` (a plot, not read): how early Regrowth reaches its level is NOT known.
- **SAC/DrQ class (the class of arm S):** searched this slot (DrQ, CURL, CCLF, Sample Factory) — **no published off-policy SAC/DrQ-class result on an egocentric foraging/survival task at any budget.** Their data-efficient numbers (100k–500k) are DMC (third-person, fixed camera) and Atari 100k only. Sample Factory trains VizDoom at 10⁹–2.5×10⁹ frames (APPO, 128×72×3, frame-skip 4).
- **Verdict for J53:** published egocentric foraging from raw sight is learned at **~5×10⁷ decisions** (on-policy and replay alike, with a curriculum where the world is varied), i.e. **≈ 170× our 300k**; nothing on record shows it at ≤ 1M. 300k decisions is **below the published range**, so an e2b "nothing eats" read is what the record predicts and is NOT evidence that the eye path is broken. Caveat in our favour: E2's eye is a 128 × 9 ring (1 152 numbers), far smaller than 84×84 pixels, and his food is in a flat world — so the published budget is an upper bracket, not a floor; no published row sits at our input size. Necessary on record: a learned conv encoder (all rows), a curriculum where worlds vary (Avalon: 0.001 without), and for DFP a dense signal from the body measurement (his needs already are). DFP names no image augmentation; whether Avalon's baselines augment was not checked.
- **What this does to the race draft:** a 300k-decision race cannot separate eyes the record says need ~10⁷; if nothing eats, the next evidence must either (a) buy a longer life for ONE eye arm (≥ 3M, priced against the free GPU week), or (b) shrink the gap from the input side (the ring is already small) — measured, not argued.
- **Not verified:** DreamerV3's DMLab curves and its Crafter scaling figure (plots only); MiniGrid-from-pixels (not searched); DFP's learning curves (figure only, so the decisions-to-threshold are not read); Avalon's per-task learning curves (appendix figure); whether Sample Factory reports health-gathering at all (not in the paper's text); Crafter's random-agent Eat Cow rate (not in its tables).

**Not verified:** SimbaV2's reset sentence (my grep missed it); ReDo and continual-backprop magnitudes (figures only); D'Oro 2023, BBF shrink-and-perturb factors, R2D2 burn-in ablations, AMAGO, C-CHAIN, Plasticine, CrossQ+WN, FFM's Pendulum-V numbers (abstracts or not read); all box timings (one run each); M1's cost (scaled, not run); the source of §5's 853.0 / 776.5 / 968.0 (from SimBa `results/sac.csv` at 100K/300K frames per `brain_b_dmc.py:24`; paper Tab. 12 at 500K frames: 863.24 / 779.99 / 951.80).

## 6. Memory, sleep and learning for a lifetime (re-checked 2026-12-05 vs 2024–26 work and our B-7c, N1-dyna, LAB sleep_burst; written 11-15; serves M7, stage 2's memory condition (J31, `stage2_a_vs_b.md` rows 12–14, S4, S17); plan part "Memory and sleep")

Long form: this re-check whole `/data/jack-research/sec6r_long.md`; the 11-15 section `/data/jack-research/sec6_as_of_2026-11-15.md` (its findings stand unless struck here; its reproduce table and last-10% list carry over); `$N/memory_sleep_continual.md`; notes + PDFs `/data/jack-research/sec6r_{A,B,C}/`. Nothing measured by us unless "ours".

**Already known**
- Cores: GRU 0.349 / LSTM 0.255 / MLP 0.067 (POPGym, ICLR 2023, read). POPGym Arcade (2503.01450, ICML 2026): LRU best, ranking "unlikely to hold"; too much memory hurts → shrink it. LSTM falters at T-Maze 250; memory tasks trained at ratio 0.25 (Ni 2023 App. C.4, read).
- **FIX: stored state + burn-in does not train long memory.** R2I (Samsami, ICLR 2024): 64-step training → zero past 64, 256 holds. Memoroids (2402.09900, NeurIPS 2024): segmenting costs return even at segment = memory length; burn-in "does not fix the underlying gradient truncation". **Ours: chunk 64/32 → loss on steps 32–63, gradient ≤ 31 steps: dark spells D 8/16 trainable, D 32/64 not.** B-7c's pass cannot show it (Pendulum-V needs a few steps).
- RESeL (2405.15384): recurrent SAC, whole 1000-step trajectories, core lr 1e-5 vs 3e-4 (shared = unstable): 2504 vs Ni 2022's 1462 at 1.5M (Tab. 4); GRU 66 ms/update, linear in length.
- Lifetime replay: CLEAR (read) 50-50 31.40/8.00/18.13 vs none 17.99/5.01/10.87; **100 % replay — our regime — 31.09/7.48/13.39: forgets least, learns the newest worst.** ERE recency for SAC: Ant 2775 → 4327 (1.5M).
- Plasticity: every quantified continual-stream result is PPO (Dohare Nature 2024; C-CHAIN 2506.00592: Continual CartPole plain 61.8, reinit 299.9, L2-to-init 266.1). Only SAC reset study on a kept buffer: AltNet (2512.01034, AAMAS 2026, 1M, 10 seeds, ratio 1) AUC plain 430 · resets 467 · RDE 510 · AltNet 543, post-reset dips, a 400k FIFO worse.
- Sleep: SPEQ now RLC 2025 (2501.08669): every 10k steps 75k critic-only updates, policy frozen; worse above 75k, degrades without dropout. Ours: N1-dyna REPRODUCES; LAB sleep_burst (no regulariser) DEAD by 1.2 — lived −337.3 vs −292.3, final skill unhurt. Dreamer: actor forgets, model keeps; self-imitation on dreams recovers 3/3, imagination RL 0/3 (2607.19749, n 3, unreplicated).
- Across lives: ReLIC (2410.02751): in-context learning only after ~157M steps; an RL²-style LSTM carried across episodes "shows no in-context learning" (Fig. 2). All such work is multi-task. Diary: nothing 2024–26 displaces NEC (16.7 % at 1M frames, fades).

**Candidates**
1. **B-mem, longer trained window:** chunk 128/32 (grad 96 > D 64), GRU, ratio 0.25, core lr ~1e-5. Proven Ni 2023 / RESeL ≤ 1.5M; unreproduced here. Est. ≈ 42 core-h a 1M life vs ≈ 107 today.
2. **Whole-life linear core (LRU/S5/FFM):** thousands of steps via parallel scan; PPO/DQN only, GPU speeds; CPU single-thread unknown.
3. **Keep-all + recent half in each batch** (CLEAR/ERE): a step-950k row is drawn ~13× by 1M vs ~767× for step 50k (256·ln(T/t)). Expect faster uptake of a new layout, same retention.
4. **Sleep = SPEQ:** critic-only burst ≤ 7.5 updates per decision lived, with LN/dropout; A: dream self-imitation. Expect equal return, 40–99 % fewer awake updates.

**Ours beside theirs**

| Setting | Published | Ours | Same / differs |
|---|---|---|---|
| Replay unit | whole episode (R2I, RESeL) | 64/32 stored state (`s2_mem.py:41`) | grad 31 < D 32, 64 |
| Core lr | own 1e-5 (RESeL) | shared 3e-4 (`brain_b_mem.py:66`) | differs |
| Ratio | 0.25 (Ni 2023) | 1.0 (`s2_mem.py:14`) | ×4 cost |
| Store | 50-50 (CLEAR) | all kept, uniform (`pilot_b.py:367`) | CLEAR's 100 % row |
| Resets | AltNet +9 %, dips | full, every 50k, replay kept (`pilot_b2.py:597`) | K1 BY VERDICT |
| State at death | carry fails (ReLIC) | zeroed per life (`brain_b_mem.py:326`) | same |

**Known-answer check.** bsuite memory_len 30/60/100 with B-mem at 64/32 and 128/32 (R2I: 64-step training fails past 64), box ≈ 1–3 CPU-h each. Continual CartPole (plain 61.8, reinit 299.9; PPO, task check). AltNet Walker at ratio 1 (SAC 570, resets 617) ≈ 10 kernel-h a seed.

**What the record does NOT answer**
- Does 64/32 hold D 32/64? Read the race's B-mem by D (free; the reader already splits by D). Predict: beats keep-heading at D 8–16, not 64.
- 64/32 vs 128/32 at ratio 0.25 on the dark probe: ~2 × 40 core-h. Predict 128/32 holds D 64.
- Recent half vs uniform under K1 in the relocated world: ~20 kernel-h. Predict faster re-learning, same late rate.
- sleep_burst's dead arm + LN/dropout: ~1 CPU-h. Predict the gap closes.
- Still unpublished at any scale: re-localising after rebirth, diary key drift, sleep tied to his sleep need.

**Not verified:** RESeL's and SPEQ's venues; Arcade, Dohare, AltNet ablations (figures); Nijjer via the long form only; FEMA, AMAGO-2, Pleines (abstracts); C-CHAIN step count; all costs marked est./≈.

## 7. Ear, words and advice (re-checked 2026-12-05 against 2023–26 work and our rows: ear REPRODUCES 96.946 (J14), `ear_predict` MSE DEAD (`837b4c6f`), one voice DEAD (`cafeed2b`); written 11-15; serves M5, M6; plan parts "Ear" and "Words and advice")

Long form: `/data/jack-research/sec7r_2026-12-05_longform.md` (34 KB; parts A ear, B words, C advice); the 11-15 section verbatim: `/data/jack-research/sec7_as_of_2026-11-15.md`.

**Question.** What does 2023–26 work add on (a) an ear taught by predicting sound, (b) words as a sense in a small brain, (c) false advice and whom to trust?

**Already known** (11-15 findings stand: log-mel; 94–97% on 12 words at 9–100k weights; Chang 0.87–0.945 with a sound loss, 0.135–0.185 without; reward alone teaches no words; narrator ≈80% at 1% of frames; good-teacher agents follow a bad one)
- **Prediction alone is a weak ear at our size.** BabySLM (2306.01506 Tab. 3): CPC-based STELA on 1,024 h of child-centred home audio is lexically at chance (49.5 vs 49.2); 128 h Providence 56.8; on phoneme transcripts instead 75.4. Audiobooks: ~63% lexical only after 3,200 h (unverified).
- **The +8–11 points of SSL for keyword nets need far more than we have**: Bovbjerg 2210.01703 Tab. 2 — Data2Vec (masked), ≥600k weights, ~485 labels a word, 18.8–100 h unlabelled: 85.7 → 93.9–94.3. At 330k weights / 960 h / all labels the gain is +0.3–0.7, contrastive the weakest (94.9 vs labels 94.6; APC 95.3), frozen encoder 61.5% (2303.04255 Tab. 1); SSL "not practical" for small few-shot KWS (2309.00647). 2025–26 gains come from distilling a big pretrained teacher (2506.17686, 2601.16316) — forbidden inside him.
- **His 200 ms clock is the wrong horizon**: predicting 50 / 80 / 100 / 200 ms ahead gives relative false accepts 0.910 / **0.818** / 0.852 / 0.973 (2303.04255 Tab. 2). Contrastive beat APC on phone discrimination with a few hours (2007.04205, abstract); phones, not words.
- **Words as a predicted sense at ≤ 10M: no published row.** Dynalang Fig. 10: from-scratch one-hot tokens do worse than T5 embeddings; pretraining the world model on a little in-domain text closes much of the gap. Words-as-sense beats a language-conditioned policy (Fig. 4). LED-WM (2511.22904, DreamerV3 + frozen T5, 1–20M steps): Messenger S1 100 / S2 51.6 / S3 35.0.
- **Small vocabulary first**: Hill 2017 (1710.09867): a 2→5→10→40-word curriculum and a reward-prediction auxiliary speed learning; learning comes as a slow start then a "vocabulary spurt". No 2023–26 embodied paper reports hearings per word.
- **False advice is still untested as such in deep RL.** Closest: LLM hints in the observation, PPO on BabyAI, ~27% wrong: PickupLoc 17.2 → 29.5 (perfect 42.1), 9× faster to 50% (2510.08779) — never tested whether wrong hints are ignored. Tabular teacher at 0.6 accuracy/availability: 52.3 vs 85.0; at 0.2 = no teacher 18.1 (2512.17180). LLM-ranked shaping at 0.54–0.69 accuracy fails to converge; 10 repeated queries rescue 60% (2410.17389). Misleading language offline ≈ no language (2410.24218 Fig. 8).
- **A false "you did it" costs more than silence**: VLM rewards on Minigrid 12.4 vs PPO 24.9 vs exploration bonus 55.5; false positives hurt more than misses (2409.15922 Tab. 1, Fig. 4).
- **Outside LLM goals into a world model work**: DLLM (2406.07381, DreamerV3 + GPT-4 goals) Crafter 26.4 at 1M vs DreamerV3 14.5.
- **Whom to trust:** TL-AC (AAMAS 2023) learns from reward which of 3 teachers to follow (one good, two random), curves only, no swap. Children (Pasquini 2007): 3-year-olds drop an informant after 1 error in 4; 4-year-olds track error rates, picking the better one .80–.88.

**Candidates**
1. **Ear: a labelled/narrated loss on sound, with prediction only as a helper at 40–120 ms inside the tick.** Expect from CPC at 200 ms (our registered second bet): +0–2 points, not +5.
2. **Words as a predicted sense in brain A, few words first** (Dynalang's design, Hill's curriculum). Proven only at 148–281M with 10–50M steps. Expect at 1–10M: slow, below pretrained embeddings he may not have.
3. **Advice as an ignorable observation + a learned chooser over sources** (2510.08779 + TL-AC). Expect: true hints speed him (×2–9); at ~0.6 accuracy hints stop helping; wrong advice becomes ignored, not inverted.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| unlabelled audio | 18.8–1,024 h | ~5.5 h (`ear_predict.py:22`) | below every positive row |
| ear size | 330k–600k for SSL gains | ≤ 100k, GRU 64 (`ear_predict.py:188`) | "too small to generalise" per 2303.04255 |
| prediction step | 80 ms best, 200 ms ≈ none | 200 ms tick (`ear_predict.py:39`) | the null we got |
| labels a word | 485 (Bovbjerg) | 25 | 20× fewer |
| words in the brain | token per step, 148–281M | none built; `cores.MODALITIES` language slot stale (CHAMPIONS END-FIT) | — |
| trust | learned chooser / tabular Beta | windowed Laplace, seat VACANT (`SO.10`) | ours is ahead of the record |

**Known-answer check.** Ear: Speech Commands 12-class BC-ResNet-1 v2 96.9 ± 0.30 — DONE (96.946, J14). Words: Chang 2019 4-word row (0.945 / 0.135), 1.5–5M steps, ~1 CPU-day a seed (unverified). Advice: 2510.08779's GoToObj, PPO 50% at 1.08M frames vs 120K with hints, ~1–2 CPU-h (estimate).

**What the record does NOT answer** (worth our compute)
- CPC/APC on his ear at 80 ms vs 200 ms, N 25, same 5.5 h: ~1 CPU-h a seed. Predicted: 80 ms beats 200 ms by 1–3 points; neither clears +5. If the second bet dies, register no third without more audio.
- Words as a sense in a 1–10M world model, 2→40 words: T4-days, no published number.
- Hints true / absent / 30% false / 60% false, hungry vs sated, as an ignorable observation: CPU-hours. Predicted: 30% false still helps, 60% ≈ none; sated ignores food hints.
- Two voices, 90% vs 50% right, then swap (SO.10 rig in a learner): the open result; children predict a switch after ~1 error in 4.

**Not verified:** STELA 50–3,200 h numbers and Lavechin 2024 (via a 2026 review); Dynalang figures (no tables); Motif's exploit (not in abstract); TL-AC numbers (curves); Pasquini row-to-pairing mapping inferred from table order; Chang 2019's CPU cost; every "predicted" is inference.

## 8. The correct test method (re-checked 2026-12-06 against 2019–26 work and stage 2's built reader; written 11-15; serves stage 2 (`stage2_read.py`, freeze sheet S2/S18/S19, today's sitting), every step-4 experiment)

Long form: `/data/jack-research/sec8r_{A,B,C}/final.md` (12-06, sims in `sec8r_A/scripts/`); 11-15's `$N/test_method.md` (163 KB) and the 11-15 section verbatim, `/data/jack-research/sec8_as_of_2026-11-15.md`, still hold the staged design, the 13 self-checks and the power tables, all kept. **(inf)** = our arithmetic.

**Already known**
- **Two looks at 0.025 each are valid and conservative** (sim, looks 10/21, normal): type I 0.043 (Pocock 0.0294×2: 0.0496; O'Brien-Fleming 0.005/0.048: 0.050). Power at 21 an arm, d 0.8/1.0/1.5: ours 0.63/0.83/0.99, OBF 0.71/0.88/0.997; ours stops at look 1 twice as often (0.43 vs 0.21 at d 1) (inf).
- **Equal n, power at α 0.025** (inf): 10 an arm d 0.5/0.8/1/1.5 → 0.12/0.29/0.44/0.81; 21 an arm → 0.25/0.61/0.82/0.99.
- **NEW RISK — permutation of a mean difference is not valid when n AND spread differ.** A at 5 or 10 runs, B at 21, A's sd 3× B's: type I **0.20 / 0.11** at nominal 0.025 (agent sim, 999 perms); re-run here 0.17 / 0.13; equal 21 v 21: 0.02–0.03; Welch 0.018–0.03 throughout. B's pilot sd is 3.29 (J32), so a noisier A is the case that inflates it (inf; theory Chung & Romano 2013, not re-read).
- **Colas 2022** ([1904.06979](https://arxiv.org/abs/1904.06979) v2, read): bootstrap test's false positives "very large unless N > 40"; permutation not below 10 runs; recommends Welch at α < 0.05; skewed + unequal sd ≈ 0.07 at 0.05. Our look 1 (10) sits at their edge.
- **Patterson 2024** (JMLR 25, [2304.01315](https://arxiv.org/abs/2304.01315), read): ≥ 15 runs a setting; ~20 for a valid bootstrap CI, 30 for the mean; best 5 of 30 seeds reproduced the SAC paper's curves; AUC "loses sharp drops", last-10 % time-average for the plateau; time-to-threshold gameable unless ≥ 3 consecutive points.
- **Collapse is real and hidden by early windows**: Dohare 2024 (Nature, read) stationary Ant PPO rises 3M steps, fails every episode by 20M, 30 runs. Chan 2020 ([1912.05663](https://arxiv.org/abs/1912.05663)): drawdown (drop from best-so-far) as a tested risk metric = our "reached then lost".
- **AdaStop** still 0.1.3 on PyPI (2025-08-08). CORRECTION: the fix is commit `1d24003d` (2026-10-17, two-sided null uses |diff|); `f272065a` is only HEAD (11-06) that contains it. We do not use AdaStop.
- **The expected answer** (sec8r_B): on vector inputs ≈ 1M steps the record shows NO DreamerV3 margin over SAC-class learners. SimBa App. K: DMC easy/medium 500k SAC 679 vs DreamerV3 682 (IQM 800 vs 749); DMC-hard 1M IQM SAC 69 vs 9.6. MR.Q Tab. 5 (DMC-proprio 500k, 10 seeds): DreamerV3 530 vs TD-MPC2 783, MR.Q 835. Craftax-Classic 1M (2502.01591): DreamerV3 53.2 %, PPO+RNN 55.5 % — memory, not the model, closed the gap.

**Candidates** for the primary test
1. **Permutation on mean late meals/life (built)** — exact at equal n; at 21 v 21 holds 0.02–0.03. Weak only if A's n is cut below B's.
2. **Welch t, or permutation of the Welch statistic** — holds 0.018–0.03 at any n/sd mix; Colas' pick. Costs ≈ nothing at equal n.
3. **Boschloo on eat counts** — stays beside: B ate 20/20, so a binary outcome cannot separate two arms that both eat (rliable: continuous score judged, the count descriptive).

**Ours beside theirs**
| setting | published | ours | same? |
|---|---|---|---|
| runs an arm | ≥ 15 (Patterson); 20–30 for CIs | 21 (ruling 155), look 1 at 10 | same; look 1 at Colas' floor |
| outcome | AUC default; last-window for plateau; drawdown beside | late-half meals/life judged, time-to-W + best-window drop beside (`stage2_read.py:136–175`) | same as Patterson F.2 + Chan |
| test | Welch (Colas) / bootstrap CI on the difference (Patterson) | permutation, 100k resamples (`stage2_read.py:68–128`) | same at equal n; **invalid if A's n < B's with A noisier** |
| looks | Pocock / OBF | 0.025 + 0.025 (`harness/__init__.py:58–59`) | valid; −5–8 pts power vs OBF at d ≈ 1 |
| equal seeds | equal n, shared seeds | reader refuses A missing any of 3001–3021 (`stage2_read.py:96–101`) | same — cutting A's n needs a reader change |
| arm cost | DreamerV3 ≈ 2.7× slower per step (MR.Q Fig. 1, 18 vs 49 FPS) | A ≈ 3.62 T4-h a 300k life (J37 s4101) → ≈ 12 T4-h a 1M life, ×21 ≈ 250 T4-h ≈ 8.4 quota-weeks (inf); B ≈ 4.5 kernel-h | A is the price |

**Known-answer check** (box, < 1 CPU-min each): (12) 4/15 vs 0/15 → Fisher 0.100, Boschloo 0.043; same-vs-same permutation at 21 v 21 → ≈ 0.025; 5 v 21 with sd 3:1 → ≈ 0.17–0.20 for the built test and ≈ 0.03 for Welch — a reader must show the second number before it is trusted at unequal n.

**What the record does NOT answer** (ours to buy)
1. **A's spread in his world** — decides whether unequal n is safe. Comes free from J37's pilot (s4101 + twin; 4102 if seated). Prediction: A's sd ≥ 2× B's 3.29 (DreamerV3's seed spread at our A1/A2 rows: 583 vs 838).
2. **The effect size.** The record predicts B ≥ A on visible food; then 21 v 21 has ≈ 0.6–0.8 power only if |d| ≥ 0.8. Prediction: NOT_DISTINGUISHED or B_AHEAD; A's edge, if any, shows in the memory row (dark eye), not the eating primary.
3. **Power of late-window vs AUC vs time-to-threshold**: no paper measures it; our pilots' per-run data could (0 compute, box arithmetic).

**Not verified**: Jordan 2024's "hundreds to thousands of seeds" (snippet); Henderson 2018 t ≈ −9.1 (memory); Chung–Romano theory; Pan 2025 survey metrics; Lyle/Kumar seed counts (abstracts); BRO, TD-MPC2, DreamerV3-Nature numbers taken from MR.Q/SimBa tables; the 2.7× compute ratio (one task). No 2025–26 RL paper on group-sequential permutation tests found (two searches — a gap, not a negative).

## 9. A battery of standard tests for brains (re-checked 2026-12-06 against 2019–26 work and J46's built adapter + smokes; written 11-15; serves J46 / freeze sheet (d) + S6–S8, ruling 196, M3)

Long form: `/data/jack-research/sec9r_{A,B,C}/notes.md`, `sec9r_main.md`; the 11-15 section verbatim (12-row table, reproduce-first list) in `sec9_as_of_2026-11-15.md`; `$N/capability_battery.md`.

**Already known**
- **bsuite scores memory_len CUMULATIVELY** (`memory_len/analysis.py`, read): a level passes iff accuracy over ALL episodes so far > 62.5 %; 23 levels (1–10, 12, 14, 17, 20, 25, 30–100 by 10), 10k episodes each; a short run is scored at its own last episode, so "learned by episode E" passes iff E < 0.75·N. Fewer episodes = a stricter test, not a cheaper one.
- **DreamerV3 (v1 paper, Tab. bsuite, read in source):** memory_len **0.478**, memory_size 0.706, umbrella_distract 0.957, umbrella_length 0.783, discounting_chain 0.290 (XL, ratio 1024). **§9's old A column (0.65 / 0.59 / 0.74 / 0.40) and the sheet's copy of it do not match this table** — use these.
- **R2I (Samsonov, ICLR 2024, 2403.04253; figure vector data, sub-agent):** a model per length, 1M env steps, 10 seeds — DreamerV3 success ≈ 1.0 to memory 18, 0.07 at 21, ≈ 0 from 31; discounting_chain delays 1/3/10/30/100: 1.0/0.99/1.0/0.0/0.0. R2I holds to 91. DreamerV3 reaches median reward 0.9 at 59k (L 3) – 80k (L 9) – 250k steps (L 18). Text says "up to 30", its own figure says 21.
- **bsuite's own recurrent baseline** (A2C-LSTM 64, unroll 32, Osband 2020 Fig.): passes N ≤ 25, fails ≥ 30 — solved N ≤ 20 in ≈ 200 episodes (inferred from regret 0.02). Feed-forward DQN / BootDQN pass N = 1 only (memory_len ≈ 0.04).
- **Training window:** every off-policy recurrent reference **pads short episodes with masks** (Ni 2022 appendix + `seq_replay_buffer_vanilla.py`; RESeL 2024; Memoroids 2024), and memory tasks train on the **whole episode** (Ni 2023 T-Maze: context = L+1; Ni 2022 Pendulum-V: `sampled_seq_len -1`). R2I's ablation: a 64-step training sequence fails beyond 64. Skipping short lives is ours alone.
- Ni 2023 (2307.03864): LSTM-DDQN passive T-Maze fine to < 250, budget 1M steps at L 50, 2M at L 100; recurrent SAC-discrete was WORSE than DDQN in their pilots (no numbers).
- **No paper runs DreamerV3 and a SAC/DQN learner on the same memory/credit/new-sense task at ≤ 1M steps** (part C). A battery head-to-head is our own result, not a reproduction.
- Continuous SAC on discrete actions: CALE (2410.23810) — SAC "dramatically under-performs" DQN/DER on Atari; no argmax-wrapper SAC published on bsuite.
- **Added sense:** no benchmark, no protocol, no number for any family (S8 stands).

**Candidates (memory row, by cost)**
1. **memory_len at 2 short lengths, 10k episodes, bsuite rule unchanged.** Signal: A and a whole-episode B-mem should pass, memoryless B must fail — a 2-way split plus a built-in must-fail. Proven: bsuite + R2I. At ours: L 8 + 17 = 7 kernel-h B, 25–27 T4-h A (sheet (d) rates) — fits 100 + 30. Weakness: separates memory from no memory, NOT A from B-mem.
2. **memory_len at 25–31** — the published DreamerV3 edge (fails ≥ 21–31; A2C-LSTM fails at 30). Where A vs B-mem could split; at ours A ≈ 17–30 T4-h a length; borderline reads (R2I proxy: DV3 cumulative 0.56–0.62 at L 26–31) need ≥ 10 seeds.
3. **Passive T-Maze (Ni 2023)** — the cleanest off-policy memory task, published to L 1500 for LSTM; no DreamerV3 number; 1M steps at L 50.
4. Out of budget: Memory Maze (17M steps 9×9), POPGym (PPO only, 10M), Craftax 1M (DV3 XL ≈ 2 GPU-days).

**Ours beside theirs**
| setting | published | ours | cost |
|---|---|---|---|
| B-mem window | whole episode, zero-pad + mask, zero start (Ni 2022/23) | chunk (64,32) `s2_mem.py:41`; S7/ruling 188 seat B-7d's **128/32**; lives < window SKIPPED (`brain_b_mem.py` Life.end) | at 128 EVERY memory_len level (≤ 101 steps) is void; at 64 every L ≤ 60 |
| B-mem algorithm | DDQN (T-Maze), SAC-discrete weaker | recurrent SAC via argmax Box (`battery/bsuite_env.py`) | no published row; read only vs must-fail twin |
| B | DQN 0.04 memory_len | SAC 2×256 + argmax | must fail L > 1 — a control, not a reproduction |
| A size | XL, ratio 1024 (v1), 1M steps a length (R2I) | sheeprl A2-off small preset; 10k episodes = (L+1)·10k steps | below published size; untested |
| episodes | 10k, cumulative | 10k (cut 1) | same; do NOT shorten (stricter) |

**Known-answer check.** bsuite's scorer: random 0.0 / oracle 1.0 — DONE (J46). Brain-level: none exists for SAC or recurrent SAC on bsuite; the nearest is B-mem's own B-7d row (velocity-only Pendulum, −171.69 REPRODUCES). A's only check is DV3 v1 per-config (0.478 over 23 levels; ≈ pass L ≤ 18) at XL — not reproducible on 30 T4-h.

**What the record does NOT answer (worth our compute)**
- E1 (box, < 1 kernel-h): does B-mem with a **whole-episode, padded** window pass memory_len L 8 at 10k episodes? Prediction: yes (accuracy > 0.9 by 2k episodes, as A2C-LSTM). Needs a battery-only window (the sitting's).
- E2 (≈ 25 T4-h): does sheeprl's small DreamerV3 pass L 8/17? Prediction: L 8 pass (cumulative ≈ 0.75), L 17 borderline; 5 seeds may read NOT SHOWN.
- E3: A vs B-mem at L 30 — the only length the record says could split them; ≥ 10 seeds; price before ordering.

**Not verified:** R2I curve values (vector extraction by a sub-agent; "memory steps" vs `memory_length` offset unknown); A2C-LSTM episodes-to-solve (inferred from regret); R2D2 / Memoroids per-task numbers (plots only); DV3's bsuite model size beyond "XL" in v1; the source of the old 0.65 / 0.59 / 0.74 / 0.40 A column; POPGym Arcade, MIKASA budgets.

## 10. Still learning on a person's own computer: real-time learning on small machines, and a life longer than its replay (re-checked 2026-12-09; written 11-15 as "the Mac mini M6", removed by ruling 113; serves END-FIT row 3, OUTSIDER 12-09, M7, M3)

Long form: `/data/jack-research/sec10r_{A,B,C}/notes.md` (real-time SAC; bounded replay; world models). The 11-15 Mac section (unmeasured estimates): `/data/jack-research/sec10_as_of_2026-11-15.md`.

**Question.** Can either brain keep learning at ≈ 5 decisions/s on an ordinary computer, and what does B + K1 do when replay cannot hold the whole life?

**Already known**
- Walk in the Park ([2208.07860](https://arxiv.org/abs/2208.07860), §VI-A, Tab. I): SAC+LN, UTD 20: a real A1 walks after ≈ 20k steps / 20 min at 20 Hz on a laptop (RTX 2070); 700 → 2,400 updates/s only after compiling the 20 updates into one call; PyTorch reached 7.5 Hz.
- RLtools ([2306.03530](https://arxiv.org/abs/2306.03530), Tab. 4): SAC on Pendulum, 64×64, batch 100, 10k steps in 2.59 s on an i9 laptop CPU (≈ 3,900 steps + updates/s).
- Yuan & Mahmood 2022 ([2203.12759](https://arxiv.org/abs/2203.12759), Figs 4–7): sequential SAC stretches the cycle 40 → 80–200 ms as updates grow, worst on moving targets; async keeps it.
- ReLoD ([2210.02317](https://arxiv.org/abs/2210.02317), Fig 3): image SAC on a 2016 laptop (batch 64, 16k buffer) ≈ 28% below a workstation; Jetson Nano 0.5 s/update, hung.
- AVG ([2411.15370](https://arxiv.org/abs/2411.15370)) and streaming RL ([2410.14606](https://arxiv.org/abs/2410.14606)): bufferless learners work on a Jetson and an ESP32 (Pong 45 → 97%, 500k steps); SAC with buffer 1 ≈ random (Fig 1c); SAC with 1M FIFO **collapses after the first friction switch** of a 20M Ant run, stream-AC improves each revisit (Fig 4).
- DayDreamer ([2206.14176](https://arxiv.org/abs/2206.14176)): Dreamer online on an A1, 1 h ≈ 72k steps at 20 Hz, learner and actor threads split; **learner hardware, updates/s, ratio unstated**. DreamerV3 Tab. 2: proprio DMC, 12M, ratio 512 ≈ 19 steps/s on an A100.
- Fedus 2020 ([2007.06700](https://arxiv.org/abs/2007.06700), Fig 2; Rainbow, Atari): a 100k buffer against 1M is −31.9% at a fixed replay ratio, and −70% at a fixed oldest-policy age.
- Wang & Ross 2019 (ERE, [1906.04009](https://arxiv.org/abs/1906.04009), Fig 2; SAC, MuJoCo): 0.1M learns fastest for 0.75M steps, then plateaus below 1M (forgets the evicted).
- Primacy bias ([2205.07802](https://arxiv.org/abs/2205.07802), Tab. 2, App. B): SAC + full resets (buffer keeps everything) IQM 501 → 656. DrQ with a 100k FIFO and resets of the **last 3 layers only** 569 → 762. **Emptying the buffer at a reset "nullifies" progress.**
- AltNet 2025 (Fig 6, no number extractable): SAC with alternating resets, buffer cut 1M → 400k FIFO, "noticeable decline".
- CLEAR ([1811.11682](https://arxiv.org/abs/1811.11682)): a reservoir of 5M in 900M frames matches 50M (50/50 new/replay + cloning). Isele 2018: 1k FIFO forgets, reservoir/coverage does not. Continual World (SAC 4×256 LN): keeping all 20M stops forgetting **and** new learning (0.12, transfer −1.34).

**Candidates**
1. **B as it is, learner moved off the acting path** (async thread, or 1 update a decision instead of 32 every 32). Proven: Walk in the Park, ReLoD, Yuan. Laptop CPU carries UTD 1 at 5 Hz with ≥ 5× headroom **(inf, from 26 dec/s on a weak Kaggle core)**. Weak: today's 32-update burst (`pilot_b.py:377`) misses 3–5 deadlines in a row at an assumed 20–30 ms/update.
2. **Bounded B: recent FIFO + long-term reservoir, sampled 50/50**, with resets relearning from both (Isele; CLEAR). Proven for DQN, IMPALA; never with SAC + full resets.
3. **Bounded B: 100–300k FIFO + partial resets** (last layers only, or shrink-and-perturb) (Nikishin DrQ, 100k over 0.5–2M). **Full** resets on a cut buffer declined (AltNet).
4. **A on one consumer GPU** (separate actor and learner). T4 23 dec/s at ratio 512 → 4.6× headroom at 5 Hz **(inf)**. On a laptop CPU, an estimated 1–4× short, i.e. an effective ratio of 128–512; our ratio-64 miss (282/276/316 vs ≈ 932) says the low end breaks it **(inf)**. On Apple silicon: no Dreamer number exists, and official JAX has no Metal route.

**Ours beside theirs**
| Setting | published | ours | cost |
|---|---|---|---|
| buffer | 1M on ≤ 1–3M runs; cuts lose 30–70% (Fedus) | `max(T, 50k)`, never evicts (`pilot_b.py:372`) | measured since: 100k FIFO falls 3/3 (k1b); 100k + 200k reservoir 0.73 × in meals from 200k on, 10/10 seeds (r4, 12-26) |
| reset | full, buffer keeps all; or partial on 100k | full, every 50k (`forge/r1_read.py:55`) | the record's failing combination |
| update schedule | every step, or async | 32 updates every 32 decisions (`pilot_b.py:377`) | a real-time stall, not a learning cost |
| bytes/step | — | obs 122 ×2 + act 8, f32 ≈ 1.0 KB → 1M ≈ 1 GB | fits a laptop; 10M does not |
| A's rate | DayDreamer 20 Hz, learner unstated | T4 ≈ 23 dec/s, ratio 512–1024 | GPU-bound; no CPU or Mac number exists |

**Known-answer check.** Bounded buffer: SAC Walker2d/Ant, 0.1M vs 1M over 1M steps reproduces ERE Fig 2's fast-then-plateau, ≈ 2–4 Kaggle-CPU h a seed **(inf)**; read off a figure, a direction check only. Speed: RLtools Pendulum 10k SAC steps ≈ 2.6 s on a laptop CPU; our SBX on the same task gives the box's factor in < 2 min.

**What the record does NOT answer (worth our compute)**
- (a) **K1 under a bounded buffer in one continuing world.** Same seeds, 1M life: 1M · 100k FIFO · 100k FIFO + 200k reservoir; late meals a life + post-reset dip; ≈ 3 chain units. Guess: FIFO −15…−30% late, deeper dips; split within 10%.
- (b) **B's per-update ms and decision latency**, burst vs 1-per-decision; minutes on the box. Guess: p99 > 200 ms burst, < 50 ms spread.
- (c) **A size1m updates/s on a CPU**, one short Kaggle cell. Guess 1–5/s: ratio 512 at 5 Hz marginal.
- (d) Lives > 1M: SAC + 1M FIFO collapses after a world change (streaming Fig 4); resets there untested.
- (e) **12-26 (JACK): must his memory be bounded at all? By arithmetic, not for room.** Kept once (`lean_replay.py`), a decision on eye H is ≈ 1.5 KB (61.8 MB for 40,000, measured), on `bins16` ≈ 0.5 KB (width). Awake 16 h a day at 5 a second is 105M decisions a year: ≈ 160 GB or ≈ 55 GB. Too much for RAM, fits a 1 TB disk for years; one update a decision reads 1,280 rows a second, ≈ 2 MB/s, an SSD's light work **(inf, not timed)**. More senses cost more. Open, and the record warns: Continual World's learner that kept all 20M stopped forgetting **and** stopped learning new things. Clean first test: whole life kept, batches half recent (`forge_r4.md`, last block). **§39: at years the limit is dilution, not disk.**

**Not verified:** D'Oro 2023 small-buffer ablation; AltNet's number; streaming App. E.9; Reset & Distill sweep; DayDreamer's learner; any Apple-silicon SAC/Dreamer timing (none found); laptop core speed and per-update ms (assumed); DreamerV3 replay bytes/step.

## 11. Brain A's large runs on free compute only: cost, free accelerators, what makes Dreamer cheaper (re-checked 2026-12-15; written 11-15 as "Porting Dreamer to MLX, and renting a GPU"; serves stage 2's A arm (ruling 187), J50, M3, END-FIT row 3)

Long form: `/data/jack-research/sec11r_{A,B,C}/notes.md` (free compute; Dreamer wall-clock; MLX/on-device). The 11-15 text (port contract, rental prices, 14-rung ladder) is kept whole at `/data/jack-research/sec11_as_of_2026-11-15.md`: renting is out (philosophy 6), the Mac port PARKED (ruling 113).

**Already known**
- **DreamerV3's bill** (2301.04104 Table 2, one A100): Proprio 500K steps, repeat 2, 16 envs, ratio 512, **12M** (its smallest size) → 0.3 A100-days ≈ 7.2 h.
- **Published Dreamer speed is ~12–18 env-steps/s on big GPUs**: official JAX DreamerV3 6.6 h / 1M steps walker_walk on an RTX 3080 Ti, PyTorch repro 7.0 h (R2-Dreamer 2603.18202 Table 1); DreamerV3 (9.7M) 18 FPS vs MR.Q 49 FPS, TD-MPC2 14 (MR.Q 2501.16142 Fig. 1); DreamerV3 11.9 FPS on V100 Atari100k (STORM 2310.09615 Table 12). **Ours, 22 dec/s on a T4 at `size1m`, is not slow**: sequential updates + overhead set the cost, not FLOPs.
- **Our preset trains 4× more per frame than the paper's**: repo `dmc_proprio` (`size1m`, ratio 1024, repeat 1) = 1 update/step; paper 12M, 512, repeat 2 ≈ 0.25 **(inf, ratio ÷ 1024 ÷ repeat)**.
- **Less training per decision costs score**: Fig. 6d, monotone in ratio (Crafter, DMLab; no DMC sweep); ours: ratio 64 → 282/276/316 vs ~932 (J28).
- **Successors buy little on vectors**: R2-Dreamer's 1.59× is dropping the image decoder; STORM is not faster per frame. Nothing published on packing world-model runs on one GPU, or DreamerV3 on TPU.
- **Kaggle, live on our account** (`kaggle quota`, 12-15): 30 GPU-h + **20 TPU-h** a week; 2 batch GPU sessions at once. CLI 2.2.4 has `--accelerator` (PR #907); ids (Sep 2026) incl. `NvidiaTeslaT4`, `NvidiaL4`, `TpuV5E8` (default TPU), `TpuV6E8`; `Tpu1VmV38`, P100 retired and SILENTLY substituted (kaggle-cli source).
- **Our two TPU pushes that ran on CPU (D58, closed "stop trying") match a known bug**: kaggle-cli #1197 (09-2026), `enable_tpu` pushes ran `torch+cpu` while the editor got a v5e-8; fix PR #1219 (10-26) is unreleased (not 2.2.4/2.2.5). Our metadata pins no docker image (`experiments/gpu.py:1373`), so #1197's cause is not proven ours.
- **Colab free forbids how we use it**: the FAQ bars free runtimes from "remote control such as SSH shells" and "bypassing the notebook UI"; `gpu.submit`'s Colab fallback is on that path.
- **Other pools**: TPU Research Cloud gives individuals free TPU quota but "other GCP services are not" free (billing account + card: the owner's call); Modal $30/month ≈ 55 T4-h; Studio Lab closed to new users; ZeroGPU minutes a day.
- **MLX re-check** (11-15 claims): 0.32.5 (11-25) still lacks scan, percentile, LaProp; now ships Windows wheels; Linux glibc floor 2.35–2.39. **Correction: MLX world-model agents now exist** — m1mic-mlx / macmimic (SuperMimic-style, robot-state, imagined-rollout policy) hit a published target in 79 min on an M1 Pro / 21.6 min on an M4 Pro (authors' own, 1 machine); no MLX DreamerV3 reproduces anything. jax-metal is dead (maintainer, 2026-01-20): a JAX agent on a Mac runs on CPU unless the community `jax-mps` works (UNVERIFIED).

**Candidates** (ways to buy A's 21 × 1M lives on free compute)
1. **Unlock Kaggle's TPU** (+20 accelerator-h/week, +67% hours). Official JAX runs on TPU by `--jax.platform tpu`; one single-stream life uses 1 of a v5e-8's 8 chips, so its worth rests on packing 4–8 lives **(inf)**. Our runner is sheeprl (torch → torch_xla): untested anywhere we read.
2. **Overlap his simulator with learning.** J5: ≈ 19 ms learn + 28 ms sim a decision ≈ 47 ms = the 22 dec/s lives; an actor/learner split → ≤ max(sim, learn), ≈ 1.6× **(inf)**. Changes when an update sees a step; published runs are synchronous.
3. **Pack 2–4 lives on one GPU** (separate processes, `jax.prealloc` off / torch caching). Nothing published for world models; ours on 2 Colab vCPUs bought 1.11× (CPU-bound). J54's timing cell: 13.2 dec/s a life paired on T4×2 vs ~22 in its lives — vCPUs bind **(inf)**.
4. **The paper's proprio protocol** (12M, ratio 512, repeat 2): ≈ 4× fewer updates, but 12M updates cost ~4× more (ours 5 vs 1.27 GPU-h/100k) and repeat 2 changes his decision rate: ≈ cost-neutral **(inf)**; not a lever.

**Ours beside theirs**
| Setting | Published | Ours | Same? |
|---|---|---|---|
| size | 12M (paper), `size1m` (repo) | `size1m`, sheeprl `dreamer_v3_5_1M` (`experiments/brain_a/README.md`) | repo-same |
| updates / decision | ~0.25 (paper), 1 (repo) | 1 (replay ratio 1.0, 4 envs; `a_pilot_s2.md`) | repo-same |
| precision | bf16 (repo) | fp32 (T4: bf16 0.8×) | differs, correctly |
| envs | 16 | 4 | differs: more serial sim |
| card | A100 / 3080 Ti | T4, ~22 dec/s, 1M ≈ 12.7 h | similar FPS |
| sim | DMC ~1,150 steps/s | his world ~28 ms/decision (J6) | sim ≈ 60% of our wall-clock **(inf)** |

**Known-answer check**: A2-off already REPRODUCES (cartpole_swingup 851.8 at 200K, band 752.6–870.2) on T4. Any new venue (TPU, packed, async) re-runs that row (3 seeds × ~2 h) inside the band before a life moves to it; a TPU probe must print `jax.devices()` AND move Kaggle's TPU meter.

**What the record does NOT answer** (worth our compute)
- Does Kaggle's TPU reach us? Fresh slug, `machine_shape` `TpuV5E8`, `enable_tpu` on, `enable_gpu` off, CLI from git main (#1219), maybe a notebook kernel; print devices. ≈ 0.1 TPU-h. Predict: yes.
- Lives per TPU-hour: official JAX `size1m`, 1/4/8 lives on a v5e-8, ≈ 1 TPU-h; predict 1 life ≤ a T4, 4–8 packed ≥ 3× **(inf)**.
- Async sim/learn: ≈ 1 T4-h timing cell; predict 1.3–1.6× dec/s, then the A2-off band.

**Not verified**: Kaggle's 12 h GPU / 9 h TPU caps and phone rule; MR.Q's GPU; the 2025 Nature text; TRC's term/chips; Modal's card rule; our CPU-fallback's cause; third-party Dreamer timings (snippets); jax-mps; on-device training via IREE/ONNX/TFLite (no primary source found).

## 12. His eye, and a sense added later (re-checked 2026-12-16 against 2024–26 work and our E2 / e2b / e2c / LAB mouth-taxis rows; written 11-16; serves M5, PLAN "Eye", the 12-16 sitting's race-eye question, LAB's reflex arm)

Long form: `/data/jack-research/sec12r_1216/` (A_small_vision, B_sense_added_later, C_reflex_prior; 11-16 text kept verbatim in `old_section12_as_of_2026-11-16.md`; first long form `reports/PRIORS section 12.md`).

**Already known**
- 11-16, kept: Dreamer's eye is 64×64×3, 12M–400M nets, no 1M-from-pixels result; pixels cost ~2× proprio steps (DMC 381/522/675 at 100k/250k/500k vs 456/675/758). Raw-pixel SAC fails (walker 42 vs 948, CURL); random shift repairs it (DrQ 921). Cutting image gradients kills Dreamer; MuDreamer/R2-Dreamer/TD-MPC replace the decoder. Depth beats RGB at 75M (Habitat SPL .79 vs .46). Ours: `mj_multiRay` 16×16 0.10 ms vs GL ≥ 14 ms.
- MR.Q (2501.16142, T6): 28 DMC tasks pixels at 500k, ~4M params: MR.Q 602, DrQ-v2 510, TD-MPC2 492, DreamerV3 463, PPO 110; from state 835 → pixels cost ~28 %.
- V-Simba (RLJ 2026): SAC + LN/residual/wd, 5.0M params, 1M steps; removing input normalisation is the biggest DMC loss (0.467 → 0.401, T1).
- Senapati & Hanna (RLJ 2026): only 40 distractor inputs on 12 DMC tasks degrade SAC/TD3 at 1M; fix = learnable per-input sigmoid mask (= §35's gate).
- Lossy proximity sensors (2610.31891, PPO, ~2e8 steps, T2): raw 4096-d ray grid NAUC 0.020 (never 25 % success); same rays min-pooled to 64-d 0.299; learned 512-d latent 0.140; oracle 0.508. "Low resolution beat high coverage."
- Animal-AI 3 (2312.11414): PPO / DreamerV3-XL on 64×64 at 1M beat chance on foraging, Dreamer ≈ a 45-ray heuristic that is handed identity; PPO at 2M without curriculum never learns the button. Goals are coloured by kind (≈ our bins16, not namebits).
- Craftax-Classic pixels 1M (2502.01591): model-free 55.5 % (55.6M), DreamerV3 53.2 % (201M); Craftax dropped pixels for one-hot cells.
- **No 2024–26 off-policy learner foraging from an egocentric eye at ≤ 5M** was found; all such results are PPO/Dreamer/IMPALA.
- Sense added later: **gap still stands** — no RL paper compares added-at-N vs from-birth. Nearest: MuSe (2606.30988, imitation, 479M): F/T added to a vision-pretrained model with zero-init beats scratch 11.5 vs 8/15; without replay of old data old tasks fall to 0.5/15. Warm start costs (Ash & Adams 1910.08475: CIFAR-10 74.4 vs 78.0), shrink-perturb closes it; modality competition: audio alone 52.5 beats naive fusion 51.7, OGM-GE 61.9 (2203.15332). Prakash: 5/11 late-sighted gain contrast in 6 months, deficits remain (PNAS 2014). 11-16 kept: Kleinman 2023 (≤ 20 % lost), Kinetics 72.6 → 71.4, OpenAI Five zero-init surgery, resets 501 → 656.
- Guiding SAC with a prior controller (LAB's reflex arm): 1–10× fewer steps on record, never 100×. JSRL (2204.02372, T1): antmaze 32.8 → 86.7 with little data, equal at full data, door 50.2 → 28.5 worse; kickstarting ~10× (DMLab); RLPD 2.5× (50/50 prior/own batches + LN critic). Tandem (2110.14020, F7): a learner trained on another policy's data collapses; 10–20 % own data helps, 50/50 removes it. EDGE (2605.09109, SAC, 100 seeds): controller-to-learner handover suffers "warm-start buffer poisoning"; no method dominates.

**Candidates**
- **A. Few channels with identity (bins16, or min-pool per kind/sector).** Today's seat; how every published forager is fed. Weak: hands the kind.
- **B. Ray-shared decoder + input LN or gate on namebits.** One small net on every ray's 9 numbers, shared over 128 rays, pooled; or §35's gate/ANF. Unproven; inference says it closes part of NB's gap.
- **C. The mouth-named eye H (+ optional reflex prior).** One value a ray, learned from his own meals — the shape of the min-pool result. Eats 2/3 alone. Reflex prior: expect 2–10× fewer decisions to first steady eating, "2/3 → 3/3", not the 10⁷ gap; most likely failure = Q collapse as the reflex fades.
- **D. Camera added later** (stage 3) — record silent.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| eye width | 64–512-d after pooling/encoder | 1152 raw (`conv_eye_s.py:40`, 128×9) | the distractor/raw-grid regime |
| identity | handed (AAI colour, Craftax one-hot) | random 8-bit names (`fast_sim.py:281-305`) | a nonlinear code decoded 128× with no shared weights |
| input norm | LN/running-stat, necessary (V-Simba) | VecNormalize (`pilot_b.py:24`) | same in kind |
| learner on egocentric eye | PPO / Dreamer, 1M–1e7 | SAC 300k–1M (`pilot_b.py:330`) | no off-policy record |
| prior-controller mix | JSRL horizon hand-off, IBRL Q-gate, RLPD 50/50 | proposed p-anneal coin-flip (`lab_mouth_taxis.py`) | untested shape; tandem risk |
| new input | zero-init + replay of old data | not built | old skills at risk |

**Known-answer check**
- Reflex prior: Tandem on CartPole (DQN, 400k frames, F8/App F12): learner on the other's data falls well below it; rerun with 0/10/20/50 % own data, < 2 h CPU. (10–20 % is Atari's.)
- Eye: none CPU-sized; 11-16's GPU rows stand (DrQ walker 921 at 500k; TD-MPC Cup Catch 933 at 100k).

**What the record does NOT answer** (our compute)
1. Shared per-ray decoder on namebits vs bins16 vs Z at 300k, 3 seeds, CPU (~9 cells × 8 h). Predict: NB-shared ≥ 2× Z on ≥ 2/3, below bins16.
2. H + reflex prior, own-data floor ≥ 50 % (p ≤ 0.5, decay on success, not a clock), vs H alone and HY + reflex twin, 3101–3103. Predict: H+reflex 3/3 eat, ≤ 10× earlier; a dip at p → 0.
3. Sense added at N (from-birth / zero-init at N / at N + K1 / C rays only), a low-dim new sense first (smell), 5 seeds. Predict: added-late ends at 80–95 % of from-birth and leans on it less (ablation drop smaller); K1 closes most of it (our estimate, no paper).

**Not verified:** EDGE, IBRL (via a summariser); UNREAL's reward-prediction alone; RLDX-1; DASH, Pawlak 2025, greedy learner (abstracts); Hubel & Wiesel (memory); AAI foraging scores (plot); 11-16's list (R2-Dreamer/TD-MPC2 curves, Dreamer sizes, Mac render, Achille, AAI rays vs pixels).

## 13. The lie-still trap: movement cost, and the reward that got agents eating (re-checked 2026-12-16 vs 2024–26 work, our J8/J11/e2b rows, OUTSIDER E-a; written 11-16; serves stage 3's dial, OUTSIDER E-a)

Long form: `/data/jack-research/` — `research_notes/j8_lie_still/`, 11-16 text verbatim `sec13_as_of_2026-11-16.md`, re-check `sec13r_A/` (rewards), `sec13r_B/` (meal head), `sec13r_ours.md`.

**Already known**
- **Movement is priced almost nowhere.** Not trp_env, EVAAA, Crafter (no-op 172 vs random 187 steps), ForageWorld, NMMO, Animal-AI; Avalon 1e-8. NEW: **Kanagawa & Doya 2024** (2406.15016, PPO, ~10M): drain e_basic 0.001 + 2e-5·|a| (≈1–2× basal; ours ≤ 3×, `drives.py:84-85`); Table 3: e_act 2e-5 → 0 % extinct, 3e-5 → 50 %, 4e-5 → 100 % — **a narrow viable band**; evolved rewards paid a *bonus* for moving in 2 of 5 seeds. Yoshida 2024 robot (bioRxiv 2024.06.03.597087, PPO): moving costs heat only; it rests and goes to food when low — adaptive, not a trap.
- **Trap in locomotion with an energy price:** Kwiatkowski 2023 ("optimum at γ≈0.99 is v=0"); Hwangbo 2019, Solo12, Yu 2018; Hollenstein 2022 (SAC/TD3, MountainCarContinuous, return 0). No 2024–26 paper shows it under an off-policy learner in a survival world.
- **Cures on record:** cost curriculum (Hwangbo k←k^0.997; Solo12; Kwiatkowski 4/5); γ = 1; goal shaping; OU noise σ 0.5 (Hollenstein); more steps (Fu 2021 ~5×10⁷; ForageWorld ~1.3×10⁹); slow movement free (zebrafish 2510.03699). Negative: alive bonus (Reda 2020), white noise.
- **Rewards that worked:** trp_env 100·ΔD, PPO, 150M; Crafter health/10 (cow 12–26 % at 1M); Avalon; **EVAAA NeurIPS 2025**: Σβ·ΔD, no movement term; PPO/DQN survive only level 1-1; DreamerV3-S with **no vision fails to learn** (App. J.2) — the nearest published "perception-limited" failure. Its +100-on-eat branch is OFF by default. +1 per food lost Yoshida's five-way and Ant Gather (Duan 2016).
- **OUR RECORD TESTED §13 (J11, `b4aa10f3`, 5 seeds × 300k, `pilot_b2.py:436-441`) and refuted it:** predicted K (movement free) SUSTAINED → SLIDES 5/5; P (`dr100-eat-pos`) NEAR RANDOM → SLIDES; B0 SLIDES → NEAR RANDOM; G (γ 0.999) SLIDES. K meals/life 1.08→.16, twin 1.36→.82. J8: white, pink and gSDE noise all slide (0 sustained in 544/602/2350 lives) — OU-style held noise did NOT cure it here. Movement fell 25–55 % (6/6) but freeing it did not stop the slide: the cause was the learner (entropy ≈ 15–18× task reward a decision, §19) and the eye. With auto entropy (ruling 64) the **blind** learner eats 5.84/9.55/12.20 late meals a life at 300k (`e2b_why_blind.md:11`); labelled eye + K1 33.11 at 1M.
- **11-16 arithmetic (inf, `drives.py`, `jack_env.py`):** stillness delays the drive bill past the 40 s horizon (0.067 vs 0.133·(1 − e) a decision); random foraging does not pay in energy at d 0.75 (one 0.31 meal per ~238 s buys 186 s) — only the +100 eat pay makes moving worth it.
- **A learned meal-prediction head (OUTSIDER E-a):** UNREAL (1611.05397, A3C, pixels): reward head on the shared conv, 3 frames → FC128 → 3-class, 50/50 sampling; Labyrinth top-3 Fig 3: A3C 54 %, +RP 72 %, +RP+VR 79 %, UNREAL 87 %, ~2.5×10⁷ steps; dense Atari: nothing. Lample 2016 (ViZDoom): aux on the shared CNN helped, a separate net did not. Li 2022 (2206.05266, SAC, DMC pixels, 100k, 10 seeds): no aux loss incl. reward prediction beat augmentation alone; 11 of 19 no gain. Ni 2024 (2401.08898): reward prediction adds nothing to next-latent on 20 sparse MiniGrid tasks. **Lyle 2021 (2102.13089): random-cumulant heads help on sparse Atari** — SAC-AE (1910.01741): aux gradient into the critic's encoder, actor gradient cut.

**Candidates**
- **A. Keep today's world** (dial: movement free at d 0.75, `jack_env.py:494`). The slide is gone for other reasons; open only for d > 0.75.
- **B. Cost ramp with competence** (KAPPA × d; Hwangbo/Solo12/Kwiatkowski, 10⁷–10⁸ PPO steps). Stage 3; mis-scheduled → stillness (1/5).
- **C. Meal-prediction head on B's critic trunk** (E-a). Shown only with shared conv features, ≥10⁷ steps, sparse reward. Expect at 300k on a flat unshared 128-ray eye: a small gain at most (inf).
- Not: alive bonus; eat-only pay.

**Ours beside theirs**

| setting | published | ours (file:line) | cost |
|---|---|---|---|
| move drain | 0 (most); 1–2× basal, narrow band (Kanagawa) | ≤ 3× (`drives.py:85`); 0 at d 0.75 (`jack_env.py:494`) | none at the entry rung |
| reward | drive change only | drive ×100 + 100/eat (`jack_env.py:1265`) | EVAAA's off branch |
| horizon | γ 0.99–0.999 | 0.995 | G (0.999) did not help (J11) |
| aux head trunk | shared conv (UNREAL, Lample) | flat MLP, 128 unshared rays (`w0.py:225`) | UNREAL's sharing absent |
| steps | 10⁶–10⁹ | 3×10⁵–10⁶ | 3–3000× short |

**Known-answer check:** movement trap — Hollenstein's MountainCarContinuous (§5 row 3; B passed 5/5 > 90). Reward-prediction head — **no published small row exists**; the nearest are OFENet (2003.01629, SAC state input, 1M: Walker 5237 vs 3402; dynamics target, dense reward; ≈ 9–10 Kaggle CPU-h a run, inf) and Hlynsson & Wiskott (2105.03172, MiniGrid, PPO, smoothed-reward horizon 64).

**What the record does NOT answer**
- E-a itself: SAC + meal-soon head, vector eye, 300k (≈ 27 CPU-h). Predict (inf): B+aux above plain B on ≤ 1 of 3 seeds; well below H. **The yoked twin may NOT fail** (Lyle 2021): the test must be B+aux > yoked, not yoked < blind. Head on the critic trunk, actor gradient cut (SAC-AE), 50/50 sampling; better on E-b's shared conv eye (UNREAL's setting).
- Movement cost above d 0.75 under SAC with auto entropy: never run; stage 3. Predict (inf): stillness returns once the cost leaves Kanagawa's band.

**Not verified:** Yoshida 2024 five-way (Neural Netw. 177:106379) and the claim trp_env adds an action cost (via 2401.08999); EVAAA steps, bars; UNREAL axis, RP-alone speed-up; Lample, Mirowski, Li 2022 per-task rows; SALE, Craftax (abstracts); zebrafish costs. 11-16's rows via a fetch summariser; trp_env's death charge. Not read: Lin 2019, SPR, Dreamer reward-head ablations.

## 14. Smell: what learned to follow an odour, with which nose and encoding, in how many steps, and does it add to sight (re-checked 2026-12-22 vs 2025–26 work; written 11-17; serves stage 3 "Other senses", `SM.02` (parked), M5)

Long form: `/data/jack-research/research_notes/smell/`, `/data/jack-research/smell_recheck_1222/` (parts A–C, 11-17 text verbatim). [V] = read in primary.

**Already known**
- **OdorSpaces** (2611.05738 [V]): PPO, depth eye + 5-point × 4-height nose + recurrence, 30M-step ramp 1.5→9 m, 1 seed. SPL 65.3 propane / 24.7 fire vs script 36.1 / 0; centre point only 12.9; one height fire 0; no ramp 53.6; no distance pay 51.6/0. Smell alone 14.6, + vision 19.1, + pose 24.7 (fire); **no vision-only row, no no-smell control, no code.**
- **SoundSpaces**, the nearest "two raw numbers beside an eye" (1912.11474, App. Table 4 [V, PDF]): PPO+GRU-512, 30M/60M steps, nothing pretrained. Audio as only RMS left/right, SPL blind/RGB/depth: Replica .276/.177/.291, MP3D **.173/.003/.014**: with the raw pair, adding an eye made it *worse*; own audio CNN .673/.626/.756, .438/.479/.552. One run a cell.
- **EVAAA** (NeurIPS 2025 D&B [V]): DreamerV3-S, ~100k steps a level; no-smell agent learns and generalises (smell "least useful"). Nose has no direction; bars only, seeds unstated.
- **Memory:** every intermittent-plume learner had memory and a wind reference (Singh 2109.12434 RNN-64 5M; Rando 2404.17495: 1 sniff 79 %, 20 sniffs 95 %). 2605.18881 [V abs.]: recurrent SAC, wake flow, memory < 6 samples ≈ 0 % vs 84.7 % at ~10, shaped. Alonso 2310.10531 [V]: memoryless "performs poorly" when sensor gap is small vs noise.
- **2025–26 small budgets, all shaped or windy:** Grow-Prune-Freeze (2605.25170 [V], code): 2 antennae log-binned + wind, MLP 22→64→6, 95.5 % by ~1,000 episodes (≤ 1.2M steps), whiff + distance pay. 2605.15938 [V]: tabular, near-sparse reward, 3×10⁶ episodes to ~90 %. FlyGym RL [V code]: SAC [32,32], 500k, 1-number turn, distance pay.
- **Encoding:** Andrychowicz 2006.05990 [V], 250k PPO agents: obs normalisation "crucial" on 4 of 5 tasks. DreamerV3's symlog ≈ identity near 0 (2301.04104 [V]): it keeps our 0.004 cue at 0.004. Joint multimodal nets "learn only a subset of modalities" (Huang 2203.12221 [V], not RL); Sensor Dropout (1705.10422 [V], DDPG from scratch) makes a policy use every sensor (score table not read).
- **Biology:** two nostrils "essential" for rats, 1–2 sniffs (Rajan 2006 [V abs.]); moles need them within 4–5 cm (Catania 2013); one larval neuron suffices, two raise SNR (Louis 2008 [V]); flies detect a 5 % L–R gap (Gaudry 2013 [V]); mice at distance compare sniff to sniff (Findley 2021 [V]); humans track a 10 m trail, worse with one nostril (Porter 2007, numbers press only). Smell use rises as sight falls (Melin 2019); memorised routes replace it (Gire 2016) [unverified].
- **Not found anywhere:** a body learning a static two-point gradient from meals only; RL one-vs-two noses; an occluded/visible smell ablation; a placebo/shuffled control.

**Ours (unchanged since 11-17; no stage-2 world smells):** 2 pts 0.16 m (`odour.py:99`), field exp(−d/2 m) (`odour.py:103`), raw [L, R, d mean/dt] (`odour.py:453-455`); L–R ≤ 8 %, cue 0.004–0.011 on inputs 0.05–0.14, noise 1e-3 (`odour.py:131`); memoryless SAC/DQN, 13k/52k decisions, meals only (`smell_sense.py`): KILLED vs shuffled. Scripted follower hits the perfect-map ceiling (`505f7ae8`); SM.02 pilot 1 NON-LEARNING, parked (CHAMPIONS l.116).

**Candidates** (for `SM.02`; none seats anything)
- **A. Re-encoded nose + memory** (Alonso, FlyGym, biology, part B): c = (L−R)/(L+R) scaled to unit sd, ln(mean C) (linear in distance), d ln C/dt, own small encoder. Published ≥ 500k with distance pay; meals-only unknown, first sign predicted ≥ 500k.
- **B. A + Sensor Dropout / smell-only episodes** (1705.10422; against SoundSpaces' collapse): forces use of the weak channel; RL evidence: one paper.
- **C. Wide multi-point nose** (OdorSpaces): a 1 m nose is not a human head (END-FIT row 1). Out.
- Not candidates: raw 12 numbers into a memoryless learner (3 kills here); casting without memory.

**Ours beside theirs**

| setting | published | ours (file:line) | cost |
|---|---|---|---|
| nose | 2 (SoundSpaces, FlyGym, GPF) to 20 pts | 2 pts, 0.16 m (`odour.py:99`) | fine with encoding |
| encoding | log / contrast / own CNN / obs-norm | raw beside 256 eye floats (`odour.py:455`) | SoundSpaces: raw pair + eye → .003 |
| memory | RNN / ≥ 6–20 samples | one d/dt; reactive learner | weak arm in 4 papers |
| reward | distance pay (all deep successes) | meals only | no precedent |
| wind | given (plumes) | none; O2 gusts (`odour.py:123`) | O2: no precedent |
| steps | 500k–30M | 13k, 52k | 10–2,300× short |

**Known-answer check:** Grow-Prune-Freeze (github `KordelFranceTech/Grow-Prune-Freeze-Neural-Networks`, 2026-06): ~95 % success by ~1,000 episodes, MLP, CPU-sized (wall-clock unpublished; est. hours, one free CPU kernel); checks a pipeline (wind, shaping), not our nose. Ours (box minutes): the scripted follower on encoding A must still hit the perfect-map ceiling.

**What the record does NOT answer** (stage 3, on the chosen brain; ~1 Kaggle CPU kernel an arm, 5 seeds, shuffled-nose + placebo controls)
- Encoding A vs raw, same nose, ≥ 500k, meals only: A out-eats shuffled on ≥ 3 of 5, raw on ≤ 1.
- Raw pair beside the eye vs smell alone: the eye predicted to suppress raw, not A (SoundSpaces).
- SM.02's split: predicted gain when occluded, ~0 in sight, but with a null-for-both risk at 1M — read the occluded arm first and give "no gain in sight" an equivalence margin; randomise layouts (Gire).
- As 11-17: span matters less with memory; O2 puffs unlearnable without wind.

**Not verified:** OdorSpaces' nets/settings; 2605.18881 details (summariser); EVAAA numbers (bars); Porter (press); Sensor Dropout and no-symlog ablation sizes; Sinha & Singh NeurIPS-W 2025 (legged vs flying, abstract); Wang & Pang 2023 LSTM-TD3 (PDF 404). Not searched: bioRxiv, non-arXiv journals (arXiv API rate-limited).

## 15. The home-made brains on the two textbook rows: what each kind of learner is on record to need (2026-11-17; serves J3 (4), M3)

Long form: `/data/jack-research/research_notes/inhouse_rows/` (three parts, `mc_noise.py`).

**Question.** J3 (4): each in-house arm on Pendulum-v1 (a 100-episode window ≥ −314.7 inside 60,000 steps, 3× SAC's) and sparse MountainCarContinuous-v0 (> 90 inside 150,000). Three failed both; four wait. Is a miss "broken" or "this class is that slow"?

**What ours are (probed 11-17).** ONE policy learner under seven names: advantage-weighted regression (AWR) on GAE targets (`cores.py:540`), 256-row ring, batch 16, 0.25 updates per decision, γ 0.95 (`survival.py:63`), i.i.d. Gaussian noise std 0.5 → 0.1 (`inhouse_rows.py:194`). They differ only in an auxiliary loss; none plans. Measured:
- **`wm-efe` IS `dreamer-xs` on these rows.** Same seed: 115 shared tensors identical, only actor/critic initial values differ; the 5 heads get no gradient and nothing calls `uncertainty` (`cores.py:408`).
- `dreamer-xs`, `wm-efe`, `wm-latent` step the GRU once from zero state and zero action (`cores.py:362`; recurrent and action weights get gradient 0.0, as `ef335cf` found): an autoencoder, no model of what comes next. `wm-latent`'s target is its own detached latent (`cores.py:395`), no EMA copy. Only `wm-dyn` predicts the next step.
- Weights: `ppo-needs` 122K, `wm-latent` 857K, `dreamer-xs` 1.53M: `wm-latent`'s ~3× faster row 1 is confounded with a 7× larger network.

**Already known**
- **Tuned on-policy learners miss row 1's rule too.** RL-Zoo's PPO on Pendulum-v1 (gSDE, γ 0.9, budget 100k): 20k-step training windows −1185, −754, **−321**, −214, −220; first rolling-100 ≥ −314.7 at ~60,700 steps (`wm-latent`'s best windows −321…−397 sit there: PPO-class speed). TRPO: 80,600. A2C (budget 1M): 370,800. SAC/TQC: inside 20k. One seed each, public logs (`DLR-RM/rl-trained-agents`; PPO re-derived here). The Zoo budgets on-policy 5–50× off-policy; ours 3×.
- AWR is published as slow online: "not yet as sample efficient as SAC and TD3" (Peng 2019, arXiv:1910.00177; 50k buffer, batch 256, β 0.05; 5k already unstable; no Pendulum result); "an order of magnitude slower" (AWAC, arXiv:2006.09359). Ours: 256 rows, batch 16, β 1.0.
- **White noise cannot find the flag.** Measured here (200 episodes each): i.i.d. Gaussian std 0.1 / 0.3 / 0.5 → **0 / 0 / 0** reaches; std 1.0 → 5. The same std 0.5 held 8 / 32 steps → 79 / 170; OU σ 0.5 → 176.
- Published, same shape: PPO with white noise scores 0.0 on this task after 2,048,000 steps (20 seeds); colored noise β ≥ 0.5 ~93.9 (Hollenstein 2024, arXiv:2312.11091, Table A14.1). Under DDPG/TD3/SAC Gaussian σ 0.6 fails, OU σ 0.5 solves (arXiv:2206.03787).
- γ 0.95 is a second blocker (inf): the best run takes ~106 steps; 100 × 0.95^100 = 0.59 vs ~2 of action cost, so doing nothing is optimal (36.6 at γ 0.99).
- Disagreement solves sparse Mountain Car in the first episode only when it PLANS the actions (Tschantz 2020, arXiv:2002.12636; MAX, arXiv:1810.12162). No result found where a model or ensemble loss that chooses no actions reaches a sparse reward; dropping an active-inference agent's epistemic term made "little to no difference" on CartPole (Millidge 2020).
- A next-state loss does help model-free learners on state inputs: TD7 +276.7% over TD3 at 300k (MuJoCo, arXiv:2306.02451); decoder vs EMA-latent target differ 2–5%, an un-stopped target loses 23–25%; OFENet lifts SAC (Humanoid 6093 → 9561), barely PPO. All NEXT-step; ours (bar `wm-dyn`) is same-step.
- Memory buys nothing on a fully observed task: DRQN worse on 6 of 9 such Atari games (Hausknecht 2015); a shared recurrent encoder hinders (Ni 2022).

**Candidates** (repairs; rule unchanged, ruling 24)
1. **Held noise at action choice** (hold 32 steps, or OU θ 0.15 σ 0.5), with γ ≥ 0.99. Proven: PPO 0 → ~94 here at 2M steps.
2. **A class-fair reading of row 1.** PPO-class needs ~60–100k steps, A2C-class ≥ 370k. A rising curve that misses at 60k is "on-policy speed", not "broken".
3. **A next-step latent loss, stopped target** (`wm-dyn`): proven on MuJoCo state with a 1M replay, not on 256 rows.

**Ours beside theirs**

| Setting | Published | Ours | Cost |
|---|---|---|---|
| Row 1 budget | PPO 100k, A2C 1M, SAC 20k | 60k for all (`inhouse_rows.py:114`) | tuned PPO misses by 6 points |
| Exploration | gSDE / OU / colored | i.i.d. Gaussian 0.5 → 0.1 | 0 flag reaches, any arm |
| γ on row 3 | 0.9999 (Zoo), 0.99 (PPO, colored) | 0.95 | do-nothing is optimal |
| Model loss | next step, 16 × 64 sequences | same step, single rows | an autoencoder |
| Epistemic term | plans the actions | untrained, uncalled | none: `wm-efe` = `dreamer-xs` |

**Predictions for the four waiting arms.** Row 3: 0 flag reaches, 0/5, every arm. Row 1: `dreamer-xs` and `wm-efe` best windows −320…−420, 0–1 of 5 seeds, indistinguishable; `wm-dyn`, `wm-latent+ring` no better than `wm-latent`.

**Known-answer check.** `mc_noise.py`: an exploration option reproduces white 0/200, held-32 ~170/200 before use. Row 1's PPO-class reference: Zoo PPO, 100k steps, windows 3 and 4 ≈ −321, −214.

**What the record does NOT answer**
- Is `wm-latent`'s 3× its loss or its size? `wm-latent` at loss weight 0 (5 seeds, ~1.7 CPU-h); predicted: most of the gain stays.
- AWR on 256 rows with held noise and γ 0.99 on row 3 (5 seeds, ~2 CPU-h); predicted: flag found at once, row still missed (256 rows forget the reach).
- Next-step vs same-step loss on 256 rows: `wm-dyn` vs `wm-latent` reads it first.

**Not verified.** R2D2's burn-in figures; Eberhard 2023's pink-noise table; VIME's and AWAC's figures; OFENet's step budgets; TD7's per-task digits; the TRPO and A2C steps (one seed, a sub-agent's arithmetic). Not found: AWR or Dreamer on state Pendulum; Dreamer on Mountain Car; a discount or replay-size ablation on Pendulum; an RSSM trained on single rows.

## 16. The walking layer on free CPUs: what the 2018 recipe really showed, and the cheapest walk to reproduce first (2026-11-18; serves order J10, M4; plan part "Body and movement")

Long form: `/data/jack-research/research_notes/walking_layer/` (`part_a_yu2018.md` = paper source and code at `b50478f8`; `part_b_cpu_walks.md`; `part_c_transfer.md`).

**Question.** J10 (2) reproduces Yu, Turk & Liu 2018 ([1801.08093](https://arxiv.org/abs/1801.08093)) over chained kernels, then (3) moves the recipe to our Humanoid-v5 body. What did the paper show, is there a cheaper published walk for ONE free CPU kernel, and what happens on a new body?

**Already known**
- Yu 2018 confirmed verbatim: 29 DoF, 76.6 kg, 1.5 m/s; PPO1, 3×64, mirror weight 4; 20k samples an iteration, 500–1,500 iterations, 8 threads, 4–15 h. Humanoid walk, read off its one curve: helper + mirror ends at ~780 iterations (~15.6M samples, return ~1,250); helper alone ~910; mirror alone and plain PPO plateau at ~500 ("fall slowly or stand still").
- **It gives no seed count, no success rate and no definition of "walks".** One curve per method; Table 2 covers "successfully trained policies" only. "Half the data" is the simple biped.
- **The released curriculum is looser than the paper**: a stage that hits its 5M cap **advances anyway, unflagged** (`pposgd_mirror.py:211`, `training_utils.py:81-85`) — all 22 stages can "complete" having learned nothing. `(2000, 2000)` are spring GAINS on sideways position and forward speed, not newtons. The helper is OFF by default (`assist_timeout` 0.0; the script sets 100). An unpublished rule restores the weights when return drops > 500. Energy is 0.3·Σ|a|; lateral damping 0.002·kp (paper: 0.1·kp).
- **Nobody has published a reproduction, or the recipe on any MuJoCo body**: 7 forks with no commits, 5 issues, all install or crash (one a DART solver crash on the humanoid).
- Mirror loss buys symmetry, not speed: "no consistent and predictable impact" on learning (Abdolhosseini 2019, 4 bodies); "detrimental" on a humanoid without the curriculum; "slower convergence" than mirrored data (Mittal 2024).
- **On Gymnasium Humanoid a return near 5,000 is STANDING**: 5 a step × 1,000 steps (`humanoid_v5.py:196-216`); speed ≈ (R − 5,000 + control cost ≤ 272)/1,250 m/s. ARS says so verbatim and sets its bar at 6,000. §4's "SAC ~5,200–5,500 at 1M" is 0.16–0.62 m/s: it does not prove a walk.
- Humanoid-v4 at 1M, 10 seeds (SimBaV2's table): PPO 477; SAC 4,825 [3,784–5,866]; TD3 5,165 [5,020–5,310]; TQC 6,029; CrossQ 10,480 (~4.4 m/s). At 2M on v3 (SB3 Zoo, ONE model, 150 episodes): SAC 6,232 ± 280, TD3 5,567, TQC 7,239 ± 1,647, A2C 388. Humanoid-v5: no comparable published number.
- Withdrawn aids elsewhere: 200 N pull −20 N per success (HoST 2025, standing up; without it fails); torque limits ×0.95 per stage (Tao 2022; weak from the start "fails"). A strong effort cost from the start "causes a performance collapse" (Schumacher 2023).
- A learning low level under a learning high level: DeepLoco froze it (joint training "impairs" the high level; a swapped low level dropped return to 0.06–0.19); HIRO found a frozen one "detrimental" on hard tasks, and its fix is for replay learners only.

**Candidates** (for J10's known-answer walk)
1. **SAC, the Zoo's Humanoid entry, Humanoid-v4, 2M steps** (256×256, one update a step; SBX SAC is brain B's own library). Strength: runs today in `jack-std`; a 10-seed band at 1M. Weakness: the 2M figure is one model; the gait is unshaped. Expect ≥ 6,000 and ≥ 12 m forward per 1,000 steps on most seeds. **Measured here: 0.046 CPU-s a step, so 2M ≈ 26 CPU-h — one seed per 12 h kernel only if it uses ≥ 2.2 cores.**
2. **Yu 2018 as released** (J10 (2) today): the only no-mocap, CPU-sized, natural-gait recipe. Weakness: unreproduced, 2018 stack, ≥ 3 chained kernels a seed, silent cap. Expect ~780 iterations if it trains.
3. **ARS, linear policy** (Mania 2018): CPU-native, 100-seed timing, bar 6,000; median 12–17 CPU-h, heavy tail; on Humanoid-v1.
- Ruled out on CPU: CrossQ (measured here 0.31 CPU-s a step → 85 CPU-h per 1M), REDQ/DroQ (20 updates a step), PPO at ≤ 1M (floor).

**Ours beside theirs**

| Setting | Published | Ours | Cost |
|---|---|---|---|
| Body | Yu: 29 DoF, 23 actions, 76.6 kg, DART | Humanoid-v5, 17 actions, MuJoCo (`drives.py:170`) | untested transfer; helper gains unscaled |
| Control rate | Yu 33 Hz; Gym 67 Hz | 67 Hz under a 5 Hz brain | §4: needs the layer |
| Reward | Yu: speed 3, alive 6, energy 0.3, posture | Gym default pays 5 a step to stand | must be replaced for (3) |
| Success test | none published | `yu2018_walk.py`: 9/10 full rollouts ≥ 0.75 m/s | ours is stricter; keep |
| "Curriculum done" | cap advances silently | `yu2018_walk.py` verdict DID-NOT-FINISH reads stage reached | **must also log which stages exited by cap** |
| Zoo SAC env | v3/v4 | floor measured on v5 (`humanoid_floor.py`) | run the row on v4, then v5 |

**Known-answer check.** SAC row: Humanoid-v4, Zoo settings, return at 1M inside [3,784, 5,866] and at 2M ≥ 5,950 (6,232 − 280) WITH ≥ 12 m forward; control = learning starts after the last step, must stay < 500. ~26 CPU-h a seed. Yu row: as registered, plus a per-stage log of exit reason.

**What the record does NOT answer**
- Does Yu's recipe train at all outside its authors' hands? (J10 (2); ≥ 3 kernels a seed; prediction: build risk > learning risk.)
- Helper + mirror on the Gym Humanoid body, with Yu's reward: no published run. One kernel a seed with SAC or PPO; prediction: helper needed for a low-energy gait, mirror changes symmetry only.
- Does Humanoid-v5 score like v4 (contact cost restored)? The SAC row on both, 2 kernels.
- A torque-level walker that keeps learning under a learned 5 Hz brain: not published.

**Not verified.** The curve figures (iterations read by eye); the Zoo table (read through a summariser); Heess 2017's and the PPO paper's humanoid step counts; the original SAC paper's Humanoid curves; Kaggle-kernel speed (box figure only, loaded 2-core ARM); ports searched once.

## 17. Teaching him to use what he is given: lives begun in hard moments, a hand rule that steers for a while, a direction handed to him (re-checked 2026-12-27 vs 2017–26 work and our `hand_over`, J68; written 11-18; serves M3, forge round 5 (H1, H2), J68's question; plan part "Learning to eat"; extends §21)

Long form: `/data/jack-research/sec17r_1227/` (`section_long.md`, `A`–`C/notes.md`, `ours/`); the 11-18 text, all its cloning findings: `/data/jack-research/sec17_as_of_2026-11-18.md`. *plot* = read off a figure, (inf) our reasoning.

**Question.** Dry and stuck, he feeds himself in 3 of 24 lives; a hand rule on his own food bins, 18. Told where food is he eats 1.18 ×, short of the size asked. What teaches a learner to use what it has?

**Already known**
- **Restarts from own stored states, judged on ordinary starts.** Robot arms, PPO ([2611.37967](https://arxiv.org/abs/2611.37967)): .36 → .99 on one task, ≈ level on two; **share none / .1 / .3 / .5 of starts: .70 / .69 / .70 / .55 (p .044, harm).** Card game, PPO 50M, half the starts where it had lost ([2611.12088](https://arxiv.org/abs/2611.12088)): wins 7.0 → 10.6 % for one character, 5.6 → 5.6 for the other; **only the last fight drilled: 138 → 102 wins (p .013).** Only SAC test ([thesis](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/michelle_saia_master_thesis.pdf), 5 seeds, *plot*): ant maze .14 → .19–.86 at 4M; Fetch at 600k all worse.
- **A scripted teacher acts, its steps enter the replay, it leaves.** SAC, 1M, 50–100 seeds ([2605.09109](https://arxiv.org/abs/2605.09109)): aircraft −6,099 → 9,651 (teacher 4,766), cheetah 667 → 774 (291), tank 243 → 237; a mistuned teacher left cheetah far below SAC alone (*plot*). Dose on MountainCar: 3,000 steps solved it, 1,000 left nothing ([2603.17468](https://arxiv.org/abs/2603.17468), SAC 200k, *plot*). Failure: 48 % teacher steps, still 0 until ≈ 4.5M on a hard hook task ([1812.06298](https://arxiv.org/abs/1812.06298), DDPG, *plot*).
- **A learner not charged for being rescued learns to need it:** success .00 against .85 ([2110.06831](https://arxiv.org/abs/2110.06831), 200k).
- An imitation pull must fade: kept 41, gone by 10 % of training 59–61, scratch 52 ([1803.03835](https://arxiv.org/abs/1803.03835), 10¹⁰ frames).
- **A direction handed over is often not learned from sparse pay.** SAC, 24 rays + goal distance and angle, ≤ 200k: 100 / 0 / 0 / 25 % on four maps, hand rule 62–100 ([2408.05744](https://arxiv.org/abs/2408.05744)). TD3, rays + goal: 13 % at 100k, 58 % at 500k ([2210.04839](https://arxiv.org/abs/2210.04839)).
- From 11-18, standing: copying a teacher drifts, and fails where it knows what the student cannot see (.88 → ≤ .11, [2007.12173](https://arxiv.org/abs/2007.12173)); labels on the student's OWN states 16–20 → 64 % ([1912.12294](https://arxiv.org/abs/1912.12294)).

**Ours, a sum off files (`ours/share.txt`; decides nothing)**
- ≈ 82 births in 500k. Born at energy .4, nine grown nets ate in 54 of 63 lives, median 36 decisions. So **H1 at 20 % of births buys ≈ 14 hungry meals, 0.9 % of his life; at every birth ≈ 70 and 4 %**, mostly easy ones.
- Left alone, a dry life runs ≈ 665 more decisions and 1 in 8 eats. H2 at 20 % of decisions from there ≈ 150 starts, ≈ 19 meals: **stuck starts alone mostly repeat failure.**

**Candidates**
1. **H2 from starts of mixed outcome:** stored some time before the end, from many places, weighted .1 + 4q(1 − q), q = share lost (2611.12088). No teacher. Record: helps about half the time.
2. **H2 + the hand rule for the first ≈ 50 decisions, fading to none.** ≈ 3 in 4 fed. Only in practice starts, which he cannot bring about, so he cannot learn to seek rescue (inf). Store the pushes really made. **It steers his body ("never his puppeteers"): an instrument unless the Director rules otherwise.**
3. **H1:** at EVERY birth or not at all.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| share | .1–.3 of STARTS | 10–20 % of DECISIONS (`FORGE_POOL.md:65`) | DIFFERS: 20 % ≈ 70 % of starts; which unit matters is unknown |
| what is restored | whole state | foods re-laid each birth (`jack_env.py:172`), no state copy (`memory_floor.py:40`) | store foods, pose, needs |
| hungry birth | – | `random_needs` lowers health too (`jack_env.py:990`) | needs an energy-only option |
| redraws | none | every 50k, replay kept | untested |
| arrow | cos, sin, distance | same (`told_place.py:5`), normalised | size of the numbers is not the cause (inf) |

**Known-answer check.** MountainCarContinuous, B's SAC, 200k: alone ≈ −3, one 3,000-step takeover ≈ 94, 1,000 nothing (*plot*). Proves takeover code; ≈ 1–2 CPU-h a run (est.). Restarts: no cheap row found.

**What the record does NOT answer**
- **First, §21's E1** (critic or actor), ≈ 15 box-min.
- **Which starts are mid-range?** Before H2 is frozen, play saved brains on from stored states at energy .5 / .4 / .3 / .2; no training. Predict 15–25 % fed once jammed under .3; use the band near half.
- **H2 against starts in fed moments;** with candidate 2, also a random-push twin. ≈ 49 kernel-h an arm. Predict starvations .7–.9 ×, which 20 seeds would mostly miss; with the rule .5–.7 ×. Judge ordinary births only, rule gone.
- **Does he read the arrow?** L7-R's saved brains, the arrow alone turned 16 ways on stored looks: do push and critic follow? Minutes. Neither → too few arrow-led meals (my guess, 60 %); critic only → the actor.

**Not verified:** *plot* values; seeds in 2408.05744, 2603.17468; 2605.09109's text and plots partly disagree. **Not found:** hungry or near-death starts, with against without, in any survival agent; restarts or teacher steps under redraws; a rule steering only in a learner's own stuck moments; SAC with rays, goal on against off, ≤ 1M.

## 18. The other senses, all together: touch, balance, pain, temperature, body-state, and many senses in one small brain (re-checked 2026-12-29 vs 2022–26 work and four looks at our own brains; written 11-19; serves PLAN part "Other senses, all together" (step 1), M5, stage 3)

Long form: `/data/jack-research/sec18r_1229/` (`section_long.md`, `{A,B,C}/report.md`, looks in `ours/`); the 11-19 text: `/data/jack-research/sec18_as_of_2026-11-19.md`. *plot* = read off a figure; (inf) = our reasoning. Taste: §32. Smell: §14.

**Question.** How do many senses live in one from-scratch brain, which are worth adding, and how is a sense shown to be used?

**Already known**
- **Five senses in one from-scratch brain has been done** (CORRECTS 11-19's "never more than 3"): [EVAAA](https://www.proceedings.com/content/085/085713-2094open.pdf), DreamerV3-S, ≈ 100k steps a level. Success on ten unseen tests, our means of its cells: all .20 · needs hidden .06 · eye .11 · heat .21 · collision .24 · smell .26. No error bars, seeds not found. Heat matters on its warmth test (.32 → .09).
- **SAC on plain numbers, 3 senses** ([2204.00117](https://arxiv.org/abs/2204.00117), 10 seeds, 50k training steps): eye 77 %, eye + own joints 89, + touch 92; touch alone 12.
- **Useless inputs cost SAC-256 little if small in scale** ([2506.00563](https://arxiv.org/abs/2506.00563), 20 tasks, 12 seeds, ≈ 2M; our means): 2 / 32 / 128 noise numbers 701 / 653 / 568; 32 of them at std .2 → 8: 683 → 502. The fix, running normalisation, we have (2410.09754).
- Attention over small vector senses: ≤ 1 of 5 seeds learned Walker (Skand 2024). Whole-sense dropout: robustness, not score (1705.10422).
- **Stuck at walls, eye given:** vacuum robot, SAC + lidar, no touch: escapes .400; + a mask of blocked moves from the lidar .469; + planner's moves in the replay .564; both .758 ([2503.03208](https://arxiv.org/abs/2503.03208)). **Feeling pays when the obstacle is UNSEEN and training had unseen ones:** 84.0 against 33.3 %; all visible, a tie ([2310.03581](https://arxiv.org/abs/2310.03581)).
- **Balance:** walkers get gravity 3 + gyro 3 at the pelvis; without them survival 96.1 → 90.4 % ([2608.29487](https://arxiv.org/abs/2608.29487)). "Boolean ≈ force" is not settled (2409.07409).
- **Several needs:** separate networks help mostly by exploring more, and 4 → 8 needs hurts one network ([PNAS 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10334746/)). Yoshida ([IJCNN 2023 suppl.](https://github.com/ugo-nama-kun/hrl_bs_ijcnn2023), *plot*): split values add nothing; a policy GATED by the needs lives ≈ 9,700 of 10,000 steps, a plain one ≈ 1,200 (1-D, 4 needs).
- **Under drive-difference pay, needs that grow fast make a learner farm one need:** 0 / 9 / 18 of 20 seeds at 1/160, 1/40, 1/30 a step ([2611.01183](https://arxiv.org/abs/2611.01183)). Ours pays meals (274): a warning for stage 3.
- **Warmth as a PLACE was learned only with a spatial sense** (EVAAA's 9 numbers, .52 → .94).
- **Pain:** a damage penalty taught safety (> 80 against ≈ 0 %, one task, [2606.31993](https://arxiv.org/abs/2606.31993)); as a bare input, weak evidence.
- **False hunger is a published test** ([2612.37772](https://arxiv.org/abs/2612.37772), PPO + LSTM, 1.3e8 steps, 5 seeds): shown false thirst, 52–85 % were at their water soon after, 9–17 % unpatched.

**Ours, four looks 12-29 (four grown B+K1 brains, bins16 eye, births at energy .4; they decide nothing)**
- **What moves his push?** One sense dealt from another of his lives: eye turns it 37–75°, own motion 11–18°, touch 5–9°, ear 2–8°, **needs 1–6°**. False hunger (energy .27 for .40, all else true; three brains, the fourth had no range): 3–6°; the critic's value drops in 2 of 3. Near-full against starving: untested.
- **He is still (< .05 m/s) on 46 % of 3,231 looks (24 births; stuck lives last longer, so they weigh more), and on 95 % of those something blocks him sideways.** Mostly a wall (84 % of blocked looks), which his eye shows on that side every time; stairs 15 %, in 3 births, shown near on 12 %.
- **His touch does not say "wall".** Four flags, no side; floor and wall count alike (3.0 flags up when still, 2.0 moving). A reader on held-out births: "am I blocked" .83 AUC from eye + motion, .86 with touch; the side missed by 54° and 49° (luck 90).

**Candidates**
1. **One vector, normalised per number, as now** for B. A: one key a sense (EVAAA's code).
2. **A bump ring:** 8 sectors in his own heading, floor left out. Record: little for walls he sees, more for low stairs.
3. **"Which ways are blocked", computed from his rays.** Best-backed for walls. As a sense, allowed (inf); as a rule on his push, barred (284).
4. **Needs that gate the push,** once two needs matter (proven in tiny worlds).
5. New senses: gravity 3 + gyro 3; warmth = 1 body number + 8–9 around him; pain = predicted or paid, not only shown.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| senses | 5 (EVAAA), one key each | 5, one flat vector (`jack_env.py:474,1166`) | A cannot weigh or hide one |
| touch | per side or region | 4 × [force, flag], floor included (`w0.py:101,287`) | no side, no wall |
| balance | gravity 3 + gyro 3 | upright cosine, height (`w0.py:303`) | no tilt side, no turning |
| last push | an input (2608.29487) | not given | "I push and do not move" is hidden |

**Known-answer check.** Needs: Yoshida's Field world, 3 needs ([env](https://github.com/ugo-nama-kun/tiny_homeostasis), `ppo_mp.py --attention-policy`): life ≈ 2,600 → 10,000 steps by ≈ .2M (*plot*). 17,000 env steps/s on one core here; training untimed.

**What the record does NOT answer**
- **Would feeling the wall free him? First without a learner:** the hand rule on the 24 dry lives and 8 fresh worlds, (a) as it is, (b) sliding along a wall found from rays + speed, (c) sliding by a bump ring, (d) by a ring with its sides shuffled. < 30 box minutes (guess). Predict b ≈ c > a in rooms without stairs. Only c above b buys the sense; b above a says his senses are enough and his pushes are the fault.
- **Which senses feed him? Half answered 2027-01-02** (`prereg/senses_hidden.md`, ten B + K1 brains, 70 hungry births): eye false, 22 fed against 49 (p .002); ear, touch, motion, needs false, 47–51, not shown. Still open, training without one: a sense counts as useful only if ALSO a brain trained without it eats less: the two tests disagree on record (2204.00117: hiding touch at test cost nearly nothing, training without it did). Page drafted 2027-01-02, not flown: `prereg/few_senses.md`.

**Not verified:** *plot* values; EVAAA's seeds; Yoshida 2024's text (abstract only); seeds of 2503.03208. **Not found:** a second need added to one already met; a bump sense with against without in a wheeled learner; learned shade-seeking.

## 19. Why his push is weakly tied to food: temperature, a learner with no actor, and a critic that is flat over headings; what foragers scored (re-checked 2026-12-28; written 11-19 as "a learner that ends below its untrained twin"; serves J71, the forge's next page, P6's read, M3; extends §21, §22)

Long form: `/data/jack-research/sec19r_1228/` (`section_long.md`, `A`–`D`, `ours/`); the 11-19 text: `/data/jack-research/sec19_as_of_2026-11-19.md`. *plot* = read off a figure, (inf) our reasoning.

**Question.** What fits a SAC forager that eats when fed and jams when starving: a wrong temperature, a stuck actor, or a critic that hardly tells one push from another? How good do published foragers get?

**Ours, off files today** (only the 17 fed lives J71 (1) already scored, no dry look; decides nothing)

| brain | Q's spread over moments (P95−P5) | best − worst of 16 headings, median | his two critics' best headings within 45° (luck .31) | learned α |
|---|---|---|---|---|
| 1464 | 21 | .45 | .32 | .025 |
| 1465 | 69 | 2.84 | .48 | .030 |
| 1466 | 54 | 1.14 | .34 | .028 |
| 1468 | 66 | 2.34 | .57 | .020 |

The heading is worth 2–4 % of Q's spread; in two brains the twin critics agree on it no better than luck. A small gap is partly TRUE: one wrong push of 0.2 s at γ .995 costs about 1 % of Q (inf). So a small error drowns the direction.

**Already known**
- **The flat critic is on record.** Q = V + δt·A: with short decisions, critic error scrambles the ranking of actions; DDPG degrades ([Tallec 2019](https://arxiv.org/abs/1901.09732)). Steps 10 × finer: SAC Ant ~2800 → ~500 ([plot](https://arxiv.org/abs/2104.04004)).
- **Holding a push helps small tasks, hurts agile bodies.** [TAAC](https://arxiv.org/abs/2104.06521) (SAC base, 3 seeds, normalised), small tasks at 100k / locomotion: SAC .64 / .89, fixed repeat of 3 .84 / .70, **learned act-or-repeat .99 / .90** (driving .88 → .97). Part of it may be better exploring (Mountain Car). [SDAR](https://arxiv.org/abs/2502.06919), ≥ 10 seeds, area under curve: SAC .76, fixed repeat .83, TAAC .90, SDAR 1.0.
- **Weaker cures.** n-step SAC ([2512.13165](https://arxiv.org/abs/2512.13165)): Walker2d 4442 → 5606, Ant 3941 → 3265. V + A split: no higher peak ([2611.05666](https://arxiv.org/abs/2611.05666)). Plain chunked critics from scratch fail ([2603.01891](https://arxiv.org/abs/2603.01891): ~20 % against 62 % unchunked).
- **Temperature: the record does not part learned from fixed.** Entropy target sweep, Ant (8 actions as ours): flat from −30 to 0 ([1812.11103](https://arxiv.org/abs/1812.11103)): −8 needs no tuning.
- **Two cures for wall jams** ([2512.06252](https://arxiv.org/abs/2512.06252), 1M, 10 runs, plot). Corridor Ant: plain .9, critic LayerNorm 5.05, a higher α while pay stalls 4.5, net resets every 20k .6. LayerNorm WITH resets, our recipe: untested.
- **SAC mostly escapes the stuck actor.** Blocked-action tasks: a critic-only learner beats TD3 4358 / 2277, but SAC equals it on two and beats it on one ([2510.18828](https://arxiv.org/abs/2510.18828), SAC plot).
- **Critic-only learners match SAC on state**, sooner on sparse Cartpole: ~720 / ~0 at 100k, level by 500k ([CQN](https://arxiv.org/abs/2407.07787), plot).
- **Foragers against a hand rule.** They match it where food is dense or wholly seen: Animal-AI, DreamerV3 ~21.5 = the rule at 1M, PPO below it ([2312.11414](https://arxiv.org/abs/2312.11414), plot). Not where it is sparse: best learner .027 against .13 at 10M; with a narrow view DQN falls BELOW random ([2605.01131](https://arxiv.org/abs/2605.01131), plot).
- **SAC, DQN, PPO on one foraging task** ([AgarCL](https://arxiv.org/abs/2505.18347), 10 seeds, ~5M decisions, pixels): no hunger 790 / 1189 / 391; once the body wastes **16 / 214 / 650**. SAC and DQN "frequently became stuck in corners". With rays and instant regrowth SAC wins, 46.4 / 36.6 ([ML-Agents](https://arxiv.org/abs/1809.02627)).

**Corrections to our pages**
- 11-19 said entropy in the target PAYS him for being alive (Yu 2022). True of a blunt policy; ours is sharp, so the sign has turned: α·H is −.05 … −.33 a decision on his own looks, against ≈ +.25–.3 from meals. **Entropy now taxes living** (inf). K4 (SACLite) removes it; judge K4 by starvations.
- `forge_r4.md`'s entropy boost of 0.02 acts on Q divided by its spread, with entropy per action. In our units it is ≈ .05–.17 (inf): P6's fixed 0.1 is about that boost, always on; the boost itself (EB) stays unbuilt here.

**Candidates**
1. **He may keep his last push (act-or-repeat).** A second choice each decision, learned: keep, or push anew (TAAC). Nothing steers him. Widens the gap up to k-fold (inf). Needs code.
2. **Fixed hold, 2–4 decisions.** A wrapper; target uses γᵏ. Cheapest. Hazard: overshoots food.
3. **A critic-only heading chooser** (9–17 headings, 3-step, ε → .01, no softmax). Leans wholly on the flat critic: not first.
- Not supported: retuning the entropy target, dueling alone, naive chunks.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| choice | held or act-or-repeat | a new one every 0.2 s (only its noise is held, 32) | DIFFERS: small gap |
| γ | .99 | .995 (`pilot_b.py:148`) | DIFFERS: gap smaller still |
| α at a reset | redrawn (SR-SAC, BRO, Nikishin's code) | kept (sbx) | DIFFERS, never tested |

**Known-answer check.** For 1–2: TAAC's small tasks (Mountain Car, Lunar Lander, Double Pendulum, all continuous; 100k). For 3: DMC Reacher Hard 951 ± 16 at 1M ([2610.20463](https://arxiv.org/abs/2610.20463), 7 seeds). CPU wall-clock unmeasured.

**What the record does NOT answer**
- **E1. Does holding cost the hand rule food?** Its pushes held 1 / 2 / 4 / 8 decisions, 8 worlds, no learner, box-minutes. Predict 2 and 4 keep ≥ 90 %, 8 loses more. Under 80 % is dropped. **READ 12-28 (`hold_look.py`): 1.07 / 1.03 / 1.02 at 2 / 4 / 8, then .89 at 16, .81 at 32, .46 at 64. Right for 2 and 4, wrong for 8: he can aim just as well with a push of 1.6 s.** Mountain Car in TAAC's Figure 9: SAC 0, hold 3 at 94 on 3 of 3.
- **E2. Fixed hold in him**, at the longest hold E1 allows, against the seat, updates per lived decision equal; 10 seeds × 300k, timing cell first, ≈ 40 kernel-h an arm (inf). Predict 1.1–1.3 × meals; ≥ 1.25 × one time in four. If the gap and the twins' agreement do not rise, the reason was wrong.
- **J71's known answer, asked again** (`e1_known_again.md`): this look predicts a MISS or a CRITIC (65 %).

**Not verified.** *Plot* values. **Not found:** a gap like ours in print; a hold sweep for SAC on state; critic-only against SAC with rays or walls; any count of starving beside food.

## 20. A living Jack: every need at once, a life of hours with no reset, stopped and resumed (re-checked 2026-12-21 vs 2024–26 and our resume twin, K1, k1b, J58; written 11-20; serves M8, M7, END-FIT row 3)

Long form: `/data/jack-research/sec20r_1221/` (A, B, C; old `sec20_as_of_2026-11-20.md`). 1 h of life = 18,000 decisions.

**Question.** Several needs, hours of one life with no reset, stopped, moved, resumed: who did it from scratch, and what should the multi-hour test measure?

**Already known**
- **Nobody has shown it:** no stationary reset-free single-life forager past ~1M reported improving. Jelly Bean World: nothing collected after ~1M (2002.06306 Fig. 4); no follow-up exists.
- **Stationary collapse, CORRECTED:** PPO 2×256, Ant, up ~3M, "failing every episode" by 20M; **L2 alone held only at 1e-3, stuck sub-optimal**; 1e-4 L2 **with** continual backprop kept improving to 50M (Dohare 2024 Nature, Fig. 4a, Ext. Fig. 5).
- **Hard resets postpone:** ReDo/ReGraMa peak later then decline; calibrated partial resets 0/15 collapses, PPO, 400M ([2607.24996](https://arxiv.org/abs/2607.24996) Fig. 1–2).
- **SAC with no resets explores badly** (continuing Reacher, 1M, 10 runs); action penalties no help; **LayerNorm, or an entropy boost on stall, recovers it** ([2512.06252](https://arxiv.org/abs/2512.06252) Fig. 4, 7, 8) — plain B's 0/10.
- **Replay vs streaming:** SAC + 1M buffer collapses after a friction switch and stays low; stream-AC improves on 8 revisits; real Ant learns 11 h (auto-reset every 120 s) ([2410.14606](https://arxiv.org/abs/2410.14606) Fig. 4–5).
- **No undo = trapped ~100 %**, reversible 0 % ([2609.17745](https://arxiv.org/abs/2609.17745) Fig. 3); EARL reset-free SAC 0.00 vs 1.00 (2112.09605).
- **Needs, verified:** reward D_t−D_{t+1}, D=(Σ|h*−h|ⁿ)^(1/m) (Keramati–Gutkin, eLife 04811). Dulberg 2023 (DDQN 1.09M weights, 8×8, 30k, no resets): per-need right at 5k, summed at 20k — **two snapshots, not a time-to-learn**; 4→8 needs hurts both, summed far more (Fig. 3c/d, S7); summed fails at flat exponents (S3); gain needs cross-module off-policy learning (2f).
- **EVAAA is a state penalty, not drive reduction** (−‖(EV−µ)/σ‖, 4 needs, NeurIPS 2025 App. D): PPO/DQN level 1-1 only; DreamerV3-S drops from 3-2; needs hidden = no learning; agents learned to **self-terminate** (§9).
- **The neglected need:** Yoshida robot (PPO, 2 needs, bioRxiv 2024.06.03.597087) — cooling posture hand-coded; Crafter eat-plant ~0 %, cow 12–26 %, drink 24–80 %, "wake up" 93.6 % RANDOM (2109.06780); a cheap need-reset action: PPO solves 2/80 vs 71/80 ([2611.01183](https://arxiv.org/abs/2611.01183)). PopArt 0.3→107 % (1809.04474).
- **Resume:** sbx `save()` keeps both Adams, `ent_coef_state`, key, never the buffer; `learn()` defaults `reset_num_timesteps=True` → random warm-up again. sheeprl DreamerV3 keeps no RNN state/RNG/env, re-seeds `envs.reset(seed)` (v0.5.7 L540-547). Adam reset helped Rainbow (2306.17833). Offline→online dip ~1/3, back by 200k (2107.00591, 2303.17396); RLPD 50/50 + LN avoids it. Disruption dips: sharp, then recover; sample every 15 steps for 30k ([2611.26252](https://arxiv.org/abs/2611.26252) Fig. 2). DayDreamer: A1 walks in 1 h, re-adapts in 10 min; SAC only rolls (2206.14176). **Same-task resume dip: measured by nobody.** Bootstrap at caps (1712.00378).

**Candidates**
1. **Summed drive reward + normalisation** (ours). Proven 2–4 needs; slows as needs grow.
2. **One critic per need, summed to act** (Dulberg). Grid DQN only; its gain is off-policy learning from other modules' actions, which a SAC critic also has (inf).
3. **Staying able to learn:** LayerNorm + K1 + reservoir (ours, to 1M); entropy boost on stall; calibrated partial resets.

**Ours beside theirs**

| setting | published | ours | same / differs |
|---|---|---|---|
| needs reward | K–G drive reduction | `homeo-dr`, `DRIVE_DIM` 6 (`drives.py:129`, `jack_env.py:1259`) | same as Dulberg; EVAAA in kind only |
| cap vs death | bootstrap | truncation ≠ new life (`jack_env.py:1177`) | same |
| life length | Crafter ~200; Yoshida 60k (1/20 seeds) | late lives ≈ 8.6k ≈ 29 min (`STAGE2_PREDICTION.md:225`) | 1 h = 2× our best |
| keep-learning | CBP+L2, CPR, LN, entropy | K1 + LN (`pilot_b.py:301`), FIFO 100k + reservoir 200k | to 1M; collapse is 3–20M |
| B resume | buffer separate | `save_life` (`brain_b.py:399`) bit-identical (`fe7d755e`, `af3d718b`) | ahead; cross-machine untested |
| A resume | no RNN state, re-seed | `buffer.checkpoint`, `memmap_buffer=copy` (`brain_a/in_world.py:295`) | A resumes with h=0, fresh start |
| learned-then-lost | none for DreamerV3, stationary | A 4103 9.1 @100–150k → 1.2 @300k (J58) | ours, unpublished |

**Known-answer check.** 2512.06252's continuing Reacher, SAC ± LayerNorm, 1M, 10 runs (~1 CPU-h a run, inf): plain fails, LN recovers. Stream-AC official code on one MuJoCo task, 2M (CPU hours, inf). Pardo's Hopper pair ~1 CPU-h (inf). Dulberg code: none.

**What the record does NOT answer**
- **A's resume dip** (h=0, re-seed) at 150k on H vs unbroken, 2 seeds, ≈ 4 T4-h. Predicted: a dip, gone within 20k (inf).
- **K1 at 3M in one life:** B+K1 on H, 3 seeds, ~30 kernel-h a run. Predicted: holds; CPR warns of a late decline.
- **Entropy boost on stall vs K1** at 1M on H, 3 seeds each (CPU). Predicted: most of the gap.
- **Water as need two:** summed vs per-need SAC critics vs min-need — no head-to-head anywhere.
- **The test:** geometric mean over needs (Crafter); late-hour rate ≥ early (Jelly Bean); a mid-life push and a stop-resume twin, each bounded (10 min), stability-gap cadence.

Kept from 11-20 (old text): Craftax lives ~200 steps; L2 interfered in Rainbow, LN no reported harm (2402.18762).

**Not verified.** Yoshida *Neural Networks* 2024 (no copy); EVAAA steps a level; K–G's n, m; Dulberg bioRxiv vs PNAS numbering; Plasticine, N&P, SimBa/BRO/BRC, C-CHAIN tables, RVI-SAC, Abbas (abstracts); 2611.01183, 2608.04232 (abstracts; attention .414 vs .199 survival); Lee/Luo/RLPD not re-read; sheeprl 0.8.5 resume code; sbx pickles across devices/JAX builds.

## 21. Win-then-lose, and why a starving Jack ignores food he sees: critic wrong, actor stuck, or too few such moments (re-checked 2026-12-26 vs 2024–26 work and our 12-23/26 looks; written 11-21; serves M3, forge pool, plan part "Learning to eat"; extends §22, §38)

Long form: `/data/jack-research/sec21r_1226/` (`section_long.md`, `A`–`C/notes.md`); the 11-21 text: `/data/jack-research/sec21_as_of_2026-11-21.md`. *plot* = read off a figure, (inf) our reasoning.

**Question.** After each redraw of his nets (every 50k) B is best at 10–30k decisions, then earns 21 % less by 40–50k. Dry, he is jammed at a wall, sees food on 68 % of looks and pushes at it no more than by luck; a hand rule feeds 18 of 24 such lives, he 3. What cures either?

**Already known**
- **Decline inside a cycle: no report found.** Published cycles (200k) climb or go flat ([AltNet](https://arxiv.org/abs/2512.01034), plot).
- **At 1 update a step resets hardly pay.** Every 100k / 200k / 400k: 1.00 / 1.08 / 1.02 × none ([RDE](https://arxiv.org/abs/2310.20287) App. D, SAC). SAC + LayerNorm, 10 seeds: none .67, resets .41 ([2608.18319](https://arxiv.org/abs/2608.18319), plot). Ours is the opposite: without them he loses eating for good.
- **Jamming is on record:** SAC 2×256, an ant in a corridor, lives without a time limit, "frequently becomes stationary against the walls" ([2512.06252](https://arxiv.org/abs/2512.06252), 10 runs). Fining big pushes hardly helped; LayerNorm recovered it (plot). **We have LayerNorm; he still jams.**
- **An actor can sit wrong under a right critic** ([AFU](https://arxiv.org/abs/2404.16159), toy, plot). Several actors + the critic's pick beat one; samples NEAR the actor do not suffice ([SAVO](https://arxiv.org/abs/2410.11833), TD3, 10 seeds, plot). On ordinary tasks the pick adds 0.2–4.3 %, inside the spread ([2206.11494](https://arxiv.org/abs/2206.11494)).
- **A critic can look perfect and choose badly:** pooled r .9995, best action in 7 of 30 states ([2607.27914](https://arxiv.org/abs/2607.27914)).
- **Replaying rare moments more: mixed.** PER on SAC: Ant 3606 / 3520 plain, Hopper 2420 / 3026 ([2209.00532](https://arxiv.org/abs/2209.00532)). 40 % of each batch from chosen SUCCESSES: same return in half the epochs ([2211.00576](https://arxiv.org/abs/2211.00576), SAC, plot).
- **Living them more: better, never tested like this.** Retry on the spot after a collision: .74 → .80 in an unseen room (SAC, 50k steps, 10 seeds, [2605.02192](https://arxiv.org/abs/2605.02192)). Restarts from stored states: mostly better in AntMaze, worse in Fetch ([thesis](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/michelle_saia_master_thesis.pdf)).
- **Memory** helps in mazes (70 → 81 %, PPO, 10⁸ steps, [2605.02528](https://arxiv.org/abs/2605.02528)); in static clutter 1 / 4 / 8 stacked looks give 65 / 57 / 42 % ([2210.04839](https://arxiv.org/abs/2210.04839), TD3).
- From 11-21, standing: LayerNorm critic + resets lead at ≥ 2 updates a step ([2403.00514](https://arxiv.org/abs/2403.00514)); no per-seed record of Zoo SAC losing its walk at 1–2M; judge an eval on ≥ 50 episodes, one CPU type.

**Ours, off files today (decides nothing)**
- **He has almost never eaten hungry.** Births are at energy .83–1. Late halves of five lives: ≈ 16 of 8,536 meals below .3; ≈ 2 % of his memories (inf) lie there, nearly all from lives that ended unfed. Replaying those repeats failures.
- Two causes look weak (§38): *hunger alone* (a fed moment's value for any one sense leaves his aim at .23–.37); *no memory* (13 of 18 rescues came before the rule's first give-up).

**Candidates**
1. **The critic picks among 16 headings, at acting only.** Published in kind (SAVO); no training. Needs a critic that is right there: unknown.
2. **Some lives begin in his own stored trapped, hungry moments** (10–20 % of decisions, near-copies dropped). A curriculum, not a part of him. Hazard: ordinary eating suffers.
3. **Hungry births** (wider `random_needs`, exists). Cheapest; untested in print.
4. **A learning rate that falls inside each cycle.** Decay .892 / .863 without ([SimbaV2](https://arxiv.org/abs/2502.15280)); never between resets. **Ceiling +12 % (§38), likely 3–5 % (inf): ten seeds cannot see it in meals.** Near zero it is a frozen Jack.
- Not supported: PER, stacked looks, a fine on big pushes, clipped critic targets (−2.7 %, [TD7](https://arxiv.org/abs/2306.02451)).

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| redraw | 200k | 50k (`pilot_b2.py:879`) | DIFFERS: 1/5 of life relearning |
| life limit | 1,000 steps ends jams | 9,000 (`pilot_b.py:146`) | DIFFERS: jammed till he starves |
| LayerNorm | critic, or both: alike | critic (`pilot_b.py:378`) | same |
| need at birth | random (2111.11647) | .83–1 (`jack_env.py:993`) | DIFFERS: 0.2 % of meals hungry |

**Known-answer check.** For 1: in the 17 fed lives the critic's best heading lies within 45° of food at least as often as his push (.41), shuffled .25. AFU's one-step toy (20k steps, minutes on a CPU; plot only) shows the trap.

**What the record does NOT answer**
- **E1. Critic or actor? Nearly free, first.** `hand_over.py`'s 24 dry lives, new arm: his critic picks the heading; twin: its scores shuffled. Needs `model.zip` of brains 1464–1466, 1468 from their finished kernels (the box kept actors only). ≈ 15 box-min (inf). ≥ 12 of 24 fed and p < .05 over him and the twin → the ACTOR: candidate 1 to the forge. ≤ 8 → the critic: candidate 2. **Predict ≤ 8 (65 %).**
- **E2, only if E1 says critic.** Candidate 2, a twin begun in stored FED moments with needs lowered alike, and the seat; 10 seeds × 500k, ≈ 70 kernel-h an arm; ordinary lives only: starvations ≤ .67 ×, meals not below. Predict .6–.8 ×. Read LAB's turned memories first.

**Not verified.** *Plot* values; D'Oro 2023 (blocked); the thesis is not peer-reviewed. **Not found:** a constant redraw ≤ 50k at 1 update a step; near-death sampling, hungry births or restarts under resets with SAC; any test that parts critic from actor at a wall.

## 22. Five keep-it knobs with no prior: 3-step returns, temperature cap and target, critic weight decay, DroQ / CrossQ on a CPU, a narrow net at a high update ratio (2026-11-21; serves the forge's F2 pool, M3; answers INBOX `RESEARCH:` FORGE 02:45)

*(01-02 16:10Z, RESEARCH: being re-checked and widened to what the forge needs next: should freshly redrawn nets study his memories before they act (P3), and the sizes of the softer redraws (P4, P5). Notes land in `/data/jack-research/sec22r_0102/`.)*

**Question.** The forge's pool names five settings of brain B (`pilot_b.py:296-301`: SBX SAC, 2×256, LayerNorm critic, 1 update a decision, γ 0.995, +100 a meal, 300k, CPU) with no prior. What was each shown to do, at what scale, and what should it do to a learner that eats, then loses it? Long form: `/data/jack-research/research_notes/sec22/`.

**Already known**
- **3-step returns help value learners with sparse reward and a big replay; on SAC the record is one negative, no number.** Rainbow ([1710.02298](https://arxiv.org/abs/1710.02298), Atari): n=3 best of 1/3/5. D4PG ([1804.08617](https://arxiv.org/abs/1804.08617), DMC): "N=5 is uniformly better", N=1 unstable on a sparse task. Fedus 2020 ([2007.06700](https://arxiv.org/abs/2007.06700)): "uniquely beneficial" with a larger replay, "may hurt … in regimes of high off-policyness". BRO ([2405.16158](https://arxiv.org/abs/2405.16158)): "does not improve the performance" (dense rewards); SimBaV2 uses 1.
- **Nobody has published a temperature cap.** 16 implementations read (SBX, SB3, rlkit, CleanRL, jaxrl, …): none clips α. The one cap in print: Meta-SAC's α ≤ 1 ([2007.01932](https://arxiv.org/abs/2007.01932), Humanoid 10M), above our 0.13–0.65.
- **Every published entropy target other than −|A| is HIGHER:** −|A|/2 (jaxrl, BRO, SimBa; unablated); REDQ's Ant (8 dims, as ours) −4. No sweep found.
- **Our α climb is described in print:** "τ will grow to infinity if the target entropy is infeasible" ([2406.05953](https://arxiv.org/abs/2406.05953)). E2c's fixed-α policy settles at −10…−20 nats; auto holds −8 by raising α. Auto is not reliably better: Hopper fixed 0.2 3,484 ± 324, auto 2,572 ± 901 ([2506.05615](https://arxiv.org/abs/2506.05615)).
- **Critic weight decay alone is weak.** Nauman 2024 ([2403.00514](https://arxiv.org/abs/2403.00514), 2×256 SAC, DMC, replay ratio 2): "generally low performance when used alone", "high synergy with full-parameter resets"; overestimation ≈ no regulariser's (1e3 vs 2e3; LayerNorm 15, spectral norm 17, by eye). Li 2023 ([2304.10466](https://arxiv.org/abs/2304.10466)): 0.01 good on DMC, "poor" on Gym. SimBa 1e-2; SimBaV2 removed it.
- **DroQ** ([2110.02034](https://arxiv.org/abs/2110.02034)): 2×256, dropout 0.01 + LayerNorm, 20 updates a step, cost ≈ a 20-update SAC.
- **CrossQ** ([1902.05605](https://arxiv.org/abs/1902.05605)): 1 update a step, no target nets, BatchRenorm (warm-up 1e5 steps), critic 2048, lr 1e-3, policy delay 3. Critic 256 "reduces performance and yet still significantly outperforms SAC"; plain BatchNorm is "prone to sudden performance collapses". Follow-up ([2502.07523](https://arxiv.org/abs/2502.07523)): its weight norms grow and units die; target nets came back.
- **Narrow net, many updates: no published 2×64 (or ≤ 2×128) result at ≥ 4 updates a step found.** The nearest points the other way (BRO): "a 26M model with RR=1 achieves significantly better performance than a small model with RR=15".

**Candidates** (predictions; knobs read in the installed SBX 0.28)
1. **`n_steps=3`** — a knob. SBX's target is r₁..₃ + γ³(min Q − α log π): uncorrected, entropy only at the bootstrap state (`sbx/sac/sac.py:295`). Fits us on paper: sparse +100, whole-run replay, overestimating critic (Meng 2020, [2006.12692](https://arxiv.org/abs/2006.12692): multi-step "significantly less affected"). At OUR budget: an earlier first capped life; keeping it is unanswered.
2. **A LOWER entropy target with auto α** (`target_entropy=-16`) — a knob. A target the sharp policy can meet, so α need not climb. Mechanism published; the value is ours — no paper ran a target below −|A|. Expect α under 0.1; the loss may remain (fixed 0.1 lost it 5/5 with no climb).
3. **CrossQ small** (`sbx.CrossQ`, critic [256,256]) — a knob, ≈ 1× our cost (inf). SBX's default [1024,1024] ≈ 10×, the paper's 2048 ≈ 40× (inf). Its 100k BatchRenorm warm-up is a third of our run — the collapse-prone plain-BatchNorm phase.
4. **Weight decay 1e-2 (AdamW) ONLY paired with K1's resets**; alone the record predicts no change. SBX's `optimizer_class` sets actor and critic alike; critic-only needs code.
- **Not supported:** a temperature cap (unpublished: `inventor`); DroQ (12–14× update cost (inf) for dropout 0.01 on top of our LayerNorm); 2×64 at a high update ratio (no result for, one against).

**Ours beside theirs**

| Setting | Published | Ours (`pilot_b.py:296-301`) | Costs |
|---|---|---|---|
| n | 3 (Rainbow, DrQ-v2), 5 (D4PG) | 1 | credit for a meal moves 1 step an update |
| entropy target | −dim(A) or higher (−4 on 8 dims) | fixed α 0.1; auto −8 | skilled policy sits at −10…−20: target infeasible |
| critic | LayerNorm; + resets; AdamW | LayerNorm | the top DMC entry, still lost 10/10 |
| updates a step · reward | 1–20 · dense | 1 · +100 sparse | high-ratio results and BRO's n-step negative do not transfer |

**Known-answer check.** n-step: none exists for SAC (D4PG: curves only). Temperature: SAC + gSDE, auto α, PyBullet 1M: Ant 3,459 ± 52, Hopper 2,646 ± 45 ([2005.05719](https://arxiv.org/abs/2005.05719)). CrossQ / DroQ: curves only. CPU wall-clock: NOT measured for any.

**What the record does NOT answer**
- Seconds per 1,000 updates of CrossQ [256,256] / [1024,1024] on one Kaggle core — minutes; before any CrossQ candidate.
- n=3 on E-food, 5 seeds, 300k. Prediction: first capped life before 18–47k; late lives unchanged.
- Target −16, same arm. Prediction: α stays < 0.1; lost anyway in ≥ 3/5.
- Weight decay + resets vs resets alone — only if K1 survives.

**Not verified.** Nauman's per-intervention values (figures, by eye); Meng 2020 (abstract only); all DroQ / CrossQ scores (figures); SimBa's sign on |A|/2 (code only); openrlbenchmark's SBX report, Ota 2021, D'Oro 2023 on width (not opened).

## 23. One parent's voice: a from-scratch ear trained on one speaker (or TTS only), tested on strangers (2026-11-21; serves M5, PLAN "Ear" right column, the lab's `ear_one_voice.py` rule `8cc61917`; answers INBOX `RESEARCH:` LAB 11:53)

Long form: `/data/jack-research/research_notes/one_voice_part{A,B,C,D}.md` (58 KB).

**Question.** Is "one voice (or TTS only), from scratch, 100+ hearings a word → unseen human speakers" answered anywhere? **No.** No from-scratch study goes down to one training speaker; Speech Commands has no speaker-count ablation. The neighbours agree: one voice does not carry, and more hearings of it do not fix that.

**Already known**
- **One human voice, a lot of it:** one speaker × 2,400 sentences, HMM from scratch → word error on three strangers 8.5 / 62.1 / 55.3% (mean 41.9; the two high rows are the other sex) vs 4.5% speaker-independent; a small normaliser fitted on 40 of the stranger's sentences → 6.8% (Huang 1991, ACL H91-1054 Table 8).
- **Voices vs hearings:** 12 speakers × 600 utterances 7.5–9.0% vs 109 × 40: 6.5–7.1% (ACL H90-1060 Table 1).
- **Synthetic voice count** (PRETRAINED encoder: shape only): 1 voice 62.4 ± 7.6%, 2 → 75.7, 5 → 86.3, 10 → 92.3, 22 → 94.2; real speakers 2 → 92.6, 5 → 96.9, 77 → 99.1 (Lugosch 2019, arXiv:1910.09463 Figs 3–4).
- **TTS only, from scratch, real test:** 92 voices × 1 clip a word 56.7% vs 88.7% for as many real clips (Lin 2020, arXiv:2002.01322 Table 1, 385k weights). A new cloned voice for EVERY clip, ~3k a word: 89.3% (73k weights) vs 98.4% real; 92.1–92.6% after a pretrained-recogniser filter (arXiv:2409.12745 Table 1). **Correction to §7:** Lin's 92.6% is the pretrained-embedding head; the from-scratch 92.57% is this paper.
- **A single voice can hurt:** adding 960 h in ONE high-quality TTS voice to 960 h of real speech moved WER 4.77 → 13.55 (Rosenberg 2019, arXiv:1909.11699).
- **Few voices heard a lot lose to many heard once** (50k weights, from scratch, synthetic only, vs real-only): 8 voices × ~6,250 clips 75.6% worse; 90k voices × 1 clip 28.9% worse (Werchniak 2021, Tables 5–6; different TTS engines).
- **A little real speech goes far:** real positives at 1% sampling weight cut the TTS-only miss rate 18.11 → 6.83%, 5% → 3.51, all-real 1.81 (arXiv:2408.10463 Table 3).
- **Augmentation as stand-in voices:** VTLP on speaker-rich data buys ~0.6 points (TIMIT PER 21.7 → 21.1, Jaitly & Hinton 2013); +0.2–0.4 on Speech Commands (arXiv:2501.03523). Under a real population mismatch (92 adults → children): speed 8% of the gap, directed VTLP 41%, voice conversion 61% (Shahnawazuddin 2020). Pitch and tempo shift: nothing or worse (Lin 2020; arXiv:2503.08954).
- **The oracle:** 7.5-month-olds carry a word across same-sex talkers, not across sex; 10.5-month-olds do (Houston & Jusczyk 2000). One talker with near-identical tokens fails at 14 months; 18 talkers succeed (Rost & McMurray 2009) — and so does ONE talker varied in pitch level, contour and duration (Galle 2015). Mother → father works at 7.5 months after fluent passages (van Heugten & Johnson 2012). Real input: ~66% from the mother, ~5 talkers a word (Bergelson 2019).

**Candidates**
1. **A handful of voices (5–10), heard often.** Every curve is steepest from 1 to 5 voices. Needs both sexes. Smallest published: 5 real speakers 96.9% (pretrained encoder). Expect most of the one-to-many gap gone by 5–10 voices.
2. **One parent whose voice varies** (the oracle's lever: pitch level, contour, rate, loud/soft, fluent context) **+ the published warp.** A TTS parent can do this. Weak alone: random VTLP closes ~14–41% of a population gap; expect a few points.
3. **Learn the stranger on arrival** (END-FIT: still learning on their machines). 40 sentences took a one-voice recogniser from 41.9 to 6.8% error. The cheapest route on record; no small-net keyword version is published.
4. **Many cloned voices from a TTS**, one per clip: 89% from scratch with no real speech.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| warp axis | linear frequency, via the mel filter centres | finished mel axis (`ear_one_voice.py:130`) | the variant Jaitly & Hinton tried and call ineffective (no number) |
| warp size | N(1, 0.1) clipped to [0.9, 1.1]; top of band pinned | log-uniform 0.8–1.25 (`:84`) = 0.64–1.67× in Hz, uneven (computed here) | far outside any vocal tract |
| test-time | average over 5–21 warps doubles the gain | none | half the gain left |
| hearings a word | 92–3,000 | 5 (`:35`) | no published neighbour below 31 |
| parent's sex vs test | the error is across sex | not split in the reading | hides where the loss is |

**Known-answer check.** None exists for one voice. Nearest: Speech Commands 35 words, from scratch, 125 clips a word → 90.3%, 1,000 → 94.8% (Lin 2020; 385k weights, ours 70k); one CPU session.

**What the record does NOT answer** (worth our compute)
- **Voices × hearings, from scratch.** AudioMNIST (60 speakers × 50 recordings of each digit; from memory, not on disk) or VCTK with word cuts: voices 1, 2, 5, 10, 30 × hearings 5, 15, 50, strangers split by sex. CPU minutes a cell. Predicted: one voice at 50 hearings 40–60% on strangers and far lower across sex; 5 voices ≥ 75% (an unreviewed 5-voice digit run reads 74.1%); voices beat hearings at every equal clip count.
- **The published warp on one voice**, with test-time averaging, beside ours. Predicted: +2 to +5 points, never the 5-voice line.
- **One varied voice vs one flat voice** (TTS parent, pitch/rate/contour spread). Predicted: half the gap to 5 voices. Untested in any machine.
- **Adapting to a stranger from k hearings** (k = 1, 5, 20 a word) without forgetting the parent. Predicted: 20 hearings beat every augmentation.

**Not verified:** Houston & Jusczyk's n (abstract only); Jaitly & Hinton's speaker count; Cui 2015 numbers; AudioMNIST's shape (memory); the FSDD 74.1% is a GitHub README; Lugosch's values come from figure data files and rest on a pretrained encoder; every "predicted" is inference.

## 24. A critic that runs away when one big block of inputs is the eye: input share, critic normalisation, and the fixes on record (2026-11-22; serves J17's cause hunt, M3; plan part "Learning to eat" + "Eye")

**Question.** J17 (`WORLD_CARD.md` § J17 + addenda): brain B (SBX 0.28.0 SAC, 2×256, `layer_norm=True`, VecNormalize clip 10, 1 update a decision) — critic loss climbs 2–13× mid→end on 10/10 sighted runs, flat on 10/10 blind/lr0; sighted Q ends ×1.2–2.2 above what its eating supports. `j17_obs_norm_probe` (s923): no clipped outliers, but the eye is 256 of 298 inputs and **91% of the normalised input energy** (rays16: 41 of 74, 56%; blind 0). Does the record say a dominant high-dimensional input block makes a SAC critic overestimate or diverge, and which published fixes exist?

**Read this slot** (abstracts verbatim from `arxiv.org/abs/<id>` meta tags; the arXiv API and Semantic Scholar both answered 429; no full text read)
- **SAC from pixels fails without help.** DrQ ([2004.13649](https://arxiv.org/abs/2004.13649)): "Existing model-free approaches, such as Soft Actor-Critic (SAC), are not able to train deep networks effectively from image pixels"; the fix is input augmentation "to regularize the value function". SAC-AE ([1910.01741](https://arxiv.org/abs/1910.01741)): adding reconstruction to off-policy RL "often leads to training instability" (cause: the VAE). Both are conv encoders on images — the nearest neighbours, not our 256-number row.
- **Critic feature norms.** Bjorck 2022 ([2110.11222](https://arxiv.org/abs/2110.11222), pixels, actor-critic): instability "leads to saturating nonlinearities"; fix "normalizing penultimate features" (§21). Hussing 2024 ([2403.05996](https://arxiv.org/abs/2403.05996)): "Overinflated Q-values are found not only on out-of-distribution but also in-distribution data and can be linked to overestimation on unseen action prediction propelled by optimizer momentum"; fix "a simple unit-ball normalization" — at high update-to-data ratios (ours is 1).
- **LayerNorm in TD.** Gallici 2024 ([2407.04811](https://arxiv.org/abs/2407.04811)): LayerNorm "can yield provably convergent TD algorithms" (theory; conditions not read). Lyle 2024 ([2402.18762](https://arxiv.org/abs/2402.18762)): no single fix suffices; "layer normalization and weight decay" together hold plasticity. Lyle 2024b ([2407.01800](https://arxiv.org/abs/2407.01800)): under normalisation, parameter-norm growth = a silent decay of the effective learning rate.
- **One modality dominating — supervised only.** Wang 2019 ([1905.12681](https://arxiv.org/abs/1905.12681)): "the best single-modal network always outperforms the multi-modal network"; modalities "overfit and generalize at different rates". Peng 2022 OGM-GE ([2203.15332](https://arxiv.org/abs/2203.15332)): a "dominated modality" leaves the others "under-optimized". Classification, not RL; nothing found for a value function.
- **More input numbers are not harmful by themselves.** OFENet ([2003.01629](https://arxiv.org/abs/2003.01629)): SAC-family agents "learn more efficiently with the high-dimensional representation than with the lower-dimensional state" (learned, informative features). Distractors do hurt: Distracting Control Suite ([2101.02722](https://arxiv.org/abs/2101.02722)) "perform poorly under distractions"; DBC ([2006.10742](https://arxiv.org/abs/2006.10742)) learns to ignore "task-irrelevant details" (pixels).
- **Architectures that control magnitude.** SimBa ([2410.09754](https://arxiv.org/abs/2410.09754)): running obs norm + residual block + "layer normalization to control feature magnitudes", into SAC. Lee 2018 ([1810.10191](https://arxiv.org/abs/1810.10191)): a separate representation per sense (vision, touch), fused into "a compact and multimodal representation" (self-supervised). DreamerV3 ([2301.04104](https://arxiv.org/abs/2301.04104)): "normalization, balancing, and transformations" (per-input encoders: memory, not read here).

**Checked in our installed code** (`/data/venvs/jack-std`, sbx 0.28.0, flax): `ContinuousCritic` = `concat(flatten(obs), action)` → [Dense(256) → LayerNorm → ReLU] ×2 → Dense(1); LN goes to the critic only (the actor is built without it). Flax Dense initialises lecun-normal, so at init each normalised input number adds the same variance to a hidden unit: **≈ 256/298 = 86% of every first-layer unit is eye** (the probe's 91% energy is the measured form). LN comes AFTER that mix — it rescales the joint sum, it does not rebalance the blocks. The hunger/thirst/body numbers enter as ~14% of each unit's input. SBX ships SimBa as one keyword: `SAC("SimbaPolicy", …)` (`SimbaContinuousCritic`: Dense → residual blocks → final LN → Dense).

**Reading J17 against the record.** (1) No source found says a dominant block of per-number-normalised VECTOR inputs makes a SAC critic overestimate — the "eye share" suspect is OUR inference, unbacked. (2) The record's cures for a runaway critic act on the critic's features (penultimate / unit-ball normalisation, LN + weight decay, SimBa), not on the input share; ours already has LN per hidden layer and still runs away — consistent with Lyle (one mechanism is not enough), not a test. (3) Modality dominance is on record only in supervised nets, where the dominant sense starves the others — the matching guess here is that the critic fits eye noise and under-uses the needs, which a lr0/blind arm cannot show.

**Published arms for the hunt** (each a recipe on record, not home-made; ranked by cost): (a) **SimBa critic+actor** — one keyword in SBX; differs from ours by its own running obs norm stacked on VecNormalize (disclose or turn VecNormalize off) and the residual blocks; (b) **LN + critic weight decay** (Lyle) — AdamW is one optimiser kwarg; (c) **penultimate / unit-ball feature normalisation** (Bjorck; Hussing) — needs a ~10-line critic class, not in SBX; (d) **a separate small encoder per sense before fusion** (Lee; DreamerV3) — an architecture change, END-FIT-friendly (it scales to more senses); (e) **eye ÷ √256** — no published source: an inventor's arm, so it runs scored-beside, not as the lead. Each arm carries its own box blind twin and reads critic loss at ≥ 100k (J17 addendum 2, 22:40).

**What the record does NOT answer** (cheapest first)
- Does the eye's input share drive the runaway? Arm (e) or (d) against its blind twin, 1 early seed (923), 100k, box (~80 CPU-min an arm).
- Does a published critic fix stop it? Arm (a) SimBa, same pairing — one keyword, the cheapest published test.
- Is it the eye's CONTENT or its WIDTH? A width-matched noise eye (256 numbers of shuffled real views) beside row128 — J17's blind arm carries width with zeros, not variance.

**Not verified.** Hussing's normalisation placement and DreamerV3's per-key encoders (abstracts only); Gallici's theorem's conditions; the action's dimension in the critic's input (not counted); whether SimBa's obs norm composes with VecNormalize in SBX without double scaling.

## 25. Beyond the jungle: a new world, another Jack, and being told (2026-11-22; serves M9 — `GEN.06`, `GEN.02`, `GEN.03`, `GEN.09`, `LG.11`)

**Question.** Does a life in world A speed him in world B over a fresh twin; can he learn by watching, model what another saw, pass knowledge down generations; USE a told fact? Long form: `/data/jack-research/scratch_sec25{A,B,C}/notes.md`.

**Already known** (read in the paper unless under Not verified)
- Continual World 2021, SAC MLP 4×256 + LN, 1M steps a task, 20 seeds: plain fine-tuning forward transfer **0.20** [0.17–0.23] (0.32 first ten tasks, 0.08 on revisits; reference ceiling 0.46); most continual methods negative (Table 1, [2105.10919](https://arxiv.org/abs/2105.10919)). With behaviour cloning of old states: 0.18 → **0.54**, the critic carrying most ([2209.13900](https://arxiv.org/abs/2209.13900)). Meta-World 4-stage: fine-tuned SAC "virtually indistinguishable" from scratch ([2402.02868](https://arxiv.org/abs/2402.02868)).
- Procgen, PPO, 200M steps: overfits small level sets; generalising starts ~500 levels, "as many as 10,000" to close the gap ([1912.01588](https://arxiv.org/abs/1912.01588)). URLB, 2M reward-free steps then 100k: on vector states "a random initialization is competitive with most baselines" ([2110.15191](https://arxiv.org/abs/2110.15191)).
- Watching: PPO+LSTM beside two experts on a 13×13 grid scores the SAME as solo on every seed; with a predict-the-next-view loss 4/5 seeds beat the experts; with no price on solo error it never appears ([2010.00581](https://arxiv.org/abs/2010.00581)). The 3D version fails without memory or an attention loss, and keeps following a WRONG leader ([2203.00715](https://arxiv.org/abs/2203.00715)).
- Generations: each from random init, predecessor in view with annealed probability, **1e5–3e5 steps a generation**, 10 seeds: TSP-24 route 20.6 → 17.4 → 13.1 (gen 0/4/7), beating one lifetime of equal total steps ([2406.00392](https://arxiv.org/abs/2406.00392)).
- False belief: passed only by a SUPERVISED behaviour predictor, not an acting agent ([1802.07740](https://arxiv.org/abs/1802.07740)).
- Told facts, from scratch: RTFM full task 23% plain, 65 ± 17% after a 4-stage curriculum of 50M frames each ([1910.08210](https://arxiv.org/abs/1910.08210)). Messenger's from-scratch baseline fits train 98% and tests 2.5% — memorises, does not read; the model that reads (85% / 85% / 10%) has **pretrained BERT inside** ([2101.07393](https://arxiv.org/abs/2101.07393)). Dynalang uses hints about dynamics with one-hot tokens at **281M weights, 50M steps**; a model-free learner got worse with more language ([2308.01399](https://arxiv.org/abs/2308.01399)).
- New word used at once: 0.98 with memory + a reconstruction loss, 0.33 (chance) without, at 1e9 steps ([2009.01719](https://arxiv.org/abs/2009.01719)). Unlived synonyms: from-scratch embeddings 0.49 (chance .50), frozen BERT 0.77 ([2005.09382](https://arxiv.org/abs/2005.09382)).

**Candidates**
- **Transfer = fine-tune + retention** (carry actor AND critic, clone old behaviour on old states). Proven: SAC, 1M steps a task, 0.54. Weak: pair-dependent, sometimes 0. Smallest: CW pairs. Ours at 300k–1M: 0.2–0.3 between like worlds (inf).
- **Watching = a brain that predicts what it sees (A), a task with hidden information, a price on solo error, mixed solo/social lives.** Proven on grids only, ~500k episodes. Plain B is the published negative. Ours: marginal at ≤ 1M.
- **Generations = predecessor visible, annealed away.** The only M9 result inside our budget (1e5 steps a generation); tiny tasks; by sight, not diaries.
- **Told facts = tokens the world model must predict (A), tiny vocabulary, roles re-drawn every life so memorising fails.** Smallest: Messenger S1, 1M steps (with pretrained T5). Ours: a prediction-probe effect at best at 1M.

**Ours beside theirs**

| Setting | Published | Ours | Cost |
|---|---|---|---|
| Worlds seen before the move | 500–10,000 levels | a new layout every life (`jack_env.py:403`) | SAME-rule world B is already in-distribution: `GEN.06` as written (`registry_expansion.py:7722`) reads accumulated training, not abstraction |
| Seeds | 20 (CW) | 3 (`GEN.*`, `LG.11`) | 0.20 ± pair noise is unreadable at 3 |
| Shuffled-rules / random-demonstrator control | none published | registered (`:7737`, `:7663`) | no known answer to check against |
| Learner that watches | recurrent + predictive loss | B: SAC MLP 256×2, no memory (`brain_b.py:40`) | B is predicted to FAIL `GEN.02`; only A can carry it |
| Transmission | live behaviour in view | diaries + teaching (`:7757`) | no precedent for a diary read by a from-scratch learner |
| Language model | 148–281M, pretrained text inside most | nothing pretrained inside (law 2) | every "reads" number above BERT/T5 is not ours to expect |

**Known-answer check.** Transfer: Continual World pair, SAC 1M steps a task, fine-tune = 0.20 on CW20 (~1 Kaggle CPU session a task, inf). Generations: Cook's Memory Sequence, PPO + GRU, 1e5 steps a generation, later generations beat an equal-budget single life (curve values not extracted). Told: BabyAI GoToRedBallGrey, 15.9–17.4k episodes to 99% ([1810.08272](https://arxiv.org/abs/1810.08272)).

**What the record does NOT answer**
- Biome / rule abstraction ("shelter" from "lean-to") at ≤ 1M steps on vector senses: nothing. Experiment: A → B with one rule changed vs fresh vs shuffled-rules B, ≥ 10 seeds; prediction 0–0.3, no gain beyond the shuffled control.
- A motor or foraging skill learned faster by watching through an eye, with a random-demonstrator control: nothing. Prediction: B no gain; A gains only if the food is hidden.
- False belief in a reward-only acting agent; a diary as the only inheritance; an anchored-against-unanchored told fact with a stripped control: no test found, pass or fail. `LG.11` would be new; the confound to shut out is the word statistics alone (BERT 0.77).

**Not verified.** XLand / AdA scale; Taylor & Stone's transfer measures; Ndousse's and CTG's step counts; Cook's and Dynalang's curve heights; BIB / AGENT (abstracts).

## 26. A sense built from outcome: "what was at my mouth when I ate" as the learner's input (2026-11-24; serves the lab's hindsight eye, rulings 84 and 98, M3; plan part "Learning to eat" + "Eye"; answers INBOX `RESEARCH:` Director 11-22)

**Question.** What is published on a sense built from OUTCOME (what was in view when reward arrived) and fed to the learner as input; did a small agent learn to reach food that way from scratch? Long form: `/data/jack-research/reports/sec26_outcome_built_sense_2026-11-24.md`.

**Already known.**
- The experiment itself is unpublished: no from-scratch agent on record builds an online table of the stimulus present at reward and reads it as an observation, with a plain-agent control.
- A reward table beats a net early, loses late. MFEC (2016), 3-D foraging from pixels: the table reached in < 3M frames what A3C needed > 40M for. NEC (2017), 57 Atari, median: 16.7% at 1M frames, 54.6% at 10M (DQN −0.7%, 15.7%), overtaken by 40M. arXiv 1606.04460, arXiv 1703.01988
- Closest input form: SAC 2×256 with a retrieved high-return past state joined to actor and critic input, 100k steps, 10 seeds: Hopper 1,677 ± 697 (TD3 374), HalfCheetah 2,788 (TD3 1,597), Walker 761 (loses to EMAC 966). Dense reward; input confounded with a reward bonus. arXiv 2401.10516
- A self-taught object channel, frozen BEFORE the learner starts, works at 100k: Transporter keypoints, Atari, 3 seeds: Pong 10.8 (Rainbow −19.5), Breakout 19.3 (3.3); loses Seaquest. arXiv 1906.11883
- A handed direction is decisive: PointGoal 99.9% with GPS+compass, 0 SPL at 100M without. Replacing it with an estimate costs 4–19 points at scale (ObjectNav 0.544 vs 0.731 with true segmentation, 10M frames) — those estimators are label-trained or PRETRAINED: not for inside him. arXiv 1911.00357, arXiv 2007.00643
- One negative for the input form: VizDoom, a detector's output re-fed as input was no better than baseline; as an auxiliary target it helped. arXiv 1609.05521
- Wrong guidance and replay: SAC "could be problematic" unless the error rate is under 0.2 (guidance as shaping, Point Maze; PPO held to 0.3). Our imprints are 26% wrong. [workshop 2025](https://aair-lab.github.io/genplan25/papers/40.pdf)
- Early useless data scars a replay learner: SAC over-fitted on its first transitions does not recover in 1M steps; resets lift DMC IQM 501 → 656. arXiv 2205.07802
- Outcome as reward, not input, costs more: Synthetic Returns 6e7 steps; RCE 200 success examples.
- Biology: one flavour–nutrient pairing gives 69–71% choice, 86% by the sixth (rats, Ackroff 2009); reward-paired colours pull human attention after 240–1,008 trials, graded by value (+8 / +16 ms), still at 4–21 days (Anderson 2011); extinction suppresses, does not erase (Bouton); giving-up time falls as the capture rate rises (Krebs 1974); pigeons can lock on a cue whose pecking cancels food (in a replication 6 of 8 did not).

**Candidates.**
1. **Table output as input (E2c with the sense's own direction).** Bearing + distance of the peak ray + a "table has an entry" bit, joined to SAC's input. Proven nowhere in this form. Strength: one variable from E2c's 4/5. Weakness: zero until the first babbled meal (median ~950 decisions), 26% wrong, drifts as the table fills; E2c's later loss (10/10) untouched.  Needs: the table kept across deaths; one reset that keeps the replay buffer. Expect: eats on fewer than 4/5 seeds, later than E2c, and loses it as E2c does.
2. **Residual on the reflex.** The reflex acts; SAC adds a correction (last layer zero at start, critic burned in). Proven: TD3 on a real robot in 8,000 samples; DDPG+HER lifts a 0.15–0.55 controller by 1M steps where scratch never touches the block (arXiv 1812.03201, 1812.06298). Strength: starts at the reflex's 70 meals, the guide is never removed. Weakness: a hand-written reflex becomes part of him (a ruler only, ruling 84) — END-FIT must rule. Expect: ≥ reflex from step 0, small gain by 100k.
3. **The table as a teacher of the eye** (the lab's unrun net). VizDoom: auxiliary beats input; UNREAL 54% → 87%, at 10M+ frames. The net form read .434 here. Expect: no gain at 100k.

**Ours beside theirs.**

| Setting | Published / biology | Ours (file:line) | Same or differs |
|---|---|---|---|
| Store | graded strength, error-driven; fast + slow stores | count, top texture wins (`hindsight_eye.py:141`) | differs: no value grading |
| Label | the thing pecked / tasted; delay 10–75 min tolerated | nearest ray at the meal (`hindsight_eye.py:130`) | same |
| First imprint | 1 pairing → 69–71%; chicks ~3 ingestions | 1 meal (`live_eye.py:39`) | same; 74% on food |
| Unlearning | suppression, counted in omitted expected rewards | deletion after 400 unfed decisions (`live_eye.py:109`) | differs: forgets what biology keeps |
| Sense ready first | Transporter: yes, frozen | empty at birth | differs: untested anywhere |
| Innate bias | chicks peck small 3-D things | none | differs: costs the ~950-decision wait |

**Known-answer check.** Candidate 1: E2c's handed arm must still read 4/5 beside it (the ceiling); the reset by SAC ± resets on DMC (IQM 501 vs 656; ~2 h a seed on a CPU kernel, our estimate). Candidate 2: Fetch curves only, no table number — its floor is the reflex's own 70 meals on worlds 1401–1408. The table: none at our size (NEC's 16.7% is at 1M frames).

**What the record does NOT answer.**
- Candidate 1 itself: E2c's cell, three arms — the sense's direction / a yoked table's (must fail) / handed (ceiling), 5 seeds, about E2c's cost. Prediction: 2–3 of 5 eat; yoked 0–1.
- A carried, frozen table (the Transporter form): one more arm. Prediction: 3–4 of 5 — then the loss is the empty start, not the 26%.
- Suppression against deletion, and a give-up that scales with his meal rate (ours is a fixed 50 decisions): box-minutes in `live_eye.cell`, no learner. Prediction: suppression ends the patience-50 failure and keeps the 2-of-8 repair.

**Not verified.** Williams & Williams (via Lesaint 2014), Rescorla-Wagner (memory); Hogan's "3 ingestions", Bouton (snippets); Krebs 1974, Yasuda 2012 (abstracts); UNREAL's and RCE's step counts; the VizDoom negative is figure-only, no numbers.

## 27. A ring of range rays under a replay learner, and a sparse reward whose explorer freezes (2026-11-25; serves J22's closed branch, the next eye row, Row B-6a / J23, the forge pool; answers INBOX `RESEARCH` Director 11-24)

Long form, every link and quote: `/data/jack-research/reports/sec27_lidar_eye_and_frozen_explorer_2026-11-25.md`.

**Question.** (a) How did the record feed a range row to a learner, and is h4's ±6-ray roll a valid DrQ augmentation? (b) What does SAC need when α reaches 0 before the first sparse reward (B-6a s3)?

**Already known**
- **No published goal-reacher reads a raw ray row.** Safety Gym: one 16-bin array PER OBJECT CLASS of closeness `max(0, 3 m − d)/3 m`, 0 = nothing, nearest wins; MLP 2×256, no conv (`safety_gym/envs/engine.py:993–1038`; Ray 2019 §4.1.4). ML-Agents FoodCollector: 7 rays × (one-hot tag + miss + fraction) = 49, MLP 2×128, 2M steps.
- **Replay learners on that encoding work, slowly.** OmniSafe PointGoal1: SAC 27.0 ± 1.5, TD3 27.3 at **3e6** steps (PPO 25.4 at 1e7). TD3 lidar navigator, MLP: 13 ± 7 % at 100k, 58 at 500k, 65 at 2M; 1-D CNN 55 (2210.04839).
- **Replay navigators pool hard, then MLP:** 10 beams (Tai 2017, 0.8M), 21 min-pooled sectors (Cimurs 2021, ≤ 400k), 1080 → 36 min-pool (Zhang 2020, SAC, 500k, ~90 %). Raw 1080 beams "fails completely" off its training map (NavRep).
- **DrQ's own rule:** an augmentation must be "optimality invariant", `Q(s,a) = Q(f(s,ν),a)` (2004.13649 §3.2). Rotation symmetry on record moves the ACTION too: `Q*(s,a) = Q*(gs,ga)` (2203.04439). RAD, walker 500k frames: crop 920, rotate 268, flip 223.
- **Critic-only conv encoder + sparse reward is the documented failure:** the "visual deadly triad" (2207.00986); "DrQ-v2 struggles to consistently solve Cartpole Swingup Sparse".
- **Shuffled never beats ordered on record:** Ant 2700 → 232 (2109.02869).
- **α → 0 on zero reward is SAC's dual, not a bug.** SBX `auto`: α₀ = 1.0, Adam on log α at 3e-4 (`sbx/sac/sac.py` L145–171). At the fastest possible fall α(10k) = e⁻³ = 0.0498; B-6a s3 measured 5.0e-2 — entropy stayed ABOVE target the whole time: he froze random, not still (inf). DrQ-v2 §4.4 dropped auto-α for "premature entropy collapse".
- **A zero seed on swingup-sparse is ordinary.** SB3 SAC, 20 seeds, 1e6 steps: white noise **377**, OU 608, **pink 730**; MountainCarContinuous 0 / 90 / 94 (Eberhard 2023, T.H.1); TD7 573 [333, 806] (MR.Q T.5). RL-Zoo's own sparse row: `ent_coef: 0.1` fixed + `use_sde` — the setting our row 3b passed with.

**Candidates**
- **A. Per-class closeness bins → the MLP he has.** 128 rays min-pooled to 16 bins per material class, `1 − d/8 m`, 0 = nothing; no running mean/std (already 0–1). Proven: Safety Gym, PPO 1e7, SAC 3e6. Weak: every published budget is 5–30× our pilot. Expect: little at 100k (13 % on record); apart from blind by 500k (inf).
- **B. Conv eye, roll removed** (or left–right mirror WITH the turn action mirrored), 3-step returns, τ 0.01. Proven on pixels only (DrQ Cup Catch 913 at 25k decisions). Weak: the triad; navigators found conv ≤ MLP. Expect: no better than A.
- **C. For the frozen explorer: correlated action noise.** Pink noise (drawn as one sequence per episode) or gSDE + fixed α 0.1. Proven: 377 → 730 on B-6a's own task. Needs an SBX port (the package targets SB3). An α floor alone keeps the same white noise (inf).

**Ours beside theirs**

| setting | published | ours | same / cost |
|---|---|---|---|
| ray encoding | closeness per class, 0 = nothing | `[d/8, scalar texture]` interleaved, miss = (1, 0) (`fast_sim.py:165–172`) | differs; no published success on ours |
| inputs | 16–49 per class | 256 flat, or 128×2 conv | 5–16× wider |
| augmentation | pixel shift, camera locked to body | roll ±6 rays = ±16.9° yaw, action unmoved (`conv_eye.py:122`) | NOT optimality-invariant (inf): it teaches that a turn does not matter |
| encoder signal | TD + shift; sparse → add aux loss | TD only | the triad's regime |
| n-step, τ | 3, 0.01 (v2) | 1, 0.005 | v2: 3-step "critical" |
| budget | 5e5–3e6 (DrQ-v2 sparse: 1.5M) | 1e5, one seed | under every published row |
| α | init 0.1 (DrQ); none (v2); fixed 0.1 (Zoo sparse) | auto from 1.0 (`brain_b.py:40`) | fine with reward; freezes without |

**Read from our own files this slot.** (1) h4's α stays 0.012–0.053 in all three cells (`j17_hunt_h4.json`): the forager is NOT a frozen explorer; that fault is B-6a's alone. (2) Whole-run meals/life: sighted 0.37 ± 0.13, blind 0.58 ± 0.14, shuffled 0.88 ± 0.29 (32–35 lives; one shuffled life ate 8): the "shuffled ate most" is inside two standard errors — no arm eats, none is ranked. (3) A rolled shuffled ring is still shuffled: the one arm the roll cannot hurt (inf).

**Known-answer check.** C: SB3 SAC + pink noise, MountainCarContinuous 0 → 94 (box-minutes, as row 3b), then swingup-sparse 730 at 1e6 (20 seeds; ≈ 1.5 core-h per 150k cell). A: SafetyPointGoal1 SAC 27.0 ± 1.5 at 3e6 — about a session a seed (inf).

**What the record does NOT answer**
- Does a ±6 roll flip the hand forager's turn? Box-minutes, no learner: his rule on rolled rows. Prediction: yes whenever food is inside ±17°, i.e. on every approach.
- Binned eye vs raw vs blind under B, same seed: 3 cells × 100k ≈ 1.8 core-h. Prediction: nothing eats at 100k; 500k is the first honest read. A new EYE, not an h5 — needs a ruling (B is closed on the wide eye).
- Pink noise on B-6a, 5 seeds × 150k ≈ 8 core-h. Prediction: zero seeds 1 → 0 of 5, mean in band; silent on win-then-lose (s1).
- Scalar id vs one-hot class, raw vs pooled beams under SAC: no published ablation.

**Not verified.** RAD's per-augmentation scores (heatmap text); steps-to-first-success anywhere (curves); the pink-noise paper's α and action repeat; DrQ-v2's entropy ablation (figure); SPR, DBC unread. `conv_eye.py`'s docstring cites two DrQ settings the config does not have (long form).

## 28. What a ray should say about WHAT it hit: a handed class, a stable look, or a code that moves between worlds (2026-11-25; serves J24's stop at (1), the INBOX lines JACK 07:10 + OUTSIDER 11-25, M3; plan parts "Eye" + "Learning to eat")

Long form, every link, table and the sub-agents' notes: `/data/jack-research/reports/sec28_what_a_ray_says_2026-11-25.md`.

**Question.** His eye codes each thing as a hash of its geom id (`w0.py:225`): three foods = three codes, each 0.01 from a wall's, re-dealt in every world. (a) What did published foragers' sensors return about identity? (b) What does a learner need when look→meaning is re-drawn each world? (c) Can an MLP carve a 0.01 slot from one scalar?

**Already known**
- **No published forager's ray returns a per-object code — 0 of 12 worlds read.** rllab Gather: two arrays, `apple_readings[10]`, `bomb_readings[10]`, `1 − d/range` ([gather_env.py](https://raw.githubusercontent.com/rll/rllab/master/rllab/envs/mujoco/gather/gather_env.py) L288–334). ML-Agents FoodCollector: per ray a one-hot over tags + miss + distance, 7 rays × 7 = 49 (`RayPerceptionSensor.cs` L214–233). Safety Gym: one geom GROUP per class, one cast per class; it never reads `geomid` (`engine.py` L973–991). Animal-AI 3: a tag per ray. No published success or failure exists for our sensor.
- **The same kind looks the same in every episode, everywhere.** Pixels too (ViZDoom, DMLab); Avalon switches food-appearance variation OFF (2210.13417). Integer ids are embedded, never read as a size (NetHack: 5,991 glyphs → 32-d each, 2006.13760 App. F).
- **Class in hand was still not enough for flat learners.** SwimmerGather **0.0 ± 0.0 for every algorithm at 25M steps**, AntGather −5.8…−0.1 of 8 (Duan 2016, T.1); HIRO AntGather 3.02 ± 1.49 at 10M (1805.08296 T.1). FoodCollector (PPO 1×256): 2M for reward 10.
- **Look→reward re-drawn per episode has only ever been solved with in-episode memory.** Harlow task (two random images, one pays): conv + LSTM, ~1e5 episodes × 32 threads, at ceiling in 43% of seeds (26% single LSTM) (Wang 2016, 1611.05763); 14 of 50 nets (Wang 2018). Same paper, goal re-drawn each episode: feed-forward A3C "unable to solve the task". Smallest: recurrent TD3/SAC, 64 units, 0.75–1.5M on toys (Ni 2021, 2110.05038).
- **Big agents fail at it too.** Alchemy: 156.2 against 145.7 for a random heuristic, ideal observer 284.4, > 5e8 steps — "a failure of meta-learning" (2102.02926).
- **A network learns smooth functions first.** Raw coordinate vs Fourier features on a text image (thin strokes): PSNR 18.40 → 30.47 (Tancik 2020, T.1); a value MLP needs 5× the epochs of a Fourier net (Yang 2022, 2206.04672).
- **Biology:** cone signals, no label; a kind keeps its signature from place to place; taste labels the look (bees: 1–3 rewarded visits). When looks are re-dealt: Harlow's monkeys, 344 problems.

**Candidates**
- **A. One stable look per KIND, a few 0/1 channels per ray** (floor food · water · rock · wall · panel), same in every world; nothing says which look feeds him. This IS ML-Agents' input: a one-hot tag is a colour with orthogonal channels (inf). Proven: FoodCollector 2M; pixels 1M–50M. Weak: 128 × (1 + K) inputs; no budget under 2M. Expect: apart from blind by 500k (§27).
- **B. The same looks pooled to 16 closeness bins per kind** (Safety Gym / rllab; J24 as written). Proven: SAC 3e6 (§27), HIRO 10M. Our lab's ruler: 16 bins 65 meals, 128 rays 55. Weak: fixes the pooling for him. Expect: as A, cheaper per update.
- **C. Keep today's code, add memory** (recurrent B, or the lab's live table as a sense). Unreliable with an LSTM at 1e5+ episodes; failed in Alchemy. Expect at 5e5 with memoryless B: an indiscriminate toucher at best (inf). Stage 3's question, not the instrument's.

**Ours beside theirs**

| setting | published | ours | same / cost |
|---|---|---|---|
| identity per ray | class array or one-hot; fixed table | one scalar, `(geom_id·0.37 mod 0.8)+0.1` (`w0.py:225`; `fast_sim.py:165–172`) | differs; no published case at all |
| same kind, same look | always | 3 foods = 3 codes; 23/23 worlds re-deal (`j24_class_probe.py`) | a Harlow problem per world |
| nearest non-food look | another channel | 0.01 = ~1/25 sd after `VecNormalize` (`pilot_b.py:462`) | a high-frequency slot, × 128 unshared rays |
| memory | LSTM/GRU wherever looks are re-drawn | none (MLP 2×256) | published feed-forward: fails |
| budget | 2M–25M | 1e5–5e5 | 4–250× under |

**Our own toy (one seed, supervised, clean labels — a pointer, not a row):** 37 codes from our formula, 4 foods, MLP 2×256: one-hot class 100% recall by step 250; scalar code 25–36% at 20,000 (`/data/jack-research/scratch_sec28C/code/toy.py`).

**Known-answer check.** None published for a scalar-coded ray. Nearest: FoodCollector 10 at 2M (Unity); AntGather 3.02 at 10M. Ours: the toy with 5 seeds, the real food ids of worlds 941–943, 200k steps and a third arm (kind look, K channels) — box-minutes. Pass line stated first: kind-look ≥ 99% recall within 10× one-hot's steps; scalar < 50%.

**What the record does NOT answer**
- One-hot kind vs a 3-number colour vs a scalar hue per kind: no ablation anywhere. The toy's third arm; prediction: both multi-channel forms pass, a scalar hue passes only if kinds are ≥ 0.2 apart.
- Does B's MLP read food's bearing from today's row at all? OUTSIDER E1 (~2 CPU-h). Prediction: < 10% explained in new worlds, > 80% with a kind look.
- A learner on a kind-look eye at our budget: J24 (2)–(6) unchanged. Prediction: sighted above blind; EATS at 500k unlikely (record: 2M+).
- Memory that finds food's look inside one life: unpublished under 0.75M, toys only. Stage 3.

**Not verified.** Tancik / Yang numbers: summarising fetch, not the tables. Menzel 1967, Harlow 1949, Cherkin 1969, Regan 2001: secondary sources. IMPALA's frames on DMLab-30; total steps for Harlow and Alchemy; AAI-3 foraging scores (plot only); PettingZoo Waterworld's sensor (404); any RL agent trained on AAI raycasts. More in the long form.

## 29. A from-scratch walker on a custom human-like body, on ONE free GPU: cost, shaping, failure modes, and the row to reproduce first (2026-11-26; serves ruling 119, stage 3's walking layer, M4; plan part "Body and movement"; answers INBOX `RESEARCH:` Director 11-26 06:40)

Long form (sources, configs, the 15-row reward table): `/data/jack-research/scratch_sec29A/notes.md` (scale, hardware), `scratch_sec29B/notes.md` (reward terms, failure modes), `scratch_sec29C/notes.md` (known-answer rows, software path).

**Question.** What does a no-mocap walker on a custom body cost with thousands of copies on one free T4, what shaping does it need, how does it fail, and which published body + number (≤ 9 T4-h) do we reproduce first?

**Already known**
- **Steps: 1.5–2×10^8, PPO, 8,192 copies, net 512-256-128.** MuJoCo Playground ([2502.08844](https://arxiv.org/abs/2502.08844)): Berkeley Humanoid 150M, G1 (29 DoF) / T1 200M; < 15 and < 30 min on two RTX 4090s; 106k–120k steps/s on one A100. **All use PD joint targets at 50 Hz around a standing pose; none uses torques.**
- **A torque humanoid on a Gym-style reward is faster:** Isaac Gym, 21 DoF, 4,096 copies: reward 5,000 in 4 min, 7,000 in ~17 min on an A100; **256 copies → ~2.7 h**; > 4,096 is slower, with worse gaits ([2108.10470](https://arxiv.org/abs/2108.10470)). MJX tutorial humanoid: 20M steps, 3,072 copies, ~6 min on an A100.
- **The only free-GPU measurement:** that tutorial on a Colab T4, 13–18 min, 5 runs (mujoco PR #1465) → a T4 is ~2.2–3× an A100's time. So 200M steps ≈ 1–1.6 h on a T4 **(inf)**.
- **PPO is not a safe default on every humanoid:** Brax's own paper: PPO did not solve its humanoid in 500M steps, SAC did in 5M ([2106.13281](https://arxiv.org/abs/2106.13281)). Playground's DM Control port (5 seeds, curve-read): HumanoidWalk PPO ~470 with seeds 100–720; SAC ~890 (840–920) at 10M; HumanoidStand PPO ~800 (620–870), flat under 100 until ~55M.
- **A custom body's first failure is memory, not learning:** a user's own humanoid in the tutorial ran out of memory on a T4 (406 possible contacts; fewer copies did not help). Fix: explicit contact pairs, 1 solver iteration (mujoco #2236).
- **Published failure modes, each with its fix:** velocity tracking alone → hopping on both feet (fix: a single-foot-contact reward or a gait clock; [2404.19173](https://arxiv.org/abs/2404.19173)); no air-time term → too-fast steps; no energy term → "high-frequency tapping" ([2111.01674](https://arxiv.org/abs/2111.01674)); no mirroring → one foot forward, one behind, seed-dependent (2610.08737, a 13-DoF custom body on MJX); torque + velocity reward → "entertaining but visually unsatisfactory gaits", seed-sensitive (Heess 2017).
- **A reward copied across bodies inverts:** Humanoid-v5's alive bonus (height ≥ 1.1 m) never fires on a 0.79 m body (2611.07679). Per new robot: retune reward weights, PD gains, randomisation ranges (2409.06366).
- **Off-policy at scale:** FastTD3 beats PPO on G1 flat (~31 vs ~22 at 1 A100-h), but a PPO-tuned reward gave it an unusable gait; FastSAC "unstable" ([2505.22642](https://arxiv.org/abs/2505.22642)).

**Candidates**
1. **PD-target velocity walker, Playground G1 recipe** — PPO; ~15 reward terms (tracking 1.0/0.75, air time 2.0, foot phase 1.0, pose, slip; 10% zero commands; pushes). Proven on five robots, 150–200M. Strength: takes the brain's command as input. Weakness: needs a PD layer, a default pose, foot sensors; scores are version-sensitive (G1 flat ~16.5 in one paper, ~22 in another). Ours: 1–2 T4-h a seed **(inf)**, if contacts are pruned.
2. **Torque walker, Gym/Isaac reward** — what his body is today. Proven to 7,000 in 17 A100-min. Weakness: unshaped gait; ~5,000 is standing (§16). Ours: 20–50 T4-min **(inf)**.
3. **Minimal shaped set on torques** (tracking + alternate-foot term + mirror + energy ramped in): **raced by nobody**.

**Ours beside theirs**

| Setting | Published | Ours | Cost |
|---|---|---|---|
| Actuation | PD targets, 50–100 Hz | 17 torque motors (`playground.py:102`) | no "zero action = stand"; add a fixed PD wrap or accept candidate 2's gaits |
| Integrator / step | Euler or implicitfast, 4–5 ms, CG ≤ 6 iterations | RK4 + PGS, 50 iterations (`assets/humanoid_full.xml:24`; `jack_env.py:353`) | **PGS does not exist in MJX**; RK4 costs several × — the GPU body is a new world (ruling 76 applies) |
| Contacts | 4–8 explicit pairs | every geom pair | out of memory on a T4 as-is (#2236) |
| Free GPU | A100 / 4090; T4 once | **Kaggle hands us a P100** (`gpu.py:192`) | see below |
| Brain rate | 5 Hz over a frozen 50 Hz walker, once (2603.00948) | 5 Hz | no ablation; torques degrade fastest at slow rates (Peng 2017) |
| Feet | contact sensors per foot | none | air-time/phase terms need them |

**Software path — the first risk.** JAX on a P100 is unproven: jax#33224 (open; read directly) shows `jax[cuda12]` 0.8.0 failing a convolution on a Tesla P100; MLP-only work is unreported. Playground's `main` is now Warp + torch; its JAX form is frozen at `playground==0.2.0`. Warp's PyPI wheel needs sm_75 (T4 yes, P100 no).

**Known-answer check.** Row W-1: Playground DM Control `HumanoidStand`, Brax PPO, config defaults (2,048 copies, nominal 60M — log the true count, the figure runs to ~88M), ≥ 3 seeds. Published ~800, seeds 620–870 (figure-read, ± 30 — the freezer re-reads the figure). Band: every seed ≥ 600 AND < 150 at 40M; control = zero-learning-rate twin. ~40–50 T4-min a seed **(inf)**. Fallback W-2: `HumanoidWalk`, Brax SAC, 128 copies, 10M: every seed ≥ 800; ~1.2–1.5 T4-h **(inf)**. **Before either: a 10-minute cell on the GPU Kaggle actually gives — `jax.devices()`, then a jitted, vmapped `mjx.step` of the humanoid at 2,048 copies, printing steps/s and peak memory.**

**What the record does NOT answer**
- Does MJX run on a P100 at all, and how fast? (The 10-minute cell. Prediction: MLP + physics run; 0.5–1× a T4.)
- Candidate 1 vs 2 vs 3 on ONE body: PD wrap vs raw torque, with and without mirror/energy. 9 runs ≈ 9–18 T4-h. Prediction: PD + alternate-foot term walks 3/3; raw torque hops or limps on ≥ 1 seed.
- A walker under a 5 Hz learned commander: no ablation in print. Prediction: holds.

**Not verified.** Every reward in the DM Control and joystick rows is read by eye from a figure; no paper tabulates a humanoid reward with its spread. An outside benchmark (SLM-Lab) gives PPO HumanoidStand 115 at 100M — it **contradicts** the ~800 and must be settled before W-1's band is frozen (**settled 11-27 in §30: read it before W-1**). PR #1465 and #2236's fix list: via a summariser. 2610.08737, 2611.07679, 2603.00948: read by one sub-agent, not cross-checked. Heess 2017's step count: not extracted. No P100 number for anything; no T4 run of a joystick task. Gait quality of the torque humanoid at 1e8+ PPO steps: nobody says.

**Ours — J28 cell 1 (Kaggle `jack-ladder-1795835472`, 11-28 03:11–03:29; raw `/data/jack-logs/body/mjx_timing.json`). FAILED before a step — no steps/s, no memory number.**
- GPU given: **2 × Tesla T4, 15,360 MiB** each. Versions installed: playground 0.2.0, **jax 0.11.1**, brax 0.14.2, mujoco/mujoco-mjx 4.0.1; IMPL `Impl.JAX`. **JAX does see both T4s** (`[CudaDevice(id=0), CudaDevice(id=1)]`).
- Error 1 (logged, non-fatal): `JaxRuntimeError: ALREADY_EXISTS: PJRT_Api already exists for device type cuda` — Kaggle's image ships a CUDA plugin and pip added a second (`xla_cuda12`).
- Error 2 (fatal): `brax/training/agents/ppo/train.py:756` → `AttributeError: jax.device_put_replicated is deprecated; use jax.device_put instead` — **brax 0.14.2 calls an API jax 0.11.1 has removed.** A version-pin mismatch of ours (unpinned jax), not a GPU limit. Next try: pin jax to the release brax 0.14.2 / playground 0.2.0 were tested on (their own requirements), one 10-minute cell.
- `RESEARCH:` walker venue — which jax/brax/playground triple installs on Kaggle's T4 image (CUDA plugin already present) and runs Playground PPO.
- **Box check, 12-02 (J33 (2), CPU scratch venv, removed after):** with brax 0.14.2 + playground 0.2.0 (mujoco/mjx 4.1.0), `jax.device_put_replicated` **works on jax 0.7.2, 0.8.3, 0.9.2** (deprecation warning only) and **raises on 0.10.0, 0.10.2, 0.12.1** (Kaggle died on 0.11.1). brax's PPO and `mujoco_playground` import and `WalkerWalk` loads on every version tried. **Newest passing = jax 0.9.2**; the cell's preamble now pins `jax[cuda12]==0.9.2, jaxlib==0.9.2, brax==0.14.2, playground==0.2.0, mujoco==4.1.0, mujoco-mjx==4.1.0, flax==0.12.6` (`52d4a1a7`, planted test). Re-run once: Kaggle `jack-ladder-1796243409`, pushed 12-02 20:30, log `/data/jack-logs/body/mjx_timing_1202.log`. The duplicate-PJRT error 1 is not addressed by the pin (one try only, ruling 124).

**Ours — J33 (2) re-run (Kaggle `jack-ladder-1796243409`, 12-02 20:30–21:15, billed 0.738 T4-h against 0.5 declared; raw `/data/jack-logs/body/mjx_timing.json`). IT RAN.** Timing only — no reward read, no seeds, nothing claimed about learning.
- **JAX runs: yes.** jax 0.9.2 sees `[CudaDevice(0), CudaDevice(1)]` (2 × T4); brax 0.14.2 PPO + playground 0.2.0 (`HumanoidStand`, `impl="jax"`, config defaults: 2,048 copies) trained to **49,152,000 env steps** with no error. The duplicate-PJRT warning still logs (Kaggle's cuda13 plugin 0.11.1 is skipped as incompatible) and is harmless.
- **Env steps a second: 25,531** (brax PPO training throughput incl. the learner, on device 0 only; the five post-compile 9.83M-step intervals took 660 / 386 / 386 / 385 / 383 s, steady at ~25.5k/s). **Compile + first eval: 871.6 s** (the first interval includes it). The paper's Table IV PPO figure is 91,927 steps/s on its own hardware → ours is 0.28× of it.
- **Peak device memory: 1,013 MB** (`peak_bytes_in_use`, device 0) of 15,360 MiB.
- **What this prices (inf):** W-1 as configured runs 88.47M steps → 88.47e6 / 25,531 ≈ 58 min + ~15 min compile ≈ **~73 T4-min a seed**, not §29's ~40–50 (inf). 3 seeds + the lr-0 twin ≈ 4.9 T4-h. W-1 stays unfrozen for §30's reason (nobody outside the authors has reproduced 795); this only says the venue works and what a seed costs.

**Ours — Row W-1 READ 12-03 14:50 (KNOWN_ANSWERS.md): REPRODUCES.** WalkerWalk Brax PPO, config unchanged, 88,473,600 true steps, Kaggle 2 × T4: seeds 0/1/2 final **972.3 / 971.9 / 970.6** (paper 965.9–972.3, mean 968.5); never-trains twin 30.0 (paper's untrained first eval 29.1–33.1). Wall ≈ 25–28 min a seed after install (1,473 s to the last eval on s1), far under the 73 T4-min priced above. **HumanoidStand beside (one seed, deciding nothing, 12-03 17:08): 531.3** at 88.47M — under 100 until ~65M (97.5 @68.8M), 202.5 @78.6M, 531.3 at the end, still climbing. That refutes §30's own expectation for this path ("~50 by `ppo.train` + Playground wrapper (#171), not 800"): our `ppo.train` + `wrap_for_brax_training` path shows the paper's late jump, starting a little later and ending short of ~800. Whatever #171 lacked, this kernel has; not identified.

- **12-04 (JACK, for `t201_mjx.md` OPEN 2/3): no published seed spread exists for PPO on the Brax/MJX Gym-style humanoid.** MJX tutorial: 1 seed (0), outputs stripped. Brax `training.ipynb`: humanoid preset PPO 50M, seed 1, saved output is ant's. Brax paper App. sweeps (2106.13281, `brax_ppo_long_reward.png`): top-20 hyperparameter configs, not seeds; humanoid untrained ~270, finals mostly 300–500, best ~780, "not solvable" with PPO at 500M. So a 5σ raw-return gate on that task has no published spread to be checked against.
- **12-04 03:30 (JACK, `t201_mjx.md` OPEN 3): HumanoidStand's 5σ gate, priced on the published seed lines themselves.** The 7 PPO seed lines of Playground Fig. 9 (2502.08844, vector-read, §30) put through T2.01's rule (σ = sample std ddof 1, random 9.63 ± 0.58 = ours): every 3-of-7 triple passes at 88.47M (35/35, worst z 6.0), 10/35 at 78.64M, 1/35 at 68.81M. Our Kaggle s0 tracks the two slowest published seeds to 78.6M, then ends at 531.3 — below all seven (625.8–851.1) — and with any two published finals beside it 0/21 triples pass. So the task is passable by the record only at ≥ 88.47M true steps, and our build's seed timing is the live risk. Script `/data/jack-research/scratch_t201_draws/draws.py` (inf: the arithmetic; the values are the figure's).
- **Ours — J41 pilot READ 12-05 14:25 (JACK; Kaggle 2 × T4, HumanoidWalk seeds 10/11/12 at 2 × 88.47M; raw `/data/jack-logs/body/t201_pilot/read.json`).** At the published 88.47M: 731.4 / 743.7 / 92.3 (mean 522, seed sd 373 — the published spread's late-seed problem, reproduced on our build; z 1.39 vs random 3.2 ± 1.5). Past the record: z 5.43 @118.0M, **9.02 @127.8M** (790 / 715 / 633), 16.3 @137.6M, 64.7 @176.9M (720 / 705 / 699, all three plateaued ~700). So PPO-HumanoidWalk becomes judgeable by T2.01's 5σ rule only past the published step count; T2.01's E = 127.8M by the pilot's rule. HumanoidStand s10 733.0 @88.47M — inside the published 625.8–851.1 (our s0 was 531.3). No published point past 88.47M exists to compare the tail with.
- **Ours — T2.01 ROW READ 12-06 13:40 (JACK; ledger PASS at `75c8cd52`, frozen `t201_mjx.md`; Kaggle 2 × T4, HumanoidWalk, Brax PPO unchanged, E 127,795,200).** Seeds 0/1/2: **746.4 / 769.7 / 750.3** (mean 755.5, seed sd 12.4) vs random 3.37 ± 1.80 (pooled n 384) → **z 60.4** (bar 5), every seed above random; the lr-0 twin 3.41 (z 0.02) does not clear → not VOID. Tighter than the pilot at the same E (9.02, sd 79): the late-seed problem did not recur on seeds 0–2. Published 88.47M is still the only outside point; ours is 1.44× past it.

## 30. W-1's band: does Playground's `HumanoidStand` PPO end near 800 or near 115? (2026-11-27; serves J28 cell 1, row W-1, stage 3's walking layer, M4; answers INBOX `RESEARCH:` Director 11-26 19:14)

Long form: `/data/jack-research/scratch_sec30A/notes.md` (paper, figure vertices, configs by version), `scratch_sec30B/notes.md` (the SLM-Lab row and spec), `scratch_sec30C/notes.md` (third sources; issue plot in `img/`), `scratch_sec30_extra/panels_final.txt` (all 25 panels, rough).

**Question.** §29's row W-1 quotes ~800 (eye-read) and an outside benchmark says 115 at 100M. Which is the published number, on which page, and can a band be frozen?

**Answer.** Both are real and they are different programs. The paper's number is **795.5 at 88.47M steps** (Fig. 9, p. 14). The 115 is another PPO implementation that never learned. **But nobody outside the authors has reproduced the 795, and three have tried** — so W-1 as written is not a safe known-answer row.

**Already known**
- **The paper: mean 795.5 at 88,473,600 steps; seed lines end 625.8 – 851.1** ([2502.08844](https://arxiv.org/abs/2502.08844) v1, Fig. 9 p. 14 — a vector figure, vertices read from the PDF stream, axis fit residual 0; no table of rewards exists anywhere in the paper). Caption says 5 seeds; the panel draws 7 lines.
- **The curve is a late jump.** Mean by eval (M steps → reward): 9.8 → 36, 19.7 → 46, 39.3 → 60, 49.2 → 70, **59.0 → 99** (seeds 71–125), 68.8 → 262, 78.6 → 629, 88.5 → 796. At the nominal 60M it is still under 100.
- **"60M" runs 88.47M** because the config's `num_resets_per_eval=10` makes Brax round up (9 × 10 × 983,040) **(inf)**. That key is absent from v0.0.4/v0.0.5 and from the paper's Table XII (p. 37), present from v0.1.0. Without it the same config stops at 61.9M — on the plateau.
- **The 115** (SLM-Lab `docs/BENCHMARKS.md` l. 802, run 2026-03-14): 114.86 = mean of 4 sessions (95–162) over the last ~10M of 100M frames, training-rollout returns. Flat all life (95 at 5M, 110 at 100M), policy entropy rising. Its own PPO: 1 unroll per update (61k transitions) where Brax uses 16 (983k), clip 0.2 vs 0.3, other nets, value normalisation, grad clip. Same code scores WalkerWalk 945, CartpoleBalance 968, CheetahRun 883; HumanoidWalk 47, HumanoidRun 19.
- **Playground's OWN script does not reproduce it.** Issue [#171](https://github.com/google-deepmind/mujoco_playground/issues/171) (closed, won't fix): `learning/train_jax_ppo.py`, 100M, 5 seeds, H100 → HumanoidStand **~50 at 105M**, smooth, no jump. Maintainer: the paper used `brax/training/learner.py`, which "repros locally" (no number posted); he could not find the difference. Issue #265: HumanoidWalk via a custom `ppo.train` → 20 where ~800 was expected, 10× the steps no help.
- **On-policy on this task has no other record:** original DM Control, A3C humanoid-stand **6.0 ± 0.1** at 1e8 (15 seeds); D4PG 946.5 (Tassa 2018, [1801.00690](https://arxiv.org/abs/1801.00690), table at 10^8).
- **Same paper, SAC:** 882.7 at 5M (seeds 776–928); 5,893 steps/s against PPO's 91,927 (Table IV p. 16).
- **Packaging (checked on PyPI 11-27):** `mujoco_playground` is **not a PyPI name (404)**. The package is `playground`; latest 1.1.0 (11-23) is Warp + torch, Python ≥ 3.12 — no `registry`, no `dm_control_suite_params`. The last JAX/Brax release is **`playground==0.2.0`**, whose humanoid defaults to `impl="warp"` (`humanoid.py:45`); the JAX path needs `config_overrides={"impl": "jax"}`.

**Candidates for the known-answer row**
1. **W-1 as written (HumanoidStand, Brax PPO).** One source, a figure; outcome hangs on an unidentified difference between two scripts and on a jump that starts after 59M. Expect at our budget: **~50 by `ppo.train` + Playground wrapper (#171), not 800.** A miss would not tell us whether our GPU path is wrong.
2. **W-1b: `WalkerWalk`, Brax PPO, same config.** Paper ~968, seeds 966–972 (rough read, `panels_final.txt`); SLM-Lab's different PPO 945 — two independent programs agree. Throughput higher than humanoid. Proposed band: every seed ≥ 900.
3. **W-2: `HumanoidWalk`/`Stand`, Brax SAC** (§29): 883–893 at 5M, tight seeds — but Brax SAC NaNs on DMC humanoids (issues #81, #153; open), ~5 h a seed on a T4 **(inf)**.

**Ours beside theirs**

| Setting | Published | Ours (`experiments/body/mjx_timing.py`) | Cost |
|---|---|---|---|
| Install | `playground==0.2.0` | `pip install … mujoco_playground` (:34) | **404 — the armed cell dies at install** |
| Backend | MJX `impl="jax"` (flag default in `train_jax_ppo.py:77`) | `registry.load(name)` (:42) → default `warp` | Warp needs sm_75: fails on a P100 |
| Trainer | `brax/training/learner.py` | `ppo.train` + `wrap_for_brax_training` (:54–55) | this is #171's path: ~50, not 796 |
| Copies | 2,048 (config) | config's own; J28's text says 8,192 | text only |
| Steps | 88.47M real | 10M (:19) — timing only | reward at 10M ≈ 25–36: says nothing |

**Known-answer check.** W-1b: `playground==0.2.0`, `impl=jax`, WalkerWalk, config defaults, 3 seeds, log true step count; band every seed ≥ 900; control = zero-learning-rate twin. ≈ 30–45 T4-min a seed **(inf: 60–88M at a T4's 1/2.5 of an A100)**. HumanoidStand is then run BESIDE it, unbanded.

**What the record does NOT answer**
- Which script difference makes the humanoid learn (`learner.py` vs `ppo.train`). 2 runs to 88M ≈ 1.5–2 T4-h. Prediction: `learner.py` jumps after ~60M on ≥ 1 seed; `ppo.train` stays < 100.
- Whether the jump survives 8,192 copies or a T4: nothing found.
- Fraction of seeds that never jump: 0 of 7 in one figure is all there is.

**Not verified.** The 88.47M arithmetic and "7 lines, mean of 7" are one reader's; my own rough pass over the same vertices found 5 HumanoidStand seed lines (625.8–841.0), so the seed count is open — the mean and the low seed agree. Other panels' values are that rough pass (axis frames not cleaned). #171's ~50 is read off a plot; the maintainer's "repros" has no number. DreamerV3, TD-MPC2, BRO, SimbaV2, FastSAC per-task tables: not opened. `learner.py` itself: not read.

## 31. Brain A's ceilings for lifelong growth, and the published fix for each (2026-11-28; serves the owner's SESSION question of 11-28, the forge's brain A rounds, M3, M7; answers INBOX `RESEARCH:` SESSION 11-28)

Long form: `/data/jack-research/sec31_ceilings/part{1_memory_language,2_horizon_curiosity,3_objective,4_capacity_plasticity}.md` (PDFs beside them). See also §6, §7, §2. Nothing measured by us. Short answer: four ceilings are measured (memory window, replay eviction, camera reconstruction under distractors, language without pretraining); two are weak (horizon, curiosity); lifetime capacity is unmeasured anywhere.

**Already known**
- **(1) Memory window is a cliff, not a slope.** R2I (2403.04253, Fig. 22): trained on 64-step sequences, episodes > 64 steps score **zero**; 256 robust; Memory Maze rises 64→128→1024 (Fig. 23). DreamerV3 learns BSuite memory gaps ≤ ~30 steps (R2I Fig. 3). TBTT (carried state), nearly free: Memory Maze 9/11/13/15 at 100M, 28.2/20.4/11.6/4.1 → 33.2/31.4/21.4/5.6 (2210.13383 Tab. 3; deter 2048); IMPALA beats both on big mazes. R2I (S5, 1024-step): 33.6/52.0/58.1/40.9 at 1.2–13.8 A100-days, MIT code; its actor went unstable on the drifting state.
- **(7) Language from scratch is out of reach at our size.** Dynalang (2308.01399, Tab. I.3): one-hot words from scratch only in HomeGrid (281M params, 50M steps, 3.75 A100-days) and LangRoom (vocab 15); Messenger/VLN-CE used **frozen T5** (pretrained: excluded). One-hot < T5 (Fig. 10); 10k vocab "fails to learn" (Fig. 9); the agent's own text pretraining (TinyStories) beat T5.
- **(3) Reconstruction IS Dreamer's learning signal; its cost is distractors.** DreamerV3 Fig. 6b: stopping reconstruction gradients collapses it. Natural-video DMC: DreamerV3 **83.6**, MuDreamer 517.0 (2405.15083 Tab. 2). R2-Dreamer (2603.18202): decoder-free, reward-free, ≈ DreamerV3, 4.4 vs 7.0 h a 1M run. Decoder-free needs an anti-collapse guard (MuDreamer w/o BN 689.5) and leans on reward heads (w/o: 505.4); MR.Q/TD-MPC2 lean on TD.
- **(5) Forgetting in Dreamer is the replay buffer and the actor.** Continual-Dreamer (2211.15944): FIFO forgets early tasks by 2–4M steps; reservoir "robustly mitigates"; bigger memory leaves hard tasks unsolved. ARROW (2603.11395, DreamerV3): short FIFO + long reservoir, less forgetting, some transfer cost. 2607.19749 (abstract): the model keeps, the actor loses.
- **(5) Plasticity:** only model-free evidence at 10^7–10^8: PPO on slippery-Ant 100M "degraded rapidly", continual backprop "minimal drop", L2 / shrink-and-perturb better (2306.13812, Fig. C.11). ReDo > resets ≈ weight decay (2302.12902); resets cause "brief collapses" (Nikishin). No DreamerV3 run past ~10^8 steps with plasticity metrics exists.
- **(4) Capacity:** DreamerV3 12M→400M "increases monotonically" and larger needs less data (Fig. 6c/d) — single-task. Progressive nets freeze (excluded). Plasticity injection (2305.15555): zero-output branch at 50M of 200M frames, +20% Atari. No world model has been grown.
- **(2) Horizon/hierarchy:** Director (2206.04114) solves Pinpad 6 where flat Dreamer fails, +20% compute; fails most MiniHack (THICK supp. F.3). THICK (ICLR 2024) ≥ flat Dreamer, gain grows with horizon. No DreamerV3 horizon ablation found. γ 0.997 already sees ~330 steps via the critic.
- **(6) Curiosity:** Crafter 1M: DreamerV2 10.0, Plan2Explore alone 2.1 (2109.06780). **Curious Replay** (2306.15934; priority = count + model loss, not a reward): DreamerV3 **19.4 ± 1.6 vs 14.5 ± 1.6**, 10 seeds; hurts sparse swingup. As a reward bonus: helps Crafter, hurts Minigrid (2503.21047). Needs + curiosity in a Dreamer: no numbers anywhere.

**Candidates** (ranked by evidence ÷ cost at our budget)
1. **Lifetime replay:** short FIFO + long reservoir, deaths/meals kept (§6). No gradient cost; aims at the measured failure. Risk: slower new learning if the long share is large.
2. **TBTT + window 64 → 256:** carry the GRU state across chunks; cost ≈ linear in length.
3. **Curious Replay:** reuses the model loss; +34% on Crafter; untested on a changing buffer.
4. **Continuous plasticity guard** (weight decay / ReDo / actor-only slow-copy reset), never a full reset of A's model.
Deferred: R2I (A100-days), Director/THICK, R2-Dreamer (only once the eye is pixels), growth (new research), Dynalang (pretraining or 10^8 steps).

**Ours beside theirs**
| setting | published | ours | costs |
|---|---|---|---|
| training window | 256–1024 for memory > 64 | 16 × 64 (`brain_a/rows.py:42`) | any dependency > 64 steps unlearnable |
| recurrent state | 1024 (smallest official), 2048 Memory Maze | 256 in `cores.py:87` dreamer-xs | 4–8× less memory capacity |
| replay | 2M FIFO forgets; reservoir fixes | in-world FIFO = run length (`in_world.py:173`) | no lifetime store yet |
| observation | camera + recon | 74-dim vector (`in_world.py:31-37`) | (3) not yet binding |

**Known-answer check.** Window: BSuite memory_len 30 vs 100 at window 64 — succeeds ≤ 30, fails 100 (R2I Fig. 3); CPU-minutes a length. Curious Replay: Crafter 1M 14.5 → 19.4 is GPU-days a seed — too dear; read at 200k vs our uniform twin, unbanded.

**What the record does NOT answer** (worth our compute)
- Does a 64-step window cap A in HIS world (e.g. remembered water out of view > 64 decisions)? 64 vs 256 + TBTT, 3 seeds: no difference until recall > 64 is needed, then 64 ≈ 0.
- Reservoir vs FIFO in a changing world: reservoir keeps an early skill FIFO loses by > 2M decisions.
- Needs + Curious Replay: sign unknown. Lifetime capacity: unmeasured anywhere; wait for the above.

**Forge lines (for FORGE_POOL.md, brain A; the Director enters them):** A-M1 replay short FIFO + reservoir (Kessler/ARROW) · A-M2 TBTT + window 256 (R2I Fig. 22, Pasukonis Tab. 3) · A-M3 Curious Replay priority (2306.15934) · A-M4 actor-only slow-copy reset (Hare & Tortoise; 2607.19749) · control: window 64 uniform FIFO, same seeds.

**Not verified:** Nature version of Dohare; LED-WM, LEXA, Choreographer, Dreaming, TIA, Iso-Dream and four others beyond abstracts (list in long form); R2-/NE-Dreamer figure-only; sheeprl 1m recurrent width not read; every "Expect" is inference.

## 32. Taste as a sense for Jack: what embodied learners do with a gustatory signal, what it costs, and whether it helps foraging over sight and touch (2026-12-02; answers INBOX `RESEARCH:` SESSION 11-28 09:40, the owner's "will he taste"; plan part "Learning to eat", seat Taste, TA.03, M3)

Long form: `/data/jack-research/taste_1202/` (A-D notes, PDFs). CTA biology: `FROZEN_VS_PLASTIC.md` §8.4, not repeated.

**Already known** ([V] read in primary text this pass)
- No published embodied agent we found has a separate taste channel: edibility arrives as colour + reward/energy (Ackley & Littman 1991; MFEC apples/lemons; Avalon's 10 fruits, no poison; Crafter ripe/unripe; Animal-AI green +d / red -d, paid at contact, no delayed effect in v1-v3) [V]. Minecraft rotten flesh (80% Hunger I, 30 s): no learner reported avoiding it [U by absence].
- Stanley, Bryant & Miikkulainen 2003 "dangerous foraging": pain/pleasure inputs fire 20 of 750 steps after eating, look uninformative, must taste one to know; NEAT pop 500: FIXED-weight nets solve 5/5 by gen 350, Hebbian nets only 3/5 in 500 [V]. Evolved one-trial avoidance, immediate signal.
- Beer & Chiel 2008: an Aplysia-style agent with a delayed "gut" reinforcement input, the nearest published delayed-sickness analogue [V].
- NetHack: tainted corpses kill 10-19 turns after eating; the 2021 winner (AutoAscend) avoids them by a HAND table (poisonous, acidic, age >= 50 turns); no neural agent reported learning it; GPT-4o (BALROG 2024) "often dies from rotten food" [V].
- Credit at our delay: gamma^150 = 4.6e-4 at gamma 0.95; with GAE 0.855^150 = 6e-11 [V arithmetic]. RUDDER tabular grid, delay d=100 (reward 150 steps late): 4,147 episodes vs MC 119,568, Q(lambda) 466,531 already at d=40 [V Table A1]. Synthetic Returns: delayed Catch 20/20 at 6e7 steps, IMPALA 13/20 at 2e8 [V]. TVT key-to-door (~450 steps): only TVT learned, ~1e9 steps [V/fig]. Ni et al. 2023: LSTM and transformer both fail at credit length 250 in a few M steps [V].
- Which cue binds to sickness is species-shaped: rats taste, quail colour, both ONE trial at a 30 min drug delay (Wilcoxon et al. 1971) [V abstract]; taste POTENTIATES a weak smell/colour cue (Rusiniak 1979; Rowe & Guilford 1996 chicks: colour aversion only with pyrazine) [V abstract/secondary].
- Positive taste learning: flavour + 16% intragastric glucose -> 74% preference by test 2 in rats (Sclafani) [V snippet]; salt appetite is sodium-specific (Richter 1936) [V secondary].

**Candidates**
1. **Dedicated associator (TA.02's `aversion.py`, seated by test, no arm held).** Bind a later illness to stored taste traces, once, by content. Proven: biology; in agents only evolved circuits (Stanley), a 2025 spiking preprint [abstract]. Ours: 0.983 avoidance after one trial, DQN null ate 196-218 toxic meals at zero discrimination. Weakness: its windows and routing are an innate structure. Expect: one trial, at any budget.
2. **Learned return redistribution in the brain (RUDDER / Synthetic Returns / TVT).** Learn which past state predicts the loss; move reward there. Proven at 1e7-1e9 steps (Atari, DM Lab). Strength: general, no taste-specific wiring. Weakness: many exposures, not one; fails >= 250 steps in Ni. Expect at 1M decisions: learns only if toxic meals are frequent (hundreds), never one-trial.
3. **Taste as a trunk input that potentiates the eye (`hindsight_eye` run backwards).** On illness, imprint the colour of what was eaten 30 s ago, gated by the taste trace (Rowe & Guilford). Proven: birds; never in an agent. Expect: only helps where looks differ; useless on plants.py's identical twins.

**What "remember the colour of what I just ate" already covers** (`hindsight_eye.py`, ruling 84): which COLOUR feeds, anchored at the mouth, 8 s back, positive only (.890 of looks at food). It does not cover harm, the 30 s delay, or identical-looking food; it is the quail half of Wilcoxon, the reward half of CTA.

**Ours beside theirs**
| Setting | published | ours | cost |
|---|---|---|---|
| taste channel | none separate; colour + reward | 5-d on ingestion, `plants.py:84-106` | differs; no prior to borrow |
| delay | NetHack 10-19 turns; Stanley 0; rat 1-6 h | 30 s = 150 decisions, `plants.py:132` | ours longer than any agent result |
| look of poison | Stanley uninformative; Animal-AI coloured | identical twin, `plants.py:24,111` | taste is the only bit |
| discount | TVT 0.96 + transport; SR 0.90 + SR | 0.95, no transport, `survival.py:63` | plain RL cannot reach 150 back |
| living world | n/a | NO taste, NO toxic food, `jack_env.py` | TA.03 has no venue; taste cannot be load-bearing today |

**Known-answer check.** Candidate 2: RUDDER's tabular grid at d=100, ~4,147 episodes vs MC ~119,568 (Table A1), CPU, minutes. Candidate 1: TA.02 is its own check (Bernstein-shaped choice). Candidate 3: none published.

**What the record does NOT answer (worth our compute)**
- E1 TA.03 in the world he lives in: toxic twin + taste into `jack_env`, taste ablated vs placebo. Predict: taste-off eats toxic at the safe rate; taste-on + associator cuts toxic meals >= 80% (inferred). CPU, one order.
- E2 Can a learned path replace the fast path? SR-style redistribution on the TA.02 fixture. Predict: >= 100 toxic meals to discriminate, never one; plain PPO at gamma 0.95 zero (DQN null agrees). CPU hours.
- E3 2x2 look predictive x taste on/off, toxic bites per life. Predict (Rusiniak, Rowe): taste-off fails only when looks are identical; taste-on learns a predictive look faster.
- E4 Flavour-nutrient preference no agent result.
- No agent has ever had taste ablated against sight-only: ours.

Counterpoint: Gallistel 2025 argues learning is time-scale invariant, with no eligibility windows [V abstract]; if right, candidate 1's windows are a modelling choice, not biology.

**Not verified:** Wilcoxon 1971 intakes/n/dose; Todd & Miller 1991; Gittleman & Harvey 1980; XLand, Polyworld food rules (from memory); Stout & Miller, Dayan CTA models (not checked); NetHack Fig. 9 counts; TVT steps (figure); 2025 spiking model; human flavour-nutrient (fragile: 2017/2020 nulls).

## 33. A readable band for brain A at its authors' current preset: DreamerV3 cartpole_swingup with an interval or per-seed values at ≤ 200K frames (2026-12-03; serves J33 / `prereg/a2_official.md` (DRAFT-BLOCKED, ruling 145), J14's named miss, M3; plan part "His brain"; answers INBOX `RESEARCH (JACK, J33 11-28 12:30)`)

Long form: `/data/jack-research/sec33_{A,B,C,D,E}/notes.md` (files, sha256, Nature supplement PDF, path scripts). Frames = env frames. Nothing below was measured by us unless it says "ours".

**Answer:** **yes, at 200K.** The Nature paper's DMC proprio runs ARE the current preset, and the supplement's curves are vector paths that can be read to about ±0.1. That makes a 200K band readable, at about 2.1 T4-h a seed (inf). There is no published point at 100K.

**Already known**
- **Nature 2025 (s41586-025-08744-2), Extended Data Table 2, "DMC Proprio" row:** model size 1M, replay ratio 1024, action repeat 1, 16 envs, 1M env steps, 1.5 GPU-days. Ext. Data Table 4 defines size 1M as hidden 64, 512 recurrent units, 4 codes. That is the repo's current `dmc_proprio` (since `f8817c4`); equating "replay ratio" with `train_ratio` is unverified. Methods: 5 seeds, mean ± 1 std.
- **Supplement MOESM1, Fig. 5 (p. 10, embedded vector `curves_dmcp.pdf`)**, Dreamer cartpole_swingup, read from the path coordinates (sec33_E). The curve has points every 40K only:

| env steps (= decisions, repeat 1) | mean | ± 1 std |
|---|---|---|
| 80K | 346.8 | 19.6 |
| 100K | 496.1 | 37.9 (**interpolated** between 80K and 120K, not a point) |
| 120K | 645.4 | 56.1 |
| **200K** | **811.4** | **29.4** (a real point) |
| 1M | 862.7 | (Table 5: 852) |

- **There is no Source Data deposit.** "Datapoints in the code repository" is false for proprio: the repo's `scores/` was last touched at `2411f7d` (2024-04), and its proprio file is still the 2023 v1 runs (18 tasks to 490K, S, repeat 2). Ours, on the (P−30K, P] window: 478.2 ± 22.6 @100K, 777.8 ± 21.3 @200K, which are `rows.py`'s bands. At the exact point P it reads 527.7 / 787.7.
- **The only v2-agent per-seed file ≤ 200K is from pixels:** `dmc_vision-dreamerv3.json.gz` @`2411f7d`, 10 seeds, frames at repeat 2. On our window: 529.3 (sd 140.8) @100K; 784.2 (sd 98.2) @200K.
- **TD-MPC2 `results/dreamerv3/cartpole-swingup.csv`** (`332f19e`, sha `e0aaa784…`): official code, S, ratio 512 (paper appendix), 3 seeds. The unit is **frames** (author replies in issues #45 and #59: the step count is multiplied by the action repeat). 100K: 637 / 719 / 674 (676.7 ± 40.8); 200K: 801 / 812 / 774 (795.6 ± 19.5). **The same S/512 recipe re-run reads ≈ 150 above the v1 file at 100K**, where our A2-v1S (610.0) and -enc (583.3) also read. At 200K it matches.
- **SimBa `results/dreamerv3.csv`** (`7d0358b`): 3 seeds, recipe not stated. 100K 746.8 ± 82.0, 200K 855.7 ± 11.5. The unit is UNRESOLVED (the code says frames; the curve overlaps the official one best at x × 1.8), so it is not pooled.
- **MR.Q** (12m/512, 10 seeds): 736 [591, 838] at 1M frames only. **EfficientZero V2** Table 1 "Proprio 50k" 527.7 is a copy of the v1 point.

**Candidates**
1. **A2-off read at 200K against Nature Fig. 5.** The current preset unchanged, official repo `e01491f` → our port. Band, if written in `rows.py`'s convention (mean ± 2 × spread): **811.4 ± 58.8 = 752.6–870.2** (inf; the paper's std is over 5 seeds, and whether it is sample or population is unknown). Cost: 1 gradient step per frame, so 200K steps; at our 25.9 steps/s (1m, T4, compiled) that is **≈ 2.1 T4-h a seed**, and 3 seeds + twin ≈ 6.5–8.5 T4-h. That fits the order's 3 T4-h-a-seed rule, which the 1M read (10.7 T4-h) did not.
2. **A 120K point as well** (645.4 ± 56.1, band 533–758 by the same convention, inf): it comes free inside the 200K run and catches a slow start. It is wide and sits on the steep part of the curve.
3. **Keep v1 S/512 as A2-v1S's reference, with TD-MPC2 beside it.** The two disagree by 3.7 sd at 100K, so a "MISS ABOVE" at 100K on that recipe is weak evidence of a build fault (inf). That is a prior, not a reread.

**Ours beside theirs (A2-off vs Nature)**
| setting | Nature Fig. 5 | ours | same? |
|---|---|---|---|
| code | official JAX | sheeprl `dreamer_v3_5` port (`rows.py:74`) | port vs official |
| size | 1M | 1m (A2) | same |
| train ratio | 1024 | 512 (`rows.py:78`) | **differs**: set 1.0 for A2-off |
| repeat | 1 | 2 (`rows.py:63,77`) | **differs**: set 1 |
| envs | 16 | 4 (`rows.py:77`) | differs; changes the batch timing, not the ratio |
| x axis | env steps = decisions | `algo.total_steps` = decisions | 200K → total_steps 200,000 at repeat 1 |
| score | 40K-binned curve (binning vs smoothing unverified) | 30K window | a reader must match the 40K bin (P−40K, P] |
| seeds | 5, mean ± std | 3 + twin | a 3-seed mean against 5-seed spread: say so |

**Known-answer check:** for the official code, Fig. 5 at 200K is the check (811 ± 29). Our port is held to the same band. Wall-clock is about 2.1 T4-h a seed (inf from our 1m speed; the current preset's 16 envs untimed). No CPU-kernel version exists: on the box CPU at 0.19 steps/s, 200K steps is about 12 days.

**What the record does NOT answer**
1. **The 100K point for the current preset.** It is not plotted, so nobody knows it. Our A2-off run would be the first; predict 400–600 (interpolation 496 ± 38, the curve steep).
2. **Whether the Fig. 5 std is over seeds of 40K-binned means.** A 3-seed run cannot settle this; read it as written.
3. **Why the v1 file reads low at 100K against TD-MPC2's re-run of the same recipe.** Not worth compute; it bears only on how strong J14's "ABOVE" miss is.
4. sheeprl / NM512 / r2dreamer / openrlbenchmark files: unchecked.

**Not verified:** "replay ratio" = `train_ratio`; std sample vs population, and binning vs smoothing; the 16-env timing; that the 2024 pixel file used the 12m/512 preset; whether TD-MPC2's ×repeat post-processing was applied to the DreamerV3 file itself; SimBa's unit; the papers agent C named from memory (SimbaV2, BRO, MAD-TD, TWISTER, STORM…; not read).

## 34. AdamW weight decay on a SAC learner's actor and critics, with NO resets: the published value, and what it does alone (2026-12-14; serves J52 Scout N1 / `P7` (ruling 215), `FORGE_POOL.md` "No prior … weight decay on the critic", M3; plan part "Learning to eat")

**Question.** What AdamW weight-decay value have published SAC-class learners used, at what lr and in which convention? With no resets, does decay alone keep plasticity on a long single-task run? Long form: `/data/jack-research/p7_adamw_sac/` (A, B, C notes).

**Already known**
- **Convention:** optax `adamw` and PyTorch `AdamW` both multiply decay by the lr, so each step shrinks the weights by lr·wd. `mask=None` decays every parameter, including LayerNorm and biases (installed `optax/_src/alias.py`).
- **SimBa** ([2410.09754](https://arxiv.org/abs/2410.09754), code `sac_simba.yaml`, Table 7): wd **1e-2** on actor and critic at lr 1e-4, so lr·wd = **1e-6**. No mask, update-to-data ratio 2, no resets.
- **Li 2023** ([2304.10466](https://arxiv.org/abs/2304.10466), App.): wd **0.01** on the critic only, on weight matrices only (no biases, no LayerNorm, no last layer). Good on DMC, "poor" on Gym.
- **SimbaV2** ([2502.15280](https://arxiv.org/abs/2502.15280), code): **dropped** decay (plain Adam) in favour of l2-normalised weights.
- **1e-4 is the library default, never a tested setting.** BRO (code `bro_learner.py:184`), MR.Q (`MRQ.py:55`) and SBX `SimbaSACPolicy` (`sac/policies.py:180`) all inherit 1e-4 at lr 3e-4, so lr·wd = 3e-8. BRO runs it *beside* resets. BBF: 0.1, LN/biases masked, with resets.
- **Decay alone is weak on SAC.** Nauman 2024 ([2403.00514](https://arxiv.org/abs/2403.00514); 2×256, lr 3e-4, DMC + MetaWorld, replay ratio 2/16, 10 seeds, 1M steps): "generally low performance when used alone", "high synergy with full-parameter resets". Value not printed.
- **In value RL with LayerNorm, L2 did nothing.** Lyle 2024 ([2402.18762](https://arxiv.org/abs/2402.18762)), C51 on Atari, L2 {1e-3, 1e-5, 1e-7}: "does not benefit"; "only adding L2 … insufficient". Lyle 2024b ([2407.01800](https://arxiv.org/abs/2407.01800)): on LayerNorm nets decay is an effective-lr change ("dramatic performance degradations often induced by weight decay").
- **Where decay alone works, it is SGD or on-policy.** Dohare ([2306.13812](https://arxiv.org/abs/2306.13812)), PPO on slippery Ant over 100M steps: PPO+L2 "substantially better". 2612.17786 is supervised with **SGD**: 1e-5 held 10/10 runs over 2,000 tasks, but **1e-4 with the head never reset collapsed 10/10** (median delayed 107 → 528); the authors say decay "may only delay".

**Candidates** (P7's value; one is raced, chosen before the freeze)
1. **`weight_decay=1e-2`, no mask, actor and critics (SimBa's printed value, copied).** At our lr 3e-4, lr·wd = 3e-6: weights shrink ×0.86 per 50k updates and ×0.05 over 1M. That is 3× SimBa's per-step rate and the same as Li's. The only deliberate published SAC value. **Recommended.**
2. **`weight_decay=3.3e-3`**: SimBa's per-step shrink (1e-6) matched at our lr. ×0.86 over a 150k S rung: likely reads as the base.
3. **`weight_decay=1e-4` (what `pilot_b.py:348` hands today: optax's default):** lr·wd = 3e-8, so ×0.97 over a whole 1M life. That is **token decay; not a candidate**. Note: J17's h1 (`WORLD_CARD.md:730`) ran exactly this, so its loss says nothing about weight decay. (N1 might-lose 3 cleared.)

**Expect at our budget:** P7 **below K1** at rung S, near the B base (the no-reset collapse) or a partial delay. Nauman's "weak alone" is the closest setting on record. Our critic already has LayerNorm, the case where Lyle found L2 inert. No source predicts the 0.9 vs 0.0 rescue without wipes.

**Ours beside theirs**

| Setting | Published | Ours | Same? |
|---|---|---|---|
| decay value | 1e-2 (SimBa, Li); 1e-4 only as default | 1e-4 if unchanged (`pilot_b.py:345-369`) | **differs ×100**: set `optimizer_kwargs` |
| lr | 1e-4 SimBa; 3e-4 Nauman | 3e-4 (`make_b`) | lr·wd is what to match |
| nets decayed | SimBa both; Li, Nauman critic only | both (sbx uses one `optimizer_class`, `sac/policies.py:101,117`) | actor decay untested alone |
| LayerNorm | SimBa all nets; Nauman tested | critic only: **sbx's SAC actor has no LayerNorm** (`common/policies.py:147` critic path) | actor decay = plain shrink, no scale-invariance |
| masked params | Li, BBF mask LN and biases; SimBa none | none (optax `mask=None`) | the critic's LN gains shrink toward 0 |
| resets | BRO, BBF, Nauman's best: with resets | P7: none | the whole bet |
| replay ratio | 2 (SimBa), 2/16 (Nauman) | 1 (32 updates every 32 steps) | less over-fitting to regularise |
| task | DMC episodic | one continual life, 1M | off the map |

**Known-answer check.** **No decay-only known answer exists.** SimBa's DMC gain (Table 12, 500k, 10 seeds: Pendulum Swingup 824.5 vs SAC 476.6; Cheetah Run 815.0 vs 716.4) mixes decay with residual blocks and RSNorm, so it cannot price decay. What a worker can check in minutes: build the AdamW optimizer with lr 3e-4, wd 1e-2 and feed it a zero gradient. After N updates the parameter norm should be exactly exp(-3e-6·N) of its start (×0.9970 at 1k), and a run with the kwarg dropped should read ×0.99997. Catches a silent fall-back to 1e-4.

**What the record does NOT answer** (the only things worth our compute)
1. **Is decay alone a reset-free rescue on replay SAC at ratio 1?** That is P7 at rung S, one line, S seeds, one P-line's price. Prediction: below K1, within the noise of base B.
2. **Is our collapse a weight-norm runaway at all?** Log the actor and critic norms on base B and on K1 (free if checkpoints exist). If the norms are flat, decay has nothing to fix (Lyle C51), and P7 can be dropped without running it.
3. **Decay + K1** (Nauman's synergy): two changes, round 4's if P7 fails.

**Not verified:** Nauman's and Dohare's decay values; Li 2023's lr; whether SimBa's code masks LayerNorm, Nauman's scores (figures only); Elsayed 2024 unread; any CPU timing of SBX SAC on DMC. The shrink factors and the "×100" are our arithmetic from the convention, not printed numbers.

## 35. A wide sight block beside a few body numbers: the SAC-AE/DrQ trunk, inputs that carry only noise, and the smallest published egocentric foragers (2026-12-15; serves J53's "width/scale is the fault" branch, the sitting's trunk-arm ruling, M3, M5; closes the gaps of INBOX `RESEARCH:` Director 12-15 after §5)

Long form: `/data/jack-research/j53_trunk_1215/` (`A_trunk.md`, `B_noise.md`, `C_small_foragers.md`).

**Already known**
- **ANF, Grooten 2023 ([2302.06548](https://arxiv.org/abs/2302.06548), LaTeX tables):** MuJoCo, SAC/TD3 [256,256], 1M steps, 5 seeds, i.i.d. N(0,1) dims appended to the state at noise fraction 0.8–0.99 (HalfCheetah 17 → 1700 inputs at 0.99). Dense SAC/TD3 "unable to learn a decent policy" at 0.98; TD3 at 0.9: Humanoid 817 vs ANF 4968, Walker 3555 vs 4622. SAC HalfCheetah at 0.98: 6124 vs ANF 9250 (dense ×0.66 of ANF). N(−2,1) noise: SAC 419 vs ANF 5048. Dense arms had weight decay 2e-4.
- **2506.00563 (2025, tables):** state DMC, 20 tasks, SAC with a 50-d MLP encoder, ~2M steps, 12 seeds: mean 701 (2 noise dims) → 568 (128 dims); hard tasks ×0.40 (finger/turn_hard 689 → 278). Louder noise hurts more (m=32: σ 0.2 683, σ 1 653, σ 8 502). A self-predictive/metric loss (SimSR) is flat (821 → 847). **A 50-d bottleneck is already in this SAC and it still drops.**
- **Senapati & Hanna, RLJ 2026 #113:** DMC + 40 distractor inputs, SAC/TD3, 1M; a learned sigmoid input mask "closes the gap" to the oracle (figures).
- **The trunk itself** (official code, read): SAC-AE `encoder.py:31-32`, CURL, RAD, DrQ `drq.py:32-33`, DrQ-v2 `drqv2.py:74-75`: flatten conv → Linear(→50) → LayerNorm → tanh; the actor's loss is detached from the convs (SAC-AE `sac_ae.py:341-343`, DrQ-v2 `:256`). SAC-AE: detaching the actor "improves results considerably" (Fig. 4b, curves). **No ablation of the LayerNorm, the tanh or feature_dim exists on record.** All five are pixel-only agents trained WITH random shift; A-LIX ([2207.00986](https://arxiv.org/abs/2207.00986)): DrQ-v2 without shift "fails to make consistent progress" (Cheetah Run).
- **Wide-beside-narrow fusion:** raw concat (Rudin 2021, 2109.11978) or MLP/GRU compression first (Agarwal 2022, 2211.07638) — never measured against each other.
- **Smallest egocentric foragers:** ML-Agents FoodCollector, ray sensor, PPO and SAC configs `max_steps 2e6`, nets 128×2 (official yaml); Animal-AI 3 ([2312.11414](https://arxiv.org/abs/2312.11414)) foraging from 64×64 pixels, PPO and DreamerV3-XL **1M steps**, both above random (one food kind; scores in a figure). **Every published ray forager hands the kind over as a one-hot per ray** (ML-Agents `RayPerception.cs`; Animal-AI raycasts; Udacity Banana 37-d state, inferred). Its camera variant "does not train" on the default settings (docs).

**Candidates (for the sitting's arm)**
1. **Sparse input layer, ANF** — first layer 80 % sparse, every 1000 steps drop the 5 % smallest weights, regrow as many at random. Proven: MuJoCo SAC/TD3 1M at up to 0.99 noise, beats dense "by a large margin". Weakness: never on rays/pixels, nor at 300k. Expect: N back near Z; NB unknown.
2. **Learned input gate** (RLJ 2026) — one sigmoid per input. Closes the distractor gap at 1M (figures only). Cheapest: 1152 parameters.
3. **SAC-AE/DrQ-v2 trunk (the named fix)** — Linear(1152→50)→LN→tanh before concat with body numbers, actor detached. Cuts the eye's input share ~99 % → ~80 % and bounds its scale, but stays dense: it must learn to ignore noise through the same failing TD gradient; 2506.00563's SAC has such a 50-d bottleneck and still loses ×0.81 (×0.40 hard tasks). Never validated without shift augmentation (ours has none).
4. **Self-predictive loss** (SimSR-type) — flat under noise (2506.00563); a bigger build.

**Ours beside theirs**
| Setting | published | ours | cost |
|---|---|---|---|
| noise fraction | 0.8–0.99 (ANF) | ≈ 0.99 (1152 of ~1164; `e2b_why_blind.md:33`) | same regime as ANF's failures |
| steps | 1M (ANF, RLJ), 2M (DMC) | 300k a life | 3–7× fewer: the drop should be at least as large |
| drop | SAC ×0.66 of ANF at 0.98; ×0.40–0.81 DMC | N ×0.31–0.48 of Z (§11) | **the size the record predicts — not a pipeline fault** |
| input norm | none / raw | VecNormalize per input: noise = signal loudness | σ sweeps say louder noise hurts more; untested per input |
| trunk | 50-d LN+tanh, pixels, with shift | none (`conv_eye_s.py:1-10` "no extra projection") | named fix is unvalidated in our regime |
| kinds | one-hot per ray, every ray forager | 8 hashed name bits (`jack_env.py:303`) | no published learner tells kinds from a hashed code |
| net | [256,256] ReLU | [256,256] + LayerNorm | LN mixed (2506.00563) |

**Known-answer check:** ANF's HalfCheetah SAC at noise 0.98 (6124 dense vs 9250 ANF, appendix table), 1M steps — wall-clock on a free CPU kernel NOT measured (a timing cell first); a 300k cut shows only the direction (no published 300k number). Our own cheaper anchor: the kind eye `bins16` (80 wide) eats 20/20 (J32) — any width fix must leave it eating.

**What the record does NOT answer (worth our compute)**
- E-T: on the N arm, which of {trunk, gate, ANF} brings late meals back to ≥ 0.8 × Z at 300k? Run each on N FIRST (it has nothing to learn, so it isolates filtering from seeing): 3 seeds × 3 arms ≈ 9 CPU-cells at ~10 dec/s ≈ 8 h each. Prediction: gate and ANF ≥ 0.8 × Z; trunk ×0.5–0.7.
- E-K: the winner on NB vs the `kind` row128 eye (768 wide, one-hot) — whether hashed bits or width is the remaining fault. Prediction: kind-row eats, NB does not at 300k.
- VecNormalize makes each noise input as loud as a body number: an eye scaled ×0.2 is one cheap arm.

**Not verified:** ANF's no-noise baselines and static-sparse curves, RLJ 2026, R2N, MaDi numbers (figures); the condition under 2506.00563's LayerNorm table; Udacity Banana's episode length and one-hot layout (inferred); Animal-AI scores (figure); ML-Agents step semantics (multi-agent); not read: Sample Factory, Crosby 2019/20; not found: MiniWorld/MiniGrid-pixels steps-to-solve, health gathering at 1–5M.

## 36. The venue: what makes a foraging world pay for memory and for planning, and how to tell before buying seeds (2026-12-22; serves J63 / `prereg/stage2_venue.md` V4–V5, the brain race, M3; plan parts "His world" + "Memory and sleep")

Long form: `/data/jack-research/sec36_venue/{A,B,C}/notes.md` (theory; learners; planning), toy model `toy/toy.py`, `toy/dials.txt`. [E] read off a figure by eye, [F] taken from figure vector data, [T] text or table, (inf) ours.

**Question.** Which dial opens J63's gate, and would a pass mean a learner can win there?

**Already known**
- **Told where and when beats naive search 3.7–6×, but beats a forager with eyes or half the map only ≈ 1.3–1.4×.** Robira 2021 [T] ([PMC8456140](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8456140/)): places alone 1.4–1.9× naive, ripeness a further ≈ 3×. Bracis 2015 ([PMC4542208](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4542208/)): memory 0.43, reactive 0.27, random 0.18; recomputed from their files, median 1.28–1.44× reactive.
- **Few sites = supply-limited.** Janson 2019 ([fevo.2019.00125](https://www.frontiersin.org/articles/10.3389/fevo.2019.00125)): timing adds 1.15× at 8 sites, 1.54× at 32.
- **Closest learner result, Morris water maze** (Yang & Nguyen 2021, [2110.12628](https://arxiv.org/abs/2110.12628), 5 seeds) [E]: recurrent SAC / plain SAC 55 / 26 at 100k steps, 87 / 30 at 500k; told 106. Goal invisible, fixed, revisited many times; x, y GIVEN.
- **A clock can pass for memory** ([2610.33816](https://arxiv.org/abs/2610.33816)) [T]: LSTM 95.0, none 65.1, none + clock 91.7.
- **Big mazes need not need memory:** ForagerSim ([2610.26395](https://arxiv.org/abs/2610.26395)) [T]: Memory Maze's 15×15 layout, as object search, is solved by memoryless policies. Avalon, 10M: memory agents no better than plain PPO.
- **World model against memory learner at ≤ 5M steps:** Memory Maze 9×9, 5M: DreamerV2 17.2, IMPALA-LSTM 6.9 [F]; at 13×13 the lead has reversed by 100M (21.4 / 27.5) [T]. MiniGrid, 20 sparse tasks, 4M: R2D2 0.48, **the same R2D2 + a next-observation loss 0.92** (Ni 2024, [2401.08898](https://arxiv.org/abs/2401.08898)) [F]: the prediction loss alone, without imagination, may be the gain.
- **Planning over nearest-first:** 1.84× in Forager ([2605.01131](https://arxiv.org/abs/2605.01131): oracle 1.42, nearest 0.77) [F], where one food is worth 30× the other. With 2–3 EQUAL regrowing foods only 1.00–1.25× (inf, C's geometry; our toy 1.18).
- No published minimum oracle/baseline ratio was found.

**Our own records beside this (inf)**
- **P is not a planner.** It walks to the nearest ready food it is told of (`e1_planner_ceiling.py:41`): it is already the scout's "N". P/R measures finding, so passing (a) says nothing about brain A's imagination.
- Time to find a ready food, V1: P ≈ 24 s, R ≈ 116 s, W ≈ 410 s, each on top of 50 s of regrowth. That shared wait squeezes the ratios; **slower regrowth (V2) works against the gate.**
- Blind finding time = area / (2 × reach × speed). **Spacing foods inside the same room does not enter it.** Toy, fitted on P and W only: reactive at 2.5 / 1.5 / 1.0 m = 3.03 / 2.04 / 1.57 (measured 2.40 / 2.18 / 1.33); it fails at 8 m (6.35 against 3.18), so trust it for short sight only.

| toy world | P/R | M/R | R/W | P/W |
|---|---|---|---|---|
| today's room, sight 1.5 m | 3.3 | 3.2 | 2.4 | 7.9 (measured 6.2) |
| V5: same, foods ≥ 4 m apart | 3.2 | 3.2 | 2.3 | 7.6 |
| **room 18 m a side, sight 2.5 m** | **4.0** | **3.7** | **3.6** | **14.3** |
| same, regrowth 25 s | 4.9 | 4.4 | 4.6 | 22.3 |

A second fit (part A) is more cautious: P/W 8.4 at 14.7 m, 10.4 at 17 m. M here is an ideal table and food stays put; the real M got ≈ 10 % of the V1 gap, with foods he shoves.

**Candidates**
1. **V6: a bigger room (≈ 18 m), sight 2.5 m, food that stays put, regrowth ≤ 50 s.** Strength: the dial that opens (a), (b), (c) together with room to spare; both fits agree on the direction. Weakness: first meals get rarer for a learner (blind rate halves). Needs a `jack_env` option for `arena_size` (`playground.py:127`) and re-checked spawn grid (`w0.py:113`, 25 points an axis).
2. **V6 + one rich, slow food.** The supported way to pay for PLANNING (1.26–1.43× at 5× worth, inf); needs a worth ruler, not a meal count. No world-model learner has been run on such a world. **12-23: those are over nearest-first; over the best simple RULE a told planner gains at most 1.24× in 36 such rooms (toy; `prereg/stage2_venue_planner.md`).**

**Ours beside theirs**
| Setting | Published | Ours | Cost |
|---|---|---|---|
| Position | x, y given (water maze) | none: no place, heading or turn rate in his body sense (`w0.py:303`), only walls in sight; M is TOLD place and yaw | **M can pass where no learner could** |
| Training window | whole 200-step episode | B-mem 128 decisions = 26 s (`s2_mem.py:42`); A 64 (§31) | shorter than ONE regrowth (251) |
| Goal | invisible until touched, fixed | seen at 2.5–8 m, shoved | looking replaces remembering |
| Controls | clock; state erased each step | scrambled places | add both |

**Known-answer check.** Water maze, 2-D point, B and B-mem; expect ≈ 26 / 55 at 100k, 30 / 87 at 500k. Theirs: 2.6 h / 13.5 h on an RTX 2080 at 500k; our CPU time is unmeasured, so a timing cell first, and stop at 200k (30 / 79). A miss blames the learner, not his world.

**What the record does NOT answer**
- E1. Smoke V6: P, R, W × 2 seeds × 20k decisions, ≈ 0.2 kernel-h after the build. Predict P/W 8–11, P/R ≥ 3, R/W ≥ 2. P/W < 7 kills it. Then the gate, 25 cells ≈ 1.3.
- E2. M with only his own senses (place summed from felt speed) against M told: 10 cells ≈ 0.5 kernel-h. Predict most of M's gain is lost without a sense of turning. If so, a felt turn rate (the inner ear) comes before any memory race.
- E3. B-mem on the water maze with windows 200 and 128 / 32, plus B + clock and B-mem erased each step. Predict 200 reproduces and the clock does not help (the place is random).

**Not verified:** all [E] values; which config made the water-maze figure; Grove 2013 and Riotte-Lambert 2015 (abstracts only); every (inf) row. **Not found:** memory against none at ≤ 3M steps on food that regrows in place; DreamerV3 against recurrent SAC at ≤ 5M on any task.

## 37. Knowing where he is: how a learner that is told neither place nor heading finds its way back to food (2026-12-23; serves J63 / `prereg/stage2_venue_own.md`, `stage2_venue_v7.md`, `watermaze.md`, M3; plan parts "Memory and sleep" + "Other senses" + "Eye")

Long form: `/data/jack-research/sec37_place/{A,B,C,main}/notes.md`. [T] text or table read in the source, [A] abstract only, [E] off a figure by eye, **[P]** measured by us today (no learner, no meals counted), (inf) reasoning.

**Question.** Told his place and heading, remembering pays 2–3 × (J63). His own senses lose him by 11–28 m in 50–100 s. What fixes that, cheapest first?

**Already known**
- **Without a sense of place, learners fail.** Datta 2020 ([2009.03231](https://arxiv.org/abs/2009.03231)) [T], success at walking to a given point: place + heading told 0.948; learned odometry, summed and fed in, 0.535; a fixed action-to-motion table, summed, 0.311; nothing 0.099 (≤ 60M steps, on an eye pre-trained ≈ 2.5B).
- **Helper losses: the target matters.** "My last motion" added nothing (0.090); "where the goal is from me" 0.192 [T, Datta]. Memory Maze, 100M: the same kind 21.4 → 37.3 ([2210.13383](https://arxiv.org/abs/2210.13383)) [T]. Both use true places as labels.
- **A plain GRU is a weak place memory.** Given exact motion, it loses landmarks after ≈ 8 looks [E]; one extra multiplicative term: navigation success 61.0 → 75.2 % ([2506.05997](https://arxiv.org/abs/2506.05997)) [T].
- **A turn sense must report the whole turn since the last look.** At 3.9 rad/s, 20 Hz snapshots leave 5.4–10.9° of tilt error, 120 Hz 2.8–3.1° ([PMC6163690](https://pmc.ncbi.nlm.nih.gov/articles/PMC6163690/)) [T]. Turns merged down to 10 Hz equal 1600 Hz ([PMC11991382](https://pmc.ncbi.nlm.nih.gov/articles/PMC11991382/)) [T].
- **Coarse eyes suffice if they see FAR.** Best at 100–1,000 pixels, distant things help more than near ones ([PMC4722065](https://pmc.ncbi.nlm.nih.gov/articles/PMC4722065)) [T].
- **Walls that look alike confuse.** PPO + GRU, 12 rays, 3M steps: distinct walls → straight to a fixed hidden goal; look-alike walls → tries corners ([2306.01066](https://arxiv.org/abs/2306.01066)) [T].
- Biology: rats without a working inner ear home in light, not in the dark ([PMC6757817](https://pmc.ncbi.nlm.nih.gov/articles/PMC6757817)) [A]; one look at the room resets a hamster ([jeb.00906](https://doi.org/10.1242/jeb.00906)) [A].

**Measured today [P]**
- **The short-sight option blinds him to the ROOM, not only to food.** `sight_range` turns every ray past the limit into a miss, walls and furniture too (`fast_sim.py:165-167`). One `bins16` look in the V6 room, matched over all turns to 1,000 remembered looks, food left out, 4 seeds:

| sight | sees nothing | found within 1 m | median error |
|---|---|---|---|
| 1.5 m (V6s, V7) | 57 % | 6 % (chance ≈ 1 %) | 8.6 m |
| 2.5 m (V6) | 26 % | 13 % | 8.1 m |
| 8 m (his normal eye) | 0 | **77 %** (four walls told apart 89 %) | **0.52 m** (0.48) |

  Along his own path (2 seeds, second script): 17–21 % at 1.5 m, 58–76 % at 8 m.
- **`Mg` lost him because it was read five times a second, not because an inner ear is too weak.** First life of seeds 4498 / 4499, metres lost at 50–100 s: no turn 19 / 26; `Mg` 18 / 15 (over several lives the frozen page has 6.3 / 3.9); 8 readings a look 3.9 / 0.7; **all 40 summed 0.8 / 0.8**, equal to perfect turns (0.8 / 0.7); summed with noise 1.3 / 1.2, with a steady 0.02 rad/s bias 2.6 / 5.4 and growing.

**Candidates**
1. **Short-sighted for food only; walls and furniture to 8 m.** Nothing new in his body. Rays must pass THROUGH far food and report what is behind, or the hole gives it away. Weakness: a new world, so the gate is read again (R wanders better too); needs many remembered looks (with 30, only 22 %).
2. **An inner ear that reports the turn since the last look** (3 numbers) + gravity 3. Should reach `Mt` (3.70 meals per 1k against 1.85 without memory, 2-seed smoke). Weakness: drifts with bias; the network must still learn to add it up, which reward alone taught nobody cheaply.
3. **Both**, as animals: the ear between looks, the room to correct it.
- The learned place key (`experiments/place_key.py`; parked) is a from-scratch signal for 1: 93 % within 1 m in the 12 m room, no place label. No beacon at the food: that ends the need to remember.
- END-FIT: a summed place handed in as a number would be an answer, not a sense.

**Ours beside theirs**
| Setting | Published | Ours | Cost |
|---|---|---|---|
| Turn sense | ≥ 50 Hz, or summed | none (`w0.py:303`); `Mg` 5 Hz snapshots (`stage2_venue_own.py:58`) | lost, against 0.8 m |
| Landmarks | far, wide | cut at 1.5–2.5 m (`fast_sim.py:165`) | he cannot tell where he is |
| Walls | distinct | one kind, `wall` (`fast_sim.py:223`) | 1 look in 10 is ≈ 10 m wrong |
| Memory | gated by motion, or a table | GRU 128, 128-decision window (`s2_mem.py:42`) | shorter than one regrowth (≈ 250) |
| Steps | 3M–2.5B | 0.3–1M | below any record |

**Known-answer check.** The summed ear must equal `Mt` to 0.2 m (passed today, scratch script). The water maze now flying GIVES him his place, so a pass there says nothing about this.

**What the record does NOT answer**
- E1. The hand table, place fixed only by sight at 8 m with food at 1.5 m, and with the summed ear, each with its scrambled twin, beside R and told M. 6 arms × 5 seeds = 30 cells ≈ 1.4 h on the laptop, 0 GPU, after a small `jack_env` option. Predict: ear ≥ 1.5 × R; sight alone ≥ 1.5 × R on ≥ 3 of 5.
- E2. Before any race seed: B-mem fed the TRUE vector to its last meal, against B-mem as he is, 300k. If the told one also fails, the learner is the limit, not the sense. Predict: told wins, plain ≈ no memory.
- E3. Does a next-observation loss (§36) build a place sense at ≤ 1M? No published curve. Predict: little.

**Not verified:** [A] and [E] rows; whether the summed ear turns into meals (only metres measured); the table assumes looks remembered from all over the floor. **Not found:** removal of heading alone; any learner that sums its own turns while tumbling; any from-scratch learner that returns to remembered places on raw senses within 1M steps.

## 38. What he should be paid for, and what to score him by: a flat pay per meal, the change in need, or food really absorbed (2026-12-23; serves M3, the reward half of §19 (34 days old), OUTSIDER 12-23 E1–E3, `prereg/ledger_eye.md` "What stops it")

Long form: `/data/jack-research/sec38_pay/` — `A/` pay forms, `B/` shaping, fading, horizon, `C/` biology, scoring, late harm; `ours/` = our arithmetic and life-file counts, made after seeing them.

**Question.** He is paid 100·(drive before − after) + 100 a meal, even when full. Drop the 100? For what? Will he starve less?

**Already known**
- **One head-to-head exists.** Yoshida 2024 (Neural Netw. 177:106379; [code + stored plots](https://github.com/ugo-nama-kun/homeostatic_agents_pfrl), body paywalled), MuJoCo ant, two foods, PPO, γ 0.99, 150M steps, 5 seeds, life in steps (±2k, off plots): change in drive ~50k by 27M; drive level ~50k by 69M; death only ~7.5k, flat; **+1 a food peaks ~12k at 12M, then < 1k** (over-eating kills there; ours is clipped, so waste) (inf). Reward scales differed; at 3M all were alike.
- **Our reward is the published model of bingeing.** Keramati & Gutkin 2014 ([eLife 04811](https://doi.org/10.7554/eLife.04811) Eq. 11): drive reduction + constant T a meal lifts the settling point by T/2K; ours: from 1 to 2.6, above the clip, so eating never stops paying (inf).
- **Only γΦ(s′) − Φ(s) is safe shaping** ([Ng 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)); flat event pay is not.
- **Sensing his own fullness is not enough:** Sokoloski 2024 ([2402.05266](https://arxiv.org/abs/2402.05266), PPO, 8×10⁹ frames, paid the satiety level) still wastes 12–27 % of food.
- **Longer horizon:** SAC γ 0.99 → 0.999, 3M, 10 runs ([2501.06937](https://arxiv.org/abs/2501.06937) T4, T15): Humanoid −68 %, Walker2d −16 %, Swimmer +685 %; with reward centering −9 / +5 / +63 %.
- **Switching pay mid-run** ([2410.16790](https://arxiv.org/abs/2410.16790), SAC 2×256, 2M, 4 seeds): finger-spin −118 → 545, finger-turn-easy 384 → 28; resetting the nets at the switch hurt. Nobody found removes a term. Relabelling old rewards helps ([2106.05091](https://arxiv.org/abs/2106.05091)).
- **Biology pays in three parts:** the mouth at once, even unabsorbed (sham-fed rats: dopamine 121–146 %, Hajnal 2004, abstract); scaled by need (Aitken 2016: need × cue p = 0.04, need alone p = 0.11); the gut later (Grove 2022, minutes 10–60).
- **Late harm:** Köster 2022 ([PMC8784148](https://pmc.ncbi.nlm.nih.gov/articles/PMC8784148), LSTM actor-critic, ~10⁹ steps): a berry that harms from 100 steps on is **never avoided**; a penalty soon after eating teaches it. Mice bind a novel flavour to sickness 30 min later in ONE trial (Zimmerman 2025).

**Ours, counted today** (late halves, 1M)

| arm | eaten / burned | starvations per 100k | starved lives with no meal at all |
|---|---|---|---|
| B+K1, bins16 (10) | 3.55 | 2.27 | 27 of 114 |
| B on H (5) | 2.75 | 6.09 | 51 of 153 |
| blind (5) | 1.31 | 11.68 | 18 of 294 |

If B+K1's meals fell at random at his own mean rate he would starve **0.0** per 100k (simulated). He starves in long dry spells, not by thin eating.

**Candidates**
1. **Absorbed pay** (E2): 100 × absorbed / 0.31. Published nowhere we found. **Same as today for every meal eaten at energy ≤ 0.69** (152 at 0, 110 at 0.69), 0 when full. He is born at 0.83–1 (`random_needs`), so a newborn's first meals pay 0–55, a risk to early learning: start some lives hungry. It cuts waste; **nothing in it targets dry spells.** It also cuts the worth of living on from ~82 to ~22, so death costs less (starving pays 0 at the last step, `survival.py:70`). Where moving costs energy, it pays for burning.
2. **Drive change only:** the record's winner; exists (`eat_pay=0`). But 52 at empty, 9.6 at 0.69: 3–11× weaker; expect slow learning at ≤ 1M (inf).
3. **Flat, then faded:** insurance if 1 fails to start. Store energy absorbed, recompute pay at sampling, no reset inside the fade.
4. Not alone: γ 0.999.

**Ours beside theirs**

| setting | published | ours (file:line) | cost |
|---|---|---|---|
| food pay | drive change | + flat 100 (`jack_env.py:1357`) | DIFFERS: gorging pays |
| fullness | over-eating can kill (Yoshida) | clipped at 1 (`drives.py:387`) | DIFFERS: waste is free |
| drive shape | each need squared, summed (Yoshida's code) | quartics summed, then rooted (`drives.py:118`) | same for hunger alone; losing 0.2 of health costs 4.1 fed, 0.2 hungry |
| γ | 0.99, meals close | 0.995; one meal lasts 930 decisions = weight 0.009 | cannot plan the next meal |

**Known-answer check.** None published for a pay change under SAC. Cheapest: Keramati's tabular eater (T = 0 settles at the set point, T > 0 above it), seconds on a CPU.

**What the record does NOT answer**
- **Why he starves: ANSWERED 12-23 (JACK), from the replays of five finished B+K1 lives (1461, 1463, 1464, 1467, 1470; the five whose saved replay reached ≥ 920k), 2.2M late decisions, 51 starvations; no life flown.** `experiments/why_starve.py`, outputs in `ours/why_starve/`. A look, not a verdict.
  - **He eats full:** 98 % of meals above energy 0.69, 85–89 % above 0.9; the median meal gives his body 27 % of itself. So E2 would cut a typical meal's pay from 100 to about 27, for nearly every meal he learns from.
  - **He starves far from food, pushing and not moving:** in the last stretch he moves at 0.08 m/s (0.35 before a meal), has food within 1.5 m 3 % of the time (89 %), yet has food in sight 76 % of it. On three seeds he pushes as hard as ever (1.04; fed 1.10) with a wall or obstacle within 0.6 m 92 % of the time (fed 82 %: hugging walls is his habit).
  - **Weakness probably feeds it:** slower as energy falls, fed or not (0.35 m/s above 0.8, 0.18 at 0.2–0.5). Once below 0.3 unfed, 51 starved, 15 ate, 6 reached the cap. But at equal energy (0.5–0.8) starving stretches are already half as fast (0.14 against 0.28), so weakness is not the whole of it.
  - **Does the weakness CAUSE it? Played 12-23 (JACK): partly at most.** `experiments/hungry_strong.py`, rule frozen first; saved copies of ten B+K1 brains, seven births each at energy 0.4, nothing learning. Fed before starving: today's body 55 of 70 (other noise 53), hunger's weakness lifted 60, as weak as a starved body throughout 38. Lives already under 0.25 unfed, taken from there twice: 3 of 35 ate as he is, 13 of 35 with his strength back. By the frozen rule both are a yes (p .031, .001). **But one of the ten (1469) was saved at the moment of a reset and is a newborn net**, seen only after the read; it gave 5 of the 10 rescues. Without it: 4–0 (p .06) and 5–0 (p .03; by birth 4–0). Even at full strength 22 of 35 dry lives starve.
  - **Stuck and starving: his body and the place, or his pushes? His pushes (12-26, JACK).** `experiments/hand_over.py`, rule frozen before any judged life (`de792880`): 24 of the dry lives above (15 births, brains 1464, 1465, 1466, 1468; the newborn 1469 left out), each lived again to the moment it went dry, weak body as it is. Going on as he is 3 of 24 ate; a hand rule reading only his own 16 food bins **18 of 24**; the same rule with its bins shuffled 3 of 24. By birth 11–0 against both (p .0005): FREED, and by seeing. 13 of the 18 meals came within 50 decisions (10 s) of the hand-over. So a meal was seconds away, in reach of his weakened body, in the eye he has; before its first 50-decision give-up the rule is "push at the nearest food you see", which needs no memory. A look after the read (`ours/hand_over/aim.txt`, decides nothing): in the 19 such lives that starved (birth 20246 out) food was in sight on 68 % of looks, and his full-size push lay within 45° of the nearest of it 24 % of the time, which is luck (25 %); in 17 births he fed himself, 41 %. Once starving, his pushes ignore the food he sees. Not shown: why his net does not do it, or that any training cure works. Four brains of one arm, today's room.
  - **Is it the bearing, or one loud sense? Neither, as far as seen (12-26, LAB, `lab_turned.py`; rule frozen first, read THIN).** The same net asked about the same moment turned 16 ways, the pushes turned back and averaged: dry lives fed 5 of 24 (as he is 3, wrongly turned back 2; p .25), aim .31 against .29; in 63 births from the start aim .57 against .38, fed 57 against 54. A look after the read (10 dry births): his push without its noise aims .24, and swapping any one sense for a fed moment's gives .23–.32, walls + obstacles .37, all but food .34; fed lives .52. So he knows little about food seen from those places; more or better lessons there are untested. Learning from turned memories waits for a seat (`prereg/lab_turned.md`).
  - **Is the jam one net's own, or every net's? Mostly shared (12-26, LAB, `lab_two_minds.py`; rule frozen first, read THIN).** The same 24 dry lives, the wheel given for good to another grown net of the same recipe (another seed, one partner a brain): 6 of 24 fed, he alone 3, the hand rule 18; in 11 of the 24 the hand rule ate and both nets starved. Turns of 50 decisions between the two nets: 7 of 24 (against him alone by birth 4–0, p .06), with a newborn partner 2 (5–0, p .03); from birth, lives nobody picked, 58 of 63 against 54 (4–0, p .06). So the recipe leaves the same hole each time it is run, and several nets (RDE-like) are a weak cure at best. Not told apart: a critic wrong there, or actors that lag it: both can be shared (E1, §21).
  - **Can he learn the hand's skill without a meal? Mostly (12-28, LAB, `lab_own_way.py`; rule frozen first).** A small net taught in hindsight by his own past ("from this look, to get where I then got, I pushed so"; no reward, no critic), grown 8,000 decisions in another life, takes the wheel in the same 24 dry lives: 15 fed; as he is 3, the net with shuffled lessons 4, the hand rule 18 (by birth 11–1, p .003; 10–1, p .006): FREED. Living alone from birth it eats .73 × the hand rule (161 / 221 meals, twin 70, babble 73): THIN, .80 was asked. The want (go to the nearest thing of the kind that has paid best) is built in. So the way to food is in his own movements; brain B's reward does not get it out. Whether B gains from it: `prereg/two_ways.md`, DRAFT.
  - **Some births cannot be lived: 14 of 400 were > 2 cm deep in the stairs or the ramp (V7: 6 of 300), 6 of them got < 15 cm away in 40 decisions of the hand rule** (12-26). W0 lets every "ground" through its own birth check, and stairs and ramp are ground. Birth 20246 is one: 11.5 cm deep in a stair, it starved in all arms, strong or weak, brain or rule, 2 of the 24 lives above. Two of the 70 births of the weakness test were inside; that one gave 2 of its 32 starvations. `jack_env(born_free=True)` drops such cells (`tests/test_born_free.py`: 3–6 of 150 births inside without it, 0 with it, on four paths). Default off; no run uses it.
  - **He starves more the longer it is since his nets were redrawn.** `experiments/since_reset.py`, life records on file, late halves, starvations by 10,000 decisions since the last reset: B+K1 32, **7, 16, 25, 34** (8 of 8 untied seeds rise from second to last); H 49, 8, 22, 26, 48 (5 of 5); C5 and P2 the same way; P6 (temperature fixed at 0.1) 55, 11, 9, 13, 12, no rise late (after 200k it rises: 31 to 58). Never-trained twin 267, 269, 273, 273, 286 and blind 67, 62, 60, 55, 50: flat, as they must be. So he relearns in 10,000, is at his best, then loses it before the next reset. Found by looking, in arms that share seeds; the cause is not shown (nets that stiffen, a falling temperature, or narrowing replay).
  - **Two of those three causes are out, and the cure is priced (12-23, JACK).** `experiments/reset_decline.py`, traces and life records on file, late halves; questions written before the read, the prices after.
    - *Replay does not narrow* (it holds his whole life, `pilot_b.py:402`) and *the temperature does not fall*: it climbs all cycle (B+K1 .012 to .024), and P6, whose temperature never moves, declines too.
    - What he earns, as a discounted return, by 10,000 since a redraw: B+K1 66, 85, 85, 77, **67**; 40–50k is below 10–30k on 10 of 10 seeds (−21 %), C5 10 of 10 (−17 %), P6 10 of 10 (−11 %), H 5 of 5 (−30 %); blind twin 0 of 5 (+19 %). The untrained twin also dips, 4.0 to 2.5 on 8 of 10: 1.5 points against 18.
    - *An inflated critic is not shown.* Its value climbs all cycle (23, 44, 57, 64, 67) while his earnings fall, but only comes level with them at the end (1.01 ×; C5 0.94, H 1.18), and the blind twin passes 1 (1.14) with no decline. Brains never redrawn are another case: the same peak, then income to ≈ 0 with values of 400–1,700. Whether the decline is the start of that is a guess.
    - *No brain is broken for good:* 5 cycles starved him in both of the last two windows, 6.3 by chance (C5 5 / 6.3, P6 2 / 1.5; H 12 / 9.2, p .06). *Nothing in the trace warns of it:* a narrow action spread does in B+K1 (p .001) but not in the other three; temperature and saturation do in H alone.
    - **Price:** held at its 10–30k level a B+K1 cycle earns 84.7, not 75.8: **+12 % at the very most**, and about half the starved windows (99 to ≈ 50 of 500). P6 already earns 89.1 on these seeds and is in round 4 on fresh ones.
    - Left standing: something that grows with updates since the redraw (stiffening nets is one). Traces cannot show it; saved nets at 15k and 45k of one cycle could.
  - **His push does change with hunger** (E1's question, asked of the net only, two brains): full → one tenth moves it as much as another moment's whole body and eye (0.98, 1.07); another moment's food, 0.74. Not that the change helps him; E1 in the world is still owed.
  - Odd: 3 of the 39 starvations looked at stood upright, 0.62 m high, still, with no wall near, from birth to death. 10,000 random-push births all toppled; cause unknown.
- **E2, B+K1, 1M, seeds 1461–1470** beside the flat runs on file, same venue; ≈ 100 h. Predict: waste falls by half or more; **starvations fall by < 30 %**, against the OUTSIDER's "4 of 5".
  **The first half is corrected 12-26 (JACK), by an exact sum, no life flown** (`experiments/pay_eater.py`, `prereg/pay_need.md`): with walking as cheap and fullness as harmless as here, a perfect eater paid for absorbed food does what one paid flat does, eats whenever a meal is in reach; candidate 2 (need alone) is the only pay that waits for hunger, and only as far as walking costs something. So E2 can only change how he learns, not what he is asked to do. Yoshida's gap has over-eating that kills behind it.
  **Which world would part them: summed 12-26 (JACK), no life flown** (`experiments/hungry_world.py`, `prereg/hungry_world.md`; food by luck, dry spells fitted to his 2.27 starvations): only one where over-eating kills. Deaths per 100k, flat / E2 / need alone: today's world 2.27 each; dead at one store above full (Yoshida) 77.7 / 0.60 / 0.67; walking at 2 × alone 3.42 / 3.42 / 2.30 (not enough); at 3 × no pay lives well. The flat eater bursts, he does not starve. A perfect eater's sum: a learner at ≤ 1M may show none of it (Yoshida's pays were alike at 3M).
- **Its bar.** "Fewer starvations on ≥ 4 of 5" passes a no-effect arm **14–16 %** of the time and catches a true halving 66–93 %. Ten seeds, total ≤ 0.67 ×: 1.5 % and 93 % (our spread).
- **Score:** deaths per 100k by cause, beside meals. Mean capped life moves only 6 % when starvation halves.
- **Poison:** absorbed pay does not cure it. A fed-by-poison meal is worth ≤ 0 only if health is priced ≈ 500 a bar at the meal, ≈ 1,350 if it lands 200 decisions later. Charging at the meal keeps the best policy only if discounted and the later charge is removed (RUDDER, [1806.07857](https://arxiv.org/abs/1806.07857)); but then the simulator, not he, found the poison.

**Not verified.** Yoshida's text; Hajnal (abstract); Rolls 1981; Neural MMO; EVAAA's main text says drive change, its App. D a level penalty (§13 and §20 each quote one). "Nobody tested absorbed pay" = not found in ~20 min.

## 39. How much of his life must he keep, and how should his batches draw from it (2026-12-26; serves J64: K1-R's loss, `prereg/r4w_forget_or_mix.md`, END-FIT row 2, M7; extends §10 candidates 2–3)

Long form: `/data/jack-research/sec39_keep/` — `A/` store size, `B/` batch mix, `C/` lives longer than the store, `ours/` = our records re-counted after the results were known. *plot* = read off a figure.

**Question.** B+K1 keeping 100k recent + a 200k even sample, batches half and half (K1-R), eats 0.73 × the whole-life seat from 200k on. Lost memories, or the mix? What is the smallest store that costs nothing?

**Already known**
- **Nearest match:** AltNet ([2512.01034](https://arxiv.org/abs/2512.01034) Fig 6; SAC, resets, 1M, 10 seeds, one task): a 400k FIFO goes flat at 400k, where it first drops rows; ends ≈ 0.89 × (plot).
- **The half-and-half store itself loses in an unchanging world:** Kaplanis 2020 ([2004.07530](https://arxiv.org/abs/2004.07530) Fig 2; SAC 2×256, 1M stores, 5M steps, 3 runs): 0.88 × (HalfCheetah), 0.80 × (Ant) of a plain FIFO as big; pure reservoir as bad (plot).
- **Even thinning is cheap on some tasks, dear on others.** Fresh nets on 50 % of the rows: 0.95–0.98 × (Atari, [1907.04543](https://arxiv.org/abs/1907.04543) Fig 6, plot). 0.3M against 1M rows ([2406.09329](https://arxiv.org/abs/2406.09329) Fig 1): 0.94–0.98 × on two tasks, 0.28–0.57 × on three hungry for coverage.
- **A third suspect, broken chains:** Endpoint Replay ([2607.25123](https://arxiv.org/abs/2607.25123); DQN type, Pinball + 12 Atari): a row kept without its successor learns from a value nobody corrects. A reservoir of single rows did poorly; chained 10-step rows matched a 1M store at 1:10, fell a little short at 1:50.
- **Favouring recent rows, whole store kept, under resets: helps.** FoG ([2507.02712](https://arxiv.org/abs/2507.02712) Fig 8; weight max(0.1, (1−10⁻⁵)^age), 10 updates a step, 3 seeds): +26 to +43 % on 4 tasks (plot); no floor on old rows "can harm".
- **But little at our update rate:** [2605.10236](https://arxiv.org/abs/2605.10236) Figs 3–4 (no resets): +1.7 % at 1 update a step, +16 % at ¼. At equal recency: smooth +12.9 %, 300k FIFO +4.6 %, ERE −41 %.
- Fresh nets, past life + new rows ([2311.15951](https://arxiv.org/abs/2311.15951) Tab. 1, % of from-scratch, mixed-return data): half new 80 (10k old episodes), 119 (100k); 90 % new 113, 120.
- **Very long lives:** keeping all 20M rows scored 0.09; with per-task critic normalisation + actor distillation 0.90 ([2311.11557](https://arxiv.org/abs/2311.11557) Tab. 3; needs task labels). Cloning only the ACTOR on 1:100 rows: 0.83; cloning the critic hurts ([2209.13900](https://arxiv.org/abs/2209.13900)).

**Ours, re-counted 12-26**
- Both suspects grow together, so round 4 cannot part them:

| decisions | K1-R / seat | life dropped | recent over-drawn |
|---|---|---|---|
| 200–250k | 0.86 (p .34) | 6 % | 1.6 × |
| 300–350k | 0.78 | 27 % | 2.1 × |
| 450–500k | 0.64 | 46 % | 2.9 × |

- **A reservoir is an even thinning: no period of his life is missing.** W50 and K1-R draw the same ages; W50 has more different rows, unbroken chains, fewer repeats. "Forgetting" here means those three.
- **"He stops improving" does not hold at 1M.** In `k1b` (dark eye, 3 seeds) K1-R rose from 2.81 (500–600k) to 3.70 (900k–1M), 3 of 3; over whole life 0.69–0.78 from 400k, then 0.92 in the last 100k (whole life near its ceiling). He lags. The 100k FIFO did stay flat (≈ 1.7).

**Candidates**
1. **Whole life on disk, half recent (W50).** Proven in parts (FoG, 1M). Expect, against the seat, **+5 % (−7 … +20)** (inf); too small for ten seeds. Weak at years, below.
2. **Same 300k, whole stretches instead of single rows** (reservoir of runs of ≥ 10, better 1,000, decisions). Proven for DQN at 1:10; never SAC. Costs nothing; stretches are less varied.
3. **Small store + actor-only cloning at each reset.** Proven 1:100 with task labels.
4. **300k drawn evenly, or a 300k FIFO.** The even one flew 12-28 for one cycle (`prereg/keep_swap.md`): 0.79 × his whole 450k, 1.36 × K1-R's store; stretches (candidate 2) 0.82 ×, not told from it. The FIFO never flew.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| store / run | 1M / 1M under resets | 300k / 500k | DIFFERS: 0.89–0.98 × expected from size alone |
| kept unit | chained 10-step | single rows (`reservoir_buffer.py:53`); at 500k 40 % keep their successor | DIFFERS: unpriced |
| recent share at 500k | FoG 54 % | 60 %, hard window (`reservoir_buffer.py:67`) | near; smooth is safer |
| resets | every 200k (AltNet) | every 50k (`pilot_b2.py:879`) | DIFFERS: relearns 4 × as often |
| updates a step | 10 (FoG) | 1 (`pilot_b.py:408`) | DIFFERS: expect less gain |

**Known-answer check.** SAC Humanoid, 500k steps, store 1M / 250k / 100k: ≈ 4250 / 3350 / 1550 ([2210.08065](https://arxiv.org/abs/2210.08065) Fig 3, plot): 3 stores × 3 seeds, ≈ 2 kernel-h a cell (inf, not timed). A direction check.

**What the record does NOT answer**
- **W50 as frozen.** Predict line 1, ≈ 80 %. Line 1 says "keeping fewer rows cost him", not which of the three; a 300k store may still be mendable (candidate 2).
- **The swap, cheaper than new lives:** give fresh nets a seat life's first 450k rows and one 50k cycle: (a) all, (b) 300k even, (c) 300k in stretches, (d) K1-R's split, (e) all, half recent. ≈ 0.7 kernel-h a cell, 10 seeds × 5 ≈ 35 (inf). a–b prices rows, b–c chains, a–e the mix. Predict b 0.9, c ≥ b, d 0.8, e 1.05. Round 4's kernels kept no replay; round 3's cut lives did (listed 12-26), five B+K1 seeds ≥ 920k (§38). **ANSWERED 12-28 but for (e), not flown: b 0.79, c 0.82, d 0.58 of (a). The guesses were too kind.**
- **Years.** Disk is not the limit, dilution is (inf): one 50k cycle draws 12.8M rows, 12 % of a year's 105M; evenly drawn, the last day is 0.3 % of a batch. FoG's floor fails there too (old rows outweigh recent ≈ 100 to 1): use a fixed recent share. Nobody has published a life past ≈ 25M rows with all kept.

**Not verified.** Any split store or reservoir under resets; any recency sweep at resets this frequent; D'Oro 2023 (code only: keeps all); whether 2406.09329's subsets are even; SSD speed (official Dreamer and DrQ-v2 write to disk but sample from RAM).

## 40. Food that is regrowing: do published worlds show it, and what happens to a learner who cannot tell? (2026-12-27; serves J71 / `prereg/ripe_look.md`, ruling 296, M3; plan parts "His world" + "Learning to eat"; written by a JACK worker, short)

**Already known**
- **Crafter shows it.** `Plant.texture` returns `plant-ripe` or `plant`; ripe means `grown > 300` steps; eating works only when ripe and sets `grown` to 0, so an eaten plant at once looks unripe (`crafter/objects.py`, main branch, read 12-27).
- **Yoshida's ant removes it.** In `trp_env` `two_resource_env.py` (read 12-27), `step()` swaps every eaten object for `generate_new_object` of the same type at a random free place: no empty food ever stands in sight, and the count is constant.
- **Looks that hide the state can cost without limit.** Singh, Jaakkola & Jordan 1994 (ICML; author's PDF read): the best memoryless policy, random or not, can be arbitrarily worse than the best policy that sees the state (Fact 3). A bound on the worst case, not a size for ours.
- **Perceptual aliasing** (Whitehead & Ballard 1991, doi 10.1007/BF00058926): the learner's inner picture confounds world states, which "destabilizes" learning of the best policy; their cure is to look again before acting. From abstracts through a search tool; the paper itself refused the download.

**Ours beside theirs**
| | theirs | ours |
|---|---|---|
| an eaten food | looks unripe, or is gone | same look, feeds nobody for ≈ 251 decisions: DIFFERS |
| a memory | Crafter's agents often have one | brain B has none: DIFFERS |

**Ours, 12-27 (looks):** nearest food seen is ready on 21 % of 29,760 looks (four saved brains, 5–52 %); a hand rule eats 1.72 × with the sign. J68: a told, true place of ready food gave a learner 1.18 ×.

**What the record does NOT answer.** One search found no test of one foraging world with the regrowth shown against hidden. How much a memoryless SAC learner loses to it is unknown.
**Not verified.** Whitehead & Ballard's full text; which version of `trp_env` the 2024 papers ran; other regrowing worlds (NetHack, Neural MMO, Melting Pot) were not opened.

## 41. A way to places learned from his own past, beside the learner that is paid: does it help, and can he learn WHERE to go too? (2026-12-28; serves `prereg/two_ways.md`, `lab_own_way.py`, ruling 308, M3; plan parts "Learning to eat" + "The science lab")

Long form: `/data/jack-research/sec41_ownway/{A,B,C}/report.md`, our looks in `ours/`. *plot* = the paper gives a curve only; (inf) = our reasoning.

**Question.** A net taught by his own movements (Way) feeds 15 of brain B's 24 dry lives; B 3. If it drives a quarter of his turns, does B eat more? Can the choice of target be learned too?

**Already known**
- **Nearest test: a goal-reacher drives .2 of the stretches, the paid learner .8, one replay** ([1909.10618](https://arxiv.org/abs/1909.10618), 4 ant tasks, 10M, 5 seeds, *plot*). Equals a full hierarchy on all but one; five paid learners taking turns do too. Its goals were random, returns 3-step.
- **Two SACs taking turns, sparse 2-D navigation, 300k** ([2503.18234](https://arxiv.org/abs/2503.18234)): .235 ± .184 → .403 ± .042; plain SAC 0. Share .08–.24: flat.
- **A weak guide gives nothing** ([2204.02372](https://arxiv.org/abs/2204.02372), 1M, 20 seeds): ant maze 15.7 → 81.5 with a fair one, 0 → 0 with a poor one.
- **Data hazard low:** half own data cures a learner fed another's ([2110.14020](https://arxiv.org/abs/2110.14020), DQN); B keeps 75 %.
- **Learning from relabelled past without a critic is quick but roundabout.** Point world, random data, return of 50 ([2202.04478](https://arxiv.org/abs/2202.04478) T1): 30.8 ± 1.7, with a critic 45.2 ± .1; with walls 24.1 / 36.2. Pushing objects: 5.4 against 91.6 % ([2410.06648](https://arxiv.org/abs/2410.06648)). Narrow data can make it worse than what it copies ([2206.03378](https://arxiv.org/abs/2206.03378)).
- **Choosing a PLACE beats choosing a heading 4–15 ×** ([2004.09141](https://arxiv.org/abs/2004.09141) T1, DQN, 60,000 choices, path planner given: 9.9 against 1.4; 18.3 against 1.2). Scoring each thing in view beat free x,y goals ([2206.01812](https://arxiv.org/abs/2206.01812), 100M+, *plot*).
- **Two levels learned at once often lose:** 0–.9 on 6 sparse walker tasks, where one practised first got 11–15 on five ([2110.10809](https://arxiv.org/abs/2110.10809) T1). On ant foraging a frozen low level beat a learning one ([1805.08296](https://arxiv.org/abs/1805.08296)).

**Ours, off files and two-minute looks, 12-28 (they decide nothing)**
- **READ 12-29, the next line's forecast missed (`lab_turns.py`, rule first):** a coin's turns of 32 feed 8.25 of 24, of 128 9.5 (p .14 apart), shuffled twin at 128 4.5, B alone 3. Both rescue.
- **READ 12-29, candidate 3 was built and works alone (`lab_own_choice.py`, rule first):** meals 189, our rule 170, a random thing 120, shuffled twin 86; dry lives 15 of 24, twin 9. Beside a learning B it is untried.
- **Forecast of 12-28: the draft's turn is too short to rescue him.** Of the pilot's 15 rescues, ONE came within 32 decisions; the rest took 66–555 (median 150). A dry life has ≈ 665 left. Expected rescues of 24 at share .25: turns of 32, **1.9 to 7.5** (B's turns undo the way made, or do not); of 128, 5.9 to 6.5 (`turn_length.py`).
- **Meals: expect ≈ 1.14 ×, not 1.3 ×, if B learns nothing from it.** Way alone 3.1 meals per 1k, the seat 2.0 (150–300k, the same room, other seeds and ages).
- **The twin may cut starvations by itself:** babble and twin alone starved 4 times in 128,000 decisions, 3 per 100k; the seat 12.7. Few events, young lives. If so, O must also beat a better F, and the page's odds are too kind there.
- **Why .73 of the hand rule?** Not known. Moving away from its goal, the net keeps to its own motion (cosine to goal −.16 to .14 above .3 m/s; ≈ 11 % of the time). Hiding felt speed at play made it worse (cosine .66 → .49; 25 → 16 meals in 6,000 decisions). Time spent near still is the same (48, hand rule 46 %).

**Candidates**
1. **The draft with turns of 128, share .25 (inf).** Published good turns: 10–50 steps, 180 in one; ours follows from his own trip times.
2. **B's critic picks the driver.** > 90 against 60 % for a uniform draw ([2302.00671](https://arxiv.org/abs/2302.00671)); no gain over random elsewhere ([1903.07400](https://arxiv.org/abs/1903.07400)). B's critic is nearly flat over pushes (§19): not first.
3. **A learned chooser:** one small net scores each visible thing (kind, nearness, needs), masked to what is seen; picks the best, .1 at random; keeps it until arrival, stall or ≈ 25 decisions; target = did this trip pay (no look-ahead first). Not one output per bearing: in our toy (one untuned setting, 6 seeds) that ate 10–14 per 500 choices late on, today's count 39, a random thing 4. The scorer itself is untried.

**Ours beside theirs**

| setting | published | ours | cost |
|---|---|---|---|
| share, turn | .2; 10–50 steps | .25; 32 (`two_ways.py:28`) | DIFFERS from his trip times: see above |
| lesson horizon | to the episode's end; ≤ 3 hurts | 3–25 (`lab_own_way.py:51`) | ≤ 10 was better in the point world, untested in his |
| lesson weight | discount, critic | distance / time (`:122`) | helps only with a short horizon |
| target returns | 3-step | 1-step (sbx) | DIFFERS; on SAC no proof either way (§22) |
| target | random, or learned | nearest of the best-paid kind (`:164`) | the kind is learned, "nearest" is ours |

**Known-answer check.** PointReach, random data (2202.04478 T1): 2,000 episodes × 50, net 3 × 256, 250 updates; ≈ 2 s a seed. A rewrite from the paper gives 33.3 ± 1.2 (30.8 ± 1.7 published); our weight with horizon ≤ 10, 44.7 ± .2. That is the recipe, NOT `Way.learn`, which has not been put through it. For the chooser: none found with one number.

**What the record does NOT answer**
- **Do short turns rescue?** The 24 dry lives, Way and B by the coin, turns 32 against 128, several coins; no learning. ≈ 1 CPU-h (guess). Predict 128 feeds more. Before any timing cell.
- **Does B itself learn from Way's turns?** Not from "meals in B's own turns": Way hands him over near food. Put each arm's saved B ALONE through the 24 dry lives.
- **A learned chooser against the count rule,** same Way, twin with meals dealt to other trips, and Way sent to a RANDOM visible thing (the control "he learned where" needs). Predict: which kind pays, within 50 meals; kind given hunger, not under 100–200.
- **Lessons of ≤ 10 against ≤ 25 decisions in his world:** < 1 CPU-h. Predict little: he has inertia and walls.

**Not verified:** *plot* results; most net sizes. **Not found:** a self-taught reacher beside SAC in one unbroken life; a sweep of the coin's share; a shuffled-lessons twin.

## 42. A LEARNED memory of the food he emptied: which memory, taught by what, and how long must it hold? (2027-01-02; serves J71's branch (rulings 299, 315: a race for a learned memory), `experiments/lab_empties.py`, M3, M7; plan parts "Memory and sleep" + "Learning to eat")

Notes: `/data/jack-research/sec42_emptied/{A,B,C,main}/notes.md`. [T] read in the source, [A] abstract, [E] off a figure, **[P]** our look today at LAB's recorded DEV lives (one seed a net; no claim), (inf) reasoning.

**Question.** A hand-carried mark gave 1.35 × meals. What is known about learning it from scratch?

**Already known**
- **Size of the prize.** Simulated forager, 8 refilling sites: distance + time since eaten earns 1.33 × distance alone; .96 × when it is often too full to eat (Janson 2019, [fevo.2019.00125](https://www.frontiersin.org/articles/10.3389/fevo.2019.00125/full)) [T]. Our 1.35 × fits; nothing found supports 2.7 ×.
- **The fade should match the refill** (Bracis 2015, [PMC4542208](https://pmc.ncbi.nlm.nih.gov/articles/PMC4542208/)) [T]. Bats took ≈ 400 visits to adjust to faster feeders ([thesis, ch. 5](https://edoc.ub.uni-muenchen.de/5130/1/Toelch_Ulf.pdf)) [T].
- **Felt motion must MOVE the memory, not just enter it.** Error at 150 steps: shifted by the known motion .033, no shift .133, motion only as an input .136 (FloWM, [2601.01075](https://arxiv.org/abs/2601.01075)) [T].
- **Teach "where" directly.** Finding 3 objects, 70M steps: no helper loss 21.8 %, "seen before?" 22.4, direction 40.2, all three 49.2 ([2107.06011](https://arxiv.org/abs/2107.06011)) [T]. True places were the labels.
- **Marking objects pays when place is perfect:** no map 10 %, learned map 27, told object map 59 (MultiON, 40M, [2012.03912](https://arxiv.org/abs/2012.03912)) [T].
- **Start the keep bias near log(span):** copy task, T = 500, an LSTM at bias 1 stays at the memoryless level ([1804.11188](https://arxiv.org/abs/1804.11188)) [T]. The training window must hold both the meal and its use ([2403.04253](https://arxiv.org/abs/2403.04253)) [T].
- **A memory taught beside the learner works:** a supervised belief LSTM from replay beat the no-label agents on 4 of 4 sparse tasks ([1905.06424](https://arxiv.org/abs/1905.06424)) [T, curves; PRIVILEGED labels]. Against: end-to-end ≥ a frozen encoder on MiniGrid ([2401.08898](https://arxiv.org/abs/2401.08898)) [T].
- **Simple traces can win:** DQN + a fading reward trace beat a GRU-DQN at 10M; a recurrent PPO did best ([2605.01131](https://arxiv.org/abs/2605.01131)) [E].

**Measured today [P]**
- **The .71 is mostly a clock.** "Decisions since my last meal", one number, predicts "the far food I see is full" at AUC **.92 / .88** (two pairs of unseen lives), above the hand mark (.79 / .81). It cannot say WHICH food is empty. Compared only between looks with the same time since a meal:

| far food, same clock | with memory (L / L2) | no memory | dealt meals (twin) | hand mark |
|---|---|---|---|---|
| lives 20373–74 (LAB's) | .58 / .60 | .55 | **.60** | .73 |
| lives 20375–76 | .69 / .67 | .67 | .59 | .80 |

  So the net is not shown to know which food he emptied: a gain of 0 to .05 over no memory.
- **Why (inf):** at their mean gates the trained nets keep ≤ 2.5 % over 250 looks, and the soft look-back smears the bearings.
- **One item is nearly enough:** the newest mark alone gives the hand mark's .79 (all marks .80).
- **The hand mark fails by PLACE, not age.** On food he truly emptied it is right .94–.96 at every age up to 250 while it has stayed on its food; after ≥ 15 looks without one, .11–.17. Hidden or mis-tracked: not in the files. It is no ceiling.

**Candidates**
1. **One entry per meal** (place, age; 1–4 slots), moved by a learned motion. No smear; age makes the fade easy. Weakness: wrong motion still loses it; event against dense writing has no clean published test.
2. **The ring, mended:** ONE learned turn for all 16 bearings, its own turn loss, keep biases spread over log 1–750, a write that sees the old memory. Nearest to the record.
3. **Plain GRU with a clock-sized gate:** the baseline. At 3B steps 512 units clearly beat none ([2506.06981](https://arxiv.org/abs/2506.06981)) [E]; expect little at ≤ 1M.

**Ours beside theirs**
| setting | published | ours (`lab_empties.py`) | cost |
|---|---|---|---|
| motion | moves the memory | an input to a soft look-back (`Ring.back`) | differs: smears |
| lesson for "where" | direction, true labels | none; only fed / not fed | differs: likely the largest |
| keep bias | ≈ log 250 = 5.5 | 4.0 | differs: 1 % left |
| window | ≥ span | 400 > 251 | same; early lessons can lack their meal |
| data | 7M steps and up | 96,000 decisions, ≈ 300 meals | far below any record |
| labels | privileged | his own meals, placed by a hand-written turn estimate (`lab_own_way.py` `turn`) | unpublished; that estimate is ours, not his |

**Known-answer check.** (a) Copy task, T = 500, LSTM-128, bias 1 against log-uniform: the first must stall, the second not (box; time it first). (b) Planted: the ring given the true turn and one mark must still name its bearing after 250 looks; minutes.

**What the record does NOT answer**
- E1. Ring with the turn supplied (dev, ≈ 15 CPU-min): is motion the fault? Predict same-clock .60 → ≥ .70.
- E2. Candidate 1 against 2 on the same lives, 3 seeds, beside "no memory + the clock", the twin, and the last food only. Predict 1 wins.
- E3. In his life, 20 seeds: today | learned | its twin | clock only; ≈ 112 kernel-h as page `four`. Predict 1.1 ×, which page `again` would see .62 of the time. **Not before E2 reaches .70 same-clock and feeds the hand rule better than "leave for 50".**
- Plugging in (inf): freeze the memory at each 50k redraw and recompute it over the whole replay. Once he avoids "empty" food he never learns it refilled: ignore the belief on a few % of approaches (1 % cured a like loop in simulated classifiers, [2305.09035](https://arxiv.org/abs/2305.09035) [T]).

**Not verified.** MapNet's numbers; [E] sizes. **Not found:** any agent shown to learn a refill time per place for food that looks the same; a memory taught by its own outcomes within 1M steps.
