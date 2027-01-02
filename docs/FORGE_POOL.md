# FORGE POOL — candidates for brain B at the entry rung (order F2)

Seeded 2026-11-21 02:40 UTC by lane `forge`; round 1 ran from it (ruling 69). Round 2's lines
(base `B+K1`) entered 2026-12-05, **not ranked: the Director ranks** and freezes a round from
it (at most 8 non-control candidates a round). Checked by `python -m experiments.forge.pool`
(format, a `prior:` on every line, ≤ 20, a known `base:`, a control on every base in use).
Lines that already raced sit in the two "Raced" sections, out of the count.

**The baseline every `base: B` line changes ONE thing in** (`pilot_b.make_b`): SBX SAC 0.28, 2×256,
LayerNorm on the critic only, lr 3e-4, batch 256, γ 0.995, 1 update a decision (32 every 32),
5,000 warm-up decisions, FIXED entropy coefficient 0.1, reward `dr100-eat` (+100 a meal),
observations normalised, replay = the whole run.

**Two walls, two bases** (both at the entry rung, body eye, body motor):
- `reach` — base **arm K** (his own eye). Pilot 2: 0 sustained lives in 25 learner runs at
  300k; learners end at 0.08–0.16 meals a life, below the never-trains twin (0.82).
- `keep` — base **E-food** (arm K + the direction to food handed in). E2c: sustained on 4/5
  seeds, then lost in 10/10 food runs (last capped life 81–189k of 300k; meals a life,
  first 20 lives → last 20: 9.9–26.6 → 0.4–3.0). The never-trains twin and E-zero do not eat.
  A keep candidate is judged on LATE lives; one that only reaches is not a winner.

Cost yardstick (E2c receipts): one 300k run ≈ 3–5 h on one Kaggle CPU core, 4 runs a
kernel. Rung S (50k × 3) ≈ 2 kernel-h a candidate; on `keep` rung S ends BEFORE the loss
begins (81k+), so it can only show that a candidate still reaches — the Director may want
rung S at 150k for a keep round.

## Candidates

- **K4** · source: published · wall: keep · change: entropy taken OUT of the critic's target, kept in the actor's loss (SACLite) · prior: §19 — Yu 2022 (2201.12434): the entropy term in the target is a pay-for-being-alive; SACLite cures it where a smaller α "will not eradicate" it · ready: code · note: needs a subclass of SBX's update and §19's known-answer check first (Yu's 5-node chain: fixed α 0.2 fails, SACLite reaches the end; seconds on the box)
- **K7** · source: published · wall: keep · change: SimBa network (`SimbaSACPolicy`: residual blocks + LayerNorm in actor and critic) · prior: §21 recipe (d) — SimBa (2410.09754) into SAC matches the best on DMC, MyoSuite, HumanoidBench · ready: knob · note: §5 says big-critic methods need a GPU — time one update on a Kaggle CPU before it enters a round
- **K8** · source: published · wall: keep · change: fixed entropy coefficient 0.005 instead of 0.1 · prior: §19 cure (c) — the only other fixed entry in the Zoo (BipedalWalkerHardcore 0.005); charter's round-1 grid (temperature) · ready: knob · note: WEAK — E2c contradicted §19's cause 1 (fixed 0.1 did not hold the policy wide: H fell to −10…−18 in 8/8); kept as the grid's temperature cell only
- **K9** · source: published · wall: keep · change: K1's full resets every 200,000 decisions with the critic's LayerNorm OFF (`policy_kwargs=dict(layer_norm=False)`), run beside K1 as written · prior: scout N2 11-26, ruling 129 — arXiv 2610.42100 (EWRL 2026; read by the scout, not by the lab): SAC, 3 DMC tasks, 1M steps, 5 seeds, replay ratios 1/4/8: "Resetting alone outperforms resets combined with LN at all three observation noise levels"; AGAINST it §21 recipe (BRO, SimBa keep LN in, on far more tasks) · ready: knob · note: for ROUND 2 only (round 1-L's terms are frozen); figures only, no score reached us, "best replay ratio per method" is a per-arm pick; their noise is added Gaussian, his is eye content; entered by the lab 11-26
- **C4** · source: control · wall: keep · change: K9's own control — the baseline with the critic's LayerNorm off and NO resets (`layer_norm=False`), so K9 cannot win on the missing layer norm alone · prior: ruling 129 (the control the scout names); 2610.42100's plain-SAC arm · ready: knob · note: must not hold what K9 holds; if it does, the finding is about layer norm, not resets
- **R1** · source: published · wall: reach · change: run length 2,000,000 decisions instead of 300,000 · prior: §19 cause 4 — the one SAC forager took 2M steps with an easier body; flat learners ≈ 0 at 25M on an 8-dim body (Duan 2016) · ready: code · note: ≈ 20–33 h a run, over one Kaggle session — needs J10's checkpoint-and-resume segments; and E2c says a learner that reaches at 300k has lost it by 189k, so longer alone is expected to read the same unless a keep candidate wins first
- **R2** · source: published · wall: reach · change: learned temperature (`ent_coef="auto"`) on arm K · prior: §19 "what the record does not answer" item 2 — fixed 0.1 vs auto on arm K, 5 seeds, 300k (E2c ran it on E-food only) · ready: knob · note: §19 predicted "meals ≥ twin NOT predicted"
- **R3** · source: published · wall: reach · change: the last 4 observations stacked · prior: §5 — stacking 4 observations equals a GRU on position-only tasks (Ni 2022); "whether the rover needs memory" is §5's listed last-10% race · ready: code · note: an observation wrapper, world untouched
- **R4** · source: recombine · wall: reach · change: the winner of a keep round, run on arm K · prior: FORGE.md "The machine" 4 (each round starts from the last round's winner); E2c's reading "J11's miss is the eye" · ready: knob · note: EMPTY until a keep round has a survivor — it is here so the seat is not forgotten
- **R5** · source: published · wall: reach · change: pink (1/f, temporally correlated) action noise, drawn as one sequence per episode, in place of SAC's white Gaussian sample (fixed α 0.1 kept) · prior: §27 (3) C — Eberhard 2023 (T.H.1), SB3 SAC, 20 seeds, 1e6 steps, cartpole-swingup_sparse: white **377**, OU 608, **pink 730**; MountainCarContinuous 0 / 90 / 94 — B-6a's own task, aimed at Fault 6a-s3 (frozen explorer, below) · ready: code · note: needs an SBX port (the package targets SB3) and §27's known-answer check first (SB3 SAC + pink, MountainCarContinuous 0 → 94, box-minutes); §27's prediction on B-6a 5 × 150k: zero seeds 1 → 0 of 5, silent on win-then-lose; differs from the LAB 11-12 DEAD pink/OU arm (a home-made run on his world, 4/3/6 of 40), which priced no published recipe — entered at the next round, added 11-25 by ORDERS Next-up 2
- **C3** · source: control · wall: reach · change: plain variation, draw 3 — the same box on arm K, `random.Random("forge-control-3")` · prior: as C1 · ready: knob

## Round 2 lines — base `B+K1`: cheaper plasticity (entered 2026-12-05 by lane `forge`, F6 proposal default; NOT ranked, NOT frozen)

**The base** (`base: B+K1`): round 1's winner as r1L ran it — brain B above + full resets of
actor and critics every 50,000 decisions, replay and temperature kept (`r1.py` RESET_EVERY,
`r1_run.py` param_resets). **The wall it shows** (F3 behaviour look, `f6a7dc65fd51`): K1 eats
73–83 meals a late life, but a late life that straddles one of its own resets fails 41/200 =
20.5 %, a life inside one cycle 61/964 = 6.3 %, placebo grids 1.5–3.0 % — ≈ 40 % of its late
failures are its own wipes; and END-FIT: a Jack held by people cannot be wiped every 50k
decisions. **The record's warning** (§5, re-checked 12-04): at replay ratio 1 full resets did
NOT help SAC on DMC (Nikishin Tab. 6: IQM 401 with vs 500 without), so K1's 0.9 vs 0.0 is a
collapse rescue off the record's map — every line below is a bet on keeping the rescue while
dropping the wipe. Each line changes ONE thing in `B+K1`; judged on the LATE half by the
frozen `metric.py`, beside the straddle/in-cycle split (decides nothing). Rung S must be
≥ 150k (round 1's lesson: the loss begins after 81k) and, under rulings 64 and 138, the
round's rule must say whether the base keeps fixed α 0.1 or takes `auto` and
`terminal_obs="dying"` — a base change for the Director, not for a candidate line (P6 below
measures the α half of it).

- **P1** · source: published · wall: keep · change: ReDo — recycle dormant units (re-initialise their incoming weights, zero their outgoing) every 50,000 decisions IN PLACE OF the full wipe · base: B+K1+T · prior: §5 P1, §21 — Sokar 2023 (2302.12902): SAC 2×256 at our lr/batch/τ, 1M, ratio 1–8, recycle every 2e5, MuJoCo ×4, 10 seeds, "the only method that does not suffer a performance degradation" vs full reset (Fig. 14, figure only); AGAINST: Nauman 2024 (2403.00514) C.3 ReDo below resets at high ratio · ready: code · note: SBX has no ReDo — a JAX hook on the param tree + a known-answer check first (§5: our B-6a band 776.5 with P1, or Hopper 1M vs Sokar Fig. 14); dormancy threshold τ NOT on file — read from 2302.12902 before any freeze; §5 predicts P1 BELOW K1 (it targets dormancy, our failure is a collapse)
- **P3** · source: published · wall: keep · base: B+K1+T · change: after each 50k wipe the fresh actor and critics take G gradient steps on the kept replay BEFORE they act again (offline post-training), G frozen in the round's rule · prior: §5 P2 — Nikishin 2022 (2205.07802) §7 names "offline post-training" as a remedy for "brief collapses in performance induced by resetting", never tested by them · ready: code · note: an untested remedy named by the record — a prior of direction only, no magnitude; G costs wall-clock, not decisions; must be priced with a timing cell (rulings 86/99) before it enters a round; **01-02: built, DRAFT page `prereg/r8_study.md`** — filling the hole perfectly is worth .68 × the starvations, 1.03 × the meals, so the page asks about the hole itself; G waits for its probe
- **P4** · source: published · wall: keep · base: B+K1+T · change: shrink-and-perturb every 50,000 decisions IN PLACE OF the full wipe: θ ← λ·θ + σ·θ_fresh (λ, σ frozen in the round's rule) · prior: §5, §31 (5) — 2306.13812 App. C: shrink-and-perturb / L2 hold PPO on slippery-Ant over 100M (figure); Ash & Adams 2020 (1910.08475), the method's source; AGAINST: §6 "Shrink-and-perturb made one learner worse (0.139 vs 0.243)" · ready: code · note: λ and σ are NOT on file (§5 "Not verified: BBF shrink-and-perturb factors") — a RESEARCH item before any freeze; evidence is on-policy only, nothing tests it on replay SAC
- **P5** · source: published · wall: keep · base: B+K1+T · change: plasticity injection at 50,000 decisions and NO later wipes: a fresh zero-output head is added beside the frozen old one and only it trains (output unchanged at the moment of injection) · prior: §31 (4) — Nikishin 2023 (2305.15555): zero-output branch injected at 50M of 200M frames, +20 % on Atari; the one intervention on record that restores plasticity with NO drop in performance at the instant it fires · ready: code · note: a one-time intervention, so the late half (500k–1M at L) sees no later fix — the honest test of "does one injection outlast the collapse"; parameter count grows ×≈1.5 (actor and critics); DQN-on-Atari evidence, never SAC
- **H2** · source: published · wall: keep · base: B+K1+T · change: some lives (10–20 % of decisions) begin in his own stored stuck, hungry moments, near-copies dropped · prior: §21 candidate 2 — retry on the spot after a collision .74 → .80 (2605.02192, SAC, 10 seeds); restarts from stored states help in AntMaze, hurt in Fetch (thesis cited there) · ready: code · note: needs a control begun in stored FED moments with needs lowered alike; §21 asks E1 first (critic or actor at fault: H2 is the critic's cure); hazard: ordinary eating suffers; judged on ordinary births only
- **Z1** · source: published · wall: keep · base: B+K1 · change: an encoder of its own, shared by actor and critics, also taught to predict its own next latent (l2, slow-copy target, weight 10; `experiments/predicts.py`) · prior: §1 E1 — Ni 2401.08898, MR.Q 2501.16142: on vectors the prediction loss is most of a world model's gain; on SAC's own layers it ruins SAC (2606.18469) · ready: code · note: DRAFT page `prereg/r6_predicts.md` (J74), its control is the same encoder without the loss
- **C5** · source: control · wall: keep · base: B+K1 · change: plain variation near `B+K1` — C1's box (lr log-uniform [1.5e-4, 6e-4], batch {128, 256, 512}, tau log-uniform [0.0025, 0.01], warm-up {2,500, 5,000, 10,000}) drawn by `random.Random("forge-control-5")` in `r1.control_draw`'s order, resets as in K1; the drawn values written in the round's spec before its first seed · prior: FORGE.md "The machine" 5; discovery evidence (Gideoni 2026: plain sampling matched or beat the search on 4 of 9 and 6 of 9) · ready: knob · note: every P-line must beat this mean, not only the base
- **N** · source: published · wall: keep · base: B+K1+T · change: his nets are never redrawn (no K1 resets) · prior: 2310.07418 (Ma 2024, DrQ-v2): with augmentation resets bring "only slight improvements, or occasionally, a decrease"; 2205.07802 Tab. 6: at one update a step resets did not help SAC · ready: code · note: DRAFT page `prereg/r7_nowipe.md`, built and tested, not frozen; 49 of the base's 128 late starvations fall in the first tenth after a redraw (13 if even); AGAINST: without turning, no redraws meant collapse (0 of 20 seeds at 1M; P7 0.005)
- **C6** · source: control · wall: keep · base: B+K1+T · change: plain variation near the new base — C5's drawn settings (lr 4.26691e-4, batch 256, tau 3.67271e-3, warm-up 2,500) on turned memories, redraws kept · prior: as C5 · ready: code · note: arm V of `prereg/r7_nowipe.md`

**Not entered, and why:** RDE, two agents reset in turn (2310.20287) — its authors find resets
"ineffective" at low ratio and it doubles compute; a normalised no-reset net (SimbaV2/BRO
class, §5 P3) — already K7 on base `B`, so it waits there (CPU cost unmeasured); ReDo + full
reset together — two changes at once.

## Sources, counted

published 15 (8 on base B, Z1 on B+K1, 6 on B+K1+T; not ranked) · recombine 1 (R4, unfilled) · inventor 0 · machine 0 (stage 2) ·
control 4 (C3, C4 on B; C5 on B+K1; C6 on B+K1+T). Raced and out of the count: 7 in round 1 (K1, K2, K3, K5, K6, C1, C2),
5 pool lines in rounds 2–5 (P0, P2, K1-R, P6, T). `LAB.md`'s other ALIVE arm (run-and-tumble steer,
14/40 with the want given) stays out: it is a hand controller, not a setting of brain B.

## Raced in round 1 (out of the count; text kept as entered — `r1.py` cites C1/C2's box)

- (raced) **K1** · source: published · wall: keep · change: full network resets every 200,000 decisions, replay kept (`param_resets=[200000, …]`; SBX rebuilds actor and critics, keeps the temperature and the buffer — read in `off_policy_algorithm.py`) · prior: §21 recipe (b), §19 — Nikishin 2022 (2205.07802) DMC IQM 501 → 656 with resets every 2e5; Nauman 2024 "the most robust intervention" · ready: knob · note: the last reset must leave ≥ 100k before the reading (first capped life came at 18–47k); at 300k that is one reset at 200k  ⟶ **r1 S+M+L: CLIMBED to L, B's keep by verdict (Test A 10/10 vs 0/10) — now the base `B+K1`; ran at 50k, not the 200k written here**
- (raced) **K2** · source: published · wall: keep · change: TQC in place of SAC (`sbx.TQC`, 2 top quantiles dropped per net, everything else the baseline) · prior: §21 recipe (c) — Kuznetsov 2020 (2005.04269) truncation "seems to reduce the seed variance on Humanoid"; §16 Zoo TQC Humanoid 7,239 vs SAC 6,232 · ready: knob · note: SBX 0.28 ships TQC (was "not verified" in §21)  ⟶ **r1 S+M+L: reached M (0.82, 0.02 behind K1), ran beside at L (0.827, one seed 0.00)**
- (raced) **K3** · source: published · wall: keep · change: learned temperature, target −8 (`ent_coef="auto"`) · prior: §19 — SAC v2 (1812.05905), every Zoo entry but two, ML-Agents FoodCollector · ready: knob · note: ALREADY RUN as E-food-auto: sustained 3/5 (fixed 4/5), late meals > 0.82 on 4/5 (fixed 2/5), lost in 5/5 — no difference shown at 5 seeds; in the pool so a round can carry it as the second baseline, not as a new bet  ⟶ **r1 S: 0.19, first below the top-third cut**
- (raced) **K5** · source: published · wall: keep · change: 1 update per 10 decisions instead of 1 per decision (`gradient_steps` 3 every 32) · prior: §19 table — the one published SAC forager (ML-Agents FoodCollector) updates 0.1 a step, ours 1: "10× the fitting on less data"; §21 Nauman: the damage grows with the replay ratio · ready: knob · note: also ~10× cheaper per run, so it can run on `reach` at the same price  ⟶ **r1 S: 0.12, out**
- (raced) **K6** · source: published · wall: keep · change: reward as the learner sees it ÷ 100 (a meal = +1) WITH the learned temperature of K3 · prior: §19 table (published foragers pay ±1 a food; ours +100) and SAC v1 Fig 3b (reward size is SAC's decisive setting); discovery evidence §1 (Auto MC-Reward locks ±1 sparse, ±0.1 dense) · ready: code · note: a learner-side wrapper, the world's reward option is not touched; with a FIXED 0.1 this would only make the entropy term 100× larger, hence the pairing  ⟶ **r1 S: 0.00, out**
- (raced) **C1** · source: control · wall: keep · change: plain variation, draw 1 — lr log-uniform in [1.5e-4, 6e-4], batch in {128, 256, 512}, tau log-uniform in [0.0025, 0.01], warm-up in {2,500, 5,000, 10,000}; drawn by `random.Random("forge-control-1")`, the drawn values written in the round's spec before its first seed · prior: FORGE.md "The machine" 5; discovery evidence (Gideoni 2026: plain sampling at the same budget matched or beat the search on 4 of 9 and 6 of 9 problems) · ready: knob  ⟶ **r1 S: 0.06 (control); its box is the one C5 redraws**
- (raced) **C2** · source: control · wall: keep · change: plain variation, draw 2 — the same box, `random.Random("forge-control-2")` · prior: as C1 · ready: knob  ⟶ **r1 S+M: 0.14 / 0.18 (control yardstick)**

## Raced in rounds 2–4 (moved out of the count 2026-12-26; text kept as entered, numbers from the scoreboard)

- (raced) **P0** · source: published · wall: keep · base: B+K1 · change: full resets every 200,000 decisions instead of 50,000 (Nikishin's own period; the pool's original K1 line) · prior: §21 recipe (b), §5 — Nikishin 2022 (2205.07802) resets every 2e5, buffer kept; §5: at ratio 1 the record predicts little gain from resets at all · ready: knob · note: ¼ the wipes, so ≈ ¼ the straddled lives — the cheapest test of "fewer wipes keep the rescue"; at a 300k rung there is ONE reset (200k), so rung S must be ≥ 300k or the line reads as the baseline  ⟶ **r2 S (300k × 5): 0.079 against the base's 0.239, below the control 0.255: OUT**
- (raced) **P2** · source: published · wall: keep · base: B+K1 · change: the same full wipe, timed at a life boundary — fired at the first death at or after each 50,000-decision mark, never inside a life · prior: §5 P2 ("K1 softened: reset at a life boundary"; predicts straddle 20.5 % → near 6.3 %); F3 behaviour look (FORGE.md F3 state, 12-04) — the measured straddle cost; no paper tests a boundary-timed reset · ready: code · note: SBX's `param_resets` is a fixed step list — needs a callback reading the world's death flag; reset count within ±1 of K1's, so it isolates the TIMING; the weakest-sourced line (our measurement + the desk's inference), the most direct test of the found failure  ⟶ **r2 S: 0.335, CLIMBED (base 0.239); r3 M (1M × 10): 0.792 against the base's 0.809 and the control's 0.814: OUT**
- (raced) **K1-R** · source: published · wall: keep · base: B+K1 · change: replay bounded to a 100k FIFO + 200k Algorithm-R reservoir, batches 50/50 (`experiments/reservoir_buffer.py`, arm `K1B-R`) in place of the whole-life buffer · prior: PUBLISHED_PRIORS §10 — CLEAR (1811.11682) FIFO + reservoir; AltNet 2025 / Nikishin 2022: resets on a small FIFO lose progress · ready: knob · note: measured: k1b 1M, seeds 3301–3303 — r vs whole-life K1 1.04 / 0.91 / 0.50 (HOLDS 2 of 3), the 100k FIFO alone 0.25 / 0.34 / 0.29 (FALLS 3 of 3); size vs composition not separated (no 300k-FIFO arm); the line a forge round on a person's-machine memory starts from.  ⟶ **r4 S (500k × 10): 0.374 against the seat's 0.639, paired gap −0.26 (−0.37 to −0.16): OUT. Why it lost is ORDERS J64's question (W50, then the swap test), not a pool line**
- (raced) **P6** · source: published · wall: keep · base: B+K1 · change: FIXED temperature 0.1 in place of the base's learned one (`ent_coef="auto"`), resets as in K1 (entered 12-05 the other way round; turned when ruling 171 made `auto` the base) · prior: §5 open item 3 ("learned vs fixed temperature in his world under K1 — §19's 300k arm, never run with resets"); §5 "every 2024–26 off-policy learner uses a LEARNED temperature"; SAC v2 (1812.05905); ruling 64 · ready: knob · note: SBX's resets keep α, so the wiped nets inherit a tuned α — differs from K3's no-reset reading in r1 (0.19 at S); the prior above argues for the BASE's side, so P6 is a bet against it. Raced so far: r2 S 0.330 / base 0.239, r3 M 0.833 / 0.809, r4 S 0.664 / 0.639; the rerun on 1481–1500 decides  ⟶ **r4 rerun (500k × 20): 0.595 against 0.538, p .15: not named**
- (raced) **T** · source: inventor · wall: keep · base: B+K1 · change: turned memories — every drawn memory is turned by a random number of eye bins, sight, motion and push together · prior: §27 (DrQ's rule: the push must turn too) — turned memories are the floor the SAC baselines of Wang, Walters, Platt stand on (2203.04439); ours `lab_turned.md`, ALIVE: 3.17 meals per 1k against 1.58 over the first 200k, 10 of 10 seeds, wrong-turn twin 0.47 · ready: code · note: raced as round 5 (`r5_turned.md`, ruling 282); holds for a body with a ring eye, on a humanoid only the left–right mirror is exact  ⟶ **r5 (500k × 20): meals 1.36 ×, starvations .37 ×; took the learning-rule seat (ruling 303 a) and is the new base**
- (raced) **P7** (AdamW decay, no wipes; text under "Round 3 rung-M candidates")  ⟶ **r3 side line (300k × 5): 0.005 against 0.239: FAILS**
- (dropped, never raced) **H1**, hungry births: ruling 283; it would buy only ≈ 14 hungry meals in 500k. **H2**'s draft waits for the sitting (`prereg/r5_hard_starts.md`).
- Still in the count: **C5**, the control of base `B+K1`, which only Z1 (J74, flying) still uses. Since 2027-01-01 the base of new lines is `B+K1+T`; P1, P3, P4, P5 and H2 moved to it, their priors unchanged and none of them tested on it.

## Not in the pool, and why (so nobody re-invents them)

- **Already lost here:** pink / OU exploration in his world (LAB 11-12 DEAD: 4/3/6 of 40; pilot item 6 — the published recipe on B-6a's sparse task is R5);
  γ 0.99 (LAB DEAD, 1 of 3) and γ 0.999 (pilot 2 arm G: SLIDE); never-negative alive reward
  (arms P, KP: SLIDE); a hand-forager teacher in replay (E2b: the teacher missed its own gate
  5/20); LayerNorm on the critic (already ON in the baseline and lost 10/10).
- **Below a pool member on the record:** ReDo / dormant-neuron recycling (Nauman 2024: below
  full resets); a kept-best checkpoint (§21: not a learning fix, breaks "never stops learning").
- **No prior in the files yet — a RESEARCH question, not a candidate (law 3a):** 3-step
  returns, a temperature cap or a different entropy target (the charter names the knobs, the
  record read so far gives no value), weight decay / spectral norm on the critic, DroQ / CrossQ
  on a CPU, a narrow 2×64 net at a high update ratio.

## Faults brain B shows on a published task (J23 / ruling 94; from Row B-6a, `KNOWN_ANSWERS.md` J19 addenda)

Not candidates (no change named yet); each is a wall a candidate must be scored against. Lib arm, DMC
cartpole-swingup_sparse, 150k, 5 seeds → 541.1 vs band 726.9–826.1; both faults are needed to explain the miss.
- **Fault 6a-s3, frozen explorer (the `reach` wall's shape on a sparse task)** · prior: §21 (signature 3: it found no
  published source tying α's movement to a failure — here α FALLS, the opposite sign), §19 (SAC v2 1812.05905 auto-α) · seen: no
  reward ever found; α 5.0e-2 @10k → 3e-5 @40k → 0 from 60k, critic loss 0, Q ≈ 0, 100/100 fixed episodes 0.0 at
  every mark — the α loss drives α to zero before any reward, and the actor's gradient vanishes with it. Not a runaway critic (Q climb 0.01 < 1.32).
- **Fault 6a-s1, win-then-lose (the `keep` wall's shape on a published task)** · prior: §21 (Nikishin 2205.07802
  resets; Nauman 2403.00514; Kuznetsov 2005.04269 TQC — the K1/K2 bets) · seen: fixed-100 772.2 @125k (in band) →
  407.7 @150k while Q still climbed 80 → 105 and critic loss sat at its run high (.48) — the J10 1M-s1 and E2c shape,
  so a keep candidate can be checked on a 150k DMC row before a 300k run in his world.

## Brain A lines (§31; entered 2026-12-02 by ORDERS Next-up 2 — text only, no round opened)

Held OUTSIDE the candidate list on purpose: `experiments.forge.pool` is brain B's checker
(walls `reach|keep` against the SBX SAC baseline above, at most 20 lines; 18 used on 12-02, 19 on 12-05), and
these lines change brain A (sheeprl DreamerV3, the `a2_size_s_enc` build), not B. They are
written so the checker does not parse them; a brain-A round needs its own base and wall
names first. **Base for every line:** brain A as `prereg/a2_size_s_enc.md` built it — which
today is a named MISS ABOVE its band at 3 seeds (J14, 583.3 vs 438–518 @100K), so A has no
reproduced base yet. Every line changes ONE thing; none is a full reset of A's world model
(§31 (5): 2607.19749 says the world model is the part that does not forget).

**Rebased 2026-12-05 (ORDERS Next-up 2, after J37):** A now HAS a reproduced base —
**A2-off** (`prereg/a2_official.md` FROZEN `530e8aa3`; `experiments/brain_a/a2_off.off_base()`):
sheeprl `dreamer_v3_5`, size `1M` (deter 512, hidden 64, 32 × 4 codes), vector input, 4 envs
(authors 16), action repeat 1, `replay_ratio` 1.0 (= train ratio 1024 / (16 × 64)), batch
16 × 64 — **REPRODUCES** 851.8 in 752.6–870.2 @200K, 3/3 seeds, lr-0 twin 34.3
(KNOWN_ANSWERS A2-off row). Every A line's base is therefore **A2-off in his world** —
`in_world(preset="a2off")`, the same preset J37's timing cell prices (`world="s2"`) —
NOT `a2_size_s_enc` (a named MISS, kept only as history). What the rebase changes per line:
A-M1's FIFO is `in_world.py`'s `buffer.size = total` (the life fits whole, so within one
life nothing is evicted — A-M1 bites only on a buffer smaller than the life, i.e. the
"long life" regime, or across rebirths if the buffer is capped; a round must name which);
A-M2's window is A2-off's 16 × 64 (unchanged by the preset); A-M3/A-M4 change nothing in
the preset; A-C0 = A2-off in his world as-is. Still TEXT ONLY: no brain-A round exists,
`experiments.forge.pool` still parses only B's walls, and stage 2's A arm (J31/J37) has
the first claim on A's GPU hours. A round opening any A line is a sitting's act.

- A-M1 · source: published · change: replay = short FIFO + long reservoir, deaths and meals kept (in place of `in_world.py:173`'s run-length FIFO) · prior: §31 (5) — Kessler 2211.15944 (Continual-Dreamer, DreamerV2): FIFO has lost early-task data by 2–4M steps (Fig. 4), reservoir "robustly mitigates forgetting"; Minigrid 3 × 0.75M, 20 seeds, avg perf 0.72 ± 0.24, forgetting −0.11 ± 0.30 (Tab. 1); ARROW 2603.11395 (DreamerV3, 2 × 512 seqs × T 512): "substantially less forgetting", but a larger long share "degrades forward transfer" (AR25 → AR75) · ready: code · note: no gradient cost; Kessler's 50:50 recent/reservoir minibatch "causes inconsistent effects" — the split is a setting to list as differing
- A-M2 · source: published · change: training window 64 → 256 with the GRU state carried across chunks (TBTT) (in place of `brain_a/rows.py:42`'s 16 × 64) · prior: §31 (1) — R2I 2403.04253 Fig. 22: trained on 64-step sequences, episodes > 64 steps score ZERO, 256 robust; Pasukonis 2210.13383 Tab. 3, Memory Maze at 100M: 28.2/20.4/11.6/4.1 → 33.2/31.4/21.4/5.6 with TBTT · ready: code · note: cost ≈ linear in length; known-answer check first (§31: BSuite memory_len 30 succeeds, 100 fails at window 64; CPU-minutes a length)
- A-M3 · source: published · change: replay priority = visit count + world-model loss (Curious Replay), not a reward bonus · prior: §31 (6) — Curious Replay 2306.15934: DreamerV3 on Crafter 1M **19.4 ± 1.6 vs 14.5 ± 1.6** uniform, 10 seeds; it HURTS sparse cartpole swingup · ready: code · note: untested on a changing buffer or with needs; Crafter 1M is GPU-days a seed, so only an unbanded 200k read vs the uniform twin is affordable (§31 known-answer line)
- A-M4 · source: published · change: actor-only slow-copy reset — the fast actor periodically reset to its own slow EMA copy; world model and critic untouched · prior: §31 (5) — Hare & Tortoise 2406.02596 (abstract: plasticity kept without losing knowledge; Atari-100k; code dojeon-ai/hare-tortoise); 2607.19749 (abstract): DreamerV3-family agents forget even with an unbounded buffer, world-model retention ~1.0, the actor collapses · ready: code · note: no number read in the primary text of either (abstracts only) — the weakest prior of the four
- A-C0 · source: control · change: NONE — A2-off as reproduced (window 64, uniform replay, no reset), the same seeds as every line · prior: §31 forge lines ("control: window 64 uniform FIFO, same seeds") · ready: knob · note: each line must beat this, not each other

## Round 3 rung-M candidates (entered 12-06 by J43's branch, from round 2's read)

- **P2** — the K1 wipe fired at the first death at or after each 50k mark, never inside a life. r2 rung S mean 0.335 vs B+K1 0.239 (5 seeds, 300k; read1.txt). Candidate for rung M: 1M, 10 seeds.
- **P6** — K1's resets with ent_coef fixed at 0.1 instead of `auto` (α only). r2 rung S mean 0.330 vs 0.239. Candidate for rung M: 1M, 10 seeds.
- **P7** — AdamW weight decay 1e-2 on actor and critics, NO wipes (PUBLISHED_PRIORS §34; arXiv 2612.17786; Lyle 2024); rung S only (Director 12-15). **Does base B need it? Measured 12-15 (box, 1 seed, decides nothing):** base B (R3-BK1 minus resets, seed 1461, `experiments/forge/weight_norms.py`, rows `/data/jack-logs/forge/wnorm/s1461_b2.json.rows.jsonl`) — dense-kernel L2 norm, actor 22.98 → 35.41 (+54 %) and critics 31.97 → 42.38 (+33 %; all params 45.2 → 62.8) from 5k to 36k decisions, rising ~0.8 per 3k with NO plateau; α 1.0 → 0.11. B's norms DO grow, so decay has something to act on. K1's 50k reset was not reached (box too slow) — not measured. **Arm BUILT 12-15:** `pilot_b2.PILOT_R3S_ARMS["R3S-P7"]` = r2's B+K1 (300k, seeds 1451–1455) minus its wipes + `optax.adamw` at `weight_decay` 1e-2 (new `make_b`/`run_b` knob, default byte-equal). Zero-gradient shrink through the built model's own optimizers: every actor/critic leaf × 0.99700 per 1k updates (want (1 − 3e-4·1e-2)^1000 = 0.99700); optax default adamw ≥ 0.99994 and plain adam 1.0 are caught (`tests/test_make_b_weight_decay.py`). Not yet in `r3_spec.json`.
- Not entered: P0 (0.079, below base), C5 (0.255, the control, not top third). K1 holds the seat until a rung-M round says otherwise; no round opened by this entry.

## Entered by k1b's read (12-16, J55's branch "F FALLS, R HOLDS"; NOT ranked, no round opened)


## What the forge would run first (a suggestion; the Director ranks)

**Round 2 (12-05):** a keep round on base `B+K1`, E-food, the late half judged: P0 (200k
period), P2 (life-boundary wipe), P6 (learned α) are knob-or-callback and could freeze first;
P1, P3, P4, P5 each need code plus a known-answer or timing check, and P1/P4 a number read
from their paper. C5 is the control, the `B+K1` never-trains twin the floor. Rung S ≥ 300k
(P0 needs one reset inside it), 5 seeds — §5 prices ≤ 8 arms × 5 seeds at 300k ≈ 145 core-h,
round 1's rung-M price.

*Round 1 suggestion (11-21, done):* a **keep** round on E-food, because that is where the baseline already eats and the measured
failure is: K1 resets, K2 TQC, K5 fewer updates, K6 reward size + learned temperature, with
K3 as second baseline and C1, C2 as the control source. K4 and K7 need a known-answer check
and a timing first. The `reach` wall (R1–R3) waits for a keep survivor (R4), since a learner
that cannot keep eating will read 0 at any length.
