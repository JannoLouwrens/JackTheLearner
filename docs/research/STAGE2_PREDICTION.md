# The prediction for stage 2, written down from the record

PLAN stage 1's last line: "The prediction for stage 2, written down from the
record." Written 2026-11-18 (JACK, ORDERS "Next up" item 1). **Nothing new was
read or run for this page.** Every number is copied from
`docs/research/PUBLISHED_PRIORS.md` (§n = its section) or from a measured row in
this repo, and says which. `(inf)` = the priors page marked it an inference, not
a published result. This page is what stage 2's rule is checked against; it is
not that rule.

## 1. What stage 2 is (PLAN)

A (Dreamer-style world model) against B (replay actor-critic, SAC family) in his
own world, 1,000,000 decisions each, run count set by a 20-run pilot; plus the
battery (memory, exploration, delayed reward, an added sense).

## 2. Decisions to first reliable eating

| brain | first meals | reliable eating | source | strength |
|---|---|---|---|---|
| B | improvement by 10k–50k | 100k–200k | §1 candidate B, from Banana DQN ~138k (community), lidar Goal SAC/TD3 ~100k | (inf) — no published world with our movement drain |
| A | 10^4–10^5 | 10^5–10^6 | §1 candidate A; DayDreamer ~57k–72k on robots | (inf) — and our net is 10–100× below any published Dreamer score (§1, §2: no `size1m` score anywhere) |
| PPO (reference) | — | 0.8–2M | §1 "Already known" | same ray/lidar tasks, no movement drain |

**The caveat that may dominate both rows (§13):** every published eater lived
where moving costs nothing extra. Ours costs 2–3× basal; "no from-scratch
learner is on record eating reliably under a 2–3× movement drain." In energy,
random foraging does not pay at d 0.75 (needs 1.3× random skill; 5× at d 1), so
stillness is the body's correct answer until he forages better than random.
Prediction from §13: under today's world and reward, **both A and B slide to
stillness** unless one of the record's cures is in (cost ramp tied to d; pay on
intake only; longer horizon). J11's pilot is the measurement of which cure; its
reading, not this page, sets stage 2's world. If J11 finds no setup where B eats,
the 100k–200k row above is void for his world, and stage 2 is premature.

**Budget fit:** 1M decisions is ≥ 5× B's predicted reliable point and at the top
of A's band. The record therefore predicts B reaches reliable eating inside the
budget and A *may* (inf). A "tie at 1M" is the expected outcome on the simple
body (PLAN: "A is close behind on today's simple body").

**Seeds:** a one-SD difference takes ~20 seeds; sparse tasks have seed SDs of
300–390 on 0–1,000 (§1, §9). Fewer than 5 seeds per arm cannot tell correct from
broken.

## 3. What each battery task should show (§9 table; A / B references)

These are the published references at the published budgets. **A's numbers come
from 10M–200M models at GPU budgets (§9)**: our small A is predicted at or below
them; read it relative to B, not to the table.

| faculty | task (§9 row) | A | B | predicted ordering |
|---|---|---|---|---|
| basics (harness) | bsuite catch / cartpole (1) | 0.96 / 0.93 | DQN 0.92 / 0.85 | tie; random 0.00 / 0.04 must fail |
| exploration | deep_sea (3) | 0.00 | 0.00 | **both fail** (§2: Dreamer deep_sea 0.00 even at 200M) — no separation expected |
| exploration | mountain_car (3) | 0.92 | 0.93 | tie; PPO 0.10, random 0.10 |
| delayed reward | umbrella_length / discounting_chain (4) | 0.78 / 0.40 | 0.39 / 0.25 | **A ahead** |
| memory | memory_len / memory_size (5) | 0.65 / 0.59 | 0.04 / 0.00 | **A ahead, the largest gap on record**; memoryless B fails above length 1 (signature, §9) |
| distraction | umbrella_distract (6) | 0.74 | 0.30 | A ahead |
| continuous control | DMC cartpole swingup at 100k (7) | 478 ± 20 (official file; §9 flags 528 ± 36 — recompute) | SAC 835 ± 8 | **B ahead at 100k**; A catches up by 200k–500k (778 ± 19 / 853 ± 13, §2) |
| sparse continuous | swingup_sparse / cup catch at 500k (8) | 504 ± 393 / 966 ± 9 | SAC 531 ± 376 / 978 ± 0 | tie inside seed noise |
| an added sense | none (§9 "last 10%", §12) | no number | no number | **(inf) A catches up (it reconstructs the sense); SAC under-uses it, more so when added late** (§12) |

**Where the record says A should pull ahead:** memory, delayed reward,
distraction, and (inference only) the added sense. **Where B should lead:**
sample efficiency on dense continuous control at ≤ 100k, and cost (A ~2,100 min
vs 15 for tuned PPO at 1M on Craftax-classic, §1). **Where neither separates:**
deep_sea, mountain_car, sparse continuous at 500k.

## 4. The decision the record predicts

PLAN's rule shape: a brain must pass its known answers, eat within budget, and
show its predicted advantage. Predicted outcome from the record: B eats within
1M (conditional on J11's cure); A eats within 1M with lower confidence; the
eating race ties or favours B on sample count; the battery separates them on
memory (0.65 vs 0.04) and delayed reward (0.78 vs 0.39) in A's favour; the added
sense is the open question the record cannot answer (E8, §1). **If the record is
right, stage 2 seats A on the battery and the added sense, not on eating** —
which is why the battery and the sense must be in the rule before the runs.

## 5. Ways this prediction can be wrong (what would surprise the record)

1. Neither eats in 1M under the movement drain (§13's open risk) — the most
   likely surprise; J11 tests it first.
2. Small A (`size1m`-class) fails its own known answers (§2: no score below
   8M/12M; "naively bigger" is not the cure, shrinking is the risk: 12M needed
   38M Crafter steps for what 400M reached at 7M).
3. A cannot learn from death with the v1 continuous actor (§2: InvertedPendulum
   stayed at return 4) — the REINFORCE actor is the published fix.
4. Our home-made AWR arms are not B: none reproduced a row (§15; J3), so they
   are not the stage-2 control.

**Not verified:** every row inherits its source section's "Not verified" list;
in particular the B eating band rests on a community Banana report and an
inferred unit conversion (§1), and the A battery numbers mix model sizes (§9).

## 6. Re-stated 2026-12-05 with this week's two facts (Next-up 2, JACK)

Nothing new was run for this section: every number is copied from
`docs/research/KNOWN_ANSWERS.md` (rows A2-off, J30, J32, r1L look 2 + Test A)
or from §1–§5 above. `(inf)` = inference, as above.

**Fact 1 — A reproduces at its authors' current preset, on our build, at
replay ratio 1.0** (row A2-off, 12-05, read once): DMC cartpole_swingup
@200K 853.3 / 844.7 / 857.3 → **851.8** (published 811.4 ± 29.4, band
752.6–870.2); lr-0 twin 34.3. @120K, beside: 771.3 / 817.8 / 796.9 → mean
795.3 (published 645.4 ± 56.1).
- §3's swingup row used A = 478 ± 20 @100K (the older file). At the current
  preset the published A is 645 @120K and ours 795 @120K. Revised: **B still
  ahead at ~100K** (SAC 835 ± 8), gap ≈ 190 on the published numbers, ≈ 40
  on ours (inf: 120K ≠ 100K, 3 seeds vs 5); tie by 200K (851.8 vs SAC's
  published band). The "B leads on sample efficiency" line of §3 shrinks
  from ~360 points to ~40–190.
- §5 risk 2 ("small A fails its own known answers") is **discharged** for
  the reproduced preset. It is NOT discharged for A in his world: A has
  never lived there (J37's timing cell unbought; the 13.7 dec/s box smoke
  is CPU, not a GPU price). A's stage-2 price is still unknown.

**Fact 2 — B eats in his world only with K1, by verdict.**
- B+K1, kind eye `bins16`, 500k (J30): sighted 27.41 meals vs blind 3.34 /
  shuffled 2.36, 3/3. To 1M (J32): late meals a life (≥ 500k) **33.20 ±
  3.29** (25.89–39.10), blind twin 9.09, **20/20** above the 18.17 bar.
- Without K1 (r1L, E-food, 1M, 10 seeds): late-half keepers (rate ≥ 0.5)
  **0/10** vs K1 **10/10**; late rate baseline 0.000 ×10 vs K1 0.86–0.97
  (Boschloo p < 0.0001). Crossing times identical on 9 seeds — plain B
  learns to eat, then stops.
- §2's B row is no longer only `(inf)`: **B+K1 eats by 500k and holds to
  1M** on 20/20 seeds. §2's caveat (movement drain → stillness) is answered
  for B+K1 on the kind eye. The decision at which B first eats reliably is
  still unmeasured (no row cuts below 300k except r2's ruler: 0.352
  late-sustained at 300k, 0.097–0.778, 20 runs).
- The record's B band (100k–200k) assumed a learner that keeps learning;
  ours does so only with K1. **Stage 2's B arm is B+K1**, as the freeze
  sheet defaults.

**What follows for A (the record is silent; these are open, not predicted):**
1. Whether A collapses late as plain B did. B's collapse is visible only in
   the late half of a 1M life (start ≥ 500k). **J37's pilot (≤ 300k) cannot
   see it**: a pilot where A eats at 300k says nothing about A at 800k.
   Only stage 2's 1M lives read it.
2. The bar A meets in the eating race is now a number, not a band: B+K1's
   33.20 late meals a life (n 21 an arm at 80 % power for worse-arm share
   0.7, J32).

**§4 re-stated in numbers.** Eating: B+K1 = 33.2 ± 3.3 late meals a life,
20/20 (measured); A = unmeasured in his world, predicted (inf) to eat
within 10^5–10^6 decisions, no record on late collapse. Battery,
unchanged: A ahead on memory_len 0.65 vs 0.04 and umbrella_length 0.78 vs
0.39; B ahead on swingup at ~100K by ~40–190 (revised from ~360); deep_sea
0.00 both. **The prediction still seats A, if at all, on the battery and
the added sense — not on eating**, and adds one way for B to win eating
outright: A stops eating late, as plain B does, with no K1 of its own.

## 7. What NOT_DISTINGUISHED will mean — written 2026-12-06, before any race life is read (Next-up 3, JACK)

Nothing new was run but box arithmetic (noncentral t, < 1 CPU-s); sources are
`experiments/stage2_read.py` (`_perm_p`: two-sided permutation, α 0.025 a
look), the prereg's decision table (ruling 137), PUBLISHED_PRIORS §8 (RESEARCH
12-06 04:15) and B+K1's measured spread (J32: 33.20 ± 3.29 late meals a life).
**NOT_DISTINGUISHED is "the test did not find a gap", never "A and B eat
alike"**: no equivalence margin was registered, so a tie is claimed by
nothing. At 21 v 21 the built test finds a gap of d 0.8 with power ≈ 0.61 and
d 1.0 with ≈ 0.82; at look 1 (10 v 10) d 1.0 only ≈ 0.44 — so a look-1
NOT_DISTINGUISHED is the expected look-1 result and means "go on to look 2",
nothing more. In meals: if A's spread equals B's (sd 3.3), gaps under ≈ 2.6–3.3
late meals a life (8–10 % of B's 33.2) can hide in it; if A's sd is ≥ 2× B's,
as §8 predicts from our A1/A2 rows, pooled sd ≈ 5.2 and gaps up to ≈ 4–5 meals
(13–16 %) can hide. It is also only read after both arms clear the floor rules
(S1: late meals against 2 × F-blind; FUTILE / NEITHER_EATS come first), so it
says both arms ATE in the late half — the eats counts and Boschloo beside are
what show that, not p. The record predicts exactly this outcome or B_AHEAD
(§4, §6, §8 item 2), so it is not a surprise and must not be retold as one.
What follows is the decision table's third line, not a seat: the battery's
memory and delayed-reward rows and the dark-eye probe decide, with B-mem read
beside B on each so a memory win is not credited to the world model; the
added sense is out of the verdict (S8); still tied → cost and simplicity, i.e.
**B**. Two ways it can be wrong: (a) if a sitting ever cuts A's n below B's,
the built permutation test is invalid with a noisier A (§8: ≈ 0.17–0.20 false
wins at 5 v 21, sd 3:1) and NOT_DISTINGUISHED must be re-read under Welch
(ruling 187), never under the built test; (b) a NOT_DISTINGUISHED where A's
late-half arm contains reached-and-lost runs (`reached_and_lost`) means A
collapses late as plain B did (§6 open item 1) — written beside the verdict,
because a tie on means can hide one arm that stops eating.

## 8. B's half beside its prediction (Next-up 2, JACK, 2026-12-10; no new run — copied from `stage2_a_vs_b.md` "B's HALF", read once 12-09 11:55)

**Predicted** (§2, §6): B reaches reliable eating by 100k–200k and, with K1, holds
it to 1M; the bar a 1M life must clear is a number — §6 quoted B+K1 at 33.20 ± 3.29
late meals a life, 20/20 (J32). **Read** (S2-B, frozen race arm, look 1, seeds
3001–3010, T 1M, all 26 cells complete, no void, no relaunch): **10/10 runs over
θ_late 15.77** (2 × F-blind's 7.89), **mean 33.11** late meals a life (26.05–36.05),
none reached-and-lost. The prediction held to within 0.1 meal a life of J32, on
fresh seeds and the frozen apparatus — the B row of §2/§6 is now a race result, not
an inference. It names no brain: A's half is unrun (unstamped, ruling 199), and §9
(E1) / J49's E2 ask whether this primary can tell brains apart at all.

### 8 (b). B-mem's HALF — what look 1 means for the race (Next-up 1, JACK, 2026-12-16; no new run — from `stage2_a_vs_b.md` "B-mem's HALF", read once 12-15 15:30)

**Added 12-22 (JACK, J63), the read itself unchanged:** every B-mem cell here ran at discount **0.9**, B-7's Pendulum value left in
`s2_mem.mem_cfg()`, and B at **0.995**. S12–S16 do not list it. The −7.57 is therefore not shown to be the cost of a memory: the arms
also differ in how far ahead they value a meal (≈ 2 s against ≈ 40 s). No run separates the two.

**Read:** B-mem 10/10 over θ_late, mean 25.54 against B's 33.11 on the same
seeds; −7.57 late meals a life, p 0.00014, below B on all 10 pairs → B_AHEAD,
look 1 stops. The prior said "expect a tie"; it missed. **What it means for the
race:** on visible food the task needs no memory (E1: near ceiling), so the
primary measures what carrying a memory COSTS (≈ 23 % of late eating at the
frozen S7 GRU settings), never what it is worth. A (Dreamer-style) carries a
recurrent state by construction (INFERRED from its design, not measured here),
so an A that lands below B on this primary may be paying the same carrying cost,
not losing on world-modelling: A is read beside B-mem as well as beside B — §7's
rule, now in both directions (a memory win is not credited to the world model,
and a memory cost is not charged to it). It moves §7's expected outcome toward
B_AHEAD, which must then be written with B-mem's −7.6 beside it. It closes
nothing for memory: words and places need it (END-FIT), and the battery's
memory and delayed-reward rows and the dark-eye probe are where its worth is
read. Seats nothing (ruling 137).

(Correction 12-23, ruling 267: that 23 % is withdrawn as a cost of memory. The memory arm ran at discount 0.9, B at 0.995.)

## 9. E1 read once — the race task's ceiling with the food's positions handed over (J49, ruling 199; 2026-12-09 15:41 UTC, JACK)

`experiments/e1_planner_ceiling.py` @ `57cd5633`, log `/data/jack-logs/e1/e1_run.log`.
A privileged planner (scored-and-ineligible, never a part of him) walks straight at
the nearest UNEATEN floor food by true world position, body-frame bearing, the same
body and motor command (`a_set`) every hand forager uses, in the race's own world
(`j31_bins_ceiling.make_env`). Seeds 4301–4303 × 100,000 decisions, lives as they come.

- **3.067 floor meals / 1k decisions** (per seed 3.59 / 2.37 / 3.24); 27 lives,
  **34.07 meals a life**, 11,111 decisions a life; causes: energy, censored.
- Beside B: 3.40 / 1k (H-bins16, eye race, late ≥ 250k) and 33.11 late meals a life
  (S2-B, 21 seeds; race late lives ≈ 8.6k decisions). Ratio 0.90 per 1k.
- **Branch (J49): ceiling < 2 × B → "the bins16 primary is saturated."** A learner on
  the kind-bins eye already eats as much as a planner that is TOLD where food is; a
  better brain on that primary has nothing left to show on meals.
- Limits, said plainly: the planner is greedy, not optimal — it walks at full command,
  ignores the move-cost dial and rest, and it starves (energy deaths). So "ceiling"
  means "the obvious perfect-information strategy", not a proven bound; a smarter
  privileged policy (pace, rest, route) could sit higher. Its first 1.5k decisions ran
  6.7 / 1k (food all ready); the long-run rate is set by respawn, not finding — which is
  itself the finding: on this world, eating is supply-limited, not perception-limited.
- E2 (same question from the other side: does B still eat when the eye is not handed
  kinds) is FROZEN `d888730c` and flying; its read is the sitting's to act on.
- **Correction 2026-12-10 (JACK, from LAB 12-09 23:40, `61c69a41`):** the "it starves"
  and "eating is supply-limited" lines above were wrong about the world. E1's 27 energy
  deaths were the planner pinned on obstacles (seed 4302: food ready, body moved
  0.007 m / 100 decisions). The same planner with a crude escape-when-pinned
  (`experiments/e1b_unstuck_ceiling.py`, kill frozen `ed40a855` before the run) ate
  **5.51 floor meals / 1k** (5.82 / 5.79 / 4.92) and lived all 100k decisions on 3 of
  3 seeds, 0 deaths. Ratio to B 1.62 × < 2 × → **the "saturated" branch still stands**
  by its frozen bar; but headroom over B per 1k is ≈ 1.6 ×, not 0.9 ×, and the world
  does keep a moving forager alive. Still a lower bound (crude escape).

## 10. E2 read once — B on an eye NOT handed kinds (J49, ruling 199; 2026-12-14 05:25 UTC, JACK)

- Frozen bar (`prereg/e2_unlabelled_eye.md`, `d888730c`): "falls" = E2-B late meals a life
  ≤ 2 × its own blind twin on ≥ 2 of 3 seeds. Reader `experiments/e2_read.py` (planted
  test + 2 mutants, `tests/test_e2_read.py`); cells from `j24_launch --variant e2 export`
  (pin `d888730c`, all 6 runs whole at 1M); receipt `/data/jack-logs/e2/reads.jsonl`.
- Read: E2-B **0.69 / 0.57 / 1.30** late meals a life (mean 0.85) vs E2-F-blind
  **5.84 / 9.55 / 12.20** → B / blind 0.117 / 0.060 / 0.107 → **"falls", 3 of 3.**
  Beside (moves no bar): θ_late 15.77; S2-B on bins16/kind 33.11; no dark eye (dev. 1b).
- What the read says, plainly: on `row128`/`paint="name"` the same learner that eats 33 a
  life on the kind-coded bins eats **under one** — and ~10 × LESS than its twin whose
  eye is zeroed. The eye is not merely unhelpful, it is harmful. The blind floor itself
  looks alive (E2-F-blind mean 9.2, the same order as the race's own floor), so the
  instrument is not dead; B also dies more (294–337 lives vs 197–217 for its twin).
- Branch (ruling 199): **perception is the open problem.** A's bins16 arm stays unstamped.
  Combined with §9 (bins16 primary saturated by a hand planner at < 2 × B), the race as
  priced cannot tell brains apart on bins16 and B cannot eat on the unlabelled eye.
- Not yet known (a measurement, not a guess, settles each): whether the harm is the
  256-wide obs drowning proprio/interoception under VecNormalize, the learner reading
  "name" paint as noise, or too few decisions for a 256-wide input. Cheapest first test:
  E2-B with the eye replaced by a fixed-noise vector of the same width (if it also
  falls below blind, it is width/normalisation, not perception). The sitting orders.

## 11. e2b read once — why seeing made B worse than blind (J53; 2026-12-15 14:45 UTC, JACK)

- Frozen bar (`prereg/e2b_why_blind.md`, FROZEN `83de251f`): an arm "eats" = late (≥ 150k) meals
  a life > 2 × its seed's Z (eye zeroed, width kept); "harms" = < 0.5 × Z; ≥ 2 of 3 seeds.
  Reader `experiments/e2b_read.py` (`4103391c`); cells `j24_launch --variant e2b export` (all 12
  runs whole at 300k, rc 0, pin `83de251f`, Kaggle T4); receipt `/data/jack-logs/e2b/reads.jsonl`.
- Z (floor) 3.63 / 1.78 / 2.47 late meals a life (seeds 3101–3103).
  **N** (1152-wide i.i.d. noise, no information) 1.12 / 0.84 / 1.14 → ×0.31 / 0.48 / 0.46 → **HARMS 3/3.**
  **NB** (`namebits` eye, flat) 0.37 / 0.31 / 0.71 → ×0.10 / 0.18 / 0.29 → **HARMS 3/3.**
  **S** (circular conv encoder on `namebits`) 0.53 / 0.55 / 0.80 → ×0.15 / 0.31 / 0.33 → **HARMS 3/3.**
- What it says, plainly: noise of the eye's width alone, with nothing to see, halves what B eats
  late — so the input's SIZE poisons B before its content can help (prereg branch "N harms").
  The real eye harms MORE than noise (NB below N on 3/3): the information is not reaching his
  eating, and a conv in front does not fix it (S harms, S is not the repair). Nothing eats.
- Branches fired (J53): "N well below Z" → **width/scale is the fault**; "nothing eats" → **no race
  draft**; e2c's read is the next evidence. A pilot (3 seeds, 300k): a direction, not a verdict.
- The one published fix, named, NOT run: VecNormalize (running-stat norm) is ALREADY on, so plain
  obs-norm is not it. The record's answer to a wide sight block beside a few body numbers is the
  SAC-AE / DrQ-v2 trunk: the sight features are projected to a SMALL code (50) through
  Linear → LayerNorm → tanh before they meet the body numbers (Yarats 2019, 2021). Our S has NO
  such trunk: it concatenates 2,048 conv features straight with ~12 body/needs numbers
  (`conv_eye_s.py` docstring, "no extra projection") — the same drowning N shows. A sitting orders
  whether that trunk is the next arm.

### 11 (b). e2c read once — the mouth-named eye (J53; 2026-12-15 20:22 UTC, JACK)

- Frozen bar (`prereg/e2c_mouth_eye.md`, FROZEN `08af3686`, e2b's bar): same "eats"/"harms" as
  above against this kernel's Z; **H credited only if H eats AND HY does not.** Reader
  `e2b_read e2c` (`4103391c`); 9 runs whole at 300k, rc 0, pin `837b11c7`, Kaggle CPU; receipt
  `/data/jack-logs/e2c/reads.jsonl`, stdout `/data/jack-logs/e2c/e2b_read_once.txt`.
- Z (floor) 2.91 / 1.21 / 1.65 late meals a life (3101–3103).
  **H** (vision 1152 → 256, each ray's look re-named by what his mouth found when he ate it)
  9.54 / 1.24 / 10.92 → ×3.28 / 1.02 / 6.62 → **EATS 2/3** (s3102 neither).
  **HY** (same width, same imprint count/timing, label from a random recent look) 0.48 / 0.58 /
  0.79 → ×0.16 / 0.48 / 0.48 → **HARMS 3/3.** → **H credited: True.**
- What it says, plainly: the same 256-wide input, filled by his own meals, lifts late eating
  3–7× on two seeds; filled with wrong names it poisons him like e2b's noise did. So the width is
  not what kills a 256-wide eye — what the numbers MEAN is; and a meaning he learned himself from
  his mouth reaches his eating at 300k where the raw `namebits` eye (NB, ×0.10–0.29) did not.
  Inside him, learned from his own meals (philosophy 2). A pilot (3 seeds, one seed flat): a
  direction, not a verdict. HY harming 3/3 also fires the prereg's "H or HY harms" line for HY:
  a mis-named lift poisons B.
- Branch fired (J53 e2c): "H eats and HY does not" → the mouth-named eye is a candidate eye for
  the race's eye question; e2b gave no winner to stand beside, so H is the only one. Whether to
  draft `stage2_race_e2.md` with H as B's eye (e2b's branch said "no race draft") is the sitting's.

## 12. E3 read once — a teacher's labels in the critic only, on eye H (J57, rulings 227/228; 2026-12-21, JACK)

Five seeds 3101–3105, every clause ≥ 4 of 5 (`e3_teacher_labels.md` RESULT). eats 3/5 ✗, **teaches 1/5** ✗,
control fails 3/5 ✗, survives 5/5 ✓ → **VOID: the label-free twin E3-X did not fail** — what gain there is
comes from width / the extra channels, not the labels. The record's asymmetric-critic speed-up (Pinto 2018)
did NOT show on a ray eye from birth at 300k. Closed for stage 2: H stands as the race-eye, no teacher in B's
rig (J60 drafts the race on H without E3-A). Pilot size: a direction, not a race verdict.

### 12 (b). Brain A's pilot on H read once (J58, ruling 229; 2026-12-21 07:08 UTC, JACK)

`a_pilot_h.md` RESULT: twin 1.37 late meals a life (< VOID floor 2.84 — the world does not leak); A 4103
**1.75** (does not eat late), A 4104 **21.82** (eats late, 15.9 × twin) → **"A below B's 2-of-3 on H at
300k (pilot)", no verdict.** After the read, per 50k: 4103 rose to 9.1 at 100–150k then fell to 1.2 / 2.5;
4104 rose to 29.7 at 150–200k. So A LEARNS on H on both seeds and holds it on one; the record's
prediction (A eats at least as early as B on a vector eye) is half-met at 300k: as early, not as reliably.
Two seeds: a direction. J60 takes its part (c) (no A arm at 300k; what A needs, and the cheapest test).

### 12 (c). What the two reads say together about the race on H (Next-up 1; 2026-12-21 15:35 UTC, JACK — text only, no run)

From the RESULT blocks of `e3_teacher_labels.md`, `a_pilot_h.md` and e2c (§11 (b)); nothing re-read.
- **B on plain H now has five seeds, not three.** E3's E2CM-H column (3101–3103 are e2c's own cells,
  3104–3105 new): 9.54 / 1.24 / 10.92 / 2.12 / 3.25 late meals a life against Z 2.91 / 1.21 / 1.65 /
  1.92 / 1.60 → ×3.28 / 1.02 / 6.62 / 1.10 / 2.03 → by e2c's "eats" (> 2 × Z) **3 of 5** (3105 by a hair).
  e2c's "2 of 3" was the high end: H is an eye B eats through on about half its seeds at 300k.
- **A on H: 1 of 2 seeds eats late (21.82, ×15.9 its twin), the other learned then lost (9.1 → 1.2).**
  A's best life out-ate every B life on H; its worst fell to B's floor. Different seeds, different
  bars (A against its twin, B against Z): **not a paired comparison — no ranking of A vs B follows.**
  *Correction 12-22 06:35 (JACK, `a_pilot_rate_probe`):* "learned then lost" is the per-life rule's artifact — it
  counts finished lives only, and 4103's four end-of-run lives (22/46/57/48 meals) were unfinished (85 % of its
  late meals dropped). Late meals per 1k decisions, all lives prorated: twin 0.094, 4103 0.388, 4104 0.505;
  4103's last 50k is its best (0.70). *(12-23: these A rates are 4 × too small; per decision lived 0.377, 1.552, 2.021, 2.8.)* The once-read branch stands as read; the sitting weighs the rule.
- **The strongest B arm on H was the control, not the teacher.** E3-X (actor = plain H; critic also sees
  80 mis-timed, deranged label numbers) 11.13 / 6.45 / 12.65 / 10.00 / 1.45 → × Z 3.8 / 5.3 / 7.7 / 5.2 /
  0.9 → 4 of 5 by the same "> 2 × Z" yardstick (a post-read observation, no clause was written for it).
  Read honestly this is seed variance plus a critic that is wider than the actor; it is NOT evidence that
  labels help (the frozen read is VOID), and it is a candidate only if a pre-registered row names it.
- **Together:** both brains can learn to eat through H within 300k, and neither does so reliably on two
  to five seeds. The race the record predicts (A ≥ B per decision on a vector eye, §5) is neither shown
  nor refuted; the spread inside each brain is as large as any gap between them. What the race on H
  needs before it can separate them is seeds (ruling 187's n 21), not a new eye or a teacher — and for A,
  seeds at a price (`stage2_race_h.md` part (c): ≈ 11.8 T4-h a 1M life; A-H2 ≈ 7 T4-h for two more 300k).
  B's arm on plain H stays as J60 drafted it (case (a)); the open line is the dark-eye condition, the sitting's.
