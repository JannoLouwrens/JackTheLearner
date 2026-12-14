# LAB — the inventor's notebook (≤ 10 KB)

One entry per idea: date · seat · the bet · the number · ALIVE / DEAD / ENTERED.
A dead idea with a number is a result. Do not retry one without a new reason.
Folded 2026-11-12 23:40 (was 20 KB): full text of every entry is in git
(`git log -p docs/LAB.md`, last long form at `0275671`).

## Already known from the ladder (so nobody re-invents them)

- 08-23 · learning core · five cores screened in W0 · only `wm-latent` learned to
  survive (4.65σ vs null); `wm-efe` 2.05σ, `ppo-lp` 1.20σ, `ppo-needs` 1.06σ,
  `dreamer-xs` −0.94σ.
- 09-07 · control path · small plastic head 506, MLP 415, 57M-trunk arms 344–350,
  SB3 518 · VOID on the wrong null; re-run as `D1.1`.
- 08-24 · deliberation · lookahead gains 13 s ± 19 in W0 — too shallow a world.
- 08-13 · mood → movement · 0.23–0.38 vs chance 0.25 · DEAD as built.

## Ideas

- 11-11 · **Working memory — ring (rotating) store** · **SEATED, `WM.02` PASS**
  (`2103829`, seeds 100–104): ring 0.902 ± 0.196 vs GRU 0.579, null 0.347; shuffled
  0.127 and no-rotation −0.047 both failed as required. 1,031 params vs 4,872.
  Dead variants: angle init ×4 (0.106), no write gate (0.119). Open: a
  non-commutative register; ME.8 / LF.02 with the ring in place. Philosophy 3, 4.

- Folded 11-22 (long forms in git at `3b2b7845`): 11-12/13 **weaning** DEAD
  twice (weaned meals 1/9/1 vs null 2/0/3: he learns eating-where-born);
  11-12 **world/body**: rays pass over floor food, eye height DEAD, smell DEAD
  ×3 (PRIORS §14), pool drive trap fixed (`W0.PL`), GAMMA .99 DEAD, 88 of 120
  meals in 5 jackpot lives; **shelter law** NO WINNER (ruling 35);
  **exploration in bouts** DEAD (fed births 4/3/6 of 40: direction, not range);
  11-13 **meal replay** DEAD (margin .0985 < .10); 11-13/14
  **predict-then-push** ×3 DEAD (6/40, .017, 4/40 vs babble 5/40).

- 11-14/15 · **Run and tumble — climb without predicting** (Deliberation;
  `run_tumble.py`, long form `837b4c6f`) · *told* DEAD 8/40 vs babble 6;
  *steer* **ALIVE with the want GIVEN: 14/40 vs babble 3, coin-yoked 2** (first
  arm of nine to beat babble; oracle 38/40); *steerwant* (want learned from 14
  meals) DEAD 7/40 vs shuffled 7. The gap is the WANT, not direction. Unrun: a
  want from the CHANGE in each sense before a meal; the critic's value as the
  want. Not entered (a given want is advice, not his). Philosophy 1, 3, 4.

- Folded 11-24 (long forms in git at `aceba2e7`): 11-15 **ear taught by
  his own prediction of sound** DEAD (+1.8 / +2.3 points, bar +5.0);
  11-16 **eye as a streak** ALIVE → J12 (128 azimuths .900 vs 16 rays .528,
  knee at 128); 11-17 **finding himself, one look** ALIVE → ruling 38 (128
  rays .933 vs 16 rays .795, no compass; the turn-free key VOID on its
  control); 11-18/20 **place key learned from the passing of time, carried
  across death** ALIVE ×2 → ruling 63 (.934 vs turn search .933; carried
  to unseen worlds .294 / .680 / .945 at 15 / 60 / 360 lives; `place_key.py`,
  `place_key_carried.py`); 11-20 **taste teaches the eye** DEAD (.080 vs
  untrained .082 — the label; food wears one of 4 colour sets by world);
  11-21 **one parent's voice, pitch-warped** DEAD (+2.2 points, bar +5.0).

- Folded 12-02 (long forms in git at `bf55a099`): 11-21 **hindsight eye**
  (`hindsight_eye.py`) ALIVE, ENTERED (ruling 84) → **CLOSED 12-05: the race (J38, `eye_race.md` READ) says NOT SHOWN at 500k — beat its random-table twin on 1/5 seeds, mean 3.35 vs holder 3.40**: imprint the nearest ray's
  colour at each meal, count table .890 of looks on food, reflex 50 meals vs
  babble 2; 11-22 **lit from empty** (`live_eye.py`) ALIVE, ENTERED: 70 vs
  babble 12, yoked 27, unlearning NEEDED; 11-24 **fed once** (Curriculum)
  DEAD at pilot (1,038 vs 1,712, the name was wrong 7 of 15); 11-25
  **own bins** DEAD (own 65 = handed 65, yoked 17); 11-25 **name all in
  reach** DEAD (6 vs 19, bar 9.5); 11-26 **own kind** (`own_kind.py`) DEAD
  BY ITS RULE: live 73, yoked 57 — on the kind paint both sit on the regrow
  ceiling, so the twin did not fail (ruling 134 asks for a ruler that can).

- 12-02 · **A ruler that can fail on the kind eye** (Vision encoder; `kind_ruler.py`,
  long form in git at `ed40a855`) · ALIVE → INBOX: decisions from first meal to
  fifth, RELOCATE after every meal; 8 fresh worlds 3101–3108: told median
  **630** (7 of 8), yoked / no-unlearning / babble censored 8 of 8; his own
  table 805. Caveat: yoked imprints 0 of 10 on food (easy twin). Philosophy 3–5.

- 11-26 · forge pool: scout N2 entered as **K9** (resets with the critic's
  layer norm off) + its control **C4**, round 2 only (ruling 129); pool ok 18.

- 12-03/04 · **Sleep bets 1–2** (Consolidation; `sleep_burst.py`, long forms
  in git at `03be8bd6`; Pendulum, B's row 1, 20k, equal updates). Bet 1 night
  every 5 lives **DEAD by 1.2** (seeds 0–4: lived −337.3 vs even −292.3, bar
  −336.1; final −171.8 vs −161.2 held) — the cost is waking on a stale policy,
  EARLY (first 20 lives −949 vs −782; last 50 −189 vs −179); sleep4000 lived
  −471 / final −140.6, unjudged. Bet 2 night every life **ALIVE** on fresh
  seeds 5–9 (`sleep_burst_bet2_whole/`: lived −300.9 vs −292.6, final −164.8
  vs −157.1; ctrl −1229.8) → stage-3 candidate (ruling 191). `sleep_burst_b2/`
  and `sleep_burst_bet2/` are partial folders, NOT evidence, never read.
  Philosophy 4, 7.

- 12-06 · **Nights that grow with age** · **ALIVE** (Consolidation; PRIORS §6 "still
  unpublished: sleep tied to his sleep need"; `sleep_burst.py --judge
  grow,sleep1000do`). **Bet 3:** a night after every life while young
  (decisions 0–4k), every 5 lives (4k–8k), then every 20 (8k–20k) costs B
  nothing awake — bet 1 put the whole cost in early life, and infants sleep
  in many short bouts, adults in one long one. If it holds, 60 % of his
  life runs awake in 4,000-decision stretches with no learning compute
  (END-FIT 2: inference by day on a person's machine, learning at night).
  **Kill, declared before the run** (fresh seeds 10–14; arms even, grow,
  shrink, sleep1000do, ctrl; 20k decisions): grow's final worse than even's
  by > 50, or its lived worse by > 15 %; VOID if ctrl lives above −1000.
  **Twin:** `shrink` = the same nights in reverse order (long first); the
  AGE claim is SHOWN only if grow passes and shrink FAILS the lived bar —
  else grow passing says only "a mix of nights is cheap". **Bet 4 (same
  run, the record's predicted fix):** sleep1000do = bet 1's dead arm +
  critic dropout 0.01, same two bars vs even. Prior: SPEQ (RLC 2025,
  2501.08669) — critic bursts beat spread updates only with dropout;
  Matsushima 2021 — SAC with few deployments does badly; nobody publishes a
  night length that changes with age. Budget: 20 cells × ~10 CPU-min ≈
  3.3 CPU-h, box, detached — reachable. Pendulum only: his world untested.
  **READ ONCE 12-06 23:10Z** (25/25 + `summary.json`, `/data/jack-logs/lab/
  sleep_burst_bet3/`). **Bet 3 ALIVE, age claim SHOWN:** grow lived −304.2
  ± 25.9 vs even −311.5 (bar −358.2), final −160.2 vs −175.6 (bar −225.6);
  shrink lived **−505.4**, below the bar on 5 of 5 seeds (final −167.6 —
  it catches up, the cost is all early); ctrl −1234.4, not VOID. Plainly:
  long nights are free once he can act, and costly while he cannot — it is
  "do not go 4k decisions unlearning while incompetent", not proof of an
  infant clock. **Bet 4 DEAD:** sleep1000do lived −376.2 (bar −358.2;
  final −155.9, best of all) — dropout does not fix bet 1's early cost,
  which confirms the cost is a stale policy, not an overfit critic (SPEQ's
  fix answers a different failure). → stage-3 candidate beside bet 2
  (INBOX). Pendulum only. Philosophy 3, 4, 7.

- 12-09 · **The world's true ceiling — a told forager that cannot get stuck**
  (World / Curriculum seat, VACANT; PLAN "His world" right column: entry
  settings; J49 E1's read `708952b4`). **Bet:** E1's "saturated" (told planner
  3.067/1k vs B 3.40) is a planner pinned on obstacles, not the world's supply:
  instrumented replay of E1's seed 4302 — life 5 had food ready 100 % of 2,680
  decisions at 3.1 m and moved 0.007 m per 100 decisions; lives 2/1 moved
  0.001 / 0.026. **Arm:** E1's planner byte-for-byte + an escape (no progress
  over 10 decisions → random heading 15 decisions; 3 escapes on one target →
  skip it 200 decisions). Same world, seeds 4301–4303 × 100k, same ruler
  (obj0+obj1 per 1k). **Kill, set before the run (`ed40a855`):** per_1k < 6.80
  (2 × B) → saturation STANDS. Prior: none to cite — a world-specific ceiling.
  **READ ONCE 23:32Z** (`e1b_unstuck_ceiling.py`, `/data/jack-logs/lab/
  e1b_unstuck/`): **5.51 / 1k** (5.82 / 5.79 / 4.92; 1.62 × B, 1.80 × E1) →
  **DEAD by its kill: saturation STANDS** (now on a stronger ceiling). But the
  stuck planner was the whole of E1's dying: unstuck, the told forager lived
  **100,000 decisions on 3 of 3 seeds, 0 deaths** (E1: 27 lives, all energy),
  ~947 escapes a seed. So §9's "it starves" and "eating is supply-limited, a
  life cannot be kept" are wrong: the world feeds a forager that can move;
  at the race's ~8.6k-decision life it is ≈ 47 meals vs B's 33.11 (1.4 ×).
  Escape is crude, so 5.51 is still a lower bound; not re-run to pass a bar.
  → INBOX (correct §9's limits line). END-FIT 4–5. Philosophy 3, 4.

- 12-14 · **The mouth names it, on the eye that hands nothing** (Vision
  encoder; `hindsight_nb.py`; new reason to reopen the closed hindsight eye:
  on J53's unlabelled `namebits` eye the kind is NOT handed — ridge reads
  food's bearing .308 vs bins16 .566). **Bet:** at each meal he stamps the
  8-bit look of his nearest ray; each ray gets a channel = LIFT of its look
  (at-mouth-when-eating ÷ near-at-all), 1152 numbers become 256, and "this
  look is food" comes from his own mouth in a few meals instead of 128 rays'
  weights over 1M decisions. Could beat NB/S in J53's race: smaller, faster to
  bind, carried across death. **Kill (frozen before judge seeds; dev 7301
  only: NB .308, HL .428, yoked .328, told-shape .667):** judge seeds
  7341–7343, 20k random decisions, J53's probe; ALIVE iff on ≥ 2/3 HL ≥ NB
  + .10 and ≥ yoked + .10, and mean HL ≥ .45; VOID < 3 meals. **Prior:**
  hindsight relabelling (Andrychowicz 2017), object-tracking labels (Pathak
  2017) at 10⁴–10⁶ clips; conditioned taste preference; nothing at ~5 meals.
