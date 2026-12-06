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

- 12-02 · **A ruler that can fail on the kind eye** (Vision encoder; ruling
  134/140, ORDERS "the lab's next unit"; `kind_ruler.py`, rule frozen and
  pushed `6e9b2155` before the run). Bet: decisions from first meal to
  fifth separates a namer that KNOWS food (`told`) from guess-and-cross-off
  (`yoked`). Kill: told not faster on 6 of 8 worlds and 1.5x by median.
  Prior: own_kind's ceiling; no published forager is judged on time to
  re-find a class after one meal (§26/§28). **Dev found the plain measure
  dead**: on 1101 all six arms ate every 251 decisions (T5 1003 each) —
  parked on the item, eating its regrowth. Fix: RELOCATE after every meal
  (forced respawn, food re-laid). **CAN FAIL**, 8 fresh worlds 3101-3108:
  told median **630** (7 of 8 reached), yoked / its no-unlearning twin /
  babble censored 8 of 8. Beside: his own mouth's table median 805 (equals
  told on 4, lost 3 — one wall named first never recovered); without
  unlearning 1,627. Caveat: yoked's imprints were 0 of 10 on food here, an
  easy twin — the race adds a random-lit-kind twin. Ruler EXISTS → INBOX.
  END-FIT 2. Philosophy 3, 4, 5.

- 11-26 · forge pool: scout N2 entered as **K9** (resets with the critic's
  layer norm off) + its control **C4**, round 2 only (ruling 129); pool ok 18.

- 12-03 · **Learn only in sleep** (Memory and sleep / Consolidation; PLAN
  right column "concentrated sleep vs the same learning spread evenly";
  `sleep_burst.py`). Bet: brain B loses nothing if ALL its updates wait for
  a night (D decisions awake, then D updates idle) — then the awake Jack
  needs only inference on a person's machine (END-FIT 2). Kill, declared
  before the run: on B's reproduced row 1 (Pendulum, 20k, seeds 0–4)
  sleep1000's final skill worse than even's by > 50, or its lived return
  worse by > 15 %; VOID if never-learns ctrl lives above −1000. Prior: SPEQ
  (1 preprint) bursts win only with dropout; deployment-efficient RL
  (Matsushima 2021) — plain SAC with few policy updates does badly; no
  day-length equal-update number published. Budget: ~1 CPU-h, reachable.
  **DEAD BY ITS RULE by 1.2 points** (5 seeds, `sleep_burst.py`, logs
  `/data/jack-logs/lab/sleep_burst`): sleep1000 lived −337.3 vs even −292.3
  (bar −336.1); final −171.8 vs −161.2 (bar 50, held). Ctrl −1230 (failed as
  required). Beside, unjudged: sleep200 lived −298.9 / final −141.6;
  sleep4000 lived −471.1 / final −140.6. What he KNOWS after the nights is
  unhurt at every night length; the cost is waking on a stale policy, mostly
  early (first 20 lives −949 vs −782; last 50 −189 vs −179). Philosophy 3, 4.
- 12-04 · **One night per life** (Consolidation; same file, `--judge
  sleep200`). Bet: a night after EVERY life (200 decisions, 200 updates) costs
  nothing awake. Seen only on bet 1's seeds, so judged on FRESH seeds 5–9,
  arms even / sleep200 / ctrl. Kill, declared before the run: sleep200 final
  worse than even's by > 50, or lived worse by > 15 %; VOID if ctrl lives
  above −1000. Prior: as above; Pendulum only, not his world.
  **ALIVE BY ITS RULE** (12-06, read ONCE on the whole five; seeds 5–9,
  `sleep_burst.py` @d2a1a660 from clean worktree, logs
  `/data/jack-logs/lab/sleep_burst_bet2_whole/`, 15/15 cells 20k steps):
  sleep200 lived −300.9 ± 14.2 vs even −292.6 ± 15.2 (bar −336.5, held by
  35.6); final −164.8 ± 33.5 vs −157.1 ± 15.1 (gap 7.7, bar 50, held). Ctrl
  −1229.8 (failed as required — not VOID). Updates 20,000 vs 19,900. The
  earlier 3-seed partial (`sleep_burst_bet2/`) is not evidence and was not
  read. Pendulum only: a night after every life costs B nothing awake HERE;
  his world is untested. Philosophy 4, 7 (END-FIT 2: inference-only waking).
