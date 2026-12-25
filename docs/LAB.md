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

- Folded 12-02 (long forms in git at `bf55a099`): 11-21 **hindsight eye** (imprint the nearest ray's
  colour at each meal; `hindsight_eye.py`) ENTERED → **CLOSED 12-05 (J38): NOT SHOWN at 500k, 1/5 seeds**; 11-22 **lit from empty** (`live_eye.py`) ALIVE, ENTERED: 70 vs
  babble 12, yoked 27, unlearning NEEDED; 11-24 **fed once** (Curriculum)
  DEAD at pilot (1,038 vs 1,712, the name was wrong 7 of 15); 11-25
  **own bins** DEAD (own 65 = handed 65, yoked 17); 11-25 **name all in
  reach** DEAD (6 vs 19, bar 9.5); 11-26 **own kind** (`own_kind.py`) DEAD
  BY ITS RULE: live 73, yoked 57 — on the kind paint both sit on the regrow
  ceiling, so the twin did not fail (ruling 134 asks for a ruler that can).

- Folded 12-15 (long forms in git at `e64516f4`): 12-02 **kind ruler** ALIVE → INBOX (told median
  630 decisions to 5th meal, twins censored 8/8); 11-26 forge scout N2 → **K9** + C4 (ruling 129);
  12-09 **unstuck ceiling** DEAD 5.51 / 1k vs kill 6.80, saturation STANDS, but unstuck it lived
  100k decisions 0 deaths (`e1b_unstuck_ceiling.py`).

- Folded 12-14 (long forms in git at `441a7f39`): 12-03/04 **sleep bets 1–2**
  (Consolidation, `sleep_burst.py`, Pendulum, 20k): night every 5 lives DEAD
  (lived −337.3 vs even −292.3; the cost is waking on a stale policy, early);
  night every life ALIVE (−300.9 vs −292.6) → stage-3 candidate (ruling 191).
  12-06 **bet 3, nights that grow with age** ALIVE, age claim SHOWN (seeds
  10–14: grow lived −304.2 vs even −311.5; reversed twin −505.4, fails 5/5;
  ctrl −1234.4) → stage-3 candidate (ruling 202); bet 4 (dropout) DEAD
  (−376.2): the early cost is a stale policy, not an overfit critic.

- Folded 12-16 (long forms in git at `d2efdab2`): 12-14 **mouth names it** (Vision encoder,
  `mouth_eye.py`) ALIVE 2/3 → e2c's arm H (HL .420/.710/.733 vs raw .334/.206/.398, yoked
  .145/.258/.208); 12-14/15 **person model, partial checking** (VACANT; `lab_partial_trust.py`,
  `lab_censored_trust.py`): shipped w30's migration falls .779 → .110 when only followed claims are
  checked; forget-by-time DEAD (.557, claim life .716 vs .771), read-the-silence DEAD (.487, but its
  q=0 twin .374: the gain is re-entry, not evidence) — re-trying a dropped voice costs claim life
  (unrun: a ruler priced in meals, both arms eat more in total).

- Folded 12-21 (long forms in git at `0fdfa499`): 12-15 **mouth taxis** (`lab_mouth_taxis.py`; fixed
  approach reflex toward the look his own mouth table lifts, reversal when blocked) **ALIVE 3/3** — H
  55/63/78 meals vs babble 4/5/14, yoked 3/23/15, nearest 15/15/13, told 94/95/83 → INBOX (B on H with the
  reflex as exploration prior; no seat now, ruling 231). 12-16 **faced birth** (`lab_faced_birth.py`; the
  hand walks him into ONE food) **DEAD 1/5**: D5 earlier on 4/5 but halved on 2/5; UNNAMED failed 3/5; the
  2nd meal still took 492–3,007 decisions.
- Folded 12-22 (long forms in git at `56cd7099`): 12-21 **food tour** (`lab_food_tour.py`) **DEAD 1/5**: the
  erased-name twin ate most (88.2 vs 72.4); regrowth, not naming, sets the pace; hand line closed (0 of 3).
  12-21 **Garcia eye** (Taste; `lab_garcia_eye.py`; at malaise onset, bitter meals of the last 500 decisions grudge
  their look, on mouth_taxis H) **DEAD 1/3**: toxic meals H 31/13/22 → G 2/4/8, placebo sickness 31/13/34,
  integrity deaths 19 → 1; bar under TOLD's accidental floor, and the grudge starved him. Taste did not potentiate (GN = G).
- Folded 12-25 (long forms in git at `80da5f80`): 12-22 **mouthing** (want under the fast path; `lab_mouthing.py`; a look is worth
  what chasing it has PAID) **ALIVE**: 5th meal median 1,413 decisions vs H 3,187 (4/5), late meals 212 vs random-credit 97; the early gain is
  trying everything, not learning; he feeds on THREE ground foods. 12-22 **two-sided ledger** (Taste, VACANT; `lab_two_sided.py`; paid minus felt loss)
  **ALIVE**: excess poison 150 → 21 (placebo in time 124), safe meals .86 of told, deaths 55 → 4; TASTE earned nothing (no-taste arm did as well): needs
  foods that look alike. Its page waits on his pay (INBOX 12-23).

- 12-23/25 · **Finding himself by looking** (Episodic retrieval / Body schema, for V7's memory race; `lab_lookback.py`, page `prereg/lab_lookback.md`).
  **Bet:** his own short walks can teach a small net "where does that look I kept lie from me", and with it he finds his way back to food, told no place, no
  heading, no room shape. **May beat the holder:** J67's `Ml` was handed the square room; summed steps lose him in a minute. **Kill:** L < 1.5 × R, or the false-place
  twin, or his steps alone, does nearly as well. **Prior:** ViNG (arXiv 2012.09812), home vectors from noisy odometry (arXiv 2405.03827): real robots, summaries
  only; no published learner does this from scratch on 16 bins (PRIORS §37). Cost here: 162k decisions of wandering, 10 CPU-min of training. **Found, on walks on file:**
  way back right to 45°, by age 1–100 / –300 / –700 / –1500 decisions: .89 / .84 / .80 / .71 vs steps alone .68 / .52 / .30 / .14 (one held-out walk). The turn between two
  looks was never labelled, yet it comes out within 22.5° on .70 of pairs 2–3.5 m apart (hand ring match .44). **Dead builds, same two dev seeds:** steer by the net at each look (2.9 / 3.5
  but the way right only .22–.35 of the time: false attractors), a cloud per place (2.4 / –), snap to a known spot (1.4 / 2.1). **Dev of the frozen build** (10k decisions, meals per 1k): L 2.3 / 5.2,
  R 1.9 / 1.8, false places – / 2.5, told M 3.4 / 6.7: one good seed, one thin, best of four builds, so expect less. **ALIVE at pilot, unjudged:** 25 cells on seeds 7521–7525
  fly on Kaggle CPU at the first free seat and read themselves once → `/data/jack-logs/lab_lookback/judge/read.txt`. By hand still: the cloud, the turn between two running looks, the table. Next if ALIVE:
  its arrow in place of BT's told arrow in L7's redo. Philosophy 1, 2 (no borrowed part, no true label), 3, 4.
