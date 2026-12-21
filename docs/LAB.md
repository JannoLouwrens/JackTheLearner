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

- 12-15 · **Mouth taxis — an innate approach reflex whose TARGET is his own** (Deliberation /
  fast path, VACANT; `lab_mouth_taxis.py`; new reason to reopen run-and-tumble's "the gap is the
  WANT": e2c credited the mouth-named eye H). **Bet:** fixed reflex form, learned content: push
  along the body-frame ray whose look has the largest lift × closeness in MouthEye's table (empty at
  birth, from his own meals), babble if no look has lift > 1; a reversal reflex on his own speed
  sense when blocked (< 2.5 cm/s over 10, random push × 15; dev showed told pinned 1,800 decisions
  without it). No weights trained. **Kill (frozen before judge seeds; dev 7301 at 20k: H 77 meals,
  TOLD 87, BABBLE 9, HY 14, NEAREST 15):** seeds 7351–7353, 20k decisions from birth, E2NB world;
  ALIVE iff on ≥ 2/3 H ≥ 2×(BABBLE+1), ≥ 2×(HY+1), ≥ 1.5×(NEAREST+1), and mean H ≥ .25 × mean TOLD.
  **Prior:** autoshaping (Brown & Jenkins 1968: approach to a food-paired cue in ~50 pairings),
  chemotaxis run/reverse (Berg & Brown 1972; Pierce-Shimomura 1999); reflex-guided exploration
  under RL (innate behaviour priors) — none on a look named by the agent's own mouth. Budget: minutes.
  **READ: ALIVE 3/3** — H 55 / 63 / 78 meals vs BABBLE 4 / 5 / 14, HY 3 / 23 / 15 (fails, 0 food
  imprints), NEAREST 15 / 15 / 13, TOLD 94 / 95 / 83 (H = .72 of told); deaths H 2/1/1 vs babble
  6/5/4. From ONE meal's naming he forages at 3.3 / 1k with no weight trained. Cannot say: that B
  learns faster with it under him. → INBOX: B on H with the reflex as its exploration prior (+ HY
  reflex twin). The form is innate and fixed; only its target is learned. Philosophy 1–4, END-FIT 1.
- 12-16 · **Faced birth — a parent's hand walks the newborn into ONE food; his own mouth names it**
  (Curriculum, VACANT; `lab_faced_birth.py`; reopens `fed_once` DEAD 11-24 with its two unrun
  reasons: that name was wrong 8/15 because he was set down side-on, and nearest-at-bite, not LIFT).
  **Bet:** first birth only, the hand sets him at the legal cell nearest the nearest food, turned to
  face it, and pushes forward until he eats (cap 400; every decision charged); then the mouth-taxis
  reflex as the holder. Might beat no staging because his first meal came at 1,113–5,299 decisions of
  babble. **Kill (frozen in the file before judge seeds; dev 7301: D5 BORN 2,522, FACED 1,431,
  UNNAMED 1,815; BORN = mouth-taxis H byte-for-byte, 77 meals):** D5 = decision of the 5th meal
  (hand meal counts; censored 20k); seeds 7361–7365; ALIVE iff on ≥ 4/5 D5(FACED) ≤ .5 × D5(BORN)
  AND D5(UNNAMED: the hand meal's imprint erased) ≥ 1.5 × D5(FACED), and mean meals FACED ≥ .9 ×
  BORN. **Prior:** Avalon's success-gated dial with food 0.5 m ahead (0.716 vs 0.001, 5×10⁷ steps);
  Ecological RL helpful starts that wear off (0→70%); Galef's rats learn food identity from one
  exposure — none at one provisioned meal named by the agent. Budget: 15 × 3 CPU-min.
  **READ: DEAD 1/5** (only 7362 met both clauses). D5 FACED 1,863 / 3,007 / 3,508 / 4,192 / 2,064
  vs BORN 9,161 / 6,716 / 3,353 / 4,613 / 2,954 (FACED earlier on 4/5, half on 2/5; 7363's newborn
  ate at decision 37 by luck); UNNAMED 2,281 / 7,644 / 5,779 / **544** / 7,454 (fails as required on
  3/5). Meals 68.2 vs 61.6 (no harm); deaths 3 vs 8, UNNAMED 6. Why: one named meal does not make
  the next one quick — the 2nd meal still took 492–3,007 decisions: on namebits each food wears its
  OWN look, so one meal names one food of three. Unrun: the hand shows him EACH food once. Philosophy 3, 4.
- 12-21 · **Food tour — the hand walks the newborn into EACH food once** (Curriculum, VACANT;
  `lab_food_tour.py`; the unrun reason faced birth left: one meal names one food). **Bet:** first birth,
  hand-faced push into the nearest food, then into the other (this world has 2 floor foods), then the
  mouth-taxis reflex. **Rule (frozen in the file before dev; judge seeds 7371–7375):** D3 = decision of
  his 3rd OWN meal (hand meals excluded; censored 20k); a seed wins iff D3 TOUR ≤ .5×BORN AND ≤ .75×FACED
  AND TOURX (imprints erased) ≥ 1.5×TOUR; ALIVE iff ≥ 4/5 and mean meals TOUR ≥ .9×BORN. **Dev 7301:**
  BORN/FACED byte-equal to 12-16 (77 meals, D5 2,522 / 1,431); D3 BORN 1,368, FACED 1,251, **TOUR 2,857**
  — after the 2nd hand meal no look holds lift > 1 for 2,000 decisions (lift 7.5 → 1.0 in 12).
  **Prior:** as faced birth (Avalon dial; Galef one-exposure). Budget 20 × 3 CPU-min. READ: pending.
