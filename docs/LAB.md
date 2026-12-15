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

- Folded 12-14 (long forms in git at `441a7f39`): 12-03/04 **sleep bets 1–2**
  (Consolidation, `sleep_burst.py`, Pendulum, 20k): night every 5 lives DEAD
  (lived −337.3 vs even −292.3; the cost is waking on a stale policy, early);
  night every life ALIVE (−300.9 vs −292.6) → stage-3 candidate (ruling 191).
  12-06 **bet 3, nights that grow with age** ALIVE, age claim SHOWN (seeds
  10–14: grow lived −304.2 vs even −311.5; reversed twin −505.4, fails 5/5;
  ctrl −1234.4) → stage-3 candidate (ruling 202); bet 4 (dropout) DEAD
  (−376.2): the early cost is a stale policy, not an overfit critic.

- 12-09 · **World's true ceiling — a told forager that cannot get stuck** (World;
  `e1b_unstuck_ceiling.py`, long form `ed40a855`) · E1's planner + an escape:
  **5.51 / 1k** vs kill 6.80 → DEAD, saturation STANDS (1.62 × B). But unstuck
  it lived 100k decisions on 3/3 seeds, 0 deaths: §9's "it starves" was the
  planner, not the world → INBOX. Philosophy 3, 4.

- 12-14 · **The mouth names it, on the eye that hands nothing** (Vision
  encoder; `hindsight_nb.py`, `mouth_eye.py`; new reason to reopen the closed
  hindsight eye: on J53's unlabelled `namebits` eye the kind is NOT handed).
  **Bet:** at each meal he stamps the 8-bit look of his nearest ray; each ray
  gets [closeness, LIFT of its look] (at-mouth-when-eating ÷ near-at-all),
  1152 numbers → 256, "this look is food" from his own mouth in a few meals.
  **Kill (frozen `441a7f39` before judge seeds; dev 7301: raw .308, HL .428,
  yoked .328):** seeds 7341–7343, 20k random decisions, J53's ridge probe on
  new lives; ALIVE iff on ≥ 2/3 HL ≥ raw + .10 and ≥ yoked + .10, mean ≥ .45.
  **Prior:** hindsight relabelling (Andrychowicz 2017), tracking labels
  (Pathak 2017) at 10⁴–10⁶ clips; conditioned taste preference; none at ~5
  meals. **READ: ALIVE 2/3** — HL .420 / .710 / .733 (mean .621) vs raw .334
  / .206 / .398, yoked .145 / .258 / .208; 7341 missed the raw margin by .014.
  Kind-handed bins16 on the same lives .463 / .463 / .627 — HL beat it on 2/3
  (not claimed: the told-shape table read lower, .521/.559/.476, unexplained).
  The mouth named food on 15 of 17 imprints (obj0/1/2), yoked mostly walls.
  Live form built: `MouthEye` + `YokedMouthEye` (tables online from empty,
  carried across death, `state()` for a chain; test ALL PASS, unnamed-imprint
  mutant caught). Cannot say: that B USES it — random policy, probe only.
  → INBOX: an arm H (+ yoked twin) beside J53's Z/N/NB/S. Philosophy 2–4, 7.

- 12-14/15 · **Person model (VACANT), partial checking** (`lab_partial_trust.py`
  frozen `ea3a2445`; `lab_censored_trust.py` frozen `1045fe2a`; seeds 0–9;
  long form of 12-14 in git at `3b5a150c`). Rig: 4 sites; an ignored claim is
  checked only if his own one-site guess finds food. **Seat finding** (→ CHAMPIONS
  Next-up 4): the shipped w30's migration falls **.779 → .110** under partial checking.
  Bet 1 **forget by time** (h 30 rounds): DEAD by (c) by .005 — migration .557
  vs w30 .110 (9/10), claim life .716 vs .771. Bet 2 (12-15) **read the silence**:
  an ignored claim his search did not refute enters the w30 window as a soft
  label p/(p+(1−q)(1−p)), q learned from his own second searches. Prior: Bayesian
  search theory (Koopman 1946, Stone 1975), the update on a failed look; never
  applied to whose word to trust. **DEAD by (c) and (f)**: migration **.487** vs
  w30 .110, exp .156 (10/10 wins), but claim life .699 vs .771 (bar −.05) and the
  twin with q=0 (silence carries no information) reached **.374** (bar ≤ .337):
  most of the gain is the ignored claims entering the window, not the evidence
  (+.113). Both arms fail (c) by a similar cost (−.055, −.072): **re-trying a
  voice he stopped following costs claim life on this rig, by time or by evidence.**
  Unrun: a ruler pricing that exploration (meals, not divergence; both arms eat
  more on the swap life, 102.6 / 99.6 vs 84.5, and less on the claim life, 118.4 /
  119.3 vs 122.5). Philosophy 1, 3, 4, 7.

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
  **READ:** pending.
