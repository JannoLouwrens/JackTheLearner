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

- Folded 12-21 (long forms in git at `0fdfa499`): 12-15 **mouth taxis** (`lab_mouth_taxis.py`; fixed
  approach reflex toward the look his own mouth table lifts, reversal when blocked) **ALIVE 3/3** — H
  55/63/78 meals vs babble 4/5/14, yoked 3/23/15, nearest 15/15/13, told 94/95/83 → INBOX (B on H with the
  reflex as exploration prior; no seat now, ruling 231). 12-16 **faced birth** (`lab_faced_birth.py`; the
  hand walks him into ONE food) **DEAD 1/5**: D5 earlier on 4/5 but halved on 2/5; UNNAMED failed 3/5; the
  2nd meal still took 492–3,007 decisions.
- 12-21 · **Food tour** (Curriculum, `lab_food_tour.py`, long form at `40dbdd39`) **DEAD 1/5**: D3 TOUR
  1,369/3,560/943/715/929 vs BORN 3,160/3,471/3,462/661/557; the erased-name twin TOURX ate most (88.2 vs 72.4)
  — regrowth, not naming, sets the pace; a hand-bought name is diluted (lift = meal share ÷ sight share). Hand
  line closed (0 of 3). Desk check 12-21 of its one unrun reason: on mouth_taxis H's late meals already equal
  TOLD's (127 vs 129, food lifts end 1.5–2.6), so a non-diluting lift has nothing to win there — not built.
- 12-21 · **Garcia eye — his own sickness un-names a look** (Taste, VACANT; TA.03 never built in his world;
  `lab_garcia_eye.py`). **Bet:** mouth_taxis H + J40's toxic twin (obj1, dose .15 = Q_FIRST, 30 s delay) +
  one innate fast path: at malaise ONSET, bitter-tasting meals of the last 500 decisions grudge their look;
  latent inhibition (averse iff grudges ≥ .5 × that look's meals). Beats H because H names the poison as food.
  **Kill:** placebo sickness (GR, G's onsets shifted in time, binds GN-style) as clean as G. **Prior:** §32 —
  CTA one trial in rats/quail; no RL agent shows one-trial aversion over minutes; TA.02 fixture .983; E1/E3
  open. Budget 18 × 3 CPU-min. **Rule (frozen before judge seeds 7381–7383; dev 7301 only):** CLEAN(X) iff
  toxic T(X) ≤ .2×(T(H)+1) AND safe S(X) ≥ .8×S(H); seed wins iff CLEAN(G) AND NOT CLEAN(GR); ALIVE iff ≥ 2/3.
  GN (no taste tag) and GY (grudge to a random look of his own meals) read only. **Dev 7301:** H toxic 43/72,
  16 integrity deaths; G 3/39, 0 (2 energy); GR 43/72, 16 (= H); GN = G; GY 8/53; TOLD-safe 4/67. Two dev
  repairs before the rule: one-strike grudge starved him (a misread look grudged the safe food), and a
  random-RECENT-look control kept the information.
  **READ: DEAD 1/3.** Toxic meals H 31/13/22 → **G 2/4/8**; placebo GR 31/13/34 (failed as required, 3/3);
  integrity deaths H 8/4/7 → **G 0/0/1** (GR 8/4/10). Safe meals H 0/74/64, G 31/82/**26**. Lost seeds:
  7382 G 4 > bar 2.8 — and TOLD-safe (5) misses the same bar: H ate poison only 13×, so .2×H sits under
  the accidental-touch floor; 7383 G's safe meals fell to 26: the mouth names the NEAREST look, and there
  the safe food's meals and three bitter ones imprinted wall-ish codes (245/247/254) — the grudge killed
  the reflex's only pointers (safe look's lift ended 0, grudge 0). GN (no taste tag) = G on 2/3, better on
  7383 (45 safe): taste did NOT potentiate here (foods already wear different looks). GY (random look of
  his own meals) = G on 7381/7383: latent inhibition does most of the work with two foods. Unrun, one new
  reason: imprint the look the MOUTH touched (forward hit at contact), not the nearest. Philosophy 1, 3, 4.
- 12-22 · **Mouthing — a look is worth what chasing it has PAID; an untried look is worth a try** (Curiosity /
  the want under the fast path; `lab_mouthing.py`). **Bet:** mouth_taxis's reflex, its lift replaced by V(look) =
  (meals + .2) / (decisions chasing it + 10), empty at birth, carried across death. Beats H because H's lift is 0
  until a babbled first meal (165–7,083 decisions) and DILUTES as he eats (food lift ~20 → 1.7: it divides by how
  often he sees food). **Kill:** the same optimism with payoffs credited to random looks (MX), or never (N), eats as
  much late. **Prior:** great tits sample both patches, then keep the better, near-optimally (Krebs 1978, Nature
  275:27, abstract); infants mouth new things and stop as they grow familiar (Ruff 1992, via reviews); optimism is
  unlearned inside nets (DOIE, AAAI 2022; OPIQ 2002.12174) — here it is a count. No agent found that does this over
  looks. **Rule (frozen before judge seeds 7391–7395; dev 7301–7303):** ALIVE iff A: 5th meal earlier than H's on
  ≥ 4/5 and median ≤ half; B: late meals ≥ 1.5 × (X+1) on ≥ 4/5 for MX and for N; C: summed late meals ≥ .9 × H's.
  Settings M0/E0 were the first tried, untuned. **Dev:** M 77/68/67 meals, 1st at 98/128/157, 0 deaths; H 77/22/–,
  1st at 1,113/7,083/165; late M 40/38/37, MX 19/14, N 20/15. Found: he feeds on THREE ground foods (the ball
  `obj2` too); every earlier TOLD ceiling was told two.
