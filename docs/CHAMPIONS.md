# CHAMPIONS.md — who holds each seat, and by what right

> Jack is assembled from the champion of every seat below. A seat changes
> hands ONLY by bakeoff verdict (WINNER, or TIE resolved to the cheaper arm),
> never by argument, fashion, or a new paper's fame. This file is the CURRENT
> STATE; docs/DECISIONS_RESOLVED.md is the history; the ledger is the proof.

## NOT SEATS — the permanent layer above every arena

Seats hold implementations. These hold the DEFINITION of Jack, set by the
owner, changeable only by the owner's word. No bakeoff, ablation, or metric —
however good its number — can touch them. **Bakeoffs decide HOW, never WHAT.**

- **The needs exist.** Hunger, thirst, sleep, temperature, company, mortality.
  The reward EQUATION competes below; the FACT of the needs does not — the
  owner ruled they stay for teaching and for relatability both. An arm showing
  "needless scores higher" changes nothing about this.
- **Every sense reaches one learning brain.** The END is fixed; the brain's
  ORGANISATION is raced (UB.10, BO.01 — non-unified arms scored-and-ineligible).
- **Nothing frozen or borrowed INSIDE him; pretrained models AROUND him are his
  world's adults** (GOAL.md, 2026-11-11). A ready-made model in a seat's ring is
  a scored-and-ineligible reference or a teacher/listener/judge — never a holder.
- **He learns by living, dies, and remembers** — the diary crosses death.
- **Memory is extractive, never generative** — he quotes his life or says nothing.
- **He is a someone**: talkable-to, knows his people by name, watchable.
- **Both drives exist** — curiosity AND needs; only their balance is empirical.
- **The method**: claims only by falsifiable tests; biology as oracle;
  caveman-realism; simplicity earned; the system is the product.
- **Who he becomes is not written here.** Character EMERGES — kindness is
  expected from his need for company, not decreed; his grasp that memories of
  people are OF people comes from attribution itself, not a rule. What
  emerges is observed and reported honestly; troubling emergence escalates to
  the owner — it is never silently patched, and never silently decreed either.
- **The owner's boundaries**: free compute only; the tenants are untouchable.

If a spec, arm, or verdict appears to conflict with this layer, the verdict
loses and the conflict escalates to DECISIONS_NEEDED.md. Sources: GOAL.md and
SYSTEM.md, which outrank this file.

## END-FIT — the finished Jack binds every seat (owner, 2026-11-13)

Owner, verbatim: *"our architecture must be like the points I mentioned"* — the
points are the closing section of `GOAL.md`. They are ENDS. Seats still change
hands only by verdict, but **a winner is ADOPTED only if every row below is
still reachable under it**, and every architecture cook-off says in its
registration which rows its arms were built to serve. A row is closed by a
PASSING spec, never by argument. "Today" is the living brain (`wm-latent` on
the survival stack) read from the code and the ledger on 2026-11-15, **amended up to 2026-12-27** (the bold clauses); the Director keeps that
column current. Gates reading "none registered" are registered when their part opens in stage 3 (ruling 89) — except the collapse guard, whose live test is forge round 1 (J18).

| the finished Jack | what it demands of the architecture | gate | today |
|---|---|---|---|
| **Human-like body** | the ONE brain drives the humanoid in the survival world; balance needs a faster loop than choosing does, inside one brain (fast and slow); hands that hold, carry and strike | `T2.01`, `LT.08`, `DP.02`; a grip rule: none registered | rover only (`cores.ACTION_DIM = 8`); one decision per 0.2 s; no hand holds anything; `D1.0` closed by the record (ruling 20). **11-22: a separate walking layer is being reproduced from the published recipe — row J10-1 FAIL 1 of 3, the resume fault named and fixed, five-seed re-run ordered (J10-2)** **12-06: the GPU walking path reproduces its published row (W-1, WalkerWalk 972 / 972 / 971, twin 30); `T2.01` is re-registered on HumanoidWalk, FROZEN at 128M steps, 3 of 4 runs home unread (J41). Still a standard body, not his; no hand; his own body and its 50 Hz reflex layer are stage 3.** **12-27: `T2.01` PASS (12-06) as a reproduction on a standard body; nothing of his own body since.** |
| **Trained here, handed over, still learning** | everything learned travels in one checkpoint to another machine; long learning without forgetting, without plasticity dying, without the latent going flat; small enough to live AND learn in real time on a person's own computer | `LF.02`, `T5.03`, `T5.04`, `NE.06`; hand-over gate `LF.06` (registered 11-13); collapse guard, size cook-off: none registered (order J9) | bit-exact resume proven on this box only; `LF.06` built, smoke only, parked behind a learner that forages (ruling 11-15/7); ~860k weights (fits); the other gates unrun; LEARNING_CORE §5.4's collapse diagnostic never built. **11-22: on the candidate brains — B's life (weights, replay, physics, world RNG) resumes bit-identically on this box (`b_life_mujoco_test`); A's checkpoint now carries its replay; A's maths passes rungs 1–3, 6, 7 of the Mac port on the Linux wheel (no Mac yet). Learn-then-lose is measured (10 of 10 runs): keeping is the forge's round 1** **12-06: the collapse guard has a verdict — periodic resets (K1) keep brain B eating late on 10 of 10 runs against 0 of 10 (forge round 1-L); round 2 races gentler keeps. B + K1 eats for 1M decisions on 20 of 20. Real-time learning on a person's own machine is untested for either candidate brain — a row the stage-2 verdict must not close.** **12-16 (k1b, read once): the guard needs a reservoir under a bounded memory — with only the last 100k decisions kept (FIFO), K1-B's late eating falls to 0.25–0.34 of the whole-life buffer's on 3 of 3 seeds; a 100k FIFO + 200k reservoir (Algorithm R, 50/50 batches) holds (r 1.04 / 0.91 / 0.50, 2 of 3). K1 holds its seat "with a reservoir"; the buffer this row's checkpoint carries is FIFO 100k + reservoir 200k, not the whole life. Size vs composition NOT separated (no 300k-FIFO arm).** **12-22 (forge round 3, read once by its frozen ruler at 1M × 10 seeds; no verdict moved): the gentler keeps did NOT beat K1 cleanly — keeping α fixed at 0.1 under K1's wipes (P6) climbs 0.833 vs B+K1 0.809 (late meals 37.9 vs 31.7 a life), a +0.02 margin with the base near its 1M ceiling (yardstick C5 0.814, never-trains twin 0.009); a wipe timed at a death (P2) 0.792 does not; weight decay with NO wipes (P7) FAILS 0.005, below the twin — so in his world nothing yet replaces the wipes. K1 keeps the seat (ruling 243); the reservoir clause above stands. He must decide 5 times a second: brain A was estimated at about 0.8 decisions a second on a person's CPU (ruling 232, inferred, not measured), so under A this row would lean on a person's GPU; to be measured before any seat is given.** **12-26: "holds" above was a count of sustained lives; in MEALS the 300k store costs him: 0.73 × the whole-life seat from 200k decisions on, 10 of 10 seeds (forge round 4), though at 1M `k1b`'s store kept rising. Forgetting or the batch mix: W50 is queued (J64). By arithmetic a year of his life is ≈ 160 GB, which fits a disk; untimed. B can now be stopped at any moment and wake the same (512 decisions, bench).** **12-27: a running B life is stopped at any moment, packed as one file and woken in a clean process (another machine not shown). Bounded memory: of what K1-R loses, forgetting is 0.19 meals per 1k and over-drawing recent life 0.62 (W50), so 300k rows drawn evenly may do; asked in J64 with a loss under 15 % as the mark.** **12-28 (swap test, read once; no seat moved): not shown to do. 300k rows drawn evenly beat K1-R's store by 0.65 meals per 1k but eat 20.6 % less than his whole 450k (12.6 to 29.8 %), 10 of 10 replays below; keeping whole stretches is not shown to help. Until a smaller store is shown to be enough, he takes his whole life along.** |
| **Advised in words, never commanded** | words reach the same brain through his own learned ear; what he hears can change what he tries; no path from words to action that bypasses his needs; who said it, and whether it proved true, is kept and used | `HR.*`, `LG.03`–`LG.06`, `LG.02`, `SO.10` | no ear, no words; the `language` slot in `cores.MODALITIES` is still specified as "a sentence embedding from the frozen text tower" — stale against GOAL's "through his ears", to be re-specified before any language arm is built; Person-model seat VACANT. **11-22: the learned ear's first known-answer run is VOID (J14); the Language-routing seat is a parent-rig seat, not his (ruling 90)** **12-06: the published ear architecture reproduces here (96.9 %, three seeds); his own learned ear and words wait for stage 3; the published word-learning world model is 150M+ weights (§7), so words at his size are ours to find out.** |
| **Chains with a late payoff** (tree → wood → fire → cooked food; shelter before the cold) | credit over hundreds of decisions; thinking ahead, raced; a memory that holds a told plan; the diary read by his decisions | `DP.*`, `BO.01`, `W1.04`, `WM.02`, `NE.08`; W2: `W.5` fire registered, unbuilt; the rest none registered (order J9) | `survival.GAMMA = 0.95` (~20 decisions); no imagination step in `survival.py`; replay of 256; ring memory seated, not wired into the living brain; diary carried, not read; `W1.04` FAIL (lives end at ~53 s of a 5600 s horizon). **11-22: brain B runs γ 0.99 with a 1M replay; brain A (imagination) passed its in-world smoke only** **12-06: the race's memory control re-earned its published row with a 96-step training window (B-7d); the race carries dark spells of 8–64 decisions with a must-fail keep-heading floor; brain A (imagination) reproduces its published number and has one 300k-decision life in his world, unread.** **12-21 (read once): on eye H brain A ate late on 1 of 2 seeds (21.8 meals a life, ×15.9 its twin); the other learned to 9.1 then lost it — "below B's 2-of-3", a pilot, no verdict; the dark-eye spells do not yet exist on H (the race draft's open line).** **12-22 (correction, no verdict moved; `a_pilot_rate_probe`): "learned then lost" was the once-read rule's artifact — it counts finished lives only, and 4103's four unfinished end-of-run lives (22/46/57/48 meals) were dropped; by late meals per 1k decisions over all lives A ate 4.1× (4103) and 5.4× (4104) its twin, and 4103's last 50k was its best. The once-read branch stands as read; A-H2 (seeds 4105/4106, flying) decides by the per-decision rate, frozen before launch (ruling 241). Remembering and thinking ahead earn nothing in today's food-in-plain-sight world (memory costs B 23 %; a told planner is only 1.62 × B), so the race waits for a world where they pay (J63, ruling 247).** **12-27: a room now exists that pays a memory in lives (V7, J70: 3 starvations against 19–22), but B told the place gains 1.18 × in meals, so using what he knows comes before remembering it; memory waits for stage 3 (ruling 286).** |
| **Watched while he struggles** | he learns online inside the life being watched; watching changes nothing | `SO.01`, `SO.04`, `LF.04` | learns online but does not improve: `LF.04` FAIL 11-14 (120/120 lives end of energy). Seven home-made learners then raced on food 11-15: none eats (a pilot, below every published budget). To earn again on the brain the plan's stage 2 chooses. **11-22: handed the direction to food, brain B eats whole lives on 4 of 5 runs and loses it in 10 of 10; on his own eye (16 or 128 rays) nothing eats — the critic runs away on eye content (J17). Neither brain is cleared against the published record yet (J19, J14)** **12-06: on his own eye a learner now eats and keeps eating — brain B + resets, 33.2 late meals a life, 20 of 20 runs at 1M decisions (J32) — on the bench stack, not yet in the living, watched Jack; `LF.04` stays FAIL until stage 3 puts the chosen brain in him. Both brains are cleared against the record; stage 2's race started 12-06.** **12-21 (reads, no verdict moved): his candidate race-eye is H, a 256-wide eye whose names come from what his own mouth found — B eats through it late on 3 of 5 seeds at 300k (×2–6.6 the blind floor), A on 1 of 2 by the frozen per-life rule (on both by the per-decision rate, 12-22 probe, unregistered); a teacher's labels to the critic did NOT help (E3 VOID). H's naming table is hand-made counting, not yet a learned part of him: the learned-filter eye (E4) must first reproduce its published row.** **12-27: `LF.04b` FAIL: B outlives both frozen twins by 920–1,040 s on 3 of 3 seeds, but on one seed gains 403 s over his own youth where 453.5 was asked. An eye learned wholly by himself (D) fed him on 5 of 5 seeds, twin 0. He starves with food in sight (J71).** |

## The rules of the title

1. **Held BY VERDICT or BY DEFAULT — and the difference is marked.** A
   DEFAULT champion never won anything; it is the thing we started with. A
   default marking is an open invitation to challengers, not a title.
   (BY DECREE = an owner decision. BY ANALYSIS = a proof, pending its arena.
   BY RECORD, owner's plan 11-15, ruling 11 = held on published evidence: the
   row cites its `PUBLISHED_PRIORS.md` section, a known-answer row showing OUR
   build reproduces a published number, and how a challenger contests it. It
   ranks below BY VERDICT. Nobody holds a seat BY RECORD yet.)
2. **Replacement re-runs the standing gates.** A new champion is adopted only
   after the integration gates (UB.11 ablation matrix, the binding tests, and
   any seat-specific gates) pass UNDER the new champion. Winning the seat's
   metric while breaking the whole is not winning (constitutional: "no
   learning core without unison" generalises to every seat).
3. **Every seat names its ARENA** — the spec that decides it. Challengers
   enter through the field watch or research; the builder runs the match; the
   verdict updates this file with the commit hash.
4. **Rematches trigger on**: a field-watch nomination for the seat, the
   arena's context changing (a W0 champion must re-defend at W1), or the
   Review flagging a seat stale (champion unexamined while credible
   challengers wait).
5. **Deposed champions are archived, not erased** — they remain the reference
   arms of their seats (a champion that cannot beat its own predecessor has
   regressed).
6. **Any run that seats or challenges a champion must persist its trained
   weights as a run artifact** (ordered free by the Review, 2026-09-07, off
   field watch wk6's measurement: no trained `A4` weights exist on disk —
   `lc03_curves_seed*.json` holds `life_spans`, `params`, `optimiser_steps`,
   `process_time_s` and no tensors — so while `A4` holds the Learning-core
   seat, every future question about the one arm the project rests on costs a
   full retrain, ~4.8 core-h per seed, before it can be asked). Not a spec,
   not an instrument, not a threshold: the whole cost of compliance is disk.
   Until a seat's weights are on disk, *"we could measure that on the seated
   arm"* is false about that seat.

## The seats (Jack's anatomy)

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Learning core | **`wm-latent` — BY VERDICT, with the single-arm caveat on its face: the verdict is a one-learner screen, not a won bakeoff.** Seated 2026-09-01 by D10's armed default firing as written (armed 2026-08-24, decide_by 2026-08-31 passed unanswered). The numbers that seat it: SOLE 3σ learner in LC.03 v2 (t_null 4.65, t_twin 4.00, needs_rise +0.022, clt +92.2 s), both PPO arms and dreamer-xs failed the null at the 4× envelope with a clean rig. **ADOPTION IS STILL GATED**: the owner's scale-transfer guard binds BEFORE adoption — `LC.07` (~10× on Kaggle, registered in the same commit that fired the default) must PASS, and the standing unison gates bind after it (SYSTEM.md: no core ADOPTED without unison). Seated ≠ adopted. **And per D12's default (fired 2026-09-01, LC.04 retired by D10's premise amendment): the owner's CONVERGENCE CHECK (Addendum 2 — winner only if the runner-up's last-third slope ≤ 0 or projected crossover beyond 3× the tested budget, else SPLIT-PENDING and extend both) is a binding pre-condition on any FUTURE arbitration that seats a core against a runner-up on this seat.** **D29 CAVEAT (armed default (iii) RECORD THE DEBT fired 2026-09-23 by the overseer, 109th audit; transcribed by the builder per the D13 rule and D22 precedent; reversal: delete this caveat sentence — option (iv) DOWNGRADE THE SEAT remains the owner's):** *`LEARNING_CORE.md` §5.4 declares a MANDATORY collapse diagnostic — effective rank and per-dimension latent variance every 1,000 decisions, a rank below a pre-registered floor being `Status.VOID` for A4. It was never implemented. `LC.03`'s committed row records 50 `wm-latent` metrics across five arms and not one is a rank or a per-dimension variance. This seat was awarded without the guard its own governing document calls mandatory against the failure mode that document calls silent, and the guard can never now be run on the evidence that seated it: the trained A4 weights are not on disk, `LC.03` v2 is VOID-FORECLOSED, and `LC.07` is VENUE-UNAFFORDABLE at ~526 wall-hours.* | **BY VERDICT (single-arm)** | LC.00–LC.07 (LC.00–LC.02 + PS.01 PASS; **LC.03 v2 CONCLUDED 2026-08-23 21:11 — VOID `fewer than two learners (1 cleared)`, fork (ii) fired, VOID-FORECLOSED: no v3, no envelope growth, no re-roll. LC.04's premise amended by D10: the screen IS the arbitration when it returns exactly one; LC.04–LC.06 run only if the premise is repaired. `LC.07` is the seat's LIVE arena — registered 2026-09-01, depends only on LC.00–LC.02/PS.01/XL.00, all PASS, so the seat is contestable today**) | **`VENUE-UNAFFORDABLE` (D24's armed default, fired 2026-09-12 — the owner did not rule by 2026-09-11). The ring exists, is registered, and cannot be entered: `LC.07`'s whole plan measures ~526 wall-hours (21 runs, ~132 kernel-hours at ideal 4-way packing) against a 30 h/week free allocation — ≈17.5 WEEKS OF EVERY GPU HOUR THIS PROJECT HAS, for one seat's arena.** The pilot is a healthy rig (seed 90, kernel `jack-ladder-1788297232`, 0.44 h, all 7 run classes measured, RSS ~550 MB) and its pre-registered branch B fired on arithmetic, not on a fault: rule A caps a full-scale run at 8.5 h wall, the CHEAPEST class projects 14.49 h and the arm projects 40.86 h — 4.8× the kernel ceiling. **The "~10x" scale ratio is UNTOUCHED and does not move**; shrinking it to fit the budget is buying a PASS with a smaller question (`D24` option (ii), a threshold move that may not fire by silence, and it did not). Checkpoint surgery on `survival.py` is feasible — `LF.02` PASSed a bit-exact SIGKILL/resume over 1000 decisions on 2026-09-03 — but it repairs the per-run 8.5 h ceiling and **not the 526-hour total**, converting *impossible* into *17.5 weeks* while staling every `LC`/`XL` certificate; refused on `lc07-checkpoint-branch`. **What this label says and all it says: stop counting a four-month arena as a live one.** The honest reading, stated rather than buried — this project cannot currently contest its own learning-core choice, and the seat stays UNDECIDED with no reachable arena. That is made visible here; it is not fixed, and nobody should read the label as a fix. Nothing in code parses this label (`champions.py`'s declaration grammar admits only `HELD:`/`ARENA:`/`VERDICT:`/`TRIGGER:`, and inventing a field that reads as machine-declared but is inert is the very trap that grammar guards); `champions --check` already prints the same fact from the other end as TRIGGER DEBT — `LC.07=PILOT-BLOCKED, LC.03=VOID-FORECLOSED, UB.10=VOID`. — The holder's own registered challenger is `LC.07`: if wm-latent cannot re-clear its 1× gates at 10×, the seat reverts to contested-VACANT. Deposed incumbent PPO (tuned per Moon et al. — F9) stays archived as the seat's reference arm, measured a non-learner in W0 at the 4× envelope. |
| Deliberation (the slow path) | **VACANT — and as of 2026-08-24 it is CONTESTED for the first time.** A reactive-only Jack is still the *incumbent by default*, which is a position nobody argued for | — | DP.00–DP.04 (registered 2026-08-10) + **DP.05** and **BO.01** (registered 2026-08-24 under the owner's "architecture is raced" ruling) | model-based lookahead vs reactive-only vs verbal inner speech (DP.04). **The seat's real challenger is now `BO.01` — three arms at matched params AND matched core-seconds: (A) reactive one-brain incumbent, (B) fast/slow shared substrate, (C) two-tower separate (the arm SYSTEM.md used to forbid, now scored-and-ineligible), with a matched-COMPUTE reactive control so "deliberation helps" cannot be "more FLOPs help".** DP.00 asks first whether this world rewards lookahead AT ALL — and **it has now been asked in W0 and answered NO: `DP.05` FAIL 2026-08-24** (lookahead buys 13.3±18.8 s, σ 0.70 against a 3.0 gate, `gap_clear` 1/3; H10 pays LESS than H4; every VOID gate green, so the world measured, not the rig). Per DP.05's pre-registered routing, **BO.01 does not run until W0 gets traps, delays and irreversibility** — the seat is contested on paper and blocked in fact. Added by the Review 2026-08-25; the arena cell named DP.00–DP.04 for a day after its two newest arena specs were registered and one of them had already run |
| Fast/slow coupling | **DECREE, contestable by evidence.** Owner 2026-08-10: differentiated function, SHARED substrate — "connected but slightly different purposes" | DECREE | DP.02 (registered) | two private towers. Re-open trigger: DP.02 shows a shared-trunk lesion sparing one mode, i.e. the substrate is already separate in fact |
| Control architecture (D1) | **VACANT** — prior holder's evidence voided (T0.14) | — | **D1.0 (REGISTERED 2026-09-01 by D1's firing commit — the arena existed as a phantom for 22 days and now resolves in BY_ID; T2.21, decided against 2026-08-13 in `a3b12f6` choice (b), removed from the cell by the 57th audit's B3 — a citation registering can never fix, and the seat keeps its real ring in D1.0)** | **Challenger list corrected per D1's default (fired 2026-09-01): frozen-trunk+head (option A) is STRUCK as unconstitutional — the PLASTIC-ONLY decree postdates nothing and option A postdates the decree. The permitted challengers are D1.0's four arms: A-prime (learned control head on plastic-trunk features), B (split value/policy trunks), C (end-to-end at more steps, UNTESTED not refuted), D (transformer out of the control path — a D win forecloses DP.02, cost recorded with the verdict).** **THE ARENA HAS NOW RUN ONCE AND THE NUMBER IS KEPT (D1.0 attempt 1, VOID 2026-09-01, 16.17 GPU-h; recorded here per SYSTEM.md's scored-and-ineligible rule and the 59th audit's B5): `d_mlp` — 530,339 PPO-trainable params, the transformer OUT of the control path — led the race at 577.0 mean vs A-prime's 410.8, a 5.99σ margin against the 1.5σ bar, with both ~57M trunk-in-path arms behind it (aprime 9.98σ, b_split 8.91σ vs random; d_mlp 15.47σ). The VOID (c_e2e 2.56σ under the 3.0 learning gate — but see the B4-routed denominator question: c_e2e's raw gain over random was 3.7×) means the seat stays VACANT and nobody is seated on this number. What the number IS: the fourth independent replication of GOAL.md:123's 57M-vs-54K lesson — complexity has now lost the direct race for the control path too. The gate-design questions are on the Review's desk (`d10-learning-gate-uses-two-different-denominators`, `d10-learning-gate-sits-at-the-untrained-twin-level`).** |
| Needs/reward form | drive-reduction, n>m≥1, γ<1 | **BY ANALYSIS** (suicide-safety proof) | NE.02 bakeoff (queued) | must confirm the analysis in the arena |
| Curiosity signal | learning-progress | **BY ANALYSIS** (favourite on pilot data) | LT.03/LT.04 (**registered 2026-08-31**, registry 202→211 with the full LT.01–LT.09 family; the seat's arena now exists and `--check` reads it "pending, not a violation") | ICM/RND enter as controls that certify the trap detectors — the genuine challengers are `disagree` and `metra`, raced against `lp` in LT.04, so the holder can lose its seat there |
| Episodic retrieval | lexical containment | BY VERDICT (ME.1/ME.9) — **known weakness: 0.000 on paraphrase** | ME.11.A–F (**family SETTLED 2026-08-31**: A PASS as the null, B/C/D FAIL, E/F VOID-FORECLOSED in `7549b79` with the arithmetic verified live) | **measured, not predicted (cell corrected per 55th audit B3 — "potion-8M favourite" was falsified by `e3824bf`):** bm25s 0.000 (a PROVEN lexical ceiling), potion-8M 0.0437, MiniLM 0.0667 — every dense configuration INFEASIBLE (tau_fpr > tau_cov, 3/3 seeds), best unthresholded ceiling 0.250 vs the 0.80 bar; the cascade's premise is dead (Arm C recall@50 measured 0.44, not the pilot's 1.0) and the hybrid's fusion channel scores gold at exactly 0.0 by the fixture's certified construction. **THE FAMILY FINDING: no bi-encoder configuration certifies paraphrase recall at this scale — five configurations, every one hit the same pre-registered INFEASIBLE branch on 3/3 seeds.** The seat keeps its incumbent; the paraphrase weakness is now a REGISTERED CONJUNCT on `T2.10` (Review item 3 executed 2026-08-31, `468772e`), and the seat's own certificate re-ran and recorded **FAIL** (attempt 2: paraphrase recall@1 0.0000 vs both controls 0.0, leaky aliveness 1.0, original templated venue still perfect at 1.0) — the weakness is on the scoreboard, not in prose, and only a scorer that wins the ME.11 arena can re-buy the seat's certificate |
| Sensory fusion | **UNDECIDED, RACED (UB.10 FAIL 2026-11-13, `de563c4`): no arm separates from A0 on this venue.** Attempt 3, Colab T4, seeds 0-2, venue (2.5 audio, 0.0 vision), every rig gate green. Slot medians A0 .8719 · A1 .8844 · A2 .8875 · A3 .8844 · A4 .8344 (DISQUALIFIED: s2 basin collapse, vslot .4844 < .80) · A5 .8781 — spread .016 among the five qualified. A2 tops the medians and beats A0 on every seed (boot_lo .0052) and its own ensemble, but the per-seed top arm is A3/A2/A1 (`top1_stable` 0), the one red clause. A5 (experts + router, the non-unified arm) did not beat one brain either. The old 'token-trunk favourite' is not supported by a verdict | — | UB.10 (**FAIL 2026-11-13, first non-VOID row**; history: **PARKED 2026-08-20** — the recipe probe's both-fail branch fired, no uniform recipe trains all six matched-param arms, arm redesign routed to the Review; the one-diagnostic cap is spent). Its prerequisite **`UB.9` is a CLEAN PASS again** — the 08-21 `PASS but STALE` flag is cleared (`run status` on 2026-08-25 flags exactly one stale claim and it is `T2.02`), and `run blocked` no longer ranks UB.9 at all. **What replaced the staleness is a CONDITIONAL, and it is the smaller problem**: per the 26th audit's B3 (`71c879f`) UB.9's registry notes now state that its unimodal at-chance readings rest on the shared-trainer argument alone — no per-arm must-learn target, no recorded loss descent, UB.10's per-arm recipe pathology not excluded — so the PASS is conditional until a re-run records per-arm descent. The seat's only evidence is current code resting on an undischarged assumption. Cell corrected by the Review 2026-08-25 | six arms, matched params |
| Vision encoder | from-scratch 0.24M | **DEFAULT, never defended — and the FROZEN alternative is now CONTESTED, see below** | T2.03 **PASS 2026-08-13** (pretrained 0.9867/0.9833/0.9533 vs from-scratch 0.4467/0.4667/0.4933 vs random-projection 0.40, seeds 0/1/2 — the gap is measured, ~half the accuracy range; seats nobody frozen per PLASTIC-ONLY) + PL.02 (pending registration). **`T3.01` PASS 2026-08-21 (v3, attempt 5) is the from-scratch encoder's first real defence: acc_full 0.61–0.63 against its own frozen probe's 0.4467 reference, the ablated and pixel-shuffled arms exactly at chance 0.25, hash_overlap 0.0 — the plastic vision path is load-bearing, not decorative.** Added by the Review 2026-08-21 | plastic from-scratch arms race for the seat; frozen DINOv2/SigLIP and adapters-on-frozen run only as scored-and-ineligible references. The warm-start-plastic ask is ANSWERED NO (owner 2026-11-11: no pretrained weights are installed in him) — a VLM may instead TEACH his eye from outside (labels, goals, scores) |
| ASR (speech→text) | **VACANT inside him.** His own speech ear must be LEARNED — a plastic from-scratch arm (few voices, small vocabulary; cost accepted in GOAL.md 2026-11-11). `whisper.cpp` (3.8–8.3× measured on this box) is NOT his ear: it is an ADULT in his world — the parent's ears that understand what he says, and the outside reference his learned ear is scored against | — | none yet for the learned ear — `HR.2` races ready-made transcribers, i.e. it picks the ADULTS' ears and the reference, not a seat-holder | learned plastic ear vs the no-ASR null, with the HR.2 winner as scored-and-ineligible reference. Re-classified 2026-11-11 (owner's inside/around rule); was `whisper.cpp BY ANALYSIS` |
| Speaker ID | **VACANT inside him.** Knowing a voice is his to LEARN (plastic, from scratch). CAM++ / TitaNet-small / the `HR.3` arms are ready-made embedders: world-side labellers and scored-and-ineligible references only | — | none yet for the learned arm — `HR.3` picks the world-side reference | learned plastic voice-recognition vs chance, `HR.3`'s winner as reference. Re-classified 2026-11-11; was `CAM++ / TitaNet-small BY ANALYSIS` |
| Language model | SmolLM2-360M as a TALKATIVE PARENT — in his world, speaking to him; NOT inside him | **BY DECREE** (owner 2026-08-09; supersedes the earlier 'frozen mouth' framing) | LG.00 anti-puppet applies to any role | any better frozen swap-in |
| Consolidation | SIESTA wake/sleep, sleep-gated | BY ANALYSIS | NE.05 (queued) | — |
| World | MuJoCo playground + needs overlays | **BY VERDICT** (measured 4–6× faster than Craftax AND goal-aligned) | W.1–W.5, W.7, W.8 fidelity gates (REGISTERED 2026-08-30, none run) — see the note below the table | rematch at each fidelity stage |
| Audio encoder (world-sound → brain) | undecided — mel favourite (raw costs 12–25×, measured) | — | HR audio-entry bakeoff (queued); PL.* applies here too | raw vs mel vs tokens vs no-audio null |
| Language grounding (word → lived skill) | undecided — skills-then-language ordering unproven | — | **`LG.04` (the grounding bakeoff: five arms, one certified cell set), `LG.05` (the Understanding Test), `LG.06` (the ordering experiment) — REGISTERED 2026-09-04, all three blocked behind `LG.03`, which VOIDed on its own liveness gate the same day.** Cell corrected by the Review 2026-09-05: the ring this cell called "queued" was written and the seat did not know | grounding approaches + the ordering experiment |

| Smell (olfaction) | **VACANT — sense fixture certified, seat unclaimed**: `SM.01` (field fidelity) **PASS 2026-08-11** | — | `SM.02` (occluded food, the claim) **implemented 2026-08-20 `eb42dd3`, then PARKED the same day by its own decision tree — pilot 1 returned NON-LEARNING (all six DQN arms 83–100% timeout on all three seeds, 1.56 Kaggle-h) and the one-diagnostic cap is SPENT. Do NOT relaunch it; gates stay provisional and `run()` hard-refuses until `_GATES_FROZEN=True`.** The repair is committed, not "in progress" — cell corrected by the Review 2026-08-21 | finds food/fire/decay through occlusion |
| Taste (gustation) | **THE CLAIM IS CLOSED — the first constitutional commitment ever closed by a claim spec, not a fixture.** `TA.01` (poison fixture) PASS; **`TA.02` PASS 2026-08-19** — pooled avoidance 0.983 in one trial, the Garcia taste↔nausea / audiovisual↔shock dissociation clean, and a DQN null eating 196–218 toxic meals at zero discrimination over 150 lives. No mechanism ARM is seated: what is demonstrated is that Jack does it, not which implementation should hold the chair | — | `TA.03` (behind UB.9) is the remaining taste spec | one-trial aversion learning; poison. Cell corrected by the Review 2026-08-21 — it still read "TA.02 is runnable today" two days after TA.02 passed |
| Voice (vocalisation) | **VACANT — and as of 2026-08-30 the CLAIM IS CLOSED, not just the fixture.** `VO.01` (emitter) **PASS 2026-08-12** after four honest FAILs; **`VO.02` PASS 2026-08-30** — two independent learners sharing no parameters invented a signalling system from nothing (coord 0.9983 vs chance 0.250, CIC 1.9995 of a 2.0 ceiling) and all three mandatory nulls died in *different* ways. Still VACANT: what is demonstrated is that signalling emerges, not which emitter implementation should hold the chair | — | `VO.02` is spent; the next arena is the emitter bakeoff, **unwritten** | prerequisite for emergent language + GEN.02. Cell updated by the Review 2026-08-30 |
| Language acquisition | LLM-as-parent (speaks to him; he learns by hearing) | **BY DECREE** (owner 2026-08-09) | LG family + LG.00 anti-puppet | pure from-scratch; critical-period |

**Eye seat in his world (the food eye stage 2 launches on) — 12-05 19:25 UTC, J38:** `bins16` (16-ray kind bins) holds **BY VERDICT** (J30, EATS); the race against the hindsight eye (`prereg/eye_race.md`, 20 seeds × 500k) read ONCE **NOT SHOWN — width** (C-hind beat its random-table twin on 1/5 shared seeds; means holder 3.400 vs hindsight 3.354 late meals / 1k). Seat unchanged; the challenger's lab line is closed. Not yet a formal row in the table above or a SEAT DECLARATION — the sitting's to add.

**The eye he learns wholly by himself (H's line) — 2027-01-01, J61:** **D**, one small net shared by his 128 rays and taught only by brain B's own losses, **takes the line from H**, the eye named by his mouth. Evidence: `prereg/e4_d_1m.md`, read ONCE: D over H 1.33 × in late meals at 1M, 10 of 10 seeds, p .001, starvations 203 against 400. Ruling 303 (b), written before the read. `bins16` keeps the seat above until a page asks that question. Unseated by: an eye that beats D over ten seeds at 1M, lives counted.

**Learning rule of the working brain B — 2027-01-01, J64:** **B + K1 + turned memories** (every remembered moment turned by a random number of eye bins, sight, motion and push together; `experiments/lab_turned_learn.py`) takes the seat from B + K1. Evidence: `prereg/r5_turned.md`, read ONCE: 1.36 × the meals and .37 × the starvations at 500k, 20 and 19 of 20 seeds, the wrong-turn twin failing 4 of 4. Ruling 303 (a), written before the read. An option of this rolling body: on a humanoid only the left-right mirror is exact (ruling 282). P6 was not named in the rerun (p .15), so the temperature stays learned. It does not say that brain B is the brain: that race is open.

### THE FIVE SENSE SEATS ADDED BY THE ANATOMY AUDIT, 2026-08-30

The Review's Sunday anatomy audit compares this seat list against GOAL.md. Of
the **ten** senses `experiments/senses.py` enumerates from the owner's
2026-08-09 directive, **five had a seat** (sight → Vision encoder, hearing →
Audio encoder/ASR, smell, taste, voice) and **five did not** — touch,
proprioception & balance, pain, temperature, interoception — although every one
of the five has registered specs and four of them have a PASS. They were given
SPECS by the 2026-08-10 coverage repair and never given CHAIRS, so no instrument
that reads this file could say who holds them or what would unseat them. Seats
are added here rather than proposed because adding one only invites competition;
merging or removing one is the owner's. Every arena named below **resolves in
`BY_ID` today** — no seat is added with a phantom ring, so the ARENA-MISSING
ratchet does not move.

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Touch (mechanoreception) | **VACANT, AND THE THINNEST SENSE IN THE PROJECT** — one registered spec, never run, zero passing specs of any kind. No fixture certifies a contact signal exists | — | `UB.5` (*Touch is load-bearing, or honestly redundant*, tier 4, `COVERS: touch/contact (claim)`) + `UB.11` | Nothing seated, nothing measured — **and `T4.02` measured touch as the DOMINANT gradient at the fusion boundary** (touch 2.93e-3 vs audio 1.04e-4, seed 0). The channel with the largest measured share of the fusion budget has never been shown to do anything. Added by the Review 2026-08-30 |
| Proprioception & balance (vestibular) | **VACANT — the fall is FELT**: `BA.01` **PASS 2026-08-12**. Acting on it is not demonstrated: `BA.02` VOID and PARKED pending a body with directional catch authority (`D8`/`D9`, both firing 08-31) | — | `T3.02` (*Ablate proprioception*, `COVERS: proprioception (claim)`), `UB.16` (*sensory information reaches the controller*, D1-agnostic by construction), `BA.03` (registered 2026-08-30, the balance successor claim) | GOAL.md calls this "the substrate of every motor skill". Three registered claim arenas, **none run**. Added by the Review 2026-08-30 |
| Pain (nociception) | **VACANT — the claim is CLOSED and the sense is UNFALSIFIABLE**: `PS.03` **PASS 2026-08-13** (`COVERS: damage/nociception (claim)`) — damage is a graded learnable signal, not a death flag | — | `PS.03` is spent. **There is no ablation arena** | **The one finding of this audit that is a HOLE rather than a chair**: `senses.py` gives pain `load_bearing=()` — alone among the ten. GOAL.md's own standard is *"ablate a sense, something measurable must degrade"*, and pain is the single sense for which no spec can ever run that test. FOR THE BUILDER, this Review. Added 2026-08-30 |
| Temperature (thermoception) | **VACANT — cold is FELT before it kills**: `PS.02` **PASS 2026-08-11** (fixture). `SH.01` PARKED 2026-08-25 (ORACLE_CANNOT: the thermal field outside is spatially flat, so no gradient reaches the policy) | — | `SH.02` (*born sheltered, he stays while it is cold*, `COVERS: thermal (kills) (claim)`) over `W.3` (*cold kills, and shelter is why it does not*, the fixture, registered 2026-08-30) | GOAL.md: *"cold nights are the only pressure that teaches shelter-building."* `SH.02` is CPU_LONG, deps all PASS, **no owner gate, no GPU — and unimplemented.** Added by the Review 2026-08-30 |
| Interoception (hunger, thirst, fatigue) | **VACANT — the drive layer is a real control problem**: `PS.01` **PASS 2026-08-10**, but its own `COVERS` says `hunger/thirst (FIXTURE)`. No claim spec has ever passed for this sense | — | `NE.02` (the need × ablation matrix) + `UB.11` (the standing modality ablation matrix) | Distinct from the **Needs/reward form** seat above, and the distinction is the point: that seat contests the reward EQUATION, this one contests whether he FEELS the needs at all. `NE.02` is blocked behind `NE.01` (FAIL, frees 8). Added by the Review 2026-08-30 |

### THE SEAT ADDED BY THE ANATOMY AUDIT, 2026-08-31

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Emotion (affect) | PAD state machine (`EmotionalState.py`) | **DEFAULT, never defended — and HALF ITS RING HAS ALREADY RETURNED A VERDICT AGAINST IT** | `T2.12` (*Emotion model produces distinguishable states*, PASS 2026-08-08) + `T3.07` (*mood changes behaviour*, **FAIL**) | **1,149 lines — one of the largest components in the repository — with two specs and, until today, no chair**, so no instrument that reads this file could say who held it or what would unseat it. The evidence is split and the split is the point: `T2.12` certifies that PAD trajectories are separable from a variance-matched random walk and from shuffled labels; `T3.07` then measured that none of it changes what Jack does, and `D7`'s default (**FIRED 2026-09-01**) accepts `MovementMoodCoupling` as **cosmetics on the record** — kept for companion UI only; no spec may cite mood as a behavioural channel, and GOAL.md's interoception claims must route through some other component (the narrowing is in T3.07's registry notes). So the holder is seated on a separability result that, for a deterministic generator, is close to tautological, while the only spec that asked whether the component *does* anything failed. The Review's Part 2 re-examination routes a strengthening of `T2.12` to the builder (add a load-bearing conjunct at the fusion boundary via `UB.11`) — GOAL.md's own standard for every sense is *"ablate it, something measurable must degrade"*, and this seat has never been asked to meet it. Added by the Review 2026-08-31; arena resolves in `BY_ID`, so no ratchet moves |

**Note on the World seat's arena (builder, 2026-08-30).** This cell read
`W.1–W.7 fidelity gates (queued)` for twenty-one days while **none of the seven
existed** — the strongest marking in this file defended by a ring that had never
been built, and the single most-cited missing arena in the project. The seven
were drafted in full in `docs/research/SURVIVAL_WORLD.md §5` the whole time;
they are now REGISTERED (`registry_expansion.py`), so the seat is contestable
for the first time. Two honest corrections came with the registration, and
neither shrinks the arena:

- **`W.6` is deliberately absent and must never be registered.** It was
  withdrawn 2026-08-09 for conflating three claims and superseded by `NE.08`
  (`docs/research/NEEDS_AND_DEATH.md`), which separates them and adds the
  C-ONELIFE control. So the old cell's range named one id that *could not* be
  honestly supplied, and `champions.py` — which expands ranges — would have
  kept this seat ARENA-MISSING forever no matter how much work was done. The
  range is now an explicit list of ids that exist. That is not the forbidden
  repair (deleting a reference to convert ARENA-MISSING into NO-ARENA): the
  arena went from **zero** runnable challengers to **seven**.
- **`NE.08` is NOT listed as a World arena**, though it superseded `W.6`. It
  tests whether the *agent* profits from what it remembers across death; this
  seat is held by a *world*, and only a world-fidelity gate can unseat it.
  Naming it here would have discharged the ratchet with a spec that cannot
  decide the question — the failure mode this file exists to prevent.

### THE TWO SEATS ADDED BY THE ANATOMY AUDIT, 2026-09-06
> PROVENANCE (scripts/lib_seal.sh, 2026-09-06T07:17:11+00:00): this entry was written by a review run that exited rc=124 without completing its own checklist — its report is sealed as an INCOMPLETE RUN draft. The entry's facts are that dead run's, unverified until an audit re-measures them; nothing here is re-dated, weakened or un-armed by this line.

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Body schema (the model of his own body) | **VACANT** — nothing holds this chair, and no component in the repository claims it | — | `UB.14` (*the fused latent locates his own body*, **VOID-FORECLOSED** — `vision_sees_body` 0.4036 ± 0.0256 against a 0.5 gate, `fused_r2` 0.0013 against a 0.05 floor, `seed_alive_ok` 0.0 on all three seeds) | **The one zero-spec hole from the owner's 2026-08-09 list that has NOT moved** — voice went 0→3 specs, smell 0→3, taste 0→3, body schema is still 0. Knowing where your limbs are and what is part of you is not proprioception (which reports joint states) but the model built from them, and `GOAL.md`'s *"a mind is shaped by what it can perceive"* makes it load-bearing. It is not unmeasured — `UB.14` measured it and foreclosed on the **venue**, not the instrument (*"in the only region the body may be seen the information to place it does not reach the gate"*). **Measured, foreclosed, and seatless is precisely what this file exists to prevent.** `ARENA: UB.14` is named knowing it is a closed door: a truthful arena that the instruments can call unreachable beats an `ARENA: NONE` that asserts the ring is unbuilt when it is built and broken. The real challenger is a venue repair, and it is a natural passenger on `w1-world-edit-window` |
| Death & persistence (what survives a life) | **VACANT** — and unlike the seat above, this ring is enterable today | — | `XL.01` (*death does not erase what he learned*, **FAIL**), `XL.00` (**PASS**), `LF.02` (*a life survives `kill -9` bit-exactly*, **PASS**) | `GOAL.md` is unambiguous — *"what survives death is the point"*, *"Life N+1 must be measurably better than life N **because of** what life N recorded"*, *"Death is not a reset; it is a page turn"* — and it calls the diary crossing death the one place Jack deliberately **surpasses** biology (genes cannot inherit experience; culture can). There was no chair for any of it. The cost of that absence is on the record: `XL.01` read **FAIL for 17 days** while `run blocked`, `coverage`, `review_queue`, `champions` and `decisions` each reported it as fine, because every one of them is keyed to a spec's REACHABILITY and none to its DISPOSITION — which is the whole reason `D23` sits on the owner's desk. Two of the three arena members PASS, so this seat is contestable now |

### THE TWO SEATS ADDED BY THE ANATOMY AUDIT, 2026-10-25 (Review, SUNDAY FULL)

The audit is this file's seat list against `GOAL.md`. Adding a seat only invites
competition, so both are added directly; merging or removing one is the owner's.
**Both were found the same way, and it is the way the 2026-08-09 scar said to
look: not by reading our own documents, but by taking the human cognitive
inventory from OUTSIDE this repo and asking of each entry "is there a chair?"**
Neither capability is named in `GOAL.md` by the word this file now uses for it,
which is exactly why no audit against `GOAL.md`'s vocabulary could surface them —
an audit inherits every hole in its own standard.

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Attention (what he attends to when senses compete) | **VACANT — and vacant in the strongest sense this file records: nothing in the repository implements the mechanism, and no registered spec measures it.** Measured this sitting over all 258 registered specs' `title`+`hypothesis`+`metric`+`venue`+`notes`: five specs match the word "atten*/salien*" and **not one of them is about attentional selection** — `UB.8` is *flow-head attention ablation* (an architectural attention module inside the flow head, not a selection policy), `UB.2`/`UB.11` are fusion, `DP.02` is trunk connectedness, `ME.11.C` is static embeddings. **Zero specs.** | — | `AT.01` (*attention reallocates when a channel goes dark*, **not implemented** — registered by this same audit, because a seat with no ring is a seat nobody can contest) | **`GOAL.md` requires this by arithmetic, not by name, which is why it was invisible.** The goal commits to *"EVERY SENSE A HUMAN HAS, one brain, trained together"* and enumerates ten channels — sight, hearing, touch, proprioception & balance, smell, taste, pain, temperature, interoception, voice. **Ten channels converging on one brain with finite capacity means something selects, and right now that something is whatever the fusion code happens to do.** That is the definition of a component escaping scrutiny: a mechanism with real competing arms (bottom-up salience; top-down task/need-driven; precision-weighting; uniform/none-at-all) picked by accident. It is also load-bearing for claims this ladder already makes: `PG.4`'s noisy-TV trap and `LT.02`'s self-generated-chaos detector are both *attention* failures described in curiosity's vocabulary — a creature that cannot disattend a high-entropy panel is not a creature with a curiosity bug, it is a creature with no attentional policy. **And the goal's own survival framing makes it consequential:** olfaction is justified in `GOAL.md` as *"the sense that works when sight fails"*, which is a claim about REALLOCATION under occlusion and presupposes an attentional mechanism to do the reallocating. Nothing tests that it happens. |
| Working memory (the third store, held across a life) | **`RingMemory` — SEATED BY VERDICT 2026-11-12 (`WM.02` PASS, commit `2103829`, claim seeds 100–104, never piloted).** A store whose events ROTATE the held state (K planes, input-dependent angles, a gated absolute write, all learned from scratch), 1,031 params / 32-float state. The shipped GRU buffer (4,872 params) is kept as the seat's CHALLENGER via `WM.01`. A 40-step register fixture on a cyclic-group task, not a life: it seats a mechanism to carry into ME.8 / LF.02 / LF.03, nothing more. The next ring should be a non-commutative register. *(Before 11-12: VACANT. The capability had PASSING certificates (ME.8, LF.02) that no seat had ever governed.)* | `WM.02` 2026-11-12: ring **0.902 ± 0.196**, GRU 0.579 ± 0.148, no-buffer null 0.347 ± 0.026. Ring−null margin ≥ 0.10 on EVERY seed (earns_ok 1.0); never trails the GRU by > 0.02 on any seed (not_worse_ok 1.0); mean ring−GRU **+0.323** (bar 0.10). Both controls RUN and failed as required: shuffled state **0.127** (≤ 0.30); rotation disabled 0.300, margin over null **−0.047** (< 0.10), so the rotation is what earned the slots. Hash-salt differential clean (4 deciding metrics reproduced in a fresh process). | `WM.01` (*the working-memory store earns its slots*, **not implemented** — registered by this same audit) | **`GOAL.md` builds this distinction itself and then this file lost it.** The goal says *"it is two memories, not one"* and the fast/slow section separates *"fast/slow LEARNING — one-shot episodic capture vs slow consolidation"*. That is THREE stores with three different failure modes, and this file seats exactly two of them: **Episodic retrieval** (seat 7) and **Consolidation** (seat 13). Working memory — the within-life scratchpad that is neither the diary nor the weights — is the one in the middle, it is the one `ME.8` certifies, and it had no chair. **A PASS with no seat is the exact condition this audit exists to find:** the mechanism `ME.8` passes WITH is unraced, so no arm ever had to beat it, and `ME.8` cannot tell us whether the store is good — only that it survives a restart. The arms are real and cheap to name (fixed-size recency buffer, the incumbent by accident; salience-gated slots; a learned recurrent state; attention over the episodic store with no separate buffer at all — which would be the *null*, and nobody has run it). **It is also the store the `fast/slow` axis most needs seated**, because `DP.04`'s verbal slow path and `NE.00`'s homeostatic algebra both read it. |

### THE SEAT ADDED BY THE ANATOMY AUDIT, 2026-09-20 (Review, FULL)

The audit is this file's seat list against `GOAL.md`. One capability the goal
requires **by name, with its own falsification written out in full**, had no
chair. Adding a seat only invites competition, so it is added directly; merging
or removing one would be the owner's call.

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Told-world anchoring (how a told fact attaches to a lived one) | **VACANT** — and vacant in the strongest sense this file records: not only does nothing hold the chair, **nothing in the repository implements the mechanism at all.** `LG.11` is registered and NOT IMPLEMENTED | — | `LG.11` (*the told world: a fact he has lived the ground of is usable, a fact he has not is parroting*, **not implemented**) | **`GOAL.md` spends an entire section on this and then writes the falsifier itself**, which is rarer than it sounds — most of the goal states a target and leaves the test to us. Here it does not: *"told-knowledge should integrate BETTER when it anchors to something he has lived. Tell him a fact grounded in his experience (&quot;volcanoes are hot rock that flows&quot;) against one that is not (&quot;bonds have coupon rates&quot;) — if grounding is real, the first is usable and the second is parroting, and he should be able to say which is which. If both integrate identically, he is reciting, and the jungle bought nothing."* **That last clause is the whole project's bet stated as a falsifiable condition, and it had no chair.** Why it is a SEAT and not merely a spec: HOW a told fact is attached to lived experience is a MECHANISM with real competing arms — retrieval against the diary at tell-time, embedding alignment between the told proposition and episodic traces, a grounding score that gates usability, or no anchoring at all (the null, which is what the repo ships today by omission). A mechanism this project has picked BY ACCIDENT is exactly what this file exists to stop. Distinct from the three neighbouring seats and the distinction is load-bearing: `Language model` (BY DECREE) is WHICH parent model speaks; `Language grounding (word → lived skill)` is what a WORD means; `Language routing` is what he SAYS and which task a command becomes. None of them is whether a FACT he was told is connected to anything he lived. **What this seat does NOT claim.** `LG.11` has never run, so nothing here is evidence about Jack; the seat asserts only that the chair exists and is empty. It is the `Body schema` situation with one difference that makes it worse rather than better — body schema was **measured** and foreclosed on its venue, whereas this has not been measured at all. **RE-OPEN / ENTRY TRIGGER, pre-registered:** the seat is contestable the day `LG.11` is implemented and run; until then the honest reading of `ARENA: LG.11` is a ring that is DRAWN but not yet BUILT, and this file's instruments should say so rather than let an empty chair read as a settled one. **Sequencing, declared so this seat does not jump a queue:** `LG.11` depends on lived primitives that this week's `PS.05`/`PS.06`/`PS.08`/`PS.09` FAILs say the world does not yet charge for — a told fact cannot anchor to a lived ground that does not exist. This seat is therefore expected to stay empty until the world is deeper, and naming it now is about not losing it, not about racing it next |

### THE TWO SEATS ADDED BY THE ANATOMY AUDIT, 2026-09-13

The audit is CHAMPIONS.md's seat list against GOAL.md: a capability the goal
requires with no chair is a component escaping scrutiny. Both seats below are
VACANT on arrival, both have live registered specs, and one of them has TWO
registered challengers already fighting with no ring to fight in.

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Language routing (what he says, and which task a command becomes) | **PARENT-RIG SEAT, NOT A PART OF HIM (Director, ruling 90, 2026-11-22): it decodes a ready-made model's output, so under GOAL "inside him, nothing borrowed … they never choose his words" it can never be adopted into him; his own voice is to be learned (M6).** **`meaning-mass` — SEATED BY VERDICT** (`LG.13`, 2026-09-13, attempt 1): aggregate the frozen mouth's softmax mass PER MEANING to choose the content, then draw the wording uniformly among that meaning's phrasings. The two decisions `GOAL.md` separates, separated. It is not shipped anywhere yet — `lg_10._draw` is still what the repo runs; what it holds is the seat, and the burden is now on anything that would displace it | 2026-09-13 by `LG.13`, the deciding race: 4 decode rules on LG.10's certified rig through the `_measure(select_fn=)` seam, one cached verdict table, 3 seeds, 2 frozen mouths. `meaning-mass` **1.0000** on every seed and both mouths, beating `topk-softmax` (0.8500) by **4.13 sigma** against a 1.5 margin and the score-blind null (0.1917, chance 3/17) by **56.00 sigma**; eligible on all three seeds. The incumbent `softmax-full` — entered as `lg_10._draw` itself — came **third at 0.6945**, and `topk-uniform` last at 0.6611. Control (LG.10's state-free prompt) 0.0639, gate FAIL at -5.02 sigma | `LG.13` (*the chooser earns the Language-routing seat, or the seat stays vacant*, **PASS** — the deciding race), `LG.10` (*Jack chooses what to say; the LLM only chooses how*, **FAIL**), `LG.12` (*he speaks correctly or he is silent — the abstaining mouth*, **FAIL**), `T2.15` (*free-form language routes to the right task*, **FAIL**) | **RACED 2026-09-13, THE DAY AFTER THE SEAT WAS CREATED, AND THIS ONE SEATED SOMEBODY** — unlike `Person model`, whose race the same morning left it empty. `GOAL.md` requires the mechanism twice over and in opposite directions: *"language is how he reports it, never where it comes from"* (the mouth) and *"one sentence can spare him a thousand falls"* (the ear that must become an act). Distinct from `Language grounding` (what a word MEANS) and from `Language model` (the parent LLM, BY DECREE): this seat is who chooses the CONTENT and the DESTINATION. **THE FINDING BEHIND THE SEATING, which is worth more than the ranking.** A diagnostic over the same cached table finds the intent meaning is the heaviest meaning in **72 of 72** trial-model cells, carrying 0.6166-0.7656 of total softmax mass. The incumbent's 0.6945 IS that mass share, sampled — the same quantity read two ways. Intent conditioning was never short of signal; per-candidate sampling was throwing it away. **TWO THINGS THIS SEATING DOES NOT BUY, recorded beside it as this file requires.** (1) `LG.10` stays **FAIL** and every bar it carries is untouched; a seat is not a certificate, and `LG.13`'s PASS may not be read as evidence that the shipped mouth pipeline preserves meaning. (2) Under `meaning-mass` three of `LG.10`'s conjuncts go green **structurally**: the meaning is a deterministic function of (trial, model), so unanimity and swap_agree are 1.0 by construction and wording variety is bounded below by 1 - 1/81 per trial however bad the chooser is. A chooser that makes the sampler incapable of flipping meaning has removed LG.10's invariance question rather than answered it. Whether the champion therefore owes `LG.10` a successor under a different aliveness proof is routed as `lg13-champion-makes-lg10s-invariance-conjuncts-structural` (DUE 2026-10-11) — the Review's call, not this file's. **RULED 2026-09-29 (Review DAILY, `e41c932`), and the ruling narrows this seat's basis rather than widening it — recorded here because a seat whose governing ruling lives only in a queue row is a seat held by an argument nobody re-reads.** A conjunct the winner makes true by construction is **DISCHARGED-BY-CONSTRUCTION, never PASSED**, and may not be counted as evidence for the seat. So `unanimity`, `swap_agree` and `variety` are struck from this seating's evidence, and **`meaning-mass` holds this chair on `match_both` and the control's 5-sigma gate failure ALONE** — `match_both` is not true by construction (the selector is never told the intent, and `topk-uniform` groups by admission too and scored 0.6611). That is a narrower basis than the cell above claimed, and it is the honest one. **A STANDING CONDITION ON THE HOLDER, and it has teeth:** the champion must clear a **mismatched-meaning null** — the same mechanism run with its structure drawn from a DIFFERENT trial's intent — before its `unanimity`/`swap_agree`/`variety` readings may be quoted as evidence anywhere. If that null also reads high, the construction was carrying the number. The control was named the same morning on `lg12` (`6d57068`) before this row was read, and the two arrived at it from opposite ends. **MEASURED 2026-09-30 (builder; diagnostic committed with its bar at `1b651ff` BEFORE any number was read; artifact `/data/lg13_mismatch_null.json`, runner `experiments/tests/lg13_mismatch_null.py`): THE CHAMPION CLEARS.** The champion's own code object (`_sel_meaning_mass`, imported, not copied) chose meanings for every report trial with the arm prompt's intent drawn from trial (i+1) mod 12 — nothing else moved: same pools, same scaffold, same pinned mouths, same TEMP — and mismatched match read **0.0000 on five of the six (seed × mouth) cells, 0.0833 worst** (seed 2, 135M) against the pre-registered bar of `NULL_MATCH_MAX` 0.35 (LG.10's own registered null bar, unmoved), while the matched anchor reproduced the champion's 1.0000 on all six cells (missing verdicts 0). And the demonstration inside the verdict: **`unanimity` stayed 1.0 under the sabotage on every cell** — the struck conjunct read perfectly green while match collapsed 1.0 → 0.0, which is precisely why it was struck. **What this buys and does not buy:** the seat's basis does NOT widen — `unanimity`/`swap_agree`/`variety` remain DISCHARGED-BY-CONSTRUCTION and are not evidence for the seat — but the standing condition is MET, so those readings may be quoted again as readings, and the champion's 1.0000 is shown to be carried by the mouth's intent-conditioned scores rather than by the pool construction. **Also ruled: `LG.10` is NOT re-run under `meaning-mass`, and a green board there would not be a pass** — every `LG.10` gate would read green under this champion, which is exactly what the 09-08 disposition refused in refusing option (b). That refusal stands unweakened. **RULE 6 (persist the weights), discharged by being inapplicable and said so rather than skipped:** `meaning-mass` trains nothing — it carries `TEMP` and `K` and no tensors — so there are no weights to persist. The deciding inputs are the 1588 cached log-probabilities at `/data/lg10_llm_verdicts.json`, which are on disk and keyed by a content hash over (model, revision, scaffold, prompt, candidate), so the race replays for 1.34 s without reloading a model. **RE-OPEN TRIGGER, pre-registered so the seat is contestable rather than permanent:** any decode rule that scores above 1.0000 cannot exist, so the seat is challenged on the LEGS instead — an arm that matches 1.0000 while keeping meaning-invariance a MEASURED rather than structural property takes it, and `T2.15`'s destination half has never been raced at all |
| Person model (trust, attribution, and whose advice proved true) | **VACANT — AND NOW VACANT BY MEASUREMENT** (`SO.10`, 2026-09-13): the seat was raced the day it was created and its own winner could not hold it. `OwnerProfile.py` still claims nothing | — | `SO.10` (*the trust rule earns its seat, or the seat stays vacant*, **FAIL** — the deciding race), `LG.02` (*trust is earned by track record — the liar loses him*, **PASS**), `SO.08` (*the diary records WHOSE hands, and he acts on it*, **PASS**), `ME.9` (*he remembers what he hears, says and does — attributed*, **PASS**) | GOAL.md gives this a section of its own — *"his diary records whose advice proved true, so trust in a person can be earned and checked"*, *"gratitude, like trust, has somewhere real to grow"* — and makes it load-bearing for the character the project deliberately refuses to carve: *"I would believe his need for socialising will make him kind"*. How a person is represented and how trust updates is a MECHANISM with real arms (per-source Bayesian reliability, recency-weighted track record, a single scalar, no model at all), and the repo has picked one by accident. **This is the seat where an unseated default is most dangerous**, because it is the one whose output is a disposition toward a human being rather than a number, and because unlike the other vacancies it is not blocked: all three arena members already PASS, which makes it the only seat added by any anatomy audit that is contestable the day it is created. **RACED 2026-09-13, AND THE RACE IS WHY THE SEAT IS STILL EMPTY.** `SO.10` put four rules on `LG.02`'s certified rig — windowed Laplace (the incumbent, entered as the shipped `_trust` itself), full-history Laplace, exponential-decay, last-claim-only — against a POOLED-SCALAR control that has no person model at all. All four cleared the 3-sigma gate; the control scored 0.0445, the null to four places, 0.00 sigma. The verdict was a TIE resolved by declared cost to **`laplace-full`** (0 tunable constants against the incumbent's 1) — and `laplace-full` is INELIGIBLE: after the advisors swap roles its divergence is **negative on every seed** (-0.133 / -0.067 / -0.133 against `MIN_MIGRATE` 0.40). It goes on trusting the voice that is now lying. The window this project shipped by accident buys nothing on the claim life (0.6889 vs 0.7222, inside the margin) and buys the entire migration. Per the spec's pre-registered consequence the seat is NOT filled and is NOT re-ranked to the best eligible arm after the fact; two eligible candidates — `laplace-w30` 0.6889 and `exp-decay-h15` 0.6778, both 1/1/1 on prior_ok/noleak/migrate — are now measured and tied, and `so10-tie-break-hands-the-seat-to-an-ineligible-arm` owns the question of whether a seat's race must screen on ADMISSION before it scores. **RULED 2026-09-29 (Review DAILY, `e41c932`), all three parts, and recorded here because this cell is where the next race will read them.** (1) **Admission is screened BEFORE scoring, and an inadmissible arm is NOT RANKED — not ranked last**, because ranked-last still lets it win a field of inadmissible arms. The rule is monotone: it can only shrink a candidate set, so it cannot turn any past FAIL into a PASS, and it does not disturb `SO.10`'s FAIL. (2) **`bakeoff.py` takes a per-arm admissibility predicate SUPPLIED BY THE CALLING SPEC** and never learns what `MIN_MIGRATE` or `noleak` mean — eligibility is a property of the decision primitive, and teaching the primitive one spec's legs is how the next spec's legs get forgotten. (3) **THIS SEAT STAYS VACANT, and that is now a RULING rather than an artefact of the race.** `laplace-w30` 0.6889 and `exp-decay-h15` 0.6778 are 0.16 sigma apart with EQUAL declared cost — one constant each (`WINDOW`; `HALF_LIFE`) — so the cost tie-break cannot separate them either, and re-ranking to the best eligible arm once you know who tied is the move pre-registration exists to forbid. **A vacant seat invites competition; a seat awarded by post-hoc re-ranking silences it.** What is owed before this seat can be filled is a **tie-break declared BEFORE the next race and derived from something other than the scores it will arbitrate** — until that exists, this chair stays empty on purpose. **AND A RIG CAVEAT THAT OUTLIVES THIS SEAT:** `last-1`'s leak-leg failure (-0.70 / -0.4667 / -0.6333 against `NULL_DIV_MAX` 0.20) is a property of the `LG.02` VENUE, not of that arm — the advisors ALTERNATE, so turn order encodes speaker identity and a memoryless rule reads it with no diary at all. `LG.02`'s own null is safe (it integrates 30 claims, so alternation averages out). Any future spec on this rig scoring a short-memory mechanism must break the alternation or show its null is not reading turn order. Only one run has ever looked. `last-1` failed the leak leg at -0.70 stripped: the advisors ALTERNATE, so turn order encodes identity and a memoryless rule reads it **RECORDED 2026-12-15 (JACK, Next-up 4; LAB bet `recency-trust`, LAB.md l. 115–129; no run): SO.10's arena needs a partial-verification life when next raced.** Under partial checking (an ignored claim is checked only if his guess finds food) the shipped `_trust`'s migration falls **.779 → .110**; SO.10's "migrate" leg passes only because its rig verifies every claim. A next race for this seat must include such a life, or its migrate leg cannot fail where a person's machine would make it fail. |

### THE SEAT ADDED BY ORDER J5, 2026-11-13 (owner, 2026-11-11: the curriculum is "as important as jack himself")

| seat | champion | held | arena | challenger status |
|---|---|---|---|---|
| Curriculum (how his WORLD and his adults are staged across his lives) | **VACANT** — he is born into lethal W0 at a uniform pose and scored; no staging exists. Arms may stage only the world and what the adults say, never his actions (`docs/research/CURRICULUM.md`) | — | `CR.01` (registered 11-13, not run; KAGGLE_CPU, behind `LF.04` on S1) — the cook-off (`CR.00` pilot, `CR.01` claim: null vs hand-staged vs learning-progress vs frontier vs teacher-proposed, shuffled-stage and matched-meal nulls as controls that must fail) is designed in `CURRICULUM.md` §4; teacher arm listed and absent until the Judge gate | Unbuilt ring, stated as such. Opens after J1's wean-with-smell harvest decides what the hand-staged arm inherits |

### DECIDED BY DECREE 2026-08-09: PLASTIC ONLY. NO FROZEN COMPONENTS IN JACK.

Owner: *"if there's already published I decide on using plastic only and never
frozen in our Jack."* Everything INSIDE Jack learns. Nothing inside him is
welded shut.

SCOPE, precisely: this governs components INSIDE Jack — his encoders, his
core, his fusion. It does NOT touch the parent LLM, which by the earlier
decree is not inside him at all; it lives in his world and speaks to him.
A frozen thing in his environment is not a frozen part of him.

THE EVIDENCE BEHIND IT (not in dispute): reshaping gain — does training with
sense B improve sense A's own representation? — is identically ZERO for a
frozen tower, by arithmetic. GOAL.md's capability target marks any choice that
forecloses a class of learning as suspect by definition. Published support:
OpenVLA 47.0% frozen vs 69.7% fine-tuned; M3L's vision+touch training improved
VISION-ONLY policies at test time; Kleinman/Achille/Soatto (CVPR 2023) —
separately pretrained backbones may fail to encode synergistic information,
and fail SILENTLY.

THE STRONGEST COUNTERARGUMENT, recorded because directives enter with eyes
open (SYSTEM.md):
  1. The research's OWN top pick was frozen-base + adapters + plastic fusion.
     Fully pure ranked SECOND. This decree overrules the #1 recommendation.
  2. Pure forfeits inherited visual knowledge — a real head start. Expect a
     longer, more data-hungry childhood for his eyes.
  3. It eliminates the PL.* bakeoff rather than winning it: of four arms
     (frozen / frozen+adapters / critical-period / pure), three involve
     freezing at some stage. Only pure survives, so there is nothing left to
     arbitrate. Two cheap CPU tests could have decided this in days; the owner
     chose to decide it on published evidence instead. That is his call and it
     is legitimate — but it is a DECREE, not a measurement, and this file says
     so.
  4. RE-OPEN TRIGGER, pre-registered so the decree is falsifiable rather than
     permanent: if a from-scratch encoder cannot hit the PL.00 throughput
     floor on this hardware, or if visual competence has not cleared its null
     after the budget PL.00 declares, the decision returns to the owner with
     that number attached.

WHAT STILL RUNS: PL.00 (throughput — now a feasibility check on the pure
encoder rather than a comparison) and PL.02 (reshaping gain — now measuring
what the plastic path BUYS, not whether to take it). Both cheap, both CPU.

**BOTH ARE NOW REGISTERED — 2026-08-30, twenty-one days and seven audits after
this paragraph promised them. Until today neither existed**, so the sentence
above and the one at the bottom of this file ("PL.02 decides it and is runnable
today") were describing specs that could not be run, and `champions.py` counted
this seat among 7/7 UNFALSIFIABLE. It is now 5/7.

**PL.00 RAN THE SAME DAY AND RETURNED FAIL — AND THE RE-OPEN TRIGGER ABOVE
THEREFORE FIRED.** It is escalated as written, `DECISIONS_NEEDED.md` **D17**,
with its number attached, because an author may not excuse his own subject from
a consequence he pre-registered. The number, and the reason it is not the
consequence the trigger was imagining: the from-scratch encoder reached
**4.145** simulated seconds per real second against the **5.0** floor — but
**render-only, with no encoder at all, reaches 4.231**, and a no-op encoder
4.246. An eye frame costs **40.0 ms** to render; the seat-holding encoder costs
**1.045 ms**, i.e. **2.6% of its own render**. No choice of encoder
architecture reaches the floor, including no encoder. **The measured
bottleneck on a pixel eye at 5 Hz is the RENDERER, and the pure path is the
cheapest thing on the table** — which is the opposite of what the trigger was
written to catch. The decree stands; D17's default changes nothing.

**AND THE FALSIFIER IS NOW BLOCKED, WHICH IS WORTH SAYING OUT LOUD.** `PL.02`
was registered with `depends_on=["PG.1", "PL.00"]` exactly as
`FROZEN_VS_PLASTIC.md` §7.3 wrote it, so `PL.00`'s FAIL blocks it. Whether a
reshaping-gain measurement genuinely needs the *loop-throughput* verdict — as
opposed to the *per-encoder cost table*, which `PL.00` delivered in full — is a
real question, and the builder is deliberately **not** answering it: editing a
dependency the hour after it produced an inconvenient FAIL is the shape of a
weakening whatever the merits. It is routed to the Review as
`pl02-dependency-on-pl00-verdict-vs-table`. Until then this seat's arena
**exists and is unanswered**, which is honestly worse than it sounds and much
better than a phantom.

**INHERITED FROM `T3.10` — TWO CONDITIONS ON THIS FAMILY'S ARENAS (the
`t310-anticorrelated-gates` ruling, 2026-10-01; registered here by the builder
2026-10-25, which is where the ruling said it is registered).** `T3.10` itself
stays PARKED and this orders no run of anything; both conditions are
strengthenings that can only turn a green reading into a VOID.

1. **THE CALIBRATION ARM IS MANDATORY on any freeze-held claim this family
   registers next.** A zero-drift reading is admissible only on a run that
   ALSO demonstrates `probe_drift >= 0.10` is reachable at the SAME operating
   point (same `EPOCHS_P`-equivalent), via a third pre-registered arm: trunk
   unfrozen AND phase A given a declared perturbation chosen before the run.
   If that arm cannot fire, the drift channel has no true positive at this
   operating point and the run is a **VOID of the instrument, never a FAIL of
   the freeze claim** — and never a tuning opportunity. Reason, from the
   ruling: `T3.10`'s negative control certified an absence by contrast with a
   presence, and convergence removed the presence (drift 0.1875 at `EPOCHS_P`
   40 vs 0.0078 at 150, while the claim moved the opposite way) — no knob
   value serves both. Generalised in `docs/LESSONS.md` under *"A control that
   certifies an absence is only as good as the last time the presence was
   seen"*.

2. **THE NEAR-SATURATED-TARGET EXPOSURE, now with the determination the
   ruling left open (builder, 2026-10-25, the one-docstring-one-function read
   the 10-12 unit owed; no run).** `null_admissible`'s criterion
   (`t3_10_trunk_knowledge_survives.py:729`) is `probe_random[t] <= 1.0 -
   KNOWLEDGE_MARGIN` — it admits a target for being sufficiently
   **UNREADABLE from a random trunk** against the absolute 1.0 ceiling. Under
   the ruling's own pre-registered dichotomy, `shape`'s retention is therefore
   evidence **AGAINST** the near-saturated-TARGET reading as posed: shape
   carried 0.5807 of arithmetically-available headroom (the exact quantity the
   rule checks; `near`/`colour` were dropped for the opposite reason, nulls at
   0.9427/0.9245), and the best-trained trunk recovered **+0.0299** of it.
   That relocates question 2's live branch to the **SUBSTRATE** — the 128-d
   globally-pooled bottleneck's achievable ceiling — which the admissibility
   rule is structurally blind to (it reads saturation only against 1.0, never
   against what the substrate can reach). The three candidate arms on the t310
   row stay unpicked and unforeclosed; this determination narrows which
   disease they would treat, it does not choose among them. One correction of
   record: the row's prose *"colour and near dropped as unreadable from a
   random trunk"* has the direction backwards — they were dropped for being
   too READABLE from one, as the spec's own PILOT RECORD states; the backwards
   sentence is plausibly why four sittings could not settle the direction from
   the row alone.

*(The pre-decree "contested phase" text — "no document may treat 'no frozen
encoders' as settled" — is superseded and lives in git, before 2026-11-11.)*

**Future seats, named so they are not forgotten:** the body itself (Humanoid-v5
has ball hands; fingers will compete one day) and the cross-life world
curriculum (how worlds mutate between deaths). They get chairs when their
first challenger exists.

## SEAT DECLARATIONS — the ring, said out loud, one line per seat

Every seat above declares its marking and its ARENA here, in the idiom of
`COVERS:` and `DECIDE:`. `experiments/champions.py` **reads these lines and not
the cells**; the cells stay as they are, for humans. A seat with no line falls
back to a parse of its prose and is reported `UNDECLARED` — the ratchet is 0, so
a new chair arrives with its ring named or `--check` goes red.

Three rules, each of them a scar:

- **`ARENA:` names only what could UNSEAT the holder.** Not the holder's own
  certificates, not a prerequisite, not a spec the cell mentions in passing. The
  arena cells are dense prose and the old parser took every id in them: the
  PLASTIC-ONLY decree's ring read `PL.* LOUD.* PL.00 PL.02 PG.1`, where
  **`LOUD.*` is the sentence "WORTH SAYING OUT LOUD." followed by a bolded
  `PL.02`** and `PG.1` is a `depends_on=` line. The 51st audit dutifully asked
  the builder to *register `LOUD.*`*.
- **`ARENA: NONE` is an assertion, not a blank.** It says the ring is unbuilt.
  `NO-ARENA` on ASR, Speaker ID and Language grounding is now a fact this file
  states about itself, and no future prose mention can discharge it by accident.
- **Removing an id from a declaration is not the forbidden repair** (deleting an
  arena reference to convert `ARENA-MISSING` into `NO-ARENA` and make a seat
  permanently safe) **as long as the seat keeps a real ring** — which
  `--check`'s `UNFALSIFIABLE` ratchet enforces mechanically, not on anyone's
  word. Every drop below is a spec that could not decide the seat; the phantom
  ids that CAN embarrass us (`D1.0` — since registered — `LT.03`, `LT.04`)
  are all still declared, because they are what those seats genuinely point
  at. `T2.21` came OFF the Control-architecture cell (57th audit B3): it was
  decided against on 2026-08-13 (`a3b12f6`, choice (b)), so registering can
  never repair that citation — it is not what the seat points at, and the
  seat keeps its real ring in `D1.0`.

- SEAT: Learning core | HELD: BY VERDICT | VERDICT: LC.03 | TRIGGER: LC.07, LC.09, LC.03, UB.10 | ARENA: LC.00–LC.07, LC.09
- SEAT: Deliberation (the slow path) | HELD: VACANT | ARENA: DP.00–DP.05, BO.01
- SEAT: Fast/slow coupling | HELD: BY DECREE | TRIGGER: DP.02 | ARENA: DP.02
- SEAT: Control architecture (D1) | HELD: VACANT | ARENA: D1.0
- SEAT: Needs/reward form | HELD: BY ANALYSIS | ARENA: NE.02
- SEAT: Curiosity signal | HELD: BY ANALYSIS | ARENA: LT.03, LT.04
- SEAT: Episodic retrieval | HELD: BY VERDICT | VERDICT: ME.1, ME.9 | TRIGGER: ME.11.A–F | ARENA: ME.11.A–F
- SEAT: Sensory fusion | HELD: UNDECIDED | ARENA: UB.10
  (Fusion-balancing margin, recorded per the 154th audit §7/B5 so the next
  reader does not have to re-derive how thin it is: `T4.06` certified
  `loss_reweight` with anchor-relative margins of **+6.9% and +8.9% of the
  anchor's OWN seed spread** — winner margin 0.0187 against incumbent seed
  spread 0.2699, anchor −2.3939; a winner chosen inside the anchor's noise by
  any ordinary reading. The verdict STANDS and nothing re-runs: the spec
  pre-registered an exogenous gate, not an anchor-relative one, and `run
  status` prints the margin REPORTING-ONLY under the SO.10 vacancy precedent.
  This line is reporting too — no gate moves in either direction.)
- SEAT: Vision encoder | HELD: BY DEFAULT | ARENA: T2.03, PL.02
- SEAT: ASR (speech→text) | HELD: VACANT | ARENA: NONE
- SEAT: Speaker ID | HELD: VACANT | ARENA: NONE
- SEAT: Language model | HELD: BY DECREE | TRIGGER: LG.00 | ARENA: LG.00
- SEAT: Consolidation | HELD: BY ANALYSIS | ARENA: NE.05
- SEAT: World | HELD: BY VERDICT | ARENA: W.1–W.5, W.7, W.8
  (World carries NO `VERDICT:` line, deliberately: its deciding run — the
  4–6× Craftax comparison — has no spec id and no ledger row, so there is
  nothing true to declare, and `VERDICT: NONE` does not exist by
  construction. The standing `VERDICT-UNDECLARED` on this seat is the debt
  itself, held at `BASELINE_VERDICT_UNVERIFIED`; the repair is
  registering/attributing the run or honestly re-marking the seat — the
  Review's call, not a declaration edit. It carries no `TRIGGER:` line for
  the same reason: no re-open trigger for this seat is written anywhere, so
  there is nothing true to transcribe, and inventing one to quiet the
  TRIGGER-UNDECLARED it now fires would be author self-certification. That
  standing red is counted at `BASELINE_TRIGGER_UNREACHABLE`.)
- SEAT: Audio encoder (world-sound → brain) | HELD: UNDECIDED | ARENA: PL.*
- SEAT: Language grounding (word → lived skill) | HELD: UNDECIDED | ARENA: LG.04, LG.05, LG.06
- SEAT: Smell (olfaction) | HELD: VACANT | ARENA: SM.02
- SEAT: Taste (gustation) | HELD: VACANT | ARENA: TA.03
- SEAT: Voice (vocalisation) | HELD: VACANT | ARENA: VO.02
- SEAT: Language acquisition | HELD: BY DECREE | TRIGGER: LG.00 | ARENA: LG.00
- SEAT: Touch (mechanoreception) | HELD: VACANT | ARENA: UB.5, UB.11
- SEAT: Proprioception & balance (vestibular) | HELD: VACANT | ARENA: T3.02, UB.16, BA.03
- SEAT: Pain (nociception) | HELD: VACANT | ARENA: PS.03
- SEAT: Temperature (thermoception) | HELD: VACANT | ARENA: SH.02, W.3
- SEAT: Interoception (hunger, thirst, fatigue) | HELD: VACANT | ARENA: NE.02, UB.11
- SEAT: Emotion (affect) | HELD: BY DEFAULT | ARENA: T2.12, T3.07
- SEAT: Body schema (the model of his own body) | HELD: VACANT | ARENA: UB.14
- SEAT: Death & persistence (what survives a life) | HELD: VACANT | ARENA: XL.01, XL.00, LF.02
- SEAT: DECIDED BY DECREE 2026-08-09: PLASTIC ONLY. NO FROZEN COMPONENTS IN JACK. | HELD: BY DECREE | TRIGGER: PL.00 | ARENA: PL.00, PL.02
- SEAT: Language routing (what he says, and which task a command becomes) | HELD: BY VERDICT | VERDICT: LG.13 | TRIGGER: LG.10, T2.15 | ARENA: LG.13, LG.10, LG.12, T2.15
- SEAT: Person model (trust, attribution, and whose advice proved true) | HELD: VACANT | ARENA: SO.10, LG.02, SO.08, ME.9
- SEAT: Told-world anchoring (how a told fact attaches to a lived one) | HELD: VACANT | ARENA: LG.11
- SEAT: Attention (what he attends to when senses compete) | HELD: VACANT | ARENA: AT.01
- SEAT: Working memory (the third store, held across a life) | HELD: BY VERDICT | VERDICT: WM.02 | TRIGGER: WM.01, WM.02 | ARENA: WM.01, WM.02
- SEAT: Curriculum (how his WORLD and his adults are staged across his lives) | HELD: VACANT | ARENA: CR.01

**TWO SEATS ADDED 2026-09-06 (Review, FULL — the ANATOMY AUDIT).** Both are
capabilities `GOAL.md` requires by name and neither had a seat, which means
both were components with no scrutiny. Adding a seat only invites competition,
which is why this direction is mine to take and removal is not.

- **`Body schema (the model of his own body)`.** `GOAL.md`'s capability target
  is *"a body with EVERY sense a human has"* and *"a mind is shaped by what it
  can perceive"* — and knowing where your own limbs are, and what is part of
  you, is not proprioception (which reports joint states) but the model built
  from them. It was named as a **ZERO-SPEC hole by the owner on 2026-08-09**
  and it is the one item on that list that has not moved since: voice went
  0 → 3 specs, smell 0 → 3, taste 0 → 3, body schema is still **0**. It is not
  unmeasured, though, and that is why the seat is owed: `UB.14` MEASURED it —
  `vision_sees_body` **0.4036 ± 0.0256** against a 0.5 gate, `fused_r2` 0.0013
  against a 0.05 floor — and is VOID-FORECLOSED, *"the binding fault is the
  VENUE, measured, not the instrument"*. A component that has been measured,
  foreclosed, and given no seat is the exact thing this file exists to stop.
  `ARENA: UB.14` is named knowing it is currently a closed door; that is a
  truthful `ARENA:`, and the file's own instruments should print the
  consequence rather than have me hide it behind `NONE`.

- **`Death & persistence (what survives a life)`.** `GOAL.md` is unambiguous:
  *"what survives death is the point"*, *"Life N+1 must be measurably better
  than life N because of what life N recorded"*, *"Death is not a reset; it is
  a page turn"* — and it calls the diary crossing death the one place Jack
  deliberately surpasses biology. There was no seat. The consequence is on the
  record: `XL.01` — *"death does not erase what he learned"* — read **FAIL for
  17 days** while five instruments called it fine, which is the whole reason
  `D23` is on the owner's desk. `ARENA: XL.01, XL.00, LF.02` — `XL.00` PASSes,
  `LF.02` PASSes (a life survives `kill -9` bit-exactly), `XL.01` is the
  contested one. This ring is real and enterable today.

**What changed, and what it cost — read this before believing the report got
better on its own (builder, 2026-08-31).** Seven of the twenty-six declarations
disagree with what the parser used to read:

- **Learning core** dropped `PS.01` — cited in the cell as a passing
  prerequisite; `PS.01` is a `hunger/thirst (FIXTURE)` and cannot seat a
  learning core.
- **Sensory fusion** dropped `UB.9` and `T2.02` — `UB.9` is named as UB.10's
  *prerequisite*, and `T2.02` appears only inside a quoted `run status` line
  about staleness.
- **Vision encoder** dropped `T3.01` — it ablates the vision path, which proves
  the seat is load-bearing and cannot decide WHO holds it.
- **Taste (gustation)** dropped `UB.9` ("`TA.03` (behind `UB.9`)" is a
  dependency, not a second ring) and is declared **VACANT**, which the parser
  read as `UNMARKED`: the `held` cell is `—` and the champion cell says in bold
  that no mechanism arm is seated.
- **The PLASTIC-ONLY decree** dropped `LOUD.*` (prose), `PG.1` (a `depends_on=`
  line) and `PL.*` (it resolves to exactly `PL.00` + `PL.02`, now named).
- **The consequence, and it is new information rather than a regression:**
  with `T3.01` gone, the Vision encoder's ring is `T2.03` (declared kind
  `fixture`) plus `PL.02` (never run), so the seat now reads **UNCONTESTED** —
  held BY DEFAULT, with a real ring that nothing has answered.

`ARENA-MISSING` therefore falls 4 → 3 seats, entirely by deleting a phantom that
was never a reference. `UNFALSIFIABLE` is unchanged at 5 — no seat lost its last
real ring, which is the whole safety property and `--check` proves it rather
than this paragraph.

**One ordered repair NOT taken, with the reason (51st audit B2).** The audit
asks that `Language grounding (word → lived skill)` name `LG.00` now that
`LG.00` exists, which would discharge a `NO-ARENA` and drop `UNFALSIFIABLE`
5 → 4. Declined, and routed to the Review as
`champions-language-grounding-arena`: `LG.00` asks whether his knowledge lives
in the core and the diary rather than in the borrowed model. This seat contests
*which grounding approach*, and its own challenger cell says so — "grounding
approaches + the ordering experiment". Naming `LG.00` here is the move this file
refused two paragraphs above the World table when it declined to list `NE.08`:
*discharging a ratchet with a spec that cannot decide the question.* A seat that
reads `NO-ARENA` and is, is worth more than a seat that reads clean and is not.

*Maintenance:* the builder updates this file as part of queue step 5 whenever
a bakeoff completes; the daily Review checks seat staleness (rule 4); the
field watch targets nominations at seats by name. **A seat's declaration line is
part of the same edit — the cell is for the reader, the line is for the
instrument, and only one of them is checked.**
