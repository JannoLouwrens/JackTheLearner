# FIELD_WATCH.md — the scout's current-state report

> Rewritten each sweep (Mon, Thu), ≤ 12 KB; history in `FIELD_WATCH_LOG.md`.
> Nominates arms; adopts nothing, changes no spec, threshold or decision.

**Sweep:** 2026-12-28 (Mon). Window: papers 12-17 → 12-24, the newest arXiv returned. Plus
a search with no date limit on the sitting's live question (PRIORS §19): *his critic hardly
tells one push from another; does holding a push help?*

**Read first:** the FINDING below. It costs one line now, or the eaten-plate page's saved brains later.

**Marks.** [V] page text relayed word for word by a fetch agent · [S] a summariser's
extraction (weak: check before citing) · [R] read in this repo today · [I] this desk's
inference. Long papers came through only for their first ~40k characters; the rest is [S].

## Coverage

| Front | Query (arXiv API unless said) | In window |
|---|---|---|
| 1 Cores | RL + off-policy / actor-critic / replay / plasticity · world model + RL · continual RL, active inference | 54 papers |
| 2 Senses | olfactory, interoceptive, homeostatic, visuo-tactile, audio-visual · "multisensory" | 9 · 0 |
| 3 Memory | episodic / spatial memory, cognitive map | 18 |
| 4 Curriculum, curiosity | curiosity + RL · curriculum, learning progress · UED, open-endedness · intrinsic motivation | 0 · 7 (from 12-10) · 1 (from 12-10) · 2 |
| 5 Worlds | Craftax, Crafter, foraging, embodied survival (from 12-10) | 13 |
| 6 Adults, ears | keyword spotting, word learning (from 12-10) · Hugging Face speech lists, 4 model cards | 2 · 45 models listed |
| Biology | q-bio.NC foraging, infant, replay, navigation | 2 |

**Gaps.** Feeds for intrinsic motivation, senses and biology were cut at 16 rows and their
tails are unread. No new language or vision teacher was searched for.

---

## FINDING IN OUR OWN CODE — the eaten-plate page would keep newborn brains

From reading the code; nothing was run [R].

- `plate_job.py:28` flies arm `R4-BK1` for 300,000 decisions. That arm's redraws are 50k, 100k … **450k** (`pilot_b2.py:882`), written for a 500k life. So **300,000 is a redraw**.
- sbx redraws when `num_timesteps >= param_resets[i]`, at the start of `train()`. SB3 still trains after the last 32 decisions, and 300,000 is a whole multiple of 32.
- So each run ends: last decision, nets redrawn, 32 updates, brain saved (`plate_job.py:135`). It is the fault that made brain 1469 a newborn (§38).

**Not affected:** meals and starvations, since every decision was lived before the redraw.
**Lost:** every later look at those brains, N1 included.
**To check:** `param_resets_done` in a finished 300k cell should read 6; a sound one reads 5.
**Smallest repair (the builder's):** pass only redraws below the run's own length, before the
stamp. The 30k timing cell cannot show this fault: it ends before any redraw.

---

## NOMINATIONS

### N1 — Does he USE the mark? Move it, and see if his push follows (Attention, Working memory)

**Source.** *Emergence of a minimal world model in model-free agents, shaped by the body it
helps regulate*, [2612.37772](https://arxiv.org/abs/2612.37772) (12-22, preprint;
[code](https://github.com/MathisImm/world-models-in-rl-agents), checkpoints on Zenodo).

**Verified [V].** Survival world (Neural MMO), food and water falling each step, eaten foliage
regrowing "only after a while", view 3×3, paid for change in health. PPO with a 64-unit LSTM,
five seeds on each of four map types. They edit what the memory says and watch him walk:
- turn the remembered place by a random angle: needy agents turn "to within 7–17°" of it;
- fade it out: progress towards it falls from 0.12–0.19 tiles a move to −0.11–0.00;
- **control, a "blind write" of the same size that the read-out cannot see:** progress unchanged;
- sated agents ignore the turned memory on structured maps (71–85° off).

**Seat / arena.** `prereg/own_mark.md`, as a look beside its race that decides nothing. On
stored looks from arm O's brains: (a) mark as lived, (b) mark faded to 0, (c) mark moved to
another food he sees, (d) **control:** a change of the same size in bins that hold no food.
Used = his push shifts under (b) and (c), and clearly less under (d). It answers what the
page's branch "NOT SHOWN" cannot: he ignored the mark, or he obeyed it and it did not pay.
Later, the same edit is a causal test for any "he remembers" claim (`WM.01`, stage 3).

**Cost.** Box minutes, no training [I]. Needs the repair above. Rule committed first.

**Might win:** the forecast on file is a yes one time in five, so "not shown" is the likely
read. This look makes that result say something.
**Might lose:**
1. Following an input on a stored look is not living better by it.
2. Our one-sense swaps on dry lives (§38) hardly moved his aim. With a critic this flat, "no shift" is likely.
3. Theirs edits a learned memory; the mark is an input built by hand. About 1.3 × 10⁸ steps [S, I], so nothing carries over about how fast such use is learned.

### N2 — If a push is held, hold it for a RANDOM length and teach the critic every length (Learning core)

**Source.** *SEAR*, [2603.01891](https://arxiv.org/abs/2603.01891) (v3, 11-04; NeurIPS 2026
by its [page](https://alrhub.github.io/SEAR/); [code](https://github.com/ALRhub/SEAR), no licence found).

**Corrects §19.** Our page cites this paper only for "plain chunked critics from scratch fail
(~20 % against 62 %)". That is its strawman. Its own method, also from scratch, "reaches over
80 %" [V]: 20 hardest Metaworld tasks, 1M steps, 10 seeds. What separates the two:
- **Random length.** "During data collection, we only execute a random prefix of each chunk" [V]. With a fixed length the actor is only ever asked at every N-th state. Without this, 86 → 68 [S].
- **A target for every length up to N**, not only the full one. Without it, about 84 → 30 [V page] or 36 [S paper].
- A plain MLP critic in place of the transformer "stays competitive" [V].

**Seat / arena.** The forge's next page, brain B, as the better form of §19's candidate 2
(fixed hold of 2–4). Arms: seat · fixed hold · random hold of 1–4 with one target per length.
Only after §19's E1: the hand rule must keep ≥ 80 % of its food at the longest hold.

**Cost.** E1 is box minutes. §19 prices a hold arm at ≈ 40 kernel-h (10 seeds × 300k). SEAR's
updates take about twice as long [S, on an A100], so allow ≈ 80 for the random arm [I], after a timing cell.

**Might win:** longer pushes widen the gap between a good and a bad heading, which is §19's
diagnosis; a random length avoids the known fault of a fixed one.
**Might lose:**
1. The authors: chunking methods "do not work in high-reactivity domains like locomotion" [S]. He topples and rolls.
2. At equal compute the plain learner wins: 62 % at 1M steps against 48 % at 500k [S]. Our limit is kernel-hours too.
3. His exploration noise is already held for 32 decisions (`hungry_strong.py:57`), so part of what holding buys he may already have.
4. Robot-arm tasks only. TAAC's learned act-or-repeat (§19, candidate 1) has the better record on bodies.

### N3 — TinyASR as an adult's ears (`HR.2`, world-side only) — NEVER INSIDE HIM

**Source.** [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
(12-17, GPL-3.0). A model card, no paper; its accuracy is the vendor's own.

**Verified on the card [V].** 30–38 MB per language, about 46 MB in RAM, streaming, kernels for
ARM. English word error 7.8 on FLEURS, 13.5 on Common Voice 17. About 39 × real time on a Galaxy
Z Fold7, 120 × on an Apple M5 Pro.

**Seat / arena.** `HR.2` picks the listener that understands what Jack says; it has no ledger
row and waits behind `HR.1`. The incumbent is `whisper.cpp`, 3.8–8.3 × measured on this box [R].
The seat *ASR* inside him stays VACANT and is not touched.

**Cost.** Under 40 MB on `/data`, box minutes. Not urgent: stage 3, when he has a voice.

**Might win:** a parent that listens all day in < 50 MB on a box with no headroom, or on a person's own machine.
**Might lose:**
1. Speeds come from chips unlike ours. Phone and i8mm figures have failed to carry over here before (LESSONS).
2. It may invent words from silence, `HR.2`'s hard disqualifier. The card does not say.
3. GPL-3.0 has consequences if it is shipped with him. Vosk (40 MB, Apache-2.0) is already an arm of the same size.

---

## EVIDENCE ON LIVE NOMINATIONS

- **12-22 N1 (a clock twin): the forager half was RUN, and the worry fell.** A forager that knows only *when* he last ate does no better than one with no memory (V6, all meals: 2.79 against 2.84; places 6.19). The learner half (B + clock, erased B-mem) waits with memory, stage 3.
- **12-22 N2 (told but greedy): RUN.** Planning pays 1.07–1.10 × in V6 and V0, and that is *timing*: looking past the next meal gave 0.97–0.98 ×. An A-over-B win there cannot be credited to planning.
- **12-22 N3 (frozen random core):** not entered; B-mem is parked (ruling 286).
- **For §36, a world where memory is used:** in 2612.37772 agents with memory return to their water 36–50 % of the time, against 18–35 % when their state is wiped each step [S]. The view is 3×3, far shorter than his: more support for food beyond sight.
- **Unentered, no new evidence:** 12-03 N1–N2, 11-19 N1–N3, 11-12 N2, 11-11 N1–N3.

**Records.** MuJoCo 4.2.0 (12-16) still newest; `requirements.txt:23` still `mujoco>=3.1.0`,
unbounded (his-world rows are pinned to 3.17.0). dreamerv3 head still `e01491f`.

---

## WATCHLIST

| Item | What it is | Promote on |
|---|---|---|
| **CT-SAC** [2602.14587](https://arxiv.org/abs/2602.14587) ([code](https://github.com/mpnguyen2/ct-rl), no licence shown) | Learns state value and advantage-rate apart, because "as time gaps shrink, the Q-function collapses to the value function" [V]: §19's diagnosis. 12 seeds [V]; beats SAC on four DMC tasks, e.g. walker 610 against 403 [S]. | Scores at ONE fixed time step in training as well. Theirs seems trained on irregular steps, which may handicap SAC. §19 already has a V + A split with no gain. |
| **COET** [2612.41191](https://arxiv.org/abs/2612.41191) | Keeps weight matrices well-shaped by rotating them, no penalty term. Beats ReDo and shrink-and-perturb on continual MetaWorld [S]. | SAC, and a comparison with full redraws. PPO, 3 seeds, no code found. |
| **PianoDream** 2612.28310 | F1 0.785 against DroQ's 0.561 on 12 piano pieces, 768k steps [abstract]. | Size, hardware, seeds. |
| **CoGrow** 2612.18192 | Planner and controller grow together; +76.9 % on Craftax [abstract]. | Is the planner an LLM? Step count. |
| **Phonon 31M** ([card](https://huggingface.co/gradium/phonon-31m-en)) | An adult's voice: English, Apache-2.0, 64.5 MB, streams, not gated [V]. The card gives no CPU speed. | A timing on this box, against today's voice. |
| Carried, not re-checked | ShiftBench 2612.33029; belief geometry 2612.32546; pathwise vs REINFORCE 2612.28750; Stiefel 2612.31800. | As 12-22. |

**Dropped.** SlotWorld (2612.32619): 17.5M parameters, four H200s [S]. PURL (2612.39528):
no forgetting, but 1–12 billion extra transitions a control task [S].

---

## NO-ACTION

- **Learning core (brain A):** 23 world-model papers; none from scratch at our size in a needs world.
- **Deliberation, Fast/slow:** nothing new.
- **Fusion, Smell, Taste, Touch, Pain, Temperature:** robot grippers and scent interfaces.
- **Interoception, Needs:** one paper, N1's.
- **Episodic retrieval, Consolidation:** robot navigation and LLM stores.
- **Curiosity:** no paper since 11-09. **Curriculum:** seven; none stages a life. **World:** none new.
- **Vision and audio encoders, ASR inside him, Speaker ID, Voice:** nothing from scratch.
- **Language, Person model, Told world, Body schema, Death:** no dedicated search this time.

**Philosophy served:** 4 (a look that tells "ignored" from "did not help"), 3 (a better-published
form of a candidate already on the table), 2 (the listener stays an adult).
