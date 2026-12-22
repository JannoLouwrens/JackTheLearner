# The working brain — what his living loop asks of a brain, and what B and A already give (ORDERS J66, ruling 248)

2026-12-22, JACK. **B with resets is a TOOL here, not a verdict.** No seat moves and nothing on this page is a
capability. Everything built from it must be a socket A could fill too.

## What the loop asks, beside what exists

The loop: `experiments/survival.py:141` (`run_survival`), re-expressed as a stepping object that can be saved,
`tests/lf_03_learner_lives.py:165` (`_Life`), and moved to another machine by `lf_06_handover.py`.

| the loop asks | home-made learner (LF.03 / LF.06) | B: SBX SAC + K1 resets | A: sheeprl DreamerV3 |
|---|---|---|---|
| **act** on one look | `core.act` each decision (`survival.py` loop) | yes, but inside `model.learn`; SB3 owns the loop (`j24_chain.run_cell_carried`) | yes, inside sheeprl's loop, 4 bodies at once (`in_world.py`) |
| **learn** while living | 0.25 updates a decision | 1 a decision, in bursts of 32 (`pilot_b.make_b`) | yes, in bursts |
| **not learn** (the frozen twin) | `train=False` | lr-0 twin exists (`K1B-W-lr0`); its resets still fire: see gap 3 | lr-0 twin exists (`a_pilot_h`) |
| **save / resume mid-life, exactly** | five stores, a sha each (`lf_03:348`, `:397`) | bit-exact (`brain_b.py:399`, `:429`; `forge/r1_run.py:376`), no sha; only on 20,000-decision chunks | exact under `JACK_UNBROKEN=1` (`brain_a/unbroken_resume.py:166`), at a checkpoint; no sha |
| **die, stay himself** | learner crosses death | yes; one world, many lives (`jack_env.py` `reset`) | yes |
| **diary** | `EpisodicMemory`, own store, own sha | **none is attached.** `JackEnv(diary=)` exists; `pilot_world` never passes one | **none** |
| **move house** | the checkpoint IS the hand-over file | world and learner move; a diary would not (gap 1) | not tried |
| **a memory small enough to carry** | ring of 256 | whole life = 1M rows; 100k recent + 200k reservoir HOLDS on 2 of 3 seeds (`k1_bounded_buffer.md`) | buffer on disk, size not measured here |

Deaths are written into the diary by the WORLD (`w0.py:535`), so a brain owes it nothing yet. No brain READS it.

## The gaps, in order (smallest first)

1. **The diary does not survive a resume.** It rides inside the pickled world, but its file is append-only at a
   fixed path (`EpisodicMemory.py:154`). A life killed after a save and resumed from it lives those decisions again
   and writes their rows twice; on another machine the path is not there. Nothing checks a sha.
   **CLOSED 12-22:** `experiments/living_brain.py` (opt-in; nothing calls it yet), brain-agnostic: it wraps the brain's
   own save and load. `tests/test_living_brain.py` on a real B life with resets: killed after its save, resumed in a
   new process, moved to a new path: same actor weights and the same 6 deaths as the unbroken life; B's plain
   resume leaves 8. A has not been put through it.
2. **Nobody owns the loop but the library.** B can be cut only on a 20,000-decision chunk (≈ 67 minutes of his time).
   A person's machine can be closed at any moment. Needs a stepping form of B's collect / train round.
3. **The frozen twin for a brain that resets.** **ANSWERED 12-22 (ruling 253): both twins gate** — A (lr 0, never reset)
   and B (lr 0, the learner's resets). `tests/test_frozen_twins.py`: B is handed the learner's own re-drawn nets.
4. **The small memory** (K1-R) is 2 of 3, not proven; forge round 4 (J64) carries it as an entrant.
5. **Reading the diary.** No brain does. That is the Memory part's step, not plumbing.

## Not on this page

The successor to `LF.04` (Do 3) is drafted, not registered: `prereg/lf04b_living_teaches_b.md`, sized by `experiments/lf04b_sizing.py`.
