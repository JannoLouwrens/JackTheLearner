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
| **move house** | the checkpoint IS the hand-over file | yes: one file, woken by a process that knows nothing else (gap 6, 12-26) | not tried |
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
2. **Nobody owns the loop but the library.** B could be cut only on a 20,000-decision chunk (≈ 67 minutes of his time).
   **CLOSED 12-26 for B:** `experiments/any_moment.py` (opt-in; no run uses it). He lives in rounds of 32 decisions (6.4 s of
   his time); what he lived is written once, to the end of one file, and a save adds only nets, world and diary; his memory's
   room doubles when full and the next reset is always on the calendar, so no run length is needed. One folder is the whole
   creature. `tests/test_any_moment.py`, a real B life of 512 decisions (9 deaths, 3 resets): killed three times without
   warning and once half-way through a save, stopped politely once, moved once: same nets, optimiser, memory rows and
   diary as the life never broken. Three planted faults caught. Measured on this box at 2,560 decisions: rounds cost no
   speed (42.3 a second against 42.2); a save 0.3–0.9 s and 15.7 MB, not growing with the memory; memory 533 bytes a
   decision on `bins16` (≈ 84 GB for a year without pause, by arithmetic).
   **Not covered:** (a) a real power cut (files are synced first, not tested); (b) waking on another KIND of chip: he
   wakes whole, but need not then live the very same life; (c) his whole memory is read back into RAM at waking (≈ 1 GB
   per million decisions on SB3's own buffer), so a life of years needs a store read from disk; (d) A is untried;
   (e) the save is a pause of 2–5 of his decisions, harmless in a simulator, not in a body that runs in real time.
3. **The frozen twin for a brain that resets.** **ANSWERED 12-22 (ruling 253): both twins gate** — A (lr 0, never reset)
   and B (lr 0, the learner's resets). `tests/test_frozen_twins.py`: B is handed the learner's own re-drawn nets.
4. **The small memory** (K1-R) is 2 of 3, not proven; forge round 4 (J64) carries it as an entrant.
5. **Reading the diary.** No brain does. That is the Memory part's step, not plumbing.
6. **The hand-over.** **CLOSED 12-26 for B:** `experiments/moving_house.py`. `pack HOME FILE` makes one file of a stopped home
   (nets, optimiser, whole memory, world, diary, a sha256 per part, the versions he was saved under); `live FILE HOME` checks
   it, wakes him and lets him live on, with nothing told by hand: his world, normaliser, learner's class and reset rule are
   read from his own save (before, the caller had to know them). `tests/test_moving_house.py`, the same 512-decision life
   (9 deaths, 3 resets): killed at about 288, packed, his old home deleted, given to a process with an empty environment in
   a bare copy of the repo: same nets, optimiser, memory rows and diary as the life never broken, and Python opened
   nothing of this repo or his old home. Weights without the memory, or a normaliser with default settings, live another
   life. Damaged, cut, incomplete or swollen files, other library versions and a home already lived in are refused.
   **Not covered:** (a) another machine: this was the same box, chip and installed libraries, so it is a clean process, not
   yet a stranger's computer (a Kaggle CPU kernel would show it; the seats are full); (b) installing the libraries; (c) **the file holds
   Python pickles, so opening one runs what is in it**: fine between our own machines, not for strangers' files;
   (d) nothing stops two copies of him living at once; that is a question about what he is, not plumbing; (e) A.

## Not on this page

The successor to `LF.04` (Do 3) is drafted, not registered: `prereg/lf04b_living_teaches_b.md`, sized by `experiments/lf04b_sizing.py`.
