# Pre-registration — the water maze once more, at the authors' replay (ORDERS J68 (2); ruling 278; PLAN step 3)

**STATUS: DRAFT 2026-12-26 (JACK).** Stamped only if a told place is of use to the learner (J68) AND J70 passes. Otherwise nothing here flies.
**Ruled out 2026-12-27 by its own condition:** J70 passed, but a told place was not shown to be of use (`l7_places.md`, `stay_alive.md`). It stays a draft; only a sitting can take it up again.

## Why

`watermaze.md` read MISS: mean 56.4 where 58.4 was needed, 3 of 5 seeds where 4 were. A look afterwards found that he does go back from memory
on every seed, so the miss was slow learning on two seeds and one lost search, not a memory that does not hold. That row trained at a quarter
of the authors' updates, on windows cut out of episodes. Ruling 278 allows **one** re-registration at the authors' replay. **A second miss closes
B-mem for stage 2.** This page is written with the first row's scores known; the seeds are new and the rule is not touched.

## Published

Yang & Nguyen 2021 (arXiv 2110.12628), the same figure and window as `watermaze.md`: told 105.6, memory **77.9** (seeds about 60 to 87), no memory
29.1. Best memoryless hand walk on our maze: 41.4.

## Arms (`experiments/watermaze.py`; 200,000 steps, seeds 5106–5110, 10 cells)

| arm | what | role |
|---|---|---|
| `mem-ep` | B-mem, the race's nets, on the authors' replay | the candidate |
| `wiped-ep` | the same, its memory erased before every step, acting and training | **must fail** |

`plain` does not fly again: it decided nothing, and it read 34.6, inside their 8 to 44.

| setting | theirs | first row | this row |
|---|---|---|---|
| replay | whole 200-step episodes, batch 10 | windows 128 with 32 burn-in, batch 32 | **as theirs** |
| updates a step | 1 | 0.25 | **1** |
| core | LSTM, 2 layers of 256; one for the actor, one for each critic | GRU, 1 of 128; one for the actor, one shared by both critics | as the first row |
| heads | 256-256 | 128-128 | as the first row |
| input | x, y, on-platform | + his last push and last reward | as the first row |

Random start (10,000), discount 0.99, learning rate, target rate and temperature are theirs in both rows. No resets, as theirs.
**Two things change at once** (the replay and the number of updates), so a pass will not say which of them did it.

## Rule: `watermaze.md`'s, unmoved (`python -m experiments.watermaze_read DIR 2`, one read, when all 10 are whole)

A seed's score is the mean of its 20 evals in 180k < step ≤ 200k. A win is a seed where `mem-ep` ≥ 1.5 × `wiped-ep` and above 41.4.

1. Anyone above 107.5, or `wiped-ep` mean ≥ 58.4 → **VOID**.
2. `mem-ep` mean ≥ 58.4 and ≥ 4 of 5 wins → **REPRODUCES**.
3. ≥ 4 of 5 wins, mean under 58.4 → **REMEMBERS, BELOW THE BAND**.
4. Otherwise → **MISS**.

No extension, no sixth seed. A cell that errors: one relaunch, same seed, from its last carry. Until the one read nobody opens, prints or quotes a curve.

## Odds (`experiments/watermaze2_odds.py`, the reader's own rule)

| if the truth is | REPRODUCES | REMEMBERS | MISS |
|---|---|---|---|
| as the first row: the change is worth nothing | 30 % | 4 % | 66 % |
| halfway from the first row to the published curve | 87 % | 8 % | 6 % |
| as published | 100 % | 0 | 0 |
| as published, but a seed in ten loses the search | 91 % | 1 % | 8 % |
| as published, but a seed in five loses it (as 5102 did) | 72 % | 1 % | 27 % |
| as published, and more updates help the wiped arm too (1.4 ×) | 95 % | 0 | 6 % |
| memory is worth nothing | 0 | 0 | 100 % |

Rests on five old seeds and on seed scores read by eye off a figure (60, 71, 80, 86, 87), so the odds are rough. **Two weak spots.** A pass is not
proof that the new replay helped: the old shape would pass three times in ten. And one fallen seed is survivable, two are not: if losing the search
is common, a miss says that and not "he cannot remember"; the kept brains are there to tell the two apart.

**Prediction:** line 2, mean about 70, at about 3 in 4. What could spoil it is four times the updates on a learner that has already dropped a skill once.

## Branches

- **2** → B-mem may be seated in V7's learner check, in this shape and at discount 0.99, at this row's cost a step. A sitting orders the flight.
- **3** → not a reproduction, as on the first page: INBOX with the table, B-mem is not seated by a worker, a sitting rules.
- **4** → **B-mem is closed for stage 2.** The look below is still run and filed; it reopens nothing.
- **1** → INBOX; no new seeds by a worker.

**After the read, whatever it says:** `watermaze_look` (finds it alone / led there, goes back / memory emptied) on the kept brains. The nets are kept
every 10,000 steps (`brain_<arm>_s<seed>_<step>.pt`, in each kernel's own Kaggle output, 200,000 included), so a fall can be dated and looked at from before.
Exploratory; it moves no line.

## What it would NOT show

- That B-mem remembers in his world. Here he is GIVEN x and y, the way back is about 10 steps and an episode is 200. In V7 food takes longer to grow back.
- That whole-episode replay is possible there. His lives run thousands of decisions; this shape cannot be carried over as it is, and what replaces
  it (longer windows, or whole short lives) would be a new setting to list.
- Anything about brain A, or about resets.

## Price and how it flies (`experiments/watermaze_launch.py --row 2`, tested)

Box, one core, today: `mem-ep` 632 ms a step, `wiped-ep` 187 (60 steps each, evals left out). At Kaggle's 0.55 of the box, the ratio the first row flew
at, a `mem-ep` cell is ≈ 19 h: **≈ 108 kernel-h** for the row with what the cuts repeat (the order guessed 90), 3 kernels a seed. CPU only, 0 GPU.

1. The chain's first kernel is the timing cell (both arms side by side, 3,000 steps, < 1 h; it reports cost and no return). The row is priced from
   it, and **over 120 kernel-h nothing flies** (`STOP`, INBOX).
2. Then one kernel a seed, both arms side by side, cut at 8.5 h and carried on from the last 10,000-step carry. At most 4 kernels a seed: 3 for the
   work and 1 for the relaunch. A seed not whole after that is lost, and then nothing is read.
3. It takes a seat only while fewer than 5 are in use, and does the one read itself.

To launch, after the stamp is pushed, from a clean worktree at that pin (`JACK_REPO=` that worktree, `JACK_WATCHER=cpu`):

    scripts/launch_detached.sh /data/jack-logs/watermaze2/chain.log nice -n 19 /data/venvs/jack-std/bin/python -m experiments.watermaze_launch chain --row 2 --pin <sha>

## RESULT

(not flown)
