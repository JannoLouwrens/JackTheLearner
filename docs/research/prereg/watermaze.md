# Pre-registration — can the memory learner the race would seat learn to go BACK to a place? (ORDERS J63, pass branch; PLAN step 3)

**STATUS: FROZEN 2026-12-22 (ruling 257; the pin is this file's last commit). No learner's return on this maze has been seen: the timing cells printed cost only.**
Ruling 257's points 2–4 went in before this stamp: they narrow what a result permits. No bar, seed or control moved.

## Why

J63 looks for a world where remembering a place pays. If one passes, the learner check puts B-mem in it. B-mem's one reproduced row
(B-7d, Pendulum seen through its speed) needs a memory of a few steps. Nothing shows it can keep a place for a hundred. If it then
failed in his world, nobody could say whether the world or the learner was at fault. PUBLISHED_PRIORS §36 names this row as the
known answer.

## Published

Yang & Nguyen 2021 (arXiv 2110.12628), `watermaze`, 5 seeds, 10 deterministic episodes every 1,000 steps. A hidden platform at a
random angle; the walker feels it only when on it; after five steps on it he is put back in the middle, and it stays where it was.
Read off their figure by pixel (`figures/watermaze.png`, mean of the curve over 180k–200k steps):

| told where it is | memory (recurrent SAC) | no memory (SAC) |
|---|---|---|
| 105.6 | **77.9** (seeds about 60 to 87) | 29.1 (seeds about 8 to 44) |

Our maze against theirs, by hand walkers (no learning, 5 × 100 episodes): told **106.3**; one that goes back to where it first touched
the platform **86.6**; the best memoryless walk we could write, round the ring the platforms lie on, **41.4**.

## Arms (`experiments/watermaze.py`; 200,000 steps, seeds 5101–5105, 15 cells)

| arm | what | role |
|---|---|---|
| `mem` | B-mem as the race would seat it, in the race's own loop (`s2_mem.run_mem_cell`) | the candidate |
| `wiped` | the same, its memory erased before every step, acting and training | **must fail** |
| `plain` | sbx SAC, brain B's learner, at the authors' SAC settings | their second number |

## Ours beside theirs

| setting | theirs (recurrent SAC) | `mem` |
|---|---|---|
| core | LSTM, 2 layers of 256, one for the actor and one for each critic | GRU, 1 layer of 128, one for the actor, one shared by both critics |
| input | x, y, on-platform | the same, + his last push and last reward (Ni 2022) |
| heads | 256-256 | 128-128 |
| replay | whole 200-step episodes, batch 10 | windows of 128 with 32 burn-in from a stored state, batch 32 |
| updates a step | 1 | **0.25** |
| random start | 10,000 steps | the same |
| discount | 0.99 | 0.99 (B-mem's own default is **0.9**, see below) |
| learning rate, target rate, temperature | 3e-4, 0.005, auto | the same |

`plain`: 256-256, batch 100, random start 1,000, discount 0.99, one update a step, as theirs.

## Rule (one read, `experiments/watermaze_read.py`, when all 15 are whole)

A seed's score is the mean of its 20 evals in 180k < step ≤ 200k. A win is a seed where `mem` ≥ 1.5 × `wiped` and above 41.4.

1. Anyone above 107.5, or `wiped` mean ≥ 58.4 → **VOID**.
2. `mem` mean ≥ 58.4 (0.75 × 77.9) and ≥ 4 of 5 wins → **REPRODUCES**.
3. ≥ 4 of 5 wins, mean under 58.4 → **REMEMBERS, BELOW THE BAND**.
4. Otherwise → **MISS**.

`plain` is printed against 8–44 and decides nothing. No extension, no sixth seed. A cell that errors: one relaunch, same seed.

**Prediction:** 3. A quarter of their updates at the same step count: about 50, near where their curve stood at 90k–100k steps (54).

## Branches

- **2** → B-mem may be seated in J63's learner check, at discount 0.99 and as shaped here. Not at 0.9, the discount it carried in stage 2.
- **3** → **not a reproduction** (PLAN step 3). INBOX with the table; a sitting rules whether B-mem is seated or first repaired. The likely
  repair, more updates a step, is priced in text only.
- **4** → B-mem is not seated. The worker writes the price of a flight at the authors' replay (whole episodes, 1 update a step; roughly four
  times `mem`'s cost a cell, not timed) and its own reading; a sitting orders it or not. Nothing flies by itself.
- **1** → fix the maze or the arm, new seeds.

Until the one read, nobody opens, prints or quotes a curve or a score. The row is these 15 cells and nothing more.

## What it would NOT show

- Anything at another discount. Which one B-mem gets in his world is held for the sitting.
- That B-mem remembers in his world. Here he is GIVEN x and y, the trip back is about 10 steps, and an episode is 200. In V6 he has no
  place sense, and food takes 250 decisions to grow back, twice the window B-mem trains on.
- Anything about brain A.

## Price

Measured on the box, one core, evals included: `mem` 148 ms a step = 8.2 core-h a cell, `wiped` 4.6, `plain` 0.5. All 15: **≈ 66
core-h**, 0 GPU. Kaggle CPU: 5 kernels of one seed each (3 cells side by side), ≈ 8–9 h each if a Kaggle core matches the box's, or
the laptop at two at a time.

**How it flies** (`experiments/watermaze_launch.py`, tested): one kernel a seed, stopped at 8.5 h; `mem` and `wiped` keep a carry every
10,000 steps, and the seed's next kernel goes on from it, at most 3 kernels a seed. The one relaunch of a cell that errors also goes on
from its carry. A seed not whole after that is lost, and then nothing is read. The chain takes a seat only while fewer than 5 Kaggle
CPU chains are alive, and does the one read itself when all 15 cells are whole.

## Found on the way: the discount

`s2_mem.mem_cfg()` carries B-7's Pendulum discount, **0.9**, into his world. Brain B lives there at **0.995** (`pilot_b.GAMMA`). At 0.9
a meal 10 decisions (2 s) away is worth 0.35 of one at his mouth, and one 50 decisions away 0.005; at 0.995 those are 0.95 and 0.78.
**B-mem's half of stage 2 flew this way** (pin `10466c49`, seeds 3001–3015): its list of differences (S12–S16) does not name it. So
"carrying a memory costs B 23 %" compares a brain that looks 2 s ahead with one that looks 40 s ahead. That read stands as read; what
it was said to mean does not. A sitting rules what B-mem's discount is before he is seeded in any venue; at 0.9 he is not (ruling 257).
