# The laptop kit — running brain A on the owner's own machine (ruling 249)

Written 2026-12-22 (JACK). For one person at an ASUS TUF F16: RTX 5060 laptop GPU 8 GB, 16 cores, 16 GB RAM, Windows 11.
**Nothing has run on it. No date and no price table depends on it.** Connecting it is the owner's act.

## Does our pinned torch run on that GPU? No. The smallest move is 2.6.0 → 2.7.1
- The A2-off row was earned on Kaggle T4s with `torch 2.6.0+cu126`, Python 3.13, `sheeprl 0.8.5` (kernel VERSIONS lines).
- NVIDIA lists the GeForce RTX 5060 at compute capability 12.0, the Blackwell family ([CUDA GPUs](https://developer.nvidia.com/cuda-gpus)).
- PyTorch 2.7 is the release that "introduces support for NVIDIA's new Blackwell GPU architecture and ships pre-built wheels for CUDA
  12.8", with `torch.compile` through Triton 3.3 ([PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/)). 2.6.0+cu126 predates that.
- The kit uses **2.7.1+cu128** (Linux, Python 3.13 wheels are on PyTorch's index). `sheeprl 0.8.5` asks for ≥ 2.6.
- **A moved version means the row is earned again there** (ruling 249), which is what step 4 does. Ours on T4: 851.8, band 752.6–870.2.

## Steps
**1. Windows.** Install the newest NVIDIA GeForce driver for Windows. **Never install an NVIDIA driver inside Linux**: it overwrites the
one Windows shares ([NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). No CUDA toolkit is needed; the wheels
carry theirs. In PowerShell as administrator, then restart when asked:

    wsl --install -d Ubuntu-24.04
    wsl --update

WSL takes half the machine's memory by default ([Microsoft](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)), here 8 GB. To give
it 12, put these two lines in `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown`:

    [wsl2]
    memory=12GB

Plug the charger in and set sleep to "Never" while plugged in. A laptop that sleeps loses the run in progress.

**2. Linux** (open "Ubuntu 24.04"):

    nvidia-smi                      # must name the RTX 5060
    sudo apt update && sudo apt install -y git gcc curl
    curl -LsSf https://astral.sh/uv/install.sh | sh && . ~/.local/bin/env
    git clone https://github.com/JannoLouwrens/JackTheLearner ~/jack && cd ~/jack

**3. Two environments**, because the row flew on mujoco 4.1.0 and his world is pinned to 3.17.0 (ruling 76):

    uv venv -p 3.13 ~/v-a2off
    uv pip sync -p ~/v-a2off --torch-backend cu128 experiments/brain_a/laptop_a2off.lock.txt
    uv pip install -p ~/v-a2off --no-deps dm_control==1.0.53
    uv venv -p 3.13 ~/v-world
    uv pip sync -p ~/v-world --torch-backend cu128 experiments/brain_a/laptop_world.lock.txt
    ~/v-a2off/bin/python -m experiments.brain_a.laptop check
    ~/v-world/bin/python -m experiments.brain_a.laptop check

Each check must end with `"ok": true`. If it prints REFUSED, stop and send the CHECK line. (`dm_control` goes in alone because its
`labmaze` part did not install on Python 3.13; the kernels did the same.)

**4. The known answer** (one command: the never-trains twin, then seeds 30, 31, 32):

    ~/v-a2off/bin/python -m experiments.brain_a.laptop a2off

On a Kaggle T4 this was 4 minutes for the twin and about 2.1 hours a seed. This GPU's speed is unknown. The same command after a stop
keeps every finished run and starts the broken one again. A seed whose first hour projects to more than 3 hours stops itself, as on
Kaggle; send that line.

**5. One timing cell in his world** (at most 35 minutes; rates only, it says nothing about Jack):

    ~/v-world/bin/python -m experiments.brain_a.laptop timing

**6. Send back** `~/jack-out/RESULT_a2off.json`, `~/jack-out/RESULT_timing.json` and the `.log` files. T4 beside: 15.21 decisions a
second, 1,071 MiB.

## What each answer means
| step 4 says | then |
|---|---|
| REPRODUCES | the machine and torch 2.7.1 are trusted for brain A; a sitting may price the timing cell |
| MISS / VOID | not used for Jack. The same code on a T4 with 2.7.1 separates the version from the machine |
| NOT JUDGED | a run was lost; run the same command again |

## Tested, and not
- Tested here: `tests/test_laptop_kit.py` replays the four runs on file through the kit: 851.8, REPRODUCES; a cut run is run again and
  never scored; a wrong-size model is refused. Both lock files resolve for Linux x86-64, Python 3.13 (uv, 12-22).
- **Not tested:** the install itself, WSL, this GPU, `torch.compile` under 2.7.1, heat on a laptop over a run of hours, 8 GB beside a
  Windows desktop (the T4 cell used 1,071 MiB). NVIDIA's guide warns that WSL limits pinned memory.

## Installed 2026-12-22 (JACK, over `ssh asus`; replaces steps 2–4 for a worker on this box)
- Install works: torch 2.7.1+cu128 names the RTX 5060 (`sm_120`), check `"ok": true`; ≈ 21 minutes, nearly all download.
- Everything is under `~/jack`: `setup_a2off.sh` (env `v-a2off`), `setup_cc.sh` (env `envs/cc`: the laptop has no gcc, and
  `torch.compile` needs a C compiler; `CC` points at zig's), `chain_a2off.sh PIN` (the row, then, only if it REPRODUCES, the world env and
  the timing cell). Outputs `~/jack/runs/R249/a2off/`. Run: `ssh asus '~/bin/laprun a2off --gpu -- bash ~/jack/chain_a2off.sh PIN'`.
- **Memory is the tight part.** Jack's jobs share 1.9 GB + 2 GB swap (tradelab first). Seed 30's first try was OOM-killed at compile;
  the runner now holds 18 MB (was a second copy of torch) and compiles in line. The learner alone holds ≈ 1.8 GB.
- Jobs are frozen while tradelab holds the GPU: the stop rule counts time awake, and `frozen_s` is printed. A timing cell with
  `frozen_s` above 0 is not a timing.

## RESULT: the known answer, read 2026-12-23 (JACK; pin `6c8087aa`)
**REPRODUCES.** Seeds 30 / 31 / 32 score 850.7 / 846.3 / 852.4 (band 752.6–870.2; mean 849.8, on the T4 851.8); the never-trains twin 34.0
(T4 34.3). By the table above the machine and torch 2.7.1 are trusted for brain A. Records: `/data/jack-logs/brain_a/laptop_a2off/`.
- Time: 3,256–4,253 s awake a seed, and 5,415–11,354 s frozen for tradelab: a job here takes 2.7–4.5 × its own running time at these hours.
- The timing cell that followed died in 10 s: his world compiles its C physics into `/data`, which this user cannot write. It printed
  `timing_valid: true` and 1,941 decisions a second all the same. Both fixed (`8505b6f8`); `scripts/laptop_run.sh` (ENV `world`) is the way in.
- **Speed in his world (s2, 20,000 decisions):** three tries, **36.0 / 40.6 / 39.6 decisions a second**, ≈ 2.5 × the T4's 15.21, 440–472 MiB of GPU.
  (Corrected 12-23: this line said 45.8 / 45.8 / 49.2 "awake", taking off 118, 56 and 99 s of freezing that our own clock most likely made up; see "Clocks" below.)
- **A whole life:** `laptop_run.sh` with ENV `world` and CMD `python -u -m experiments.brain_a.laptop life --world W --seed S --out $RUN` flies the Kaggle pilots' job here Smoke 12-23: a blind
  life of 5,000 decisions (seed 976) ran whole, lives logged, world-model loss 26.2 → 4.1, brain copies of 8.5 MB. Not shown: memory at 300,000 decisions.

## Brain B's known answer here — THE RULE, written 2026-12-23 before any run (owner 12-22: B's row must come home too)
- **Row:** `experiments/brain_b.py` row 1b, unedited: Pendulum-v1, 20,000 steps, the library's SAC and ours on seeds 5–19, a never-learns
  control on 5–9. Band [-314.7, -282.1] on each 15-seed mean (published -298.4); ours counts only if the library reproduces; VOID if the
  control reaches the band. On Kaggle: library -309.3, ours -302.0, control -1227.7. The code that judges is `verdict_row1`, as it was.
- **Differs from Kaggle:** Python 3.12.x, torch 2.15.0, jax 0.11.2, numpy 2.5.5 (the box's jack-std, where his world runs) and the machine.
- **One flight, one read.** Both reproduce → brain B's results from this laptop may count, on the CPU and these packages only; it says
  nothing about his world, where a frozen page still names its venue. A miss → not used for B; the versions are the first suspect, and
  the same packages on Kaggle separate them from the machine. No second seed set.
- How: `scripts/laptop_brain_b.sh PIN check`, then `PIN row1b` (deleted 12-25; in git at `4a1151f7`); three at a time in Jack's 1.9 GB.

## RESULT: brain B's known answer, read 2026-12-23 (JACK; each file read once by its waiter, 04:10Z and 04:13Z)
**REPRODUCES, both.** Mean of 15 seeds, band [-314.7, -282.1]: the library -309.3 (sd 13.7), ours -301.3 (sd 25.1); the never-learns control -1227.7,
outside the band as it must be. On Kaggle: -309.3 / -302.0 / -1227.7. The library's and the control's scores equal Kaggle's seed for seed to the
printed decimal; ours differ seed by seed and agree in the mean. By the rule above, brain B's results from this laptop may count, on the CPU and these
packages. It says nothing about his world. ≈ 207 s a cell, three at a time. Records: `/data/jack-logs/brain_b/laptop_row1b/`.
- **Speed in his world** (B on eye H, 20,000 decisions, alone on the machine): 105.6 decisions a second, about 3.2 cores busy, 0.94 GB. A Kaggle CPU
  seat gave 31.2 with three cells side by side. The job was frozen 12.4 s for tradelab, so by this page's own rule this is an
  estimate, not a timing. At that speed 300,000 decisions take ≈ 0.8 h and 1,000,000 ≈ 2.6 h, awake.
- **Not shown:** the speed with several cells side by side, and the memory of a long life. A 1M-decision cell's saved state was 2.4 GB on eye H and 9.6 GB blind
  (J65), and Jack's share of memory here is about 1.9 GB, so a 1M cell may not fit; a 300,000 one has not been tried.

## Brain B side by side here: how many lives fit (12-23, `laptop_brain_b.sh PIN fit`, pin `44601feb`, timing seeds, no meals looked at)
20,000 decisions a cell on eye H (`E2CM-H`) and its blind twin (`E2CM-Z`). Jack's share today is 1.94 GB of memory + 2 GB of swap.

| at once | decisions a second, each | own memory at the peak, each | together |
|---|---|---|---|
| H alone (the timing above) | 105.6 | not read this way | |
| H + blind | 89 / 63 | 0.67 / 1.05 GB | 1.69 GB |
| H + blind + H | 72 / 53 / 71 | 0.70 / 1.05 / 0.69 GB | 2.38 GB, into swap |

Four at once was not finished: I stopped it, because three already use the swap. A Kaggle CPU seat gives 31 with three cells.
- **Length is what does not fit.** SB3 keeps every look twice, zeros included. By arithmetic (looks × width, on top of the measured base), an H + blind
  pair needs ≈ 5.1 GB at 300,000 decisions and ≈ 13.6 GB at 1,000,000. So as the code stood, no H + blind pair of brain B could live here.
- **`experiments/lean_replay.py`** (opt-in, `JACK_LEAN_REPLAY=1`) keeps each look once and gives always-zero numbers no room. Samples are
  the same bytes (test; two broken versions caught), and **two whole learning lives were the same life** (12-23, pin `e4ae3673`): eye H and its blind
  twin, 40,000 decisions cut and carried at 20,000, every life and every traced loss equal. The saved memory fell from 480 to 10.6 MB blind and
  from 121 to 61.8 MB on H, at the same speed. By the same arithmetic a pair needs ≈ 2.0 GB at 300,000 and ≈ 3.2 GB at 1,000,000:
  the first at the edge of today's share, the second only after the restart that gives Jack ≈ 4 GB. Neither length has been flown here.
- **The laptop's wall clock leaps** 5.2 s ahead and 5.7 s back every 5.5 s (22 leaps in one minute watched), right on average: 90.6 s against this
  box's 90.6. `time.monotonic()` runs 10 % fast (99.6 s); the raw hardware clock is right and steady (90.6). A length timed with `time.time()`
  is therefore good to ≈ 6 s, which is 1–3 % of the runs above; `monotonic` and `perf_counter` read 10 % long.
- **So our freeze counter saw freezes that never happened:** each leap one of its ticks met was booked as 6.2 s frozen. Five copies of it in a process
  nobody froze counted 31–56 s in 240 s; the mended one, on the raw clock, 0.0 (planted in `tests/test_laptop_kit.py`). Brain B's 12.4 s is two such
  leaps, and only `--gpu` jobs are ever frozen, so **its 105.6 is a timing**. Brain A's 56–118 s in ≈ 500 s are the size this fault makes, so nothing shows
  those runs were frozen; it cannot be proved now. A2-off's hours of freezing are far more than the fault can make (≤ a quarter of the clock), so most of that was real. Its scores are untouched.
