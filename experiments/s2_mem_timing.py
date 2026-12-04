"""Stage 2's OPEN S17: what does B-mem's update cost on a Kaggle T4 (J31, `stage2_a_vs_b.md`).

A TIMING CELL, not a reading: no row is judged on it, no seed of the race lives, nothing goes to
the ledger. The box measured 0.384 s a decision-with-update at his shape (od 122, ad 8, chunk
64/32, batch 32, LSTM-128; `/data/jack-logs/j31/memtime/out.json`) — ≈ 107 core-h a 1M cell,
≈ 2,240 for 21 seeds, which no free CPU fits. S17's default: measure the same update on a T4
before the sitting chooses between GPU / update ratio / fewer seeds / shorter life.

What is timed (both devices, same code, same synthetic replay):
  - `per_update_s`: one `BrainBMem.update()` on stored-state windows — ≈ 97 % of the box cost.
    Synthetic lives (Gaussian senses, uniform actions, 0/1 rewards) through `Life` — the update's
    cost depends on shapes, not values, so no world is needed (and no mujoco on the kernel).
  - `per_act_s`: one acting decision (actor + critic encoder step, as `Life.act` stores states).
  - `est_kernel_h_1M_cell` = (update + act + the box's measured env step 0.0121 s) × 1e6 / 3600.
    The env step on a Kaggle host is NOT measured here; the box's figure is added, declared.
A cuda brain is not bit-equal to a cpu brain (see `BrainBMem` docstring); timing only.

    python -m experiments.s2_mem_timing local [--device cpu|cuda] [--updates N]
    python -m experiments.s2_mem_timing kernel     # one T4 Kaggle kernel, both devices, ≤ 1 h
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ENV_STEP_BOX_S = 15.688438177108765 / 1300      # memtime/out.json env_only_1300_s / 1300 decisions
SHAPE = dict(od=122, ad=8)                      # S2-B's senses and motors (s2_mem docstring)
SEED = 9101                                     # never a race seed (race: 3001-3021)
FETCH = "s2memtime.json"
OUT = Path("/data/jack-logs/j31/memtime")


def _sync(dev):
    import torch
    if dev.type == "cuda":
        torch.cuda.synchronize()


def measure(device: str = "cpu", updates: int = 200, warm: int = 10, lives: int = 4,
            life_len: int = 300, acts: int = 200, seed: int = SEED) -> dict:
    import numpy as np
    import torch
    from experiments.brain_b_mem import BrainBMem, Life
    from experiments.s2_mem import mem_cfg
    c = mem_cfg()
    b = BrainBMem(seed, c, device=device, **SHAPE)
    g = np.random.default_rng(seed)
    obs = lambda: g.normal(size=SHAPE["od"]).astype(np.float32)
    for _ in range(lives):                       # fill the replay as warmup does (random acts)
        life = Life(b, obs(), random=True)
        for t in range(life_len):
            a = life.act(); life.observe(a, float(g.integers(2)), obs(), t == life_len - 1)
        life.end()
    life = Life(b, obs())                        # acting cost: the learned policy's path
    _sync(b.dev); t0 = time.perf_counter()
    for _ in range(acts):
        a = life.act(); life.observe(a, 0.0, obs(), False)
    _sync(b.dev); per_act = (time.perf_counter() - t0) / acts
    for _ in range(warm):
        b.update()
    _sync(b.dev); t0 = time.perf_counter()
    for _ in range(updates):
        b.update()
    _sync(b.dev); per_upd = (time.perf_counter() - t0) / updates
    out = dict(device=str(b.dev), updates_timed=updates, per_update_s=round(per_upd, 5),
               per_act_s=round(per_act, 5), env_step_box_s=round(ENV_STEP_BOX_S, 5),
               est_kernel_h_1M_cell=round((per_upd + per_act + ENV_STEP_BOX_S) * 1e6 / 3600, 2),
               threads=torch.get_num_threads(), torch=torch.__version__, chunk=list(c["chunk"]),
               batch=c["batch"], rnn=c["rnn"], **SHAPE)
    if b.dev.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


_JOB = r'''
import json, os, subprocess, sys, time
try:
    import gymnasium
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gymnasium"], check=False)
from experiments import s2_mem_timing as T
res = {"row": "S17 timing (not a reading)", "seed": T.SEED}
def save(): json.dump(res, open(os.path.join(os.environ["JACK_OUT"], __FETCH__), "w"), indent=1)
import torch
res["cuda_available"] = torch.cuda.is_available(); save()
for dev, n in (("cuda", 2000), ("cpu", 150)):
    if dev == "cuda" and not torch.cuda.is_available():
        res[dev] = {"error": "no cuda"}; save(); continue
    t0 = time.time()
    try:
        res[dev] = T.measure(dev, updates=n)
    except Exception as e:
        res[dev] = {"error": repr(e)[:2000]}
    res[dev]["wall_s"] = round(time.time() - t0, 1); save()
    print("TIMING", dev, json.dumps(res[dev]), flush=True)
print("RESULT " + json.dumps(res), flush=True)
'''


def job_body() -> str:
    return _JOB.replace("__FETCH__", repr(FETCH))


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["local", "kernel"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--updates", type=int, default=50)
    a = ap.parse_args(argv[1:])
    if a.cmd == "local":
        print(json.dumps(measure(a.device, updates=a.updates)))
        return 0
    import os
    from experiments.gpu import build_job, result_json, submit
    os.environ["JACK_ITER_DEADLINE"] = str(time.time())   # never fail over to Colab (w1_walker's idiom)
    sub = submit(build_job(job_body()), prefer="kaggle", est_hours=0.5, timeout_s=3600,
                 fetch=[FETCH], fetch_only=True)
    print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
    if not sub.ok or sub.backend != "kaggle":
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s2memtime.kaggle.json").write_text(json.dumps(result_json(sub, FETCH)))
    print("WROTE", OUT / "s2memtime.kaggle.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
