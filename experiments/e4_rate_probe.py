"""J61: does an E4 life slow down as it ages? (box probe, smoke seed, nothing scored)

Seed 3101's T4 life trained at 78.7 (anf) / 87.2 (dense) steps a wall-s against the
timing cell's 105.8 / 127.6, which was measured over the FIRST 5k trained steps. The
Kaggle-CPU price (9.12 h a pair, fits a 12 h session) comes from the same kind of 5k
window. If the rate falls with the age of the life (a growing buffer, the ANF mask
schedule), the CPU price is low by the same ~26-32 % and a pair would NOT fit 12 h;
if the rate is flat here, the T4 shortfall is a venue effect and the CPU price stands.

One arm, single-threaded, no evals: wall and CPU seconds per 5k-step chunk, written
after every chunk (so a cut probe still reports), to OUT.json.

    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 python -m experiments.e4_rate_probe ARM SEED T OUT.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from experiments.e4_anf_run import _cpu_s
from experiments.e4_anf_sac import N_FAKE_098, build, make_env

CHUNK = 5_000
LEARNING_STARTS = 25_000


def run(arm: str, seed: int, T: int, out: Path) -> dict:
    from stable_baselines3.common.callbacks import BaseCallback

    if seed >= 3000:
        raise SystemExit("e4_rate_probe: smoke seeds only (9xx); the reproduce seeds never run here")
    env = make_env(seed=seed)
    model = build(env, arm, seed, n_real=env.n_real, n_fake=N_FAKE_098,
                  learning_starts=LEARNING_STARTS)
    rec = {"arm": arm, "seed": seed, "T": T, "chunk": CHUNK, "learning_starts": LEARNING_STARTS,
           "chunks": []}
    last = {"w": time.time(), "c": _cpu_s()}

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            t = self.num_timesteps
            if t % CHUNK == 0:
                w, c = time.time(), _cpu_s()
                rec["chunks"].append({"t": t, "wall_s": w - last["w"], "cpu_s": c - last["c"]})
                last["w"], last["c"] = w, c
                out.write_text(json.dumps(rec, indent=1) + "\n")
            return True

    model.learn(total_timesteps=T, callback=Cb(0))
    rec["done"] = True
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def summarise(rec: dict) -> dict:
    """Trained steps a wall-s in the first trained chunk vs the last, and their ratio."""
    tr = [c for c in rec["chunks"] if c["t"] > rec["learning_starts"]]
    if len(tr) < 2:
        return {"chunks_trained": len(tr)}
    first, lastc = tr[0], tr[-1]
    r0, r1 = rec["chunk"] / first["wall_s"], rec["chunk"] / lastc["wall_s"]
    return {"chunks_trained": len(tr), "rate_first": r0, "rate_last": r1,
            "last_over_first": r1 / r0, "t_last": lastc["t"]}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "summary":
        print(json.dumps(summarise(json.loads(Path(a[1]).read_text()))))
    else:
        run(a[0], int(a[1]), int(a[2]), Path(a[3]))
