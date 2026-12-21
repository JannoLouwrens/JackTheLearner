"""E4 part (a) (J61 step 2): one ANF-SAC / dense-SAC life on HalfCheetah at 0.98 noise,
scored the published way, and its timing cell.

Score (prereg table, from the published code): every 5,000 env steps, 5 deterministic
episodes on a SEPARATE env (own noise stream); the run's number = the mean over the
last 10 % of evaluations. The life is `e4_anf_sac.build` unchanged.

    python -m experiments.e4_anf_run ARM SEED T OUT.json [--learning-starts N]

Timing (`--timing`): the rate is measured over the TRAINED steps only (after
learning_starts), in env steps per wall-second and per process CPU-second, so the
10 runs are priced on what costs: 1M steps of which 975k are updates.
Smoke/timing seeds are 9xx; the reproduce seeds of the prereg never run here as a timing.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from experiments.e4_anf_sac import N_FAKE_098, build, make_env

EVAL_EVERY = 5_000
EVAL_EPS = 5


def _cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def evaluate(model, env, episodes: int = EVAL_EPS) -> float:
    rets = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, ret = False, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(a)
            ret += float(r)
            done = term or trunc
        rets.append(ret)
    return float(np.mean(rets))


def run(arm: str, seed: int, T: int, out: Path, learning_starts: int = 25_000,
        eval_every: int = EVAL_EVERY, eval_eps: int = EVAL_EPS) -> dict:
    from stable_baselines3.common.callbacks import BaseCallback

    env = make_env(seed=seed)
    eval_env = make_env(seed=seed + 1_000_003)
    eval_env.reset(seed=seed + 1_000_003)
    model = build(env, arm, seed, n_real=env.n_real, n_fake=N_FAKE_098,
                  learning_starts=learning_starts)
    evals, clock = [], {}

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            t = self.num_timesteps
            if t == learning_starts:
                clock["w0"], clock["c0"] = time.time(), _cpu_s()
            if t % eval_every == 0:
                w, c = time.time(), _cpu_s()
                evals.append({"t": t, "ret": evaluate(model, eval_env, eval_eps)})
                clock["eval_w"] = clock.get("eval_w", 0.0) + time.time() - w
                clock["eval_c"] = clock.get("eval_c", 0.0) + _cpu_s() - c
            return True

    w0 = time.time()
    model.learn(total_timesteps=T, callback=Cb(model.verbose))
    w1, c1 = time.time(), _cpu_s()
    trained = T - learning_starts
    res = {"arm": arm, "seed": seed, "T": T, "learning_starts": learning_starts,
           "n_real": env.n_real, "n_fake": N_FAKE_098, "evals": evals,
           "wall_s": w1 - w0}
    if trained > 0 and "w0" in clock:
        tw = (w1 - clock["w0"]) - clock.get("eval_w", 0.0)
        tc = (c1 - clock["c0"]) - clock.get("eval_c", 0.0)
        res.update(trained_steps=trained, trained_wall_s=tw, trained_cpu_s=tc,
                   steps_per_wall_s=trained / tw, steps_per_cpu_s=trained / tc,
                   eval_wall_s=clock.get("eval_w", 0.0))
    if evals:
        k = max(1, int(round(0.1 * len(evals))))
        res["score_last10pct"] = float(np.mean([e["ret"] for e in evals[-k:]]))
    if model._masks is not None:
        from experiments.e4_anf_sac import real_column_density
        res["actor_real_col_density"] = real_column_density(model._masks["actor"], env.n_real)
    try:
        import jax
        res["jax_backend"] = jax.default_backend()
    except Exception as e:  # noqa: BLE001
        res["jax_backend"] = f"err {e}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    ls = 25_000
    if "--learning-starts" in a:
        i = a.index("--learning-starts")
        ls = int(a[i + 1])
        del a[i:i + 2]
    r = run(a[0], int(a[1]), int(a[2]), Path(a[3]), learning_starts=ls)
    print(json.dumps({k: v for k, v in r.items() if k != "evals"}), flush=True)
