"""tortoise_reset.py — LAB 12-03: reset brain B to its own slow average, not to birth.

Seat: Learning core's KEEP wall (the forge's `keep` candidates; K1 holds the
best number: full resets, rung M late-half sustained 0.84 vs baseline 0.059).
END-FIT rows served: "trained here, handed over, still learning" and "watched
while he struggles". Closes none (same brain B, same replay, same budget).

THE BET. K1 keeps brain B able to learn by rebuilding actor and critics from
random every 50,000 decisions — so every ~2.8 h of his life he acts like a
newborn until replay re-teaches him. Hare & Tortoise (Lee et al., ICML 2024,
arXiv 2406.02596, code dojeon-ai/hare-tortoise) keeps a slow EMA copy (the
"neocortex") and periodically resets the fast net (the "hippocampus") to IT,
not to random: plasticity kept, knowledge kept. Published on Atari-100k with
advanced value-based RL; never on SAC / continuous control / a forager (that
part is ours). Read here as SLEEP: the reset is done at night.

THIS PILOT (mechanism only, box minutes). It cannot show plasticity — Pendulum
has no keep wall. It asks the one thing that can kill the idea cheaply: is the
EMA of a moving SAC actor-critic a working network, so a tortoise reset costs
no newborn crash where a hard reset does?

THE RULE (written before any run, 12-03):
Task     gymnasium `Pendulum-v1` (brain B's row 1 task), 60,000 steps = 300
         episodes; resets at 15k, 30k, 45k (episode boundaries).
Learner  brain B "ours": SBX SAC 0.28, layer_norm=True, lr 1e-3, every other
         setting the library default (train_freq 1, gradient_steps 1).
Arms     none      no reset (beside, deciding nothing)
         hard      SBX `param_resets` = K1's mechanism (actor + critics rebuilt
                   from random, optimisers fresh, temperature and replay kept)
         tortoise  same reset points; actor, critic AND critic target set to
                   the tortoise (EMA of the hare's params, decay 0.999 per
                   gradient step, i.e. ~1,000-step horizon), optimisers fresh
Seeds    0, 1, 2.
Measure  dip(seed) = mean over the 3 resets of [mean return of the 10 episodes
         before the reset - mean return of the 10 episodes after it].
         final(seed) = mean return of the last 20 episodes.
Ruler    VOID unless dip(hard) >= 300 on every seed (the ruler must SEE the
         newborn crash; random Pendulum is ~ -1200, learned ~ -150).
ALIVE    iff on every seed dip(tortoise) <= 0.25 * dip(hard) AND
         final(tortoise) >= final(hard) - 50.   Otherwise DEAD.
ALIVE does not enter anything by itself: the plasticity question goes to the
forge's keep wall (B-6a's win-then-lose row, then rung M), with K1 as holder.

    /data/venvs/jack-std/bin/python -m experiments.tortoise_reset --arm tortoise --seed 0
    /data/venvs/jack-std/bin/python -m experiments.tortoise_reset --read
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

STEPS = 60_000
RESETS = [15_000, 30_000, 45_000]
EMA = 0.999
ARMS = ("none", "hard", "tortoise")
SEEDS = (0, 1, 2)
OUT = Path("/data/jack-logs/lab/tortoise_reset")


def _single_thread():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["JAX_PLATFORMS"] = "cpu"


def make_tortoise_sac(SAC, decay: float, resets: list):
    """SBX SAC whose fast nets are reset to their own EMA at `resets`."""
    import jax
    import optax  # noqa: F401  (the optimiser is rebuilt by TrainState.create)

    class TortoiseSAC(SAC):
        def _setup_model(self):
            super()._setup_model()
            self._tort = None
            self._t_idx = 0

        def train(self, gradient_steps: int, batch_size: int) -> None:
            if self._t_idx < len(resets) and self.num_timesteps >= resets[self._t_idx] \
                    and self._tort is not None:
                a, q = self._tort
                p = self.policy
                # fresh optimisers exactly as a build would make them; params := tortoise
                p.actor_state = p.actor_state.replace(
                    params=a, opt_state=p.actor_state.tx.init(a))
                p.qf_state = p.qf_state.replace(
                    params=q, target_params=q, opt_state=p.qf_state.tx.init(q))
                self._t_idx += 1
            super().train(gradient_steps, batch_size)
            p = self.policy
            if self._tort is None:
                self._tort = (p.actor_state.params, p.qf_state.params)
            else:
                k = decay ** gradient_steps
                ema = lambda t, h: jax.tree_util.tree_map(lambda x, y: k * x + (1 - k) * y, t, h)
                self._tort = (ema(self._tort[0], p.actor_state.params),
                              ema(self._tort[1], p.qf_state.params))

    return TortoiseSAC


def run(arm: str, seed: int, steps: int = STEPS) -> dict:
    _single_thread()
    import gymnasium as gym
    from stable_baselines3.common.monitor import Monitor
    from sbx import SAC

    env = Monitor(gym.make("Pendulum-v1"))
    kw = dict(learning_rate=1e-3, seed=seed, verbose=0,
              policy_kwargs=dict(layer_norm=True))
    if arm == "none":
        m = SAC("MlpPolicy", env, **kw)
    elif arm == "hard":
        m = SAC("MlpPolicy", env, param_resets=list(RESETS), **kw)
    elif arm == "tortoise":
        m = make_tortoise_sac(SAC, EMA, RESETS)("MlpPolicy", env, **kw)
    else:
        raise SystemExit(f"unknown arm {arm}")
    m.learn(total_timesteps=steps)
    rets = [float(r) for r in env.get_episode_rewards()]
    return dict(arm=arm, seed=seed, steps=steps, resets=RESETS, ema=EMA, returns=rets)


def read(rows: list) -> dict:
    import numpy as np
    by = {(r["arm"], r["seed"]): r["returns"] for r in rows}
    eps = [x // 200 for x in RESETS]
    out = {"per_seed": {}}
    for s in SEEDS:
        d = {}
        for a in ARMS:
            R = by.get((a, s))
            if R is None:
                continue
            dip = float(np.mean([np.mean(R[e - 10:e]) - np.mean(R[e:e + 10]) for e in eps]))
            d[a] = dict(dip=round(dip, 1), final=round(float(np.mean(R[-20:])), 1))
        out["per_seed"][s] = d
    ps = out["per_seed"]
    try:
        void = any(ps[s]["hard"]["dip"] < 300 for s in SEEDS)
        alive = all(ps[s]["tortoise"]["dip"] <= 0.25 * ps[s]["hard"]["dip"]
                    and ps[s]["tortoise"]["final"] >= ps[s]["hard"]["final"] - 50 for s in SEEDS)
        out["verdict"] = "VOID" if void else ("ALIVE" if alive else "DEAD")
    except KeyError:
        out["verdict"] = "INCOMPLETE"
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.read:
        rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))
                if p.name != "verdict.json"]
        v = read([r for r in rows if r["steps"] == STEPS])
        (OUT / "verdict.json").write_text(json.dumps(v, indent=1))
        print(json.dumps(v, indent=1))
        return 0
    r = run(a.arm, a.seed, a.steps)
    f = OUT / f"{a.arm}_s{a.seed}_{a.steps}.json"
    f.write_text(json.dumps(r))
    print(f, len(r["returns"]), "episodes; last20", sum(r["returns"][-20:]) / 20)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
