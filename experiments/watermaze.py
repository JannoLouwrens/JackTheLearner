"""The water maze: can the memory learner the race would seat learn to go BACK to a place? (ORDERS J63)

PLAN step 3 (reproduce) for B-mem, before a venue where memory pays is given to it. Published: Yang &
Nguyen 2021 (arXiv 2110.12628), five seeds; their environment `water-maze-simple-pomdp-v0`, code
github.com/zhihanyang2022/off-policy-continuous-control @ 30ea97dc (GPL-3; READ for the rules of the maze,
the class below is written here, no line is theirs). prereg/watermaze.md holds the rule.

  room      a disc of radius 1; a hidden platform of radius 0.3, centre 0.7 from the middle, at a random angle
            each episode; he starts in the middle
  senses    x, y, on-the-platform (0/1). Never where the platform is
  act       a push of up to 0.03 on each axis, speed capped at 0.1 an axis; a step out of the room is undone
  reward    1 for each step on the platform; after every fifth such step he is put back in the middle
  length    200 steps; the platform stays put, so going back is what memory is paid for

  mem     B-mem as the race would seat it (s2_mem.mem_cfg: GRU, 0.25 updates a step, windows 128/32) and
          s2_mem's own loop; discount 0.99, the authors' (B-mem's default is 0.9)
  wiped   the same, its memory erased before every step, acting and training: must fail
  plain   sbx SAC (brain B's learner) at the authors' SAC settings
  mem-g90 B-mem at its default discount 0.9: what would have flown
  mem-ep, wiped-ep   the second row (prereg/watermaze2.md): the same nets on the authors' replay, whole 200-step
          episodes, batch 10, one update a step; the brain is kept every KEEP steps so that a fall can be explained

    python -m experiments.watermaze hand | time ARM | cell ARM SEED STEPS OUTDIR [CUT]
"""
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

EP, EVERY, EVAL_EPS = 200, 1000, 10          # theirs: 200-step episodes, 10 deterministic episodes each 1k steps
WARMUP = {"mem": 10_000, "wiped": 10_000, "mem-g90": 10_000, "plain": 1000,
          "mem-ep": 10_000, "wiped-ep": 10_000}     # theirs: update_after
ARMS, KEEP = tuple(WARMUP), 10_000


class Maze(gym.Env):
    PUSH, VMAX, R_ROOM, R_PLAT, D_PLAT, STAY = 0.03, 0.1, 1.0, 0.3, 0.7, 5

    def __init__(self):
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def _obs(self, on):
        return np.array([self.p[0], self.p[1], on], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        th = 2 * math.pi * self.np_random.random() if not options else options["theta"]
        self.plat = self.D_PLAT * np.array([math.cos(th), math.sin(th)])
        self.p, self.v, self.stay, self.t = np.zeros(2), np.zeros(2), 0, 0
        return self._obs(0.0), {}

    def step(self, a):
        self.v = np.clip(self.v + self.PUSH * np.clip(np.asarray(a, float), -1, 1), -self.VMAX, self.VMAX)
        q = self.p + self.v
        if np.linalg.norm(q) < self.R_ROOM:
            self.p = q
        else:
            self.v = np.zeros(2)
        on = float(np.linalg.norm(self.p - self.plat) < self.R_PLAT)
        if on:
            self.stay += 1                       # counted over the visit AND across a slip off it, as theirs
            if self.stay == self.STAY:
                self.p, self.v, self.stay = np.zeros(2), np.zeros(2), 0
        self.t += 1
        return self._obs(on), on, False, self.t >= EP, {}


# ---- hand walkers: known answers for the maze itself ------------------------------------------------------
def steer(env, target):
    want = np.clip(np.asarray(target) - env.p, -env.VMAX, env.VMAX)
    return np.clip((want - env.v) / env.PUSH, -1, 1)


def hand(kind: str, seed: int, episodes: int = 100) -> float:
    """told: walks to the platform. ring: walks the circle the platforms lie on, each time from the start.
    recall: ring until his first touch, then back to the place he touched it."""
    env, tot = Maze(), 0.0
    env.reset(seed=seed)
    for _ in range(episodes):
        o, _ = env.reset()
        found, th, home = None, None, True
        done = False
        while not done:
            if home:
                th, home = None, False
            if kind == "told":
                target = env.plat
            elif kind == "recall" and found is not None:
                target = found
            else:
                r = np.linalg.norm(env.p)
                th = 0.0 if r < 0.4 else math.atan2(env.p[1], env.p[0]) + 0.35
                target = env.D_PLAT * np.array([math.cos(th), math.sin(th)])
                if o[2]:
                    target = env.p               # he feels the platform: stay
            before = env.p.copy()
            o, r, _, done, _ = env.step(steer(env, target))
            tot += r
            if r and found is None:
                found = before + env.v if np.any(env.p) else before
            home = r > 0 and not np.any(env.p)
    return tot / episodes


# ---- learners ---------------------------------------------------------------------------------------------
@contextlib.contextmanager
def wiped():
    """B-mem with its memory erased before every step: each step is a sequence of its own, from zeros."""
    import torch
    from experiments.brain_b_mem import Encoder
    keep = Encoder.forward

    def forward(self, pa, r, o, h=None):
        T, B = o.shape[:2]
        one = lambda x: x.reshape(1, T * B, -1)
        y, _ = keep(self, one(pa), one(r), one(o), None)
        y = y.reshape(T, B, -1)
        return y, tuple(torch.zeros(1, B, y.shape[-1]) for _ in range(2 if self.core == "lstm" else 1))

    Encoder.forward = forward
    try:
        yield
    finally:
        Encoder.forward = keep


def eval_mem(brain, seed: int, episodes: int = EVAL_EPS) -> float:
    """Deterministic episodes side by side; draws nothing from the brain's streams."""
    import torch
    envs = [Maze() for _ in range(episodes)]
    o = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)])
    pa, r, h, tot = np.zeros((episodes, 2), np.float32), np.zeros((episodes, 1), np.float32), None, 0.0
    f = lambda x: torch.as_tensor(np.asarray(x, np.float32)).unsqueeze(0)
    for _ in range(EP):
        with torch.no_grad():
            a, _, h = brain.actor(f(pa), f(r), f(o), h=h, deterministic=True)
        pa = a[0].numpy()
        s = [e.step(x) for e, x in zip(envs, pa)]
        o, r = np.stack([x[0] for x in s]), np.array([[x[1]] for x in s], np.float32)
        tot += float(r.sum())
    return tot / episodes


def cfg(arm: str) -> dict:
    from experiments.s2_mem import mem_cfg
    if arm.endswith("-ep"):
        return dict(mem_cfg(gamma=0.99, ratio=1.0, batch=10), chunk=None)
    return mem_cfg() if arm == "mem-g90" else mem_cfg(gamma=0.99)


def keep_brain(b, f: Path, c: dict, n: int):
    """The nets as they stand (no replay, no optimiser); draws nothing."""
    import torch
    torch.save({"cfg": c, "decisions": n, "log_alpha": b.log_alpha.detach().clone(),
                **{k: getattr(b, k).state_dict() for k in ("actor", "critic", "critic_t")}}, f)


def cell(arm: str, seed: int, steps: int, outdir, carry=True, warmup=None, cut=50_000) -> dict:
    """One learner; the curve is on disk after every point, and a killed run goes on from its last carry."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    f, t0, warm = out / f"wm_{arm}_s{seed}.json", time.process_time(), WARMUP[arm] if warmup is None else warmup
    rec = {"arm": arm, "seed": seed, "steps": steps, "warmup": warm, "complete": False, "evals": []}

    def note(n, ret):
        rec["evals"].append([n, round(ret, 2)])
        rec["cpu_s"] = round(rec.get("cpu_before", 0) + time.process_time() - t0, 1)
        f.with_suffix(".tmp").write_text(json.dumps(rec))
        os.replace(f.with_suffix(".tmp"), f)

    if arm == "plain":
        rec["final_updates"] = _plain(seed, steps, warm, note)
    else:
        from experiments import s2_mem as sm
        rec["cfg"] = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg(arm).items()}
        kept = out / f"carry_{arm}_s{seed}"
        if (kept / "carry.json").is_file() and f.exists():
            at, old = json.loads((kept / "carry.json").read_text())["decisions"], json.loads(f.read_text())
            rec["evals"], rec["cpu_before"] = [e for e in old["evals"] if e[0] <= at], old.get("cpu_s", 0)

        def look(b, n):
            if n % EVERY == 0:
                note(n, eval_mem(b, seed * 100_000 + n // EVERY))
            if arm.endswith("-ep") and n % KEEP == 0:
                keep_brain(b, out / f"brain_{arm}_s{seed}_{n}.pt", rec["cfg"], n)
        cuts = [n for n in range(cut, steps, cut)] if carry else []
        with wiped() if arm.startswith("wiped") else contextlib.nullcontext():
            for stop in cuts + [None]:
                r = sm.run_mem_cell(seed, steps, carry=str(kept) if carry else None, stop_at=stop, warmup=warm,
                                    c=cfg(arm), make_env=lambda s: Maze(), on_decision=look)
        rec["final_updates"] = r["updates"]
    rec["complete"] = True
    f.write_text(json.dumps(rec))
    return rec


def _plain(seed, steps, warm, note):
    from sbx import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    class Look(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % EVERY == 0:
                envs, tot = [Maze() for _ in range(EVAL_EPS)], 0.0
                s0 = (seed * 100_000 + self.num_timesteps // EVERY) * 1000
                o = np.stack([e.reset(seed=s0 + i)[0] for i, e in enumerate(envs)])
                for _ in range(EP):
                    a, _ = self.model.predict(o, deterministic=True)
                    s = [e.step(x) for e, x in zip(envs, a)]
                    o, tot = np.stack([x[0] for x in s]), tot + sum(x[1] for x in s)
                note(self.num_timesteps, tot / EVAL_EPS)
            return True

    m = SAC("MlpPolicy", Maze(), learning_rate=3e-4, buffer_size=1_000_000 if steps > 1_000_000 else steps,
            learning_starts=warm, batch_size=100, tau=0.005, gamma=0.99, train_freq=1, gradient_steps=1,
            ent_coef="auto", policy_kwargs=dict(net_arch=[256, 256]), seed=seed, verbose=0)
    m.learn(steps, callback=Look())
    return int(m._n_updates)


def timing(arm: str, n: int = 1500) -> dict:
    """CPU cost a step once it is learning. Not a reading: the return is not printed."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        got = {k: cell(arm, 1, k, d, carry=False, warmup=400)["cpu_s"] for k in (1000, 1000 + n // 1000 * 1000 + 1000)}
    (a, ca), (b, cb) = got.items()
    return {"arm": arm, "cpu_ms_per_step": round(1000 * (cb - ca) / (b - a), 2),
            "est_cpu_h_200k": round((cb - ca) / (b - a) * 2e5 / 3600, 2)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "hand":
        print(json.dumps({k: [round(hand(k, s), 1) for s in range(5)] for k in ("told", "recall", "ring")}))
    else:
        if a[1] != "plain":
            import torch
            torch.set_num_threads(1)
        if a[0] == "time":
            print(json.dumps(timing(a[1])))
        elif a[0] == "cell":
            r = cell(a[1], int(a[2]), int(a[3]), a[4], cut=int(a[5]) if len(a) > 5 else 50_000)
            print(json.dumps({k: r[k] for k in ("arm", "seed", "complete", "cpu_s")}))
