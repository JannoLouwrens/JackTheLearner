"""After the water maze's one read: did he fail to go BACK, or to FIND it? (prereg/watermaze.md, "Looked at after the read")

Exploratory: written after the scores were open, so it moves no verdict. Plays each kernel's last carry (190k steps)
for fresh episodes, no training.

  search  he plays alone: does he touch the platform at all, and after how many steps?
  led     a walker who is told the place takes him there once, his senses running; back in the middle he is let go. Is he
          on it again within NEAR steps? Every angle counts once, so a habit of always leaving one way cannot pass for memory
          (counting trips would: a habit piles its trips up on the places it happens to serve).
  emptied led, but his memory is erased at the moment he is let go: must fail if it was memory

    python -m experiments.watermaze_look DIR [seeds ...]     DIR/k<seed>/carry_<arm>_s<seed>/, from `kaggle kernels output`
"""
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.watermaze import EP, Maze, steer, wiped

NEAR = 15          # steps; a walker told the place needs about 8


def search(act, n=100, seed=900_000) -> dict:
    envs, o = fresh(n, seed)
    a, r, first, ret = np.zeros((n, 2), np.float32), np.zeros((n, 1), np.float32), np.full(n, EP), np.zeros(n)
    for t in range(EP):
        a, r, o = step(envs, act(a, r, o, envs))
        ret += r[:, 0]
        first = np.where((r[:, 0] > 0) & (first == EP), t + 1, first)
    found = first < EP
    return {"return": round(float(ret.mean()), 1), "found": round(float(found.mean()), 2),
            "steps_to_find": int(np.median(first))}


def led(act, empty=None, n=200, seed=950_000) -> float:
    """Share of places he is back on within NEAR steps of being let go in the middle."""
    envs, o = fresh(n, seed)
    a, r = np.zeros((n, 2), np.float32), np.zeros((n, 1), np.float32)
    free, back = np.full(n, -1), np.zeros(n, bool)          # step he was let go; back in time
    for t in range(60):
        mine = np.asarray(act(a, r, o, envs), np.float32)   # his memory runs on what he feels, led or not
        a, r, o = step(envs, np.where((free >= 0)[:, None], mine, told(a, r, o, envs)))
        back |= (free >= 0) & (t - free <= NEAR) & (r[:, 0] > 0)
        for i, e in enumerate(envs):
            if free[i] < 0 and r[i, 0] and not np.any(e.p):
                free[i] = t
                if empty:
                    empty(i)
    assert (free >= 0).all() and free.max() + NEAR < 60, "someone was never led there"
    return round(float(back.mean()), 2)


def fresh(n, seed):
    envs = [Maze() for _ in range(n)]
    return envs, np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])


def step(envs, a):
    a = np.asarray(a, np.float32)
    s = [e.step(x) for e, x in zip(envs, a)]
    return a, np.array([[x[1]] for x in s], np.float32), np.stack([x[0] for x in s])


def told(a, r, o, envs):
    return np.stack([steer(e, e.plat) for e in envs])


def brain(d: Path, seed: int):
    """d: a kernel's carry, or one of row 2's kept brains (brain_<arm>_s<seed>_<step>.pt)."""
    import torch
    from experiments.brain_b_mem import BrainBMem
    if d.is_file():
        st = torch.load(d, weights_only=False)
        b = BrainBMem(seed, st["cfg"], od=3, ad=2)
        b.actor.load_state_dict(st["actor"])
    else:
        st = json.loads((d / "carry.json").read_text())
        b = BrainBMem(seed, st["cfg"], od=3, ad=2)
        b.load_state(torch.load(d / "brain.pt", weights_only=False)["brain"])
    f, h = (lambda x: torch.as_tensor(np.asarray(x, np.float32)).unsqueeze(0)), [None]

    def act(a, r, o, envs):
        with torch.no_grad():
            x, _, h[0] = b.actor(f(a), f(r), f(o), h=h[0], deterministic=True)
        return x[0].numpy()

    def empty(i):
        for part in h[0]:
            part[:, i] = 0
    return lambda: (h.__setitem__(0, None), act)[1], empty, st["decisions"]


if __name__ == "__main__":
    root, seeds = Path(sys.argv[1]), [int(x) for x in sys.argv[2:]] or [5101, 5102, 5103, 5104, 5105]
    print(json.dumps({"arm": "told", **search(told), "led": led(told)}))
    for arm in ("mem", "wiped"):
        for s in seeds:
            with wiped() if arm == "wiped" else contextlib.nullcontext():
                new, empty, at = brain(root / f"k{s}" / f"carry_{arm}_s{s}", s)      # new(): the brain at an episode's start
                print(json.dumps({"arm": arm, "seed": s, "at": at, **search(new()), "led": led(new()),
                                  "emptied": led(new(), empty)}), flush=True)
