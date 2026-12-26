"""FORGE F3, 12-26: the seat scored 0.449 on r3's ten seeds (cut at 500k) and 0.639 on r4's ten. Decides nothing.

A look at records already read; only r4's rerun may name P6 (ruling 264). It prints, for the arms both
rounds flew: each round's mean, the permutation p that the two rounds differ, the 20-seed mean and sd;
then how often the frozen rerun (20 fresh seeds an arm, one-sided p <= 0.05) would name P6, with noise
drawn from the arms' own 20 scores. The gap on r3's seeds flatters P6: those runs chose it (at 1M).
A run cut at 500k is the 500k run only if both pins are one program: shown on the box 12-26, seed 1465,
4,000 decisions through learning start and one reset, every action and reward byte-equal between
6022e2ac and 88f76e55, while P6's cell differed.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r4_twenty
"""
from __future__ import annotations

import glob
import json

import numpy as np

from experiments.forge.metric import sustained_rate
from experiments.forge.r4_base import rows
from experiments.forge.r4_power import ALPHA, draw, perm_p

T, FRESH = 500_000, 20
FILES = "/data/jack-logs/forge/{r}/chains/{r}_s*.json"
ARMS = {"BK1": "B+K1", "P6": "P6", "C5": "C5", "BK1-lr0": "B+K1-lr0"}


def scores(files=FILES) -> dict:
    """{(round, arm): {seed: late sustained rate at 500k}} for the arms both rounds flew."""
    out: dict = {}
    for r in ("r3", "r4"):
        for f in sorted(glob.glob(files.format(r=r))):
            for name, c in json.load(open(f))["cells"].items():
                arm, seed = name.split("-", 1)[1].rsplit("_s", 1)
                if arm not in ARMS:
                    continue
                if c.get("rc") != 0 or c["decisions"] < T:
                    raise SystemExit(f"{name}: not a whole run of {T}")
                out.setdefault((r, ARMS[arm]), {})[int(seed)] = sustained_rate(rows(c), T)
    return out


def two_sided(a, b, rng, n=20_000) -> float:
    x = np.concatenate([a, b])
    obs = abs(np.mean(a) - np.mean(b))
    order = rng.random((n, len(x))).argsort(axis=1)
    y = x[order]
    return (1 + int((abs(y[:, :len(a)].mean(1) - y[:, len(a):].mean(1)) >= obs - 1e-12).sum())) / (1 + n)


def rerun_names(seat, arm, gap: float, sims: int, rng) -> float:
    """How often the rerun names the arm when its true mean is the seat's + gap."""
    arm = np.asarray(arm) - np.mean(arm) + np.mean(seat)       # the arm's spread, the seat's mean
    return float(np.mean([perm_p(draw(rng, arm, FRESH, gap), draw(rng, seat, FRESH), rng) <= ALPHA
                          for _ in range(sims)]))


def main():
    S, rng = scores(), np.random.default_rng(0)
    v = lambda r, a: np.array([S[r, a][s] for s in sorted(S[r, a])])  # noqa: E731
    print("arm | r3 seeds | r4 seeds | p the rounds differ | all 20: mean (sd)")
    both = {}
    for a in ARMS.values():
        x, y = v("r3", a), v("r4", a)
        both[a] = np.concatenate([x, y])
        print(f"{a} | {x.mean():.3f} | {y.mean():.3f} | {two_sided(x, y, rng):.4f} | "
              f"{both[a].mean():.3f} ({both[a].std(ddof=1):.3f})")
    seat, p6 = both["B+K1"], both["P6"]
    print(f"P6 - seat: r3 {v('r3', 'P6').mean() - v('r3', 'B+K1').mean():+.3f}, "
          f"r4 {v('r4', 'P6').mean() - v('r4', 'B+K1').mean():+.3f}, all 20 {p6.mean() - seat.mean():+.3f}")
    print("the rerun names P6 if its true gain is: "
          + ", ".join(f"{g:.3f} -> {rerun_names(seat, p6, g, 2000, rng):.2f}" for g in (0, 0.025, 0.06, 0.10, 0.15)))


if __name__ == "__main__":
    main()
