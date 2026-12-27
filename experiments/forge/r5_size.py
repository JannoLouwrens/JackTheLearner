"""FORGE F3, 12-27: how many seeds must round 5 fly, and on which number? Decides nothing, opens no unread cell.

Input: the seat's (B+K1) twenty runs at 500k that are already read (r3 cut at 500k, r4), scored three ways over
the late half: the lab's sustained-life rate, all meals per 1k decisions, starvations per 100k decisions
(ruling 273). Part 1: how often a one-sided permutation test (p <= 0.05, n fresh seeds an arm) sees an arm that
truly eats 1.x times as much, or truly starves 0.x times as often. Part 2: the one real gap on file (K1-R below
the seat, r4's ten seeds) redrawn at smaller n: which number shows the SAME gap with the fewest seeds.
Assumed: an arm's spread between seeds is the seat's; the gain is the same factor on every seed.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r5_size
"""
from __future__ import annotations

import glob
import json

import numpy as np

from experiments.forge.metric import sustained_rate
from experiments.forge.r4_base import rows
from experiments.forge.r4_power import ALPHA, perm_p
from experiments.stay_alive import meals, starved

T, LATE = 500_000, 250_000
FILES = "/data/jack-logs/forge/{r}/chains/{r}_s*.json"     # never rerun/: those cells are unread
NUMBERS = ("sustained", "meals", "starved")


def load(files=FILES) -> dict:
    """{(round, arm): {number: [one value a seed, in seed order]}}"""
    got: dict = {}
    for r in ("r3", "r4"):
        for f in sorted(glob.glob(files.format(r=r))):
            for name, c in json.load(open(f))["cells"].items():
                arm, seed = name.split("-", 1)[1].rsplit("_s", 1)
                if arm not in ("BK1", "K1R"):
                    continue
                if c.get("rc") != 0 or c["decisions"] < T:
                    raise SystemExit(f"{name}: not a whole run of {T}")
                got.setdefault((r, arm), {})[int(seed)] = (
                    sustained_rate(rows(c), T), meals(c["lives"], LATE, T), starved(c["lives"], LATE, T))
    return {k: {q: [v[s][i] for s in sorted(v)] for i, q in enumerate(NUMBERS)} for k, v in got.items()}


def redraw(rng, pool, n, factor=1.0):
    """n seeds from the pool with its sample spread, every value times factor, never below 0."""
    pool = np.asarray(pool, float)
    dev = (rng.choice(pool, n) - pool.mean()) * np.sqrt(len(pool) / (len(pool) - 1))
    return np.clip(pool.mean() + dev, 0, None) * factor


def seen(better, worse, n, sims, rng, factor=1.0) -> float:
    """Share of redrawn races in which `better`'s mean is shown above `worse`'s."""
    return float(np.mean([perm_p(redraw(rng, better, n, factor), redraw(rng, worse, n), rng, 400) <= ALPHA
                          for _ in range(sims)]))


def main(sims=2000):
    S, rng = load(), np.random.default_rng(0)
    seat = {q: S["r3", "BK1"][q] + S["r4", "BK1"][q] for q in NUMBERS}
    for q in NUMBERS:
        x = np.array(seat[q])
        print(f"seat, {q}: mean {x.mean():.3f}, sd {x.std(ddof=1):.3f} ({x.std(ddof=1) / x.mean():.2f} of the mean), {len(x)} seeds")
    print("\n1. how often n seeds an arm show it")
    for n in (10, 20, 30, 40):
        up = " ".join(f"{f}x {seen(seat['meals'], seat['meals'], n, sims, rng, f):.2f}" for f in (1.0, 1.1, 1.2, 1.3))
        # fewer starvations is better: the seat's count must be shown above the arm's
        dn = " ".join(f"{f}x {seen(np.array(seat['starved']), np.array(seat['starved']) * f, n, sims, rng):.2f}" for f in (1.0, 0.8, 0.67, 0.5))
        print(f"  n {n}: meals {up} | starvations {dn}")
    print("\n2. K1-R below the seat (r4, ten seeds, real): how often n seeds an arm show it")
    a, b = S["r4", "BK1"], S["r4", "K1R"]
    for n in (4, 6, 8, 10):
        print(f"  n {n}: sustained {seen(a['sustained'], b['sustained'], n, sims, rng):.2f}, meals {seen(a['meals'], b['meals'], n, sims, rng):.2f}, "
              f"starvations {seen(b['starved'], a['starved'], n, sims, rng):.2f}")


if __name__ == "__main__":
    main()
