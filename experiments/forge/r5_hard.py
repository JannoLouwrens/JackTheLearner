"""Forge round 5, arm H: some lives begin in his own stored hungry moments (page: docs/research/prereg/r5_hard_starts.md, DRAFT). Rule, dose and odds only: nothing flies.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r5_hard dose|odds
"""
from __future__ import annotations

import sys

import numpy as np

from experiments.stay_alive import P_MAX, RATIO, flip_p

T_DEC, LATE = 500_000, 250_000
SEEDS = tuple(range(1501, 1521))


def number(lives, lo=LATE, hi=T_DEC) -> tuple:
    """(meals per 1k, starvations per 100k) of the ordinary lives alone: a practice life moves the clock and leaves both counts, its decisions too."""
    t, lived, ate, starved = 0, 0, 0., 0
    for x in lives:
        n = int(x["decisions"])
        if not x.get("practice"):
            inside = max(0, min(t + n, hi) - max(t, lo))
            lived += inside
            ate += (x["floor_meals"] + x["apples"]) * inside / max(n, 1)
            starved += lo < t + n <= hi and x["cause"] == "energy"
        t += n
    if t < hi or not lived:
        raise ValueError("not a whole run")
    return 1000 * ate / lived, 1e5 * starved / lived


def judge(h, f, s) -> dict:
    """h, f, s: {seed: (meals, starvations)}, hard starts / the twin begun in fed moments / the seat."""
    if not set(h) == set(f) == set(s) == set(SEEDS):
        raise ValueError("seeds missing")
    col = lambda d, i: np.array([d[k][i] for k in SEEDS], float)

    def longer(a, b):
        A, B = col(a, 1), col(b, 1)
        return bool(flip_p(B - A) <= P_MAX and A.sum() <= RATIO * B.sum() and col(a, 0).sum() >= col(b, 0).sum())
    hs, fs = longer(h, s), longer(f, s)
    hf = bool(flip_p(col(f, 1) - col(h, 1)) <= P_MAX)
    worse = flip_p(col(h, 1) - col(s, 1)) <= P_MAX
    says = ("HARD STARTS KEEP HIM ALIVE" if hs and hf else "PRACTICE KEEPS HIM ALIVE, WHICH KIND NOT SHOWN" if hs
            else "HARD STARTS COST LIVES" if worse else "NOT SHOWN")
    mean = lambda d: [round(float(col(d, i).mean()), 3) for i in (0, 1)]
    return dict(says=says, twin_keeps_him_alive_too=fs, H=mean(h), F=mean(f), S=mean(s))


def pool() -> np.ndarray:
    """The seat's twenty late halves already read (seeds 1461-1480), meals and starvations of a seed kept together."""
    from experiments.forge.r5_size import load
    S = load()
    return np.array([S["r3", "BK1"][q] + S["r4", "BK1"][q] for q in ("meals", "starved")]).T


def dose(births=86, dry=665, eat=.5, to_meal=36):
    """births: a seat run's lives in 500k, read off its twenty files; dry, to_meal: decisions from dry to the end / from a birth at .4 to the meal (PRIORS 17)."""
    for share in (.1, .2, .3, .5):
        n = births * share
        d = n * (eat * to_meal + (1 - eat) * dry)
        print(f"{share:.0%} of starts: {n:.0f} practice lives, {n * eat:.0f} hungry meals, {d:.0f} hungry decisions = {d / T_DEC:.1%} of what he lives")


def odds(sims=400):
    P, g = pool(), np.random.default_rng(0)
    print("seat, late half: meals %.2f per 1k, starvations %.1f per 100k" % tuple(P.mean(0)))
    arm = lambda m, h: dict(zip(SEEDS, P[g.integers(0, len(P), len(SEEDS))] * (m, h)))
    for hm, hh, fm, fh in ((1, 1, 1, 1), (1, .9, 1, 1), (1.05, .8, 1, 1), (1.1, .67, 1, 1), (1.2, .5, 1, 1), (1.2, .5, 1.1, .75), (1.2, .5, 1.2, .5), (1, .5, 1, 1)):
        hit = {}
        for _ in range(sims):
            v = judge(arm(hm, hh), arm(fm, fh), arm(1, 1))["says"]
            hit[v] = hit.get(v, 0) + 1
        print(f"H {hm} x meals {hh} x starved, F {fm} x / {fh} x:", {k: round(v / sims, 3) for k, v in sorted(hit.items())}, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["dose"], ["odds"]):
        sys.exit(__doc__)
    globals()[sys.argv[1]]()
