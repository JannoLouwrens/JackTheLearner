"""FORGE F3, 01-02: what does the new base (B + K1 + turned memories, ruling 303 a) leave to win? Decides nothing, opens no unread cell.

Input: round 5's read alone: its T cells and the seat S on the same twenty seeds (1481-1500, 500,000 decisions).
  1. Both arms by the three numbers of r5_size (sustained-life rate, meals per 1k, starvations per 100k), late half.
  2. How often n seeds an arm show a true gain on the new base (r5_size's redraws and its permutation test).
  3. Where in a 50,000-decision cycle he starves. K1 redraws his nets at every mark; if that did not matter, a late starvation would
     fall anywhere in the cycle. p = the chance that evenly placed deaths put as many in the first tenth after a mark.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.turned_base
"""
from __future__ import annotations

import json
from math import comb

import numpy as np

from experiments.forge import r5_size as Z, r5_turned as R
from experiments.forge.metric import sustained_rate
from experiments.forge.r4_base import rows

CYCLE, TENTHS = 50_000, 10


def load() -> dict:
    """{arm: {seed: cell}}, both arms whole on every seed."""
    got = {}
    for u in R.UNITS:
        got.update(json.loads((R.OUT / f"r5_turned_{u}.json").read_text())["cells"])
    return {"S": R.seat(), "T": {s: got[f"T|{s}"] for s in R.SEEDS}}


def numbers(cells: dict) -> dict:
    """{number: [one value a seed, in seed order]}"""
    v = [(sustained_rate(rows(cells[s]), R.T_DEC), *R.number(cells[s]["lives"])) for s in sorted(cells)]
    return {q: [x[i] for x in v] for i, q in enumerate(Z.NUMBERS)}


def deaths(lives, lo=R.LATE, hi=R.T_DEC) -> list:
    """The decision of each starvation in (lo, hi], booked as stay_alive books it."""
    t, out = 0, []
    for x in lives:
        t += int(x["decisions"])
        if lo < t <= hi and x["cause"] == "energy":
            out.append(t)
    return out


def by_tenth(cells: dict) -> list:
    """Late starvations of all seeds by tenth of the cycle since the last redraw."""
    n = [0] * TENTHS
    for c in cells.values():
        for t in deaths(c["lives"]):
            n[(t - 1) % CYCLE * TENTHS // CYCLE] += 1
    return n


def tail(k: int, n: int, p: float) -> float:
    """P(at least k of n) for a binomial."""
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def main(sims=2000):
    C, rng = load(), np.random.default_rng(0)
    N = {a: numbers(c) for a, c in C.items()}
    for a in "ST":
        for q in Z.NUMBERS:
            x = np.array(N[a][q])
            print(f"{a} {q}: mean {x.mean():.3f}, sd {x.std(ddof=1):.3f} ({x.std(ddof=1) / x.mean():.2f} of the mean), {x.min():.2f}-{x.max():.2f}")
    m, h = (np.array(N["T"][q]) for q in ("meals", "starved"))
    print("\nhow often n seeds an arm show it, on T")
    for n in (5, 10, 20):
        up = " ".join(f"{f}x {Z.seen(m, m, n, sims, rng, f):.2f}" for f in (1.0, 1.05, 1.1, 1.2))
        dn = " ".join(f"{f}x {Z.seen(h, h * f, n, sims, rng):.2f}" for f in (1.0, 0.67, 0.5, 0.33))
        print(f"  n {n}: meals {up} | starvations {dn}")
    print("\nlate starvations by tenth of the 50,000-decision cycle since his nets were redrawn")
    for a in "ST":
        d = by_tenth(C[a])
        print(f"  {a}: {d}  first tenth {d[0]} of {sum(d)}, even {sum(d) / TENTHS:.1f}, p {tail(d[0], sum(d), 1 / TENTHS):.2g}")


if __name__ == "__main__":
    main()
