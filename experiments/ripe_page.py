"""Rule and odds of docs/research/prereg/ripe_look.md (DRAFT; ruling 296). Nothing flies from here.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.ripe_page odds
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

from experiments.stay_alive import RATIO, flip_p, meals, starved

T, LATE = 300_000, 150_000
SEEDS = tuple(range(1721, 1741))         # fixed beside the odds table; the odds may be asked at other sizes
P_EACH = .025                            # two numbers, half of .05 each (as r5_turned.md)


def over(a, b, p=flip_p) -> dict:
    """a, b: (seeds, 2) arrays of (meals per 1k, starvations per 100k), paired. Is a better than b, on which number (ruling 273)?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    A, B = a.sum(0), b.sum(0)
    return dict(eats=bool(p(a[:, 0] - b[:, 0]) <= P_EACH and A[1] <= B[1]),
                lives=bool(p(b[:, 1] - a[:, 1]) <= P_EACH and A[1] <= RATIO * B[1] and A[0] >= B[0]),
                meals=round(float(A[0] / B[0]), 3), starved=round(float(A[1] / B[1]), 3) if B[1] else None)


def judge(sign, today, twin, n=len(SEEDS), p=flip_p) -> dict:
    """A yes needs the true sign over BOTH others on the SAME number."""
    if not len(sign) == len(today) == len(twin) == n:
        raise ValueError("seeds missing")
    t, f, back, x = over(sign, today, p), over(sign, twin, p), over(today, sign, p), over(twin, today, p)
    won = [w for k, w in (("eats", "EATS MORE"), ("lives", "LIVES LONGER")) if t[k] and f[k]]
    says = (" AND ".join(won) if won else "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN" if t["eats"] or t["lives"]
            else "THE SIGN COSTS HIM" if back["eats"] or back["lives"] else "NOT SHOWN")
    return dict(says=says, over_today=t, over_twin=f, twin_over_today=x)


def pool() -> np.ndarray:
    """The seat's (B+K1) twenty runs already read (forge r3, r4; seeds 1461-1480), scored over 150-300k; a seed's two numbers stay together."""
    out = {}
    for r in ("r3", "r4"):
        for f in sorted(glob.glob(f"/data/jack-logs/forge/{r}/chains/{r}_s*.json")):
            for name, c in json.load(open(f))["cells"].items():
                arm, seed = name.split("-", 1)[1].rsplit("_s", 1)
                if arm == "BK1":
                    if c.get("rc") != 0 or c["decisions"] < T:
                        raise SystemExit(f"{name}: not whole")
                    out[int(seed)] = (meals(c["lives"], LATE, T), starved(c["lives"], LATE, T))
    if len(out) != 20:
        raise SystemExit(f"{len(out)} runs, 20 expected")
    return np.array([out[s] for s in sorted(out)])


TRUTHS = (   # the true sign's factor on (meals, starvations), then the twin's; today is 1, 1
    ((1, 1), (1, 1)), ((1.1, .9), (1, 1)), ((1.2, .8), (1, 1)), ((1.3, .67), (1, 1)), ((1.4, .67), (1, 1)), ((1.5, .5), (1, 1)),
    ((1.3, .67), (.9, 1.1)), ((1.3, .67), (1.1, .9)), ((1.3, .67), (1.3, .67)))


def odds(sims=600, sizes=(10, 16, 20)):
    P, g = pool(), np.random.default_rng(0)
    print("seat at 150-300k: meals %.2f per 1k (sd %.2f), starvations %.1f per 100k (sd %.1f)" % (P[:, 0].mean(), P[:, 0].std(ddof=1), P[:, 1].mean(), P[:, 1].std(ddof=1)))
    for n in sizes:
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda k: P[g.integers(0, len(P), n)] * k
        for s, x in TRUTHS:
            hit = {}
            for _ in range(sims):
                v = judge(draw(s), draw((1, 1)), draw(x), n, quick)["says"]
                v = "yes" if v.startswith(("EATS", "LIVES")) else v
                hit[v] = hit.get(v, 0) + 1
            print(f"{n} seeds | sign {s[0]} x meals {s[1]} x starved, twin {x[0]} / {x[1]}:", {k: round(v / sims, 2) for k, v in sorted(hit.items())}, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["odds"]:
        sys.exit(__doc__)
    odds()
