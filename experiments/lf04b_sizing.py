"""J66 Do (3): sizes the successor to LF.04 from 1M lives already on file. Read-only; no verdict.

Records: forge r3 rung L (B+K1 and its lr-0 twin, seeds 1461-1470) + K1B seed 3301. The twin on
file is ruling 253's kind B (lr 0, the learner's resets). No kind-A twin (lr 0, never reset) has
lived 1M: its stand-in is the same twin's lives before the first reset (50k), when A IS B.

    python -m experiments.lf04b_sizing
"""
from __future__ import annotations

import glob
import json

import numpy as np

FILES = ("/data/jack-logs/forge/r3/chains/r3_s*.json", "/data/jack-logs/k1b/chains/k1b_s[14].json")
LEARNER, TWIN = ("R3-BK1", "K1B-W"), ("R3-BK1-lr0", "K1B-W-lr0")
FIRST_RESET = 50_000


def margin(sd: float, floor: float = 20.0, k: int = 5) -> float:
    return max(floor, 2.0 * sd * (2.0 / k) ** 0.5)          # LF.04's rule


def thirds(rows, T, cap_weight=1.0):
    """First / last third of the lives ended by decision T; a capped life counts cap_weight x."""
    end = np.cumsum([r["decisions"] for r in rows])
    s = np.array([r["seconds"] * (cap_weight if r["cause"] == "capped" else 1) for r in rows])[end <= T]
    n = len(s) // 3
    return s[:n].mean(), s[-n:].mean()


def load():
    L, B = {}, {}
    for pat in FILES:
        for f in sorted(glob.glob(pat)):
            for c in json.load(open(f))["cells"].values():
                d = L if c["pilot_arm"] in LEARNER else B if c["pilot_arm"] in TWIN else None
                if d is not None:
                    d[c["seed"]] = [r for r in c["lives"] if r["cause"] != "unfinished"]
    return L, B


def main():
    L, B = load()
    seeds = sorted(set(L) & set(B))
    sec = lambda v: np.array([r["seconds"] for r in v])
    first = {s: sec(B[s])[np.cumsum([r["decisions"] for r in B[s]]) <= FIRST_RESET] for s in seeds}
    sd_a = np.concatenate(list(first.values())).std(ddof=1)
    sd_b = np.concatenate([sec(B[s]) for s in seeds]).std(ddof=1)
    M = margin(max(sd_a, sd_b))
    capped = [sum(r["cause"] == "capped" for r in B[s]) for s in seeds]
    print(f"{len(seeds)} seeds; sd A-stand-in {sd_a:.1f}, B {sd_b:.1f} -> margin {M:.1f} s")
    print(f"twin lives at the 9,000-decision cap: {sum(capped)} of {sum(len(B[s]) for s in seeds)}, "
          f"on {sum(c > 0 for c in capped)} of {len(seeds)} seeds")
    for n in (15, 45):
        g = [(np.mean(sec(L[s])[:n][-5:]) - first[s].mean(), np.mean(sec(L[s])[:n][-5:]) -
              np.mean(sec(B[s])[:n][-5:]), np.mean(sec(L[s])[:n][-5:]) - np.mean(sec(L[s])[:5])) for s in seeds]
        d = [sum(r["decisions"] for r in v[s][:n]) for v in (L, B) for s in seeds]
        print(f"N={n} lives, first 5 / last 5 (LF.04's form): {sum(min(x) >= M for x in g)}/{len(seeds)} seeds "
              f"clear it; decisions learner {np.median(d[:len(seeds)]):.0f}, twin {np.median(d[len(seeds):]):.0f}")
    print("T | learner - A-stand-in, - B, - own first third: min (median) | seeds clearing | twin B fires")
    for T in (200_000, 300_000, 500_000, 700_000, 1_000_000):
        g, t = [], []
        for s in seeds:
            e, l = thirds(L[s], T)
            be, bl = thirds(B[s], T, 2.0)                     # capped twin life counts double
            g.append((l - first[s].mean(), l - bl, l - e))
            t.append((bl - first[s].mean() >= M) and (bl - be >= M))
        g = np.array(g)
        print(T, "|", "  ".join(f"{a:.0f} ({b:.0f})" for a, b in zip(g.min(0), np.median(g, 0))),
              "|", f"{(g >= M).all(1).sum()}/{len(seeds)}", "|", f"{sum(t)}/{len(seeds)}")


if __name__ == "__main__":
    main()
