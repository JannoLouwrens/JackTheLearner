"""J64 (1): on which base has B+K1 room above it? Reads records on file; no run, no verdict.

A 1M run of B+K1 cut at T is the run of length T: K1's marks are absolute, the replay never evicts
and nothing in the learner reads T. So every 1M record holds its own shorter rungs. Only the seat
holder and its floor twin are printed: a base picked after looking at entrants would be picked for one.

    python -m experiments.forge.r4_base
"""
from __future__ import annotations

import glob
import json
import statistics as st

from experiments.forge.metric import sustained_rate

LOGS = "/data/jack-logs"
BASES = {                      # name: (records, seat holder, its floor twin)
    "bins16, d 0.75 (r3 M)": ("forge/r3/chains/r3_s*.json", ("R3-BK1",), ("R3-BK1-lr0",)),
    "bins16, d 0.75 (r2 S)": ("forge/r2/chains/r2_s*.json", ("R2-BK1",), ("R2-BK1-lr0",)),
    "bins16 + dark eye (stage 2)": ("stage2/chains/s2_s*.json", ("S2-B",), ("S2-F-blind",)),
    "eye H, d 0.75 (e2c)": ("e2c/**/*.json", ("E2CM-H",), ("E2CM-Z",)),
}
LENGTHS = (150_000, 300_000, 400_000, 500_000, 600_000, 700_000, 800_000, 1_000_000)


def rows(c):
    return [(r["decisions"], r["cause"] == "capped", r["intake"], r["basal_drain"])
            for r in c["lives"] if r["cause"] != "unfinished"]


def load(pattern, arms):
    out = {}
    for f in sorted(glob.glob(f"{LOGS}/{pattern}", recursive=True)):
        if "/segments/" in f:
            continue
        d = json.load(open(f))
        for c in (d.get("cells") or {}).values() if isinstance(d, dict) else ():
            if isinstance(c, dict) and c.get("pilot_arm") in arms and c.get("lives"):
                if c["decisions"] >= out.get(c["seed"], {"decisions": 0})["decisions"]:
                    out[c["seed"]] = c
    return out


def main():
    print("base | T | seeds | B+K1 mean (sd, min-max) | floor twin mean (max, seeds)")
    for name, (pat, seat, twin) in BASES.items():
        S, F = load(pat, seat), load(pat, twin)
        for T in LENGTHS:
            s = [sustained_rate(rows(c), T) for c in S.values() if c["decisions"] >= T]
            f = [sustained_rate(rows(c), T) for c in F.values() if c["decisions"] >= T]
            if len(s) > 1:
                print(f"{name} | {T} | {len(s)} | {st.mean(s):.3f} ({st.stdev(s):.3f}, {min(s):.2f}-{max(s):.2f}) | "
                      + (f"{st.mean(f):.3f} ({max(f):.2f}, {len(f)})" if f else "none"))


if __name__ == "__main__":
    main()
