"""J64, prereg/r4w_forget_or_mix.md: his whole life kept, half of every batch recent (W50). Forgetting or the mix? Reads once, names no arm.

Number, split and test are r4_mix_or_loss's: meals per 1k decisions lived in a window, ten paired seeds, exact two-sided sign-flip.
Until decision 200,000 W50 is K1-R draw for draw, so that window is the check; the claim is read in 200-500k.
  0 NOT READ        W50 and K1-R differ in 0-200k (p <= 0.05): another program or machine, not another memory.
  1 FORGETTING      W50 above K1-R and not below the seat: what he forgot cost him.
  2 MIX             W50 below the seat and not above K1-R: drawing recent life more often cost him.
  3 BOTH            above K1-R and below the seat.
  4 NOT TOLD APART  neither.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r4w_read [odds]
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

from experiments.forge.r4_mix_or_loss import FILES, compare, rate

W50_FILES = "/data/jack-logs/forge/r4/w50/chains/r4w_s*.json"
SEAT, KEPT, W50 = "R4-BK1", "R4-K1R", "R4-W50"
SEEDS, T = tuple(range(1471, 1481)), 500_000
WINDOWS = {"P": (0, 200_000), "C": (200_000, T)}


def cells(files: str, arms) -> dict:
    """{arm: {seed: record}}; a cell that died, was cut or is missing refuses the read."""
    out = {a: {} for a in arms}
    for f in sorted(glob.glob(files)):
        for name, c in json.load(open(f))["cells"].items():
            arm, seed = name.rsplit("_s", 1)
            if arm not in out:
                continue
            if c.get("rc") != 0 or c.get("error") or c.get("cut") or c.get("decisions") != T or int(seed) in out[arm]:
                raise SystemExit(f"NOT READ: {name} is not one whole cell")
            out[arm][int(seed)] = c
    for a, d in out.items():
        if sorted(d) != list(SEEDS):
            raise SystemExit(f"NOT READ: {a} has seeds {sorted(d)}")
    return out


def same_lives(a: list, b: list, until: int = 200_000) -> bool:
    """Every life that ended before `until` has the same length and meals in both."""
    def head(lives):
        t, out = 0, []
        for r in lives:
            t += r["decisions"]
            if t > until:
                break
            out.append((r["decisions"], r["floor_meals"], r["apples"]))
        return out
    return bool(head(a)) and head(a) == head(b)


def verdict(p: dict, over_kept: dict, over_seat: dict) -> str:
    if p["p"] <= 0.05:
        return "0 NOT READ: W50 and K1-R differ before anything was dropped"
    up = over_kept["p"] <= 0.05 and over_kept["gap"] > 0
    down = over_seat["p"] <= 0.05 and over_seat["gap"] < 0
    return {(1, 0): "1 FORGETTING", (0, 1): "2 MIX", (1, 1): "3 BOTH", (0, 0): "4 NOT TOLD APART"}[up, down]


def read(r: dict) -> tuple:
    """r = {arm: {seed: {"P": rate, "C": rate}}}."""
    rng, col = np.random.default_rng(0), lambda a, w: [r[a][s][w] for s in SEEDS]
    p = compare(col(W50, "P"), col(KEPT, "P"), rng)
    k = compare(col(W50, "C"), col(KEPT, "C"), rng)
    s = compare(col(W50, "C"), col(SEAT, "C"), rng)
    return p, k, s, verdict(p, k, s)


def rates(c: dict) -> dict:
    return {a: {s: {w: rate(x["lives"], *e) for w, e in WINDOWS.items()} for s, x in d.items()} for a, d in c.items()}


def odds(sims: int = 2000) -> None:
    """What the rule says when the truth is known: W50's ten late rates drawn from the seat's, from K1-R's, or half way."""
    r, rng = rates(cells(FILES, (SEAT, KEPT))), np.random.default_rng(1)
    seat, kept = (np.array([r[a][s]["C"] for s in SEEDS]) for a in (SEAT, KEPT))
    flips = 1 - 2 * ((np.arange(1024)[:, None] >> np.arange(10)) & 1)
    p = lambda g: (abs(flips @ g / 10) >= abs(g.mean()) - 1e-12).mean()
    for name, pool in (("forgetting only", seat), ("mix only", kept), ("half each", (seat + kept) / 2)):
        got = {}
        for _ in range(sims):
            w = rng.choice(pool, 10)
            gk, gs = w - kept, w - seat
            v = verdict({"p": 1.0}, {"p": p(gk), "gap": gk.mean()}, {"p": p(gs), "gap": gs.mean()})
            got[v] = got.get(v, 0) + 1
        print(name, {k: round(n / sims, 3) for k, n in sorted(got.items())})


def main(argv) -> None:
    if argv[:1] == ["odds"]:
        return odds()
    c = {**cells(FILES, (SEAT, KEPT)), **cells(W50_FILES, (W50,))}
    p, k, s, v = read(rates(c))
    print("compared | other | W50 | gap | p | ratio (95 %) | seeds below")
    for n, x in (("0-200k, K1-R", p), ("200-500k, K1-R", k), ("200-500k, seat", s)):
        print(f"{n} | {x['seat']:.2f} | {x['arm']:.2f} | {x['gap']:+.2f} | {x['p']:.3f} | {x['ratio']:.2f} ({x['lo']:.2f}-{x['hi']:.2f}) | {x['below']}/10")
    print("same lives as K1-R up to 200k:", sum(same_lives(c[W50][i]["lives"], c[KEPT][i]["lives"]) for i in SEEDS), "of 10 seeds")
    print("VERDICT:", v)


if __name__ == "__main__":
    main(sys.argv[1:])
