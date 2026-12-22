"""J63 V6, sizing only: does a bigger room open the venue gate? Decides nothing; no learner runs.

PUBLISHED_PRIORS §36 E1: blind finding time goes with the room's area, so an 18 m room at sight 2.5 m,
with food that stays put, should lift P / W past the 6 the gate needs. P / W < 7 KILLS it (written
there before this ran). Bars, foragers and ruler are `stage2_venue`'s own, unedited.

    python -m experiments.stage2_venue_v6 cell P 4498 10000 [SIGHT]     one cell, one JSON line
    python -m experiments.stage2_venue_v6 table FILE...         cells pooled by forager
"""
import json
import sys

from experiments import stage2_venue as V

ROOM = 9.0                     # half a side: 18 m, against today's 12 m
KILL_P_OVER_W = 7.0
V6 = {"sight_range": 2.5, "arena_size": ROOM, "anchor_food": True}


def cell(forager: str, seed: int, n: int, sight: float = 2.5) -> dict:
    V.WORLDS["V6"] = dict(V6, sight_range=sight)
    try:
        r = V.run_cell("V6", forager, seed, n)
    finally:
        del V.WORLDS["V6"]
    r["sight"] = sight
    r["floor_meals"] = sum(x["floor_meals"] for x in r.pop("lives"))
    return r


def pooled(rows: list) -> dict:
    """Meals over decisions, per forager: a long cell weighs as long as it is."""
    out = {}
    for f in V.FORAGERS:
        mine = [r for r in rows if r["forager"] == f]
        if mine:
            meals, dec = sum(r["floor_meals"] for r in mine), sum(r["decisions"] for r in mine)
            out[f] = {"per_1k": 1000 * meals / dec, "meals": meals, "decisions": dec,
                      "deaths": sum(r["deaths"] for r in mine),
                      "by_seed": {r["seed"]: round(r["per_1k"], 2) for r in mine}}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cell":
        print(json.dumps(cell(a[1], int(a[2]), int(a[3]), *map(float, a[4:]))), flush=True)
    else:
        rows = [json.loads(open(f).read().strip().splitlines()[-1]) for f in a[1:]]
        t = pooled(rows)
        for f, x in t.items():
            print(f, {k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()})
        g = lambda p, q: t[p]["per_1k"] / t[q]["per_1k"] if p in t and q in t and t[q]["meals"] else None
        for p, q in (("P", "W"), ("P", "R"), ("R", "W"), ("M", "R"), ("M", "M-x")):
            if g(p, q) is not None:
                print(f"{p}/{q} {g(p, q):.2f}", end="   ")
        print("| §36's kill: P/W <", KILL_P_OVER_W)
