"""ORDERS J67 (1), ruling 259: can the memory that pays be kept on his OWN senses, in the food-only short-sight room?

The arms, bars and reading of `prereg/stage2_venue_own.md` (section "J67"), in the room the race would use: 18 m, anchored food,
food seen at 1.5 m, walls and water at 8 m. 45 cells: R, M, Mo, Mg, Mt and the four scrambled twins x seeds 4511-4515
(the order lists 40; M-x is the control the reading's line 0 asks for). It names no venue.

    python -m experiments.j67_own run OUTDIR WORKERS       a second call flies only what is missing
    python -m experiments.j67_own read SUMMARY.json        once (the waiter's reader)
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments import stage2_venue as V
from experiments import stage2_venue_own as O
from experiments import stage2_venue_repeat as RP
from experiments import stage2_venue_v6 as V6

WORLD, SUMMARY, ARMS = "V7F", "j67_own.json", ("R", "M", "M-x") + O.ARMS
ROOM = dict({k: v for k, v in V6.V6.items() if k != "sight_range"}, food_sight_range=1.5)


def cells() -> list:
    return [(f, s) for s in RP.SEEDS for f in ARMS]


def one(f: str, s: int, n: int = V.N_DEC) -> dict:
    kept = []
    with O.own_arms(kept), V6.world(WORLD, ROOM):
        r = V.run_cell(WORLD, f, s, n)
    if kept:
        r["lost"], r["felt_meals"] = O.lost_card(kept[0]), kept[0].felt.meals
    return r


def whole(r, f, s) -> bool:
    return bool(r) and not r.get("error") and (r.get("world"), r.get("forager"), r.get("seed"), r.get("decisions")) == (WORLD, f, s, V.N_DEC)


def run(outdir: str, workers: int, mod: str = "experiments.j67_own", cells=cells, summary: str = SUMMARY) -> int:
    out_f = Path(outdir, summary)
    out = json.loads(out_f.read_text())["cells"] if out_f.exists() else {}
    todo, t0 = [c for c in cells() if not whole(out.get("%s|%d" % c), *c)], time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", mod, "cell", *map(str, c)], cwd=V.ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}

    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): c for c in todo}
        for i, j in enumerate(as_completed(jobs), 1):
            k = "%s|%d" % jobs[j]
            out[k] = j.result()
            print(f"TIMING {i}/{len(todo)} {k} cpu {out[k].get('cpu_s')} s, wall {time.time() - t0:.0f} s"
                  f"{' ERROR' if out[k].get('error') else ''}", flush=True)
            part = out_f.with_suffix(".part")
            part.write_text(json.dumps({"world": WORLD, "cells": out}))
            part.replace(out_f)
    return 0 if all(whole(out.get("%s|%d" % c), *c) for c in cells()) else 1


def judge(raw: dict) -> dict:
    """`stage2_venue_repeat.judge_own`, word for word, on all meals; the two-food count is judged beside and decides nothing."""
    if raw["world"] != WORLD:
        raise V.Refused(f"flown in {raw['world']}, not {WORLD}")
    bad = ["%s|%d" % c for c in cells() if not whole(raw["cells"].get("%s|%d" % c), *c)]
    if bad:
        raise V.Refused(f"{len(bad)} of 45 cells not whole: {bad[:6]}")
    by = lambda key: {c: raw["cells"]["%s|%d" % c][key] for c in cells()}
    res = RP.judge_own(by("all_per_1k"))
    if res["says"].startswith("THE PUBLISHED BALANCE SENSE"):          # ruling 259's one text edit
        res["says"] = ("A SENSE READ FIVE TIMES A SECOND IS NOT ENOUGH by adding up alone; one that reports the whole turn is, "
                       "if it makes no error")
    c = by("all_per_1k")
    res["mean"] = {f: round(sum(c[(f, s)] for s in RP.SEEDS) / len(RP.SEEDS), 3) for f in ARMS}
    two = RP.judge_own(by("per_1k"))
    return dict(res, beside_two_food_count={"says": two["says"], "ratio_to_R": two["ratio_to_R"]},
                lost={k: r.get("lost") for k, r in raw["cells"].items() if r.get("lost")})


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[0] == "cell":
            print(json.dumps(one(a[1], int(a[2]), *map(int, a[3:]))), flush=True)
        elif a[0] == "run":
            sys.exit(run(a[1], int(a[2])))
        elif a[0] == "read":
            print(json.dumps(judge(json.loads(Path(a[1]).read_text())), indent=1))
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        sys.exit(2)
