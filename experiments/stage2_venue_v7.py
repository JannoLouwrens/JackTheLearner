"""ORDERS J67 (2), the gate after V6: six foragers, two meal counts, ten seeds, in the food-only short-sight room (ruling 259).

What moved from the V6 gate, and why (its RESULT block): every clause must hold by BOTH counts, the old one (two foods) and all
meals (at d = 0.75 the room has a third floor food the old one left out); S, who only stays where he ate, is a second control;
the scrambled control is read on the seeds' summed meals, because a vote over seeds is a coin at this size
(`stage2_venue_v6_result/control_size.py`), and M must also beat it seed by seed. The ratios are the gate's own, unmoved.

    python -m experiments.stage2_venue_v7 run OUTDIR WORKERS     refuses while the prereg is a draft
    python -m experiments.stage2_venue_v7 read OUTDIR            once
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments import stage2_venue as V
from experiments.j67_own import ROOM
from experiments import stage2_venue_sitter as S
from experiments import stage2_venue_v6 as V6

PREREG = "docs/research/prereg/stage2_venue_v7.md"
SUMMARY = "stage2_venue_v7.json"
SEEDS = tuple(range(4521, 4531))
NEED = 8
RULERS = {"two_foods": "per_1k", "all_meals": "all_per_1k"}
FORAGERS = V.FORAGERS + ("S",)
WORLDS = {"V0": {}, "V7": ROOM}            # V0 is the control: it must fail


def gate_cells() -> list:
    return [(w, f, s) for s in SEEDS for w in WORLDS for f in FORAGERS]


def cell(w: str, f: str, s: int, n: int = V.N_DEC) -> dict:
    held = V.make_forager
    V.make_forager = lambda name, env, seed: (S.Sitter(env._meals, env.difficulty or 1.0, seed) if name == "S"
                                              else held(name, env, seed))
    try:
        with V6.world(w, WORLDS[w]):
            return V.run_cell(w, f, s, n)
    finally:
        V.make_forager = held


def run(out: Path, workers: int, prereg: Path = V.ROOT / PREREG, cells=None, n: int = V.N_DEC) -> dict:
    """Each cell its own process, kept as soon as it is whole; the same command again flies only what is missing."""
    import subprocess
    if not V.frozen(Path(prereg).read_text()):
        raise V.Refused("prereg is not FROZEN")
    out.mkdir(parents=True, exist_ok=True)
    f = out / SUMMARY
    got = json.loads(f.read_text())["cells"] if f.exists() else {}
    todo = [c for c in cells or gate_cells() if "error" in got.get("|".join(map(str, c)), {"error": 1})]

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.stage2_venue_v7", "cell", *map(str, c), str(n)],
                           cwd=V.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}

    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): "|".join(map(str, c)) for c in todo}
        for j in as_completed(jobs):
            got[jobs[j]] = j.result()
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"cells": got}))
            tmp.replace(f)
            print("CELL", jobs[j], "ERROR" if "error" in got[jobs[j]] else "whole", flush=True)
    return got


def load(f: Path) -> dict:
    raw, out, bad = json.loads(Path(f).read_text())["cells"], {}, []
    for c in gate_cells():
        r = raw.get("|".join(map(str, c)))
        if not r or "error" in r or r["decisions"] != V.N_DEC or (r["world"], r["forager"], r["seed"]) != c:
            bad.append(c)
        else:
            out[c] = {k: r[key] for k, key in RULERS.items()}
    if bad:
        raise V.Refused(f"{len(bad)} of {len(gate_cells())} cells not whole: {bad[:4]}")
    return out


def by_ruler(cells: dict, w: str, ruler: str) -> dict:
    v = lambda f: [cells[(w, f, s)][ruler] for s in SEEDS]
    votes = lambda f, k, g: sum(x > 0 and x >= k * y for x, y in zip(v(f), v(g)))
    n = {"a_headroom": votes("P", V.HEADROOM, "R"), "b_memory": votes("M", V.MEMORY, "R"),
         "b_over_staying": votes("M", V.MEMORY, "S"), "b_over_scrambled": votes("M", V.MEMORY, "M-x"),
         "c_alive": votes("R", V.ALIVE, "W")}
    x_over_r = sum(v("M-x")) / sum(v("R")) if sum(v("R")) else float("inf")
    return {"seeds": n, "scrambled_over_R": round(x_over_r, 3),
            "ok": dict({k: x >= NEED for k, x in n.items()}, b_scrambled=x_over_r < V.CONTROL),
            "beside_scrambled_vote": sum(x < V.CONTROL * y for x, y in zip(v("M-x"), v("R"))),      # decides nothing
            "mean": {f: round(sum(v(f)) / len(SEEDS), 3) for f in FORAGERS}}


def judge(cells: dict) -> dict:
    """A clause holds on a world iff it holds by both rulers."""
    out = {}
    for w in WORLDS:
        r = {k: by_ruler(cells, w, k) for k in RULERS}
        ok = {c: all(x["ok"][c] for x in r.values()) for c in r["all_meals"]["ok"]}
        out[w] = {"ok": ok, "passes": all(ok.values()), "rulers": r}
    broken = out["V0"]["passes"]
    return {"worlds": out, "gate_broken": broken, "venues": [] if broken else [w for w in WORLDS if out[w]["passes"]]}


def main(a) -> int:
    if a[0] == "cell":
        print(json.dumps(cell(a[1], a[2], int(a[3]), int(a[4]))), flush=True)
        return 0
    try:
        if a[0] == "run":
            got = run(Path(a[1]), int(a[2]))
            return int(any("error" in got.get("|".join(map(str, c)), {"error": 1}) for c in gate_cells()))
        else:
            print(json.dumps(V.read(Path(a[1]), V.ROOT / PREREG, SUMMARY, load, judge), indent=1))
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
