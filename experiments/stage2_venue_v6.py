"""J63 V6: a bigger room with food that stays put. The sizing smoke, and the gate (prereg/stage2_venue_v6.md).
No learner runs.

PUBLISHED_PRIORS §36 E1: blind finding time goes with the room's area, so an 18 m room at sight 2.5 m,
with food that stays put, should lift P / W past the 6 the gate needs. P / W < 7 KILLS it (written
there before the smoke ran). Bars, foragers and ruler are `stage2_venue`'s own, unedited.

    python -m experiments.stage2_venue_v6 cell P 4498 10000 [SIGHT]     one cell, one JSON line
    python -m experiments.stage2_venue_v6 table FILE...         cells pooled by forager
    python -m experiments.stage2_venue_v6 job --pin SHA | submit --pin SHA | read     the gate
"""
import contextlib
import json
import sys
import time
from pathlib import Path

from experiments import stage2_venue as V

ROOM = 9.0                     # half a side: 18 m, against today's 12 m
KILL_P_OVER_W = 7.0
PREREG = "docs/research/prereg/stage2_venue_v6.md"
OUT = Path("/data/jack-logs/j63_venue_v6")
SUMMARY = "stage2_venue_v6.json"
SEEDS = (4501, 4502, 4503, 4504, 4505)
V6 = {"sight_range": 2.5, "arena_size": ROOM, "anchor_food": True}


GATE = {"V0": {}, "V6": V6, "V6s": dict(V6, sight_range=1.5)}
NO_LOOK = ("P", "W")           # they never look, so V6's cell IS V6s's: flown once


@contextlib.contextmanager
def world(name: str, kw: dict):
    """`stage2_venue.run_cell` looks worlds up by name; the frozen gate's own table is put back after."""
    held = dict(V.WORLDS)
    V.WORLDS[name] = kw
    try:
        yield
    finally:
        V.WORLDS.clear()
        V.WORLDS.update(held)


def cell(forager: str, seed: int, n: int, sight: float = 2.5) -> dict:
    with world("V6", dict(V6, sight_range=sight)):
        r = V.run_cell("V6", forager, seed, n)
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


# ---- the gate -----------------------------------------------------------------------------------
def gate_cells() -> list:
    return [(w, f, s) for s in SEEDS for w in GATE for f in V.FORAGERS
            if not (w == "V6s" and f in NO_LOOK)]


def gate_cell(w: str, f: str, s: int, n: int = V.N_DEC) -> dict:
    with world(w, GATE[w]):
        return V.run_cell(w, f, s, n)


def in_kernel(outdir: str, workers: int, cells=None, n_dec: int = V.N_DEC) -> dict:
    """Every cell its own process; written after each one; an error is a record, not a lost kernel."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed
    cells, out, t0 = cells or gate_cells(), {}, time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.stage2_venue_v6", "gcell", *map(str, c),
                            str(n_dec)], cwd=V.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}

    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): "|".join(map(str, c)) for c in cells}
        for j in as_completed(jobs):
            k = jobs[j]
            out[k] = j.result()
            print(f"TIMING {len(out)}/{len(cells)} {k} cpu {out[k].get('cpu_s')} s, wall "
                  f"{time.time() - t0:.0f} s", flush=True)
            Path(outdir, SUMMARY).write_text(json.dumps({"cells": out}))
    return out


def load(f: Path) -> dict:
    raw, out, bad = json.loads(Path(f).read_text())["cells"], {}, []
    for w, fo, s in gate_cells():
        r = raw.get(f"{w}|{fo}|{s}")
        if not r or r.get("error") or r.get("decisions") != V.N_DEC \
                or (r["world"], r["forager"], r["seed"]) != (w, fo, s):
            bad.append(f"{w}|{fo}|{s}")
            continue
        out[(w, fo, s)] = r["per_1k"]
    if bad:
        raise V.Refused(f"{len(bad)} of {len(gate_cells())} cells not whole: {bad[:6]}")
    out.update({("V6s", f, s): out[("V6", f, s)] for f in NO_LOOK for s in SEEDS})
    return out


def judge(cells: dict) -> dict:
    out = {}
    for w in GATE:
        v = lambda f, s: cells[(w, f, s)]
        n = {"a": sum(v("P", s) > 0 and v("P", s) >= V.HEADROOM * v("R", s) for s in SEEDS),
             "b": sum(v("M", s) > 0 and v("M", s) >= V.MEMORY * v("R", s) for s in SEEDS),
             "b_control": sum(v("M-x", s) < V.CONTROL * v("R", s) for s in SEEDS),
             "c": sum(v("R", s) > 0 and v("R", s) >= V.ALIVE * v("W", s) for s in SEEDS)}
        ok = {k: x >= V.NEED for k, x in n.items()}
        out[w] = {"seeds": n, "a": ok["a"], "b": ok["b"] and ok["b_control"], "c": ok["c"],
                  "passes": all(ok.values()),
                  "mean": {f: round(sum(v(f, s) for s in SEEDS) / len(SEEDS), 3) for f in V.FORAGERS}}
    broken = out["V0"]["passes"]
    return {"worlds": out, "gate_broken": broken,
            "venues": [] if broken else [w for w in ("V6", "V6s") if out[w]["passes"]],
            "memory_beats_R_anywhere": any(x["mean"]["M"] > x["mean"]["R"] for x in out.values())}


def read(out: Path = OUT, prereg: Path = V.ROOT / PREREG) -> dict:
    return V.read(out, prereg, SUMMARY, load, judge)


def gate_main(cmd: str, pin) -> int:
    body = lambda: V.body(pin, PREREG, "experiments.stage2_venue_v6")
    try:
        if cmd == "job":
            print(body())
            return 0
        if cmd == "submit":
            from experiments.gpu import build_job, result_json, submit
            if (OUT / SUMMARY).exists():
                raise V.Refused("already home")
            sub = submit(build_job(body()), prefer="kaggle-cpu", est_hours=4.0,
                         timeout_s=int(9.5 * 3600), fetch=[SUMMARY], fetch_only=True)
            if SUMMARY not in sub.artifacts:
                print("VENUE KERNEL FAILED:", sub.message, flush=True)
                return 1
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / SUMMARY).write_text(json.dumps(result_json(sub, SUMMARY)))
            print("HOME", sub.job_id, flush=True)
        V.show(read())
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in ("job", "submit", "read"):
        sys.exit(gate_main(a[0], a[a.index("--pin") + 1] if "--pin" in a else None))
    if a[0] == "gcell":
        print(json.dumps(gate_cell(a[1], a[2], int(a[3]), int(a[4]))), flush=True)
        sys.exit(0)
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
