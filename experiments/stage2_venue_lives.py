"""ORDERS J70 (rulings 277, 280): the V7 room asked in LIVES. Does remembering places keep a hand creature alive there? No learner runs.

V7's own runner and foragers (`stage2_venue_v7.cell`), fresh seeds, judged by `stay_alive`'s rule on starvations over the whole cell.
How deep in the stairs or the ramp each birth lies is measured on a copy of the world's state, so no life is changed by the looking.

    python -m experiments.stage2_venue_lives odds [NDRAWS]      what the gate can show, whole seeds redrawn from V7's old records
    python -m experiments.stage2_venue_lives cell W F SEED N    one cell, one JSON line
    python -m experiments.stage2_venue_lives submit PIN         one Kaggle CPU kernel; refuses while the page at PIN is a draft
    python -m experiments.stage2_venue_lives read               once
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments import stage2_venue as V
from experiments import stage2_venue_v7 as G
from experiments import stay_alive as SA

PREREG = "docs/research/prereg/stage2_venue_lives.md"
OUT = Path("/data/jack-logs/j70")
SUMMARY = "stage2_venue_lives.json"
OLD = V.ROOT / "docs/research/prereg/stage2_venue_v7_result/stage2_venue_v7.json"
SEEDS = tuple(range(4541, 4561))
ARMS = {"V7": ("R", "M", "M-x", "S", "W"), "V0": ("R", "M")}      # V0, today's room, is the control: line 1 must fail there
LINES = {"1_memory_over_none": "R", "2_true_over_scrambled": "M-x", "3_memory_over_staying": "S"}      # M under each, by stay_alive's rule
ALIVE = 0.5                                                                                           # 4: R's sum <= 0.5 x W's
DEPTHS = {"over_1mm": 1e-3, "over_2cm": 2e-2}


def gate_cells() -> list:
    return [(w, f, s) for s in SEEDS for w in ARMS for f in ARMS[w]]


# ---- the lives ----------------------------------------------------------------------------------
def depth(w) -> float:
    """m his body lies inside the stairs or the ramp (born_free's own test, W0's ground less the floor), on a copy of the state."""
    m, d = w.model, w.mujoco.MjData(w.model)
    d.qpos[:] = w.data.qpos
    if m.nmocap:
        d.mocap_pos[:], d.mocap_quat[:] = w.data.mocap_pos, w.data.mocap_quat
    w.mujoco.mj_fwdPosition(m, d)
    solid = w.ground_gids - {int(m.geom("floor").id)}
    return max([0.0] + [-float(c.dist) for c in d.contact[:d.ncon]
                        if (c.geom1 in w.body_gids and c.geom2 in solid) or (c.geom2 in w.body_gids and c.geom1 in solid)])


def cell(w: str, f: str, s: int, n: int = V.N_DEC) -> dict:
    held, births = V.make_env, []

    def make(world, seed):
        env = held(world, seed)
        reset = env.reset

        def watched(*a, **k):
            got = reset(*a, **k)
            births.append(round(depth(env.w), 5))
            return got
        env.reset = watched
        return env
    V.make_env = make
    try:
        r = G.cell(w, f, s, n)
    finally:
        V.make_env = held
    for x, b in zip(r["lives"], births):            # a birth after the last decision has no life
        x["born_inside_m"] = b
    return r


def whole(r, w, f, s) -> bool:
    return bool(r) and "error" not in r and (r["world"], r["forager"], r["seed"], r["decisions"]) == (w, f, s, V.N_DEC) \
        and sum(x["decisions"] for x in r["lives"]) == V.N_DEC and all("born_inside_m" in x for x in r["lives"])


def in_kernel(outdir: str, workers: int, cells=None, n: int = V.N_DEC) -> dict:
    """Every cell its own process; written after each one; an error is a record, not a lost kernel."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed
    cells, out, t0 = cells or gate_cells(), {}, time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.stage2_venue_lives", "cell", *map(str, c), str(n)],
                           cwd=V.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode}

    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): "|".join(map(str, c)) for c in cells}
        for i, j in enumerate(as_completed(jobs), 1):
            out[jobs[j]] = r = j.result()
            print(f"TIMING {i}/{len(cells)} {jobs[j]} cpu {r.get('cpu_s')} s, wall {time.time() - t0:.0f} s"
                  f"{' ERROR' if 'error' in r else ''}", flush=True)
            Path(outdir, SUMMARY).write_text(json.dumps({"cells": out}))
    return out


# ---- the gate -----------------------------------------------------------------------------------
def lines(v: dict, arms) -> dict:
    """{forager: starvations by seed} -> the four lines, each with what it was read from. A line about an arm not flown here is absent."""
    out = {k: SA.pair(v["M"], v[f]) for k, f in LINES.items() if f in arms}
    for r in out.values():
        r["holds"] = r.pop("keeps_him_alive")
    if "W" in arms:
        r, w = sum(v["R"]), sum(v["W"])
        out["4_the_room_lets_him_live"] = {"ratio": round(r / w, 3) if w else None, "holds": bool(w > 0 and r <= ALIVE * w)}
    return out


def judge(cells: dict) -> dict:
    """{(world, forager, seed): whole record} -> PASS iff all four lines hold in V7 and line 1 fails in V0."""
    n = V.N_DEC
    v = {w: {f: [SA.starved(cells[(w, f, s)]["lives"], 0, n) for s in SEEDS] for f in fs} for w, fs in ARMS.items()}
    ln = {w: lines(v[w], fs) for w, fs in ARMS.items()}
    broken = ln["V0"]["1_memory_over_none"]["holds"]
    missed = [k for k, x in ln["V7"].items() if not x["holds"]]
    says = "BROKEN: line 1 holds in today's room" if broken else "MISS: " + ", ".join(missed) if missed else "PASS"
    beside = {}
    for w, fs in ARMS.items():
        for f in fs:
            lives = [x for s in SEEDS for x in cells[(w, f, s)]["lives"]]
            inside = {k: [x for x in lives if x["born_inside_m"] > d] for k, d in DEPTHS.items()}
            beside[f"{w} {f}"] = {
                "starvations": sum(x["cause"] == "energy" for x in lives), "per_100k": round(float(np.mean(v[w][f])), 2),
                "by_seed": [round(x * n / 1e5) for x in v[w][f]],
                "other_deaths": sum(x["cause"] not in ("energy", "unfinished") for x in lives), "births": len(lives),
                "born_inside": {k: {"births": len(x), "starved": sum(y["cause"] == "energy" for y in x)} for k, x in inside.items()},
                "meals_per_1k_all": round(float(np.mean([cells[(w, f, s)]["all_per_1k"] for s in SEEDS])), 3),
                "meals_per_1k_two_foods": round(float(np.mean([cells[(w, f, s)]["per_1k"] for s in SEEDS])), 3)}
    return {"says": says, "lines": ln, "beside_deciding_nothing": beside,
            "v7_in_meals": "V7 DID NOT PASS in meals (12-23, headroom 7 of 10 seeds, 8 needed); that stands."}


def load(f: Path) -> dict:
    raw = json.loads(Path(f).read_text())["cells"]
    bad = [c for c in gate_cells() if not whole(raw.get("|".join(map(str, c))), *c)]
    if bad or len(raw) != len(gate_cells()):
        raise V.Refused(f"{len(bad)} of {len(gate_cells())} cells not whole, {len(raw)} in the file: {bad[:4]}")
    return {c: raw["|".join(map(str, c))] for c in gate_cells()}


def read(out: Path = OUT, prereg: Path = V.ROOT / PREREG) -> dict:
    return V.read(Path(out), Path(prereg), SUMMARY, load, judge)


def submit(pin: str) -> int:
    from experiments.gpu import build_job, result_json, submit as send
    if (OUT / SUMMARY).exists():
        raise V.Refused("already home")
    sub = send(build_job(V.body(pin, PREREG, "experiments.stage2_venue_lives")), prefer="kaggle-cpu", est_hours=4.0,
               timeout_s=int(9.5 * 3600), fetch=[SUMMARY], fetch_only=True)
    if SUMMARY not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / SUMMARY).write_text(json.dumps(result_json(sub, SUMMARY)))
    print("HOME", sub.job_id, flush=True)
    return 0


# ---- what it can show ---------------------------------------------------------------------------
def quick_pair(better, worse) -> bool:
    """`stay_alive.pair`'s answer for whole counts, its exact share found by adding up integer sums (the test holds them equal)."""
    d = np.asarray(worse, int) - np.asarray(better, int)
    ways, top = np.ones(1), 0
    for x in np.abs(d[d != 0]):
        ways = (np.concatenate([ways, np.zeros(2 * x)]) + np.concatenate([np.zeros(2 * x), ways])) / 2
        top += x
    p = ways[top + d.sum() + np.arange(0, top - d.sum() + 1)].sum()          # ways[i] is the share whose sum is i - top
    return bool(sum(worse) > 0 and p <= SA.P_MAX and sum(better) <= SA.RATIO * sum(worse))


def odds(draws: int = 4000, n_seeds: int = len(SEEDS)) -> dict:
    """Whole seeds (every arm of a seed together) drawn with replacement from V7's ten; 80,000 decisions = two draws added."""
    raw = json.loads(OLD.read_text())["cells"]
    c = {w: {f: np.array([sum(x["cause"] == "energy" for x in raw[f"{w}|{f}|{s}"]["lives"]) for s in G.SEEDS]) for f in fs} for w, fs in ARMS.items()}
    rng = np.random.default_rng(70)
    pois = lambda per_seed: lambda v, long: rng.poisson(per_seed * long, n_seeds)

    def other(f):                                                 # M lives as arm f does, on seeds of its own
        return lambda v, long: sum(rng.choice(c["V7"][f], n_seeds) for _ in range(long))
    truths = {"as V7's ten seeds (M 0)": None, "M starves 1 per ten seeds": pois(.1), "M starves 2 per ten seeds": pois(.2),
              "M starves 3 per ten seeds, as in today's room": pois(.3), "memory worth nothing: M lives as R": other("R"),
              "M lives as scrambled": other("M-x"), "M lives as one who stays put": other("S")}
    res = {}
    for name, m in truths.items():
        for long in (1, 2):
            hit = np.zeros(5)
            for _ in range(draws):
                pick = [rng.integers(0, len(G.SEEDS), n_seeds) for _ in range(long)]
                v = {f: sum(c["V7"][f][p] for p in pick) for f in ARMS["V7"]}
                if m:
                    v["M"] = m(v, long)
                h = [quick_pair(v["M"], v[f]) for f in LINES.values()] + [v["R"].sum() <= ALIVE * v["W"].sum()]
                hit += h + [all(h)]
            res[f"{name} | {40 * long},000"] = [round(float(x), 3) for x in hit / draws]
    ctl = {"as there (R 0, M 3)": lambda: (c["V0"]["R"][rng.integers(0, 10, n_seeds)], c["V0"]["M"][rng.integers(0, 10, n_seeds)]),
           "both 1.5 per ten seeds": lambda: (rng.poisson(.15, n_seeds), rng.poisson(.15, n_seeds)),
           "R 3, M 0": lambda: (rng.poisson(.3, n_seeds), np.zeros(n_seeds, int))}
    for name, g in ctl.items():
        hit = 0
        for _ in range(draws):
            r, m = g()
            hit += quick_pair(m, r)
        res[f"control broken by luck, {name}"] = round(hit / draws, 3)
    return res


def main(a) -> int:
    try:
        if a[0] == "cell":
            print(json.dumps(cell(a[1], a[2], int(a[3]), int(a[4]))), flush=True)
        elif a[0] == "odds":
            print("lines 1, 2, 3, 4, all four")
            for k, x in odds(*map(int, a[1:])).items():
                print(f"  {k}: {x}")
        elif a[0] == "submit":
            return submit(a[1])
        elif a[0] == "read":
            print(json.dumps(read(), indent=1))
    except V.Refused as e:
        print("REFUSED:", e, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
