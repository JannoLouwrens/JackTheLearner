"""Forge round 5, arm T: do turned memories still pay at 500,000 decisions, on twenty seeds they have not met? (page: docs/research/prereg/r5_turned.md)

The seat is P6's rerun's own B+K1 runs (1481-1500), so only T and its twin fly: 24 cells, six Kaggle CPU kernels of four. The learner is lab_turned_learn's.
Each cell also leaves its grown brain (no memories) in the kernel's output, for the readers who ask critic or actor.
    python -m experiments.lab_turned_learn submit r5-UNIT PIN      (that name, because every seat counter already counts it)
    python -m experiments.forge.r5_turned cell ARM SEED | read | odds
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments.stay_alive import P_MAX, RATIO, flip_p, meals, starved

T_DEC, LATE = 500_000, 250_000
SEEDS, TWIN = tuple(range(1481, 1501)), tuple(range(1481, 1485))
UNITS = tuple(range(1, 7))
PREREG = "docs/research/prereg/r5_turned.md"
OUT = Path("/data/jack-logs/forge/r5/turned")
SEAT = "/data/jack-logs/forge/r4/rerun/chains/r4r_s*.json"
P_EACH = P_MAX / 2                       # two numbers may each say yes, so each gets half


class Refused(RuntimeError):
    pass


def cells(unit) -> list:
    flat = [(a, s) for s in SEEDS for a in (("T", "X") if s in TWIN else ("T",))]
    return flat[int(unit) - 1::len(UNITS)]


def cell(arm, seed, T=T_DEC, keep=None) -> dict:
    """lab_turned_learn's cell; the learner is caught as it is made, and saved when the life is over."""
    from experiments import lab_turned_learn as L, pilot_b as b
    made, own = [], b.make_b

    def catch(*a, **k):
        made.append(own(*a, **k))
        return made[-1]
    b.make_b = catch
    try:
        r = L.cell(arm, seed, T)
    finally:
        b.make_b = own
    if keep:
        m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
        m.save(str(Path(keep, f"brain_{arm}_{seed}.zip")))
        r["brain_kept"] = True
    return r


def in_kernel(unit, outdir, workers=4):
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    f, out, t0 = Path(outdir, f"r5_turned_{unit}.json"), {}, time.time()

    def go(c):
        p = subprocess.run([sys.executable, "-m", "experiments.forge.r5_turned", "cell", *map(str, c)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return dict(json.loads(p.stdout.strip().splitlines()[-1]), rc=p.returncode)
        except (ValueError, IndexError):
            return {"error": p.stdout[-800:], "rc": p.returncode or 1}
    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, c): c for c in cells(unit)}
        for j in as_completed(jobs):
            k = "%s|%d" % jobs[j]
            out[k] = j.result()
            print(f"TIMING {k} wall {time.time() - t0:.0f} s", "ERROR " + out[k]["error"][-300:] if out[k].get("error") else "", flush=True)
            f.write_text(json.dumps({"cells": out}))


def body(unit, pin) -> str:
    from experiments import stage2_venue as Q
    if int(unit) not in UNITS:
        raise Refused(f"no unit {unit}")
    b = Q.body(pin, PREREG, "experiments.forge.r5_turned")
    new = b.replace("in_kernel(os.environ['JACK_OUT'], os.cpu_count())", f"in_kernel({int(unit)}, os.environ['JACK_OUT'])")
    assert new != b
    return new


def submit(unit, pin) -> int:
    from experiments.gpu import build_job, result_json, submit as send
    name = f"r5_turned_{unit}.json"
    if (OUT / name).exists():
        raise Refused("already home")
    sub = send(build_job(body(unit, pin)), prefer="kaggle-cpu", est_hours=8.0, timeout_s=int(11 * 3600), fetch=[name], fetch_only=True)
    if name not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(dict(result_json(sub, name), job_id=sub.job_id)))
    print("HOME", sub.job_id, flush=True)
    return 0


def judge(t, s, x) -> dict:
    """t, s, x: {seed: (meals per 1k, starvations per 100k)}, late half."""
    col = lambda d, i, seeds=SEEDS: np.array([d[k][i] for k in seeds], float)
    tm, sm, th, sh = col(t, 0), col(s, 0), col(t, 1), col(s, 1)
    p_eat, p_live, p_less = flip_p(tm - sm), flip_p(sh - th), flip_p(sm - tm)
    fails = all(x[k][0] < t[k][0] for k in TWIN) and col(x, 0, TWIN).sum() <= col(s, 0, TWIN).sum()
    eats = p_eat <= P_EACH and th.sum() <= sh.sum()
    lives = p_live <= P_EACH and th.sum() <= RATIO * sh.sum() and tm.sum() >= sm.sum()
    says = ("NOT READ: the twin did not fail" if not fails else "EATS MORE AND LIVES LONGER" if eats and lives else "EATS MORE" if eats
            else "LIVES LONGER" if lives else "EATS LESS" if p_less <= P_EACH else "NOT SHOWN")
    r = lambda v: round(float(v), 4)
    return dict(says=says, meals=[r(tm.mean()), r(sm.mean())], meals_ratio=r(tm.sum() / sm.sum()), p_meals=r(p_eat), starvations=[r(th.mean()), r(sh.mean())],
                p_starvations=r(p_live), twin_fails=bool(fails), twin_meals=r(col(x, 0, TWIN).mean()))


def number(lives) -> tuple:
    return meals(lives, LATE, T_DEC), starved(lives, LATE, T_DEC)


def seat(files=SEAT) -> dict:
    out = {}
    for f in sorted(glob.glob(files)):
        for name, c in json.load(open(f))["cells"].items():
            arm, seed = name.rsplit("_s", 1)
            if arm != "R4-BK1":
                continue
            if c.get("rc") != 0 or c.get("error") or c.get("cut") or c.get("decisions") != T_DEC or int(seed) in out:
                raise Refused(f"the seat's {name} is not one whole cell")
            out[int(seed)] = c
    if sorted(out) != list(SEEDS):
        raise Refused(f"the seat is home on {len(out)} of {len(SEEDS)} seeds")
    return out


def read() -> dict:
    from experiments import stage2_venue as Q
    if not Q.frozen((Q.ROOT / PREREG).read_text()):
        raise Refused("not FROZEN")
    s, got = seat(), {}
    for u in UNITS:
        if not (OUT / f"r5_turned_{u}.json").exists():
            raise Refused(f"unit {u} is not home")
        got.update(json.loads((OUT / f"r5_turned_{u}.json").read_text())["cells"])
    want = [c for u in UNITS for c in cells(u)]
    bad = ["%s|%d" % (a, k) for a, k in want if (lambda r: r.get("error") or (r.get("turned"), r.get("seed"), r.get("decisions"), r.get("rc")) != (a, k, T_DEC, 0))
           (got.get(f"{a}|{k}") or {})]
    if bad:
        raise Refused(f"not whole: {bad}")
    n = {a: {k: number(got[f"{a}|{k}"]["lives"]) for b, k in want if b == a} for a in "TX"}
    sn = {k: number(c["lives"]) for k, c in s.items()}
    return dict(judge(n["T"], sn, n["X"]), T=n["T"], S=sn, X=n["X"])


def odds(sims=600):
    """Seat and T redrawn from the seat's twenty late halves already read (seeds 1461-1480), a seed's two numbers kept together; T's times the factors."""
    from experiments.forge.r5_size import load
    S, rng = load(), np.random.default_rng(0)
    pool = np.array([S["r3", "BK1"][q] + S["r4", "BK1"][q] for q in ("meals", "starved")]).T
    print("seat, late half: meals %.2f, starvations %.1f" % tuple(pool.mean(0)))
    for fm, fh in ((1, 1), (1.1, .9), (1.2, .8), (1.3, .67), (1.5, .5)):
        hit = {}
        for _ in range(sims):
            t, s = (dict(zip(SEEDS, pool[rng.integers(0, len(pool), len(SEEDS))] * f)) for f in ((fm, fh), (1, 1)))
            v = judge(t, s, {k: (0., 99.) for k in TWIN})["says"]
            hit[v] = hit.get(v, 0) + 1
        print(f"meals {fm} x, starvations {fh} x:", {k: round(v / sims, 3) for k, v in sorted(hit.items())}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[:1] == ["cell"]:
            print(json.dumps(cell(a[1], int(a[2]), int(a[3]) if len(a) > 3 else T_DEC, os.environ.get("JACK_OUT"))), flush=True)
        elif a[:1] == ["read"]:
            print(json.dumps(read(), indent=1))
        elif a[:1] == ["odds"]:
            odds()
        else:
            sys.exit(__doc__)
    except Refused as e:
        sys.exit(f"REFUSED: {e}")
