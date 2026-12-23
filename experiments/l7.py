"""ORDERS J68, L7 (prereg/l7_learnable.md, ruling 260): told the way to the food, does the learner use it?

Brain B, no race, no seat. Four arms x five seeds x 300,000 decisions, all on the laptop.
    python -m experiments.l7 timing OUTDIR            3 cells of 20,000 side by side: speed only, no meals; rc 3 = too slow
    python -m experiments.l7 run OUTDIR WORKERS       whole cells are kept; a second call flies only what is missing
    python -m experiments.l7 read OUTDIR              once; the waiter's reader
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/l7_learnable.md"
SUMMARY = "l7.json"
ARMS = ("L7-B", "L7-BT", "L7-BTx", "L7-Z")
SEEDS = (5201, 5202, 5203, 5204, 5205)
T, LATE_FROM, WINDOW = 300_000, 150_000, 50_000
EATS, PAYS, WRONG, NEED = 2.0, 1.5, 1.2, 4
TRUE_ARROW, FALSE_ARROW = 0.9, 0.2        # share of remembered places with a food within 1 m
TIMING_SEED, TIMING_T, MAX_HOURS = 976, 20_000, 14.0


class Refused(RuntimeError):
    pass


def frozen(prereg: Path) -> bool:
    for line in Path(prereg).read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def cells() -> list:
    return [(a, s) for s in SEEDS for a in ARMS]


def meals(life) -> int:
    return life["floor_meals"] + life["apples"]


def rate(lives: list, lo: int, hi: int) -> float:
    """All meals per 1k decisions in [lo, hi): every life, its meals spread evenly over its own decisions."""
    t, got = 0, 0.0
    for x in lives:
        n = int(x["decisions"])
        got += meals(x) * max(0, min(t + n, hi) - max(t, lo)) / max(n, 1)
        t += n
    return 1000 * got / (hi - lo)


def fault(r, arm: str, seed: int, n: int = T) -> str | None:
    """Why this record is not a whole cell of the page's arm (None: it is)."""
    from experiments.pilot_b2 import PILOT_L7_ARMS
    c = PILOT_L7_ARMS[arm]
    if not r:
        return "missing"
    if r.get("error") or r.get("rc") != 0 or r.get("cut"):
        return "error: " + str(r.get("error"))[-200:]
    if (r.get("pilot_arm"), r.get("seed"), r.get("T"), r.get("decisions")) != (arm, seed, n, n) \
            or sum(int(x["decisions"]) for x in r["lives"]) != n:
        return "not this arm's whole run"
    if r.get("room") != c["room"] or r.get("blind") != bool(c.get("blind")) or (r.get("told") or {}).get("arrow") != c.get("told"):
        return "not this arm's settings"
    if n == T and c.get("told"):
        share = r["told"]["recall_true"] / max(r["told"]["recall"], 1)
        if r["told"]["recall"] and (share < TRUE_ARROW if c["told"] == "M" else share > FALSE_ARROW):
            return f"the arrow is not its arm's: {share:.2f} of {r['told']['recall']} remembered places hold food"
    return None


def fly(arm: str, seed: int, out: Path, n: int) -> dict:
    f = out / f"{arm}_s{seed}.json"
    f.unlink(missing_ok=True)
    p = subprocess.run([sys.executable, "-m", "experiments.j24_launch", "cell", "--arm", arm, "--seed", str(seed), "--T", str(n),
                        "--out", str(f), "--partial", str(f) + ".partial", "--carry-dir", str(out / "carry" / f"{arm}_s{seed}")],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    r = json.loads(f.read_text()) if p.returncode == 0 and f.exists() else {"error": p.stderr[-800:] or "no record"}
    return dict(r, rc=p.returncode)


def run(out: Path, workers: int, prereg: Path = PREREG, todo=None, n: int = T, flyer=fly) -> int:
    if not frozen(prereg):
        raise Refused("the page is not FROZEN")
    (out / "cells").mkdir(parents=True, exist_ok=True)
    f, t0 = out / SUMMARY, time.monotonic()
    got = json.loads(f.read_text())["cells"] if f.exists() else {}
    todo = [c for c in todo or cells() if fault(got.get("%s|%d" % c), *c, n)]
    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(flyer, *c, out / "cells", n): c for c in todo}
        for i, j in enumerate(as_completed(jobs), 1):
            c = jobs[j]
            r = got["%s|%d" % c] = j.result()
            tmp = f.with_suffix(".part")
            tmp.write_text(json.dumps({"cells": got}))
            os.replace(tmp, f)
            print(f"CELL {i}/{len(todo)} {c[0]} {c[1]}: {'whole' if not fault(r, *c, n) else 'NOT WHOLE'}, {r.get('decisions_per_s')} "
                  f"decisions a second, {(time.monotonic() - t0) / 3600:.2f} h", flush=True)
    return int(any(fault(got.get("%s|%d" % c), *c, n) for c in cells()))


def timing(out: Path) -> int:
    """No prereg seed, no meals printed or kept: three side by side, as they will fly."""
    (out / "timing").mkdir(parents=True, exist_ok=True)
    arms = ("L7-BT", "L7-BTx", "L7-Z")
    with ThreadPoolExecutor(3) as ex:
        rs = list(ex.map(lambda a: fly(a, TIMING_SEED, out / "timing", TIMING_T), arms))
    bad = {a: fault(r, a, TIMING_SEED, TIMING_T) for a, r in zip(arms, rs)}
    if any(bad.values()):
        print("TIMING FAILED", bad, flush=True)
        return 1
    speed = {a: r["decisions_per_s"] for a, r in zip(arms, rs)}
    hours = len(cells()) / 3 * T / min(speed.values()) / 3600
    for p in (out / "timing").glob("L7-*"):
        p.unlink()
    (out / "timing.json").write_text(json.dumps({"decisions_per_s": speed, "hours_for_20_cells": round(hours, 2)}))
    print(f"TIMING {speed} -> about {hours:.1f} h for {len(cells())} cells (most allowed {MAX_HOURS})", flush=True)
    return 0 if hours <= MAX_HOURS else 3


def judge(raw: dict) -> dict:
    bad = {"%s|%d" % c: w for c in cells() if (w := fault(raw.get("%s|%d" % c), *c))}
    if bad:
        raise Refused(f"{len(bad)} of {len(cells())} cells not whole: {dict(list(bad.items())[:4])}")
    v = {a: [rate(raw[f"{a}|{s}"]["lives"], LATE_FROM, T) for s in SEEDS] for a in ARMS}
    b, bt, bx, z = (v[a] for a in ARMS)
    over = lambda x, k, y: sum(p > 0 and p >= k * q for p, q in zip(x, y))
    n = {"B over 2 x Z": over(b, EATS, z), "BT over 1.5 x B": over(bt, PAYS, b)}
    x_over_b = sum(bx) / sum(b) if sum(b) else float("inf")
    eats, seeds_pay, wrong_ok = n["B over 2 x Z"] >= NEED, n["BT over 1.5 x B"] >= NEED, x_over_b < WRONG
    pays = seeds_pay and wrong_ok
    if pays:
        says = "TOLD PAYS: B uses a place it is told" + ("" if eats else "; plain B does not eat here")
    elif eats:
        says = "EATS, TOLD DOES NOT PAY: B eats by its eye and does not use the place"
    else:
        says = "DOES NOT EAT, and telling it the place does not help"
    if seeds_pay and not wrong_ok:
        says += " (BT did beat B, but wrong arrows help too)"
    return {"says": says, "eats": eats, "told_pays": pays, "seeds": n, "BTx_over_B_summed": round(x_over_b, 3),
            "late_meals_per_1k": {a: [round(x, 3) for x in v[a]] for a in ARMS},
            "beside": {"BT over 2 x Z": over(bt, EATS, z), "BT over 1.5 x BTx": over(bt, PAYS, bx),
                       "curve_per_1k_by_50k": {a: [round(sum(rate(raw[f"{a}|{s}"]["lives"], lo, lo + WINDOW) for s in SEEDS) / len(SEEDS), 3)
                                                   for lo in range(0, T, WINDOW)] for a in ARMS},
                       "arrow": {k: r["told"] for k, r in raw.items() if r.get("told")}}}


def read(out: Path, prereg: Path = PREREG) -> dict:
    if not frozen(prereg):
        raise Refused("the page is not FROZEN")
    once = Path(out) / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    res = dict(judge(json.loads((Path(out) / SUMMARY).read_text())["cells"]), read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as h:
        h.write(json.dumps(res, indent=1) + "\n")
    return res


def main(a) -> int:
    try:
        if a[0] == "timing":
            return timing(Path(a[1]))
        if a[0] == "run":
            return run(Path(a[1]), int(a[2]))
        print(json.dumps(read(Path(a[1])), indent=1))
    except Refused as e:
        print("REFUSED:", e, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
