"""J43 / forge round 2 READER (rung S): raw chain unit files -> forge.climb rows.

Thin by design: the judge is `forge.climb` (locked, untouched); this file only
turns `{"cells": {"<R2 arm>_s<seed>": {"lives": [...]}}, "kernel": {...}}` unit
files into the rows climb() reads, and applies OPEN line 1's ruler FIRST:
B+K1's mean late sustained rate < 0.176 (half of J32's 0.352 cut at 300k,
`r2_ruler.py`) -> round NOT JUDGED, no arm read, climb() never called.

Score  = metric.sustained_rate(lives, 300000, 0.5)   (frozen hash in the spec)
Tiebreak = late meals a life (lives starting >= 150k, ending <= 300k) — the spec's
Cost   = the unit's kernel duration split evenly over its cells.
Refuses: a cell name outside r2_cells(), a cell in two files, a metric hash
on disk differing from the spec's. Writes nothing; prints.

    python -m experiments.forge.r2_read --raw DIR [--spec experiments/forge/rounds/r2/spec.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

from experiments.forge import Refused, climb
from experiments.forge.metric import metric_hash, sustained_rate

T = 300_000
RULER = 0.176
ARM_ID = {"R2-BK1": "B+K1", "R2-P0": "P0", "R2-P2": "P2", "R2-P6": "P6",
          "R2-C5": "C5", "R2-BK1-lr0": "B+K1-lr0"}
SPEC = Path(__file__).resolve().parent / "rounds" / "r2" / "spec.json"


def _late_meals(lives) -> float:
    t, ms = 0, []
    for l in lives:
        if l["cause"] != "unfinished" and t >= T // 2 and t + l["decisions"] <= T:
            ms.append(l["floor_meals"] + l["apples"])
        t += l["decisions"]
    return sum(ms) / len(ms) if ms else 0.0


def rows_from_units(files, frozen: str) -> list:
    from experiments.pilot_b2 import r2_cells
    named = {f"{a}_s{s}" for a, s in r2_cells()}
    rows, seen = [], set()
    for f in files:
        d = json.loads(Path(f).read_text())
        cells = d["cells"]
        kh = float(d.get("kernel", {}).get("duration_s", 0.0)) / 3600 / max(len(cells), 1)
        for name, rec in cells.items():
            if name not in named:
                raise Refused(f"r2_read: cell {name!r} ({f}) is not a cell of r2_cells()")
            if name in seen:
                raise Refused(f"r2_read: cell {name!r} in two files")
            seen.add(name)
            arm, seed = name.rsplit("_s", 1)
            lv = [(l["decisions"], l["cause"] == "capped", l["intake"], l["basal_drain"])
                  for l in rec["lives"] if l["cause"] != "unfinished"]
            rows.append({"arm": ARM_ID[arm], "rung": "S", "seed": int(seed),
                         "metric_sha256": frozen, "score": sustained_rate(lv, T, 0.5),
                         "tiebreak": _late_meals(rec["lives"]),
                         "kernel_hours": kh, "core_hours": 0.0})
    return rows


def read(spec: dict, files, *, code_hash: str | None = None) -> dict:
    frozen = spec["outcome"]["metric_sha256"]
    now = metric_hash() if code_hash is None else code_hash
    if now != frozen:
        raise Refused("r2_read: metric code on disk differs from the spec's frozen hash")
    rows = rows_from_units(files, frozen)
    base = [r["score"] for r in rows if r["arm"] == spec["baseline"]]
    seeds = spec["rungs"]["S"]["seeds"]
    if len(base) != len(seeds):
        return {"status": "INCOMPLETE", "baseline_n": len(base), "rows": len(rows)}
    bm = st.mean(base)
    if bm < RULER:
        return {"status": "NOT JUDGED (ruler)", "baseline_mean": bm, "ruler": RULER}
    c = climb(spec, rows, "S", code_hash=code_hash)
    return {"status": c.status, "baseline_mean": bm, "climbers": c.climbers,
            "means": c.means, "control_mean": c.control_mean, "reasons": c.reasons}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--spec", default=str(SPEC))
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    files = sorted(glob.glob(str(Path(a.raw) / "*.json")))
    print(json.dumps(read(spec, files), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
