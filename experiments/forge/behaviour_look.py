"""The behaviour look (docs/FORGE.md, "JUDGE"): what a rung-L winner DOES, read
from the per-life records its kernels already wrote. It DECIDES NOTHING — no
verdict, no rung, no seat. The charter makes a look necessary before promotion
("a fixed score is necessary and not sufficient"); this is the trace half of
"trace or video".

    python -m experiments.forge.behaviour_look [--raw DIR] [--arms K1,E-food]

Per run, over its LATE lives (lives ENDING in (T/2, T], the frozen metric's
scope, as `metric.sustained_rate` counts them — the life cut at T is in,
a life ending past T is not):
  rate      sustained share by the harness's own mark (`sustained_life`)
  meals     floor meals per late life
  life      median decisions per late life
  deaths    causes of the late lives that were NOT sustained
  sat       mean action saturation over trace points in the late half

The reset test (only for an arm whose settings carry `param_resets`): a late
life STRADDLES a reset when a reset step r satisfies start < r <= end. Its
failure share is set beside the failure share of lives inside one cycle, AND
beside the same split at three PLACEBO boundaries (the reset grid shifted by
1/4, 1/2, 3/4 of its period), where no reset happens. A real reset cost shows
at the true grid and not at the placebos; a length artefact shows at all four.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from experiments.harness import sustained_life

RAW = Path("/data/jack-logs/forge/r1L/raw")
PLACEBO_SHIFTS = (0.25, 0.5, 0.75)


def late_lives(lives: list, T: float) -> list:
    """[(start, end, life)] for lives ending in (T/2, T]."""
    out, cum = [], 0.0
    for l in lives:
        start, cum = cum, cum + float(l["decisions"])
        if cum > T:
            break
        if cum > T / 2:
            out.append((start, cum, l))
    return out


def ok(l: dict) -> bool:
    return bool(sustained_life(l["cause"] == "capped", l["intake"], l["basal_drain"]))


def run_look(cell: dict) -> dict:
    T = float(cell["T"])
    late = late_lives(cell["lives"], T)
    if not late:
        return {"n": 0, "rate": 0.0, "meals": 0.0, "life": 0.0, "deaths": {}, "sat": None}
    good = [ok(l) for _, _, l in late]
    sat = [p["sat"] for p in cell.get("trace", []) if p.get("t", 0) > T / 2 and "sat" in p]
    return {"n": len(late), "rate": sum(good) / len(late),
            "meals": statistics.mean(l.get("floor_meals", 0) for _, _, l in late),
            "life": statistics.median(e - s for s, e, _ in late),
            "deaths": dict(Counter(l["cause"] for (_, _, l), g in zip(late, good) if not g)),
            "sat": statistics.mean(sat) if sat else None}


def resets_of(cell: dict) -> list:
    pr = ((cell.get("forge") or {}).get("settings") or {}).get("param_resets") or {}
    steps = sorted({int(r) for v in pr.values() for r in v})
    return steps


def straddle_split(cells: list, grid: list) -> dict:
    """Failure share of late lives that straddle a step of `grid`, and of the rest."""
    s = {True: [0, 0], False: [0, 0]}
    for c in cells:
        for start, end, l in late_lives(c["lives"], float(c["T"])):
            st = any(start < r <= end for r in grid)
            s[st][0] += 1
            s[st][1] += not ok(l)
    return {"straddle": tuple(s[True]), "inside": tuple(s[False])}


def reset_test(cells: list) -> dict | None:
    grids = {tuple(resets_of(c)) for c in cells}
    if len(grids) != 1 or not next(iter(grids)):
        return None
    grid = list(next(iter(grids)))
    period = grid[1] - grid[0] if len(grid) > 1 else grid[0]
    if any(b - a != period for a, b in zip(grid, grid[1:])):
        return None
    T = max(float(c["T"]) for c in cells)
    out = {"period": period, "true": straddle_split(cells, grid), "placebo": {}}
    for f in PLACEBO_SHIFTS:
        shift = int(period * f)
        fake = [r + shift for r in [0] + grid if 0 < r + shift <= T]
        out["placebo"][f] = straddle_split(cells, fake)
    return out


def load(raw: Path) -> list:
    cells = []
    for f in sorted(glob.glob(str(raw / "L_g*.json"))):
        cells += list(json.loads(Path(f).read_text()).get("cells", {}).values())
    return cells


def _share(t):
    return f"{t[1]}/{t[0]} = {100 * t[1] / t[0]:.1f}%" if t[0] else "0/0"


def report(cells: list, arms: list) -> str:
    out = ["BEHAVIOUR LOOK (decides nothing): late lives = lives ending in (T/2, T]"]
    for arm in arms:
        runs = sorted((c for c in cells if c["arm"] == arm), key=lambda c: c["seed"])
        if not runs:
            out.append(f"{arm}: no runs")
            continue
        looks = [(c["seed"], run_look(c)) for c in runs]
        rates = [lk["rate"] for _, lk in looks]
        out.append(f"{arm}: {len(runs)} runs, late rate mean {statistics.mean(rates):.3f} "
                   f"(min {min(rates):.2f}, max {max(rates):.2f})")
        for seed, lk in looks:
            sat = "-" if lk["sat"] is None else f"{lk['sat']:.3f}"
            out.append(f"  s{seed}: late lives {lk['n']}, rate {lk['rate']:.2f}, meals/life "
                       f"{lk['meals']:.1f}, median life {lk['life']:.0f}, sat {sat}, "
                       f"failed by {lk['deaths']}")
        rt = reset_test(runs)
        if rt:
            out.append(f"  RESET TEST (period {rt['period']}): late lives that STRADDLE a reset "
                       f"fail {_share(rt['true']['straddle'])}; inside one cycle "
                       f"{_share(rt['true']['inside'])}")
            for f, sp in rt["placebo"].items():
                out.append(f"    placebo grid +{f:.2f} period: straddle {_share(sp['straddle'])}; "
                           f"inside {_share(sp['inside'])}")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--arms", default="K1,K2,E-food,E-food-lr0")
    a = ap.parse_args(argv)
    sys.stdout.write(report(load(a.raw), a.arms.split(",")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
