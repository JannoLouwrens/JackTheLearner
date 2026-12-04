"""eye_spread_read — the ONE reader of `docs/research/prereg/eye_spread_probe.md` (J38).

A PILOT read: it decides no seat and no verdict. It prints, once, what the
frozen probe's "What is printed" section names, and the pre-registered
outcome line it lands on:
  1. per seed: late_rate, meals, relocations vs meal_steps_alive
  2. holder mean, SD (ddof 1), CV, and the CV's chi-square 90 % interval
     (df = home holder seeds - 1; at 4 df that is SD x [0.65, 2.37], the
     prereg's factors)
  3. n for the race from section 8's formula, 15.7 (sigma/d)^2, at OPEN 6's
     25 % gap (d = 0.25 x holder mean, so sigma/d = CV / 0.25), from the CV
     point AND its upper bound
  4. learnability in the race's line-3 words on these seeds: holder > F-blind
     on how many of 5; holder > 2 x F on how many of 5; holder mean vs 2 x F
Outcome (the prereg's list, in order):
  WORLD_BROKEN      any home cell with relocations != meal_steps_alive
  RUNNABLE_500K     holder > 2 x F on >= 4 of 5 seeds
  TAKE_1M_OR_RETURN holder > 2 x F on <= 3 of 5 seeds
A cell not home or not `complete` is printed LOST, never filled; a lost holder
seed cannot be "> 2 x F", so it counts against >= 4 of 5 (the read says so).
F-blind lost -> no learnability line can be read: NO_FLOOR, said plainly.
F-blind late_rate == 0 -> "2 x F" is vacuous (ruling 164): flagged, and the
holder's absolute per-seed rates are the line the sitting reads.

Refuses (never reads): an unfrozen prereg; an arm other than H-bins16 /
F-blind; an H seed outside 3291-3295 or an F seed other than 3291 (the race's
seeds 3201-3220 must never be peeked at here); a second read (the output file
exists). Input: `j24_launch --variant spread export` cells,
`<chains>/cells/er_<arm>_s<seed>.json` (`j24_chain.er_cell`).

Built on synthetic cells only. Nothing here has read a real probe cell.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/eye_spread_probe.md"
CELLS = Path("/data/jack-logs/j38/spread/chains/cells")
H_SEEDS = (3291, 3292, 3293, 3294, 3295)
F_SEED = 3291
GAP = 0.25
N_COEF = 15.7


class Refused(Exception):
    pass


def prereg_frozen(path: Path = PREREG) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _check(cells: dict) -> None:
    extra = set(cells) - {"H-bins16", "F-blind"}
    if extra:
        raise Refused(f"unknown arms {sorted(extra)}")
    for s in cells.get("H-bins16", {}):
        if s not in H_SEEDS:
            raise Refused(f"H-bins16 seed {s} outside 3291-3295 (race seeds are never read here)")
    for s in cells.get("F-blind", {}):
        if s != F_SEED:
            raise Refused(f"F-blind seed {s} is not 3291")


def _home(c) -> bool:
    return bool(c and c.get("complete") and "late_rate" in c
                and not math.isnan(float(c["late_rate"])))


def cv_interval(sd: float, mean: float, df: int) -> tuple[float, float]:
    from scipy.stats import chi2
    lo = sd * math.sqrt(df / chi2.ppf(0.95, df))
    hi = sd * math.sqrt(df / chi2.ppf(0.05, df))
    return lo / mean, hi / mean


def n_race(cv: float) -> int:
    return int(math.ceil(N_COEF * (cv / GAP) ** 2))


def judge(cells: dict) -> dict:
    """Pure: no files, no freeze check."""
    _check(cells)
    H = cells.get("H-bins16", {})
    Fc = cells.get("F-blind", {}).get(F_SEED)
    rows, lost = [], []
    for arm, seeds in (("H-bins16", H_SEEDS), ("F-blind", (F_SEED,))):
        for s in seeds:
            c = cells.get(arm, {}).get(s)
            if not _home(c):
                lost.append(f"{arm}/s{s}")
                rows.append({"arm": arm, "seed": s, "LOST": True})
                continue
            rows.append({"arm": arm, "seed": s, "late_rate": float(c["late_rate"]),
                         "meals": int(c["meals"]), "relocations": int(c["relocations"]),
                         "meal_steps_alive": int(c.get("meal_steps_alive", c["meals"]))})
    out = {"rows": rows, "lost": lost}
    broken = [f"{r['arm']}/s{r['seed']}" for r in rows
              if not r.get("LOST") and r["relocations"] != r["meal_steps_alive"]]
    hr = {s: float(H[s]["late_rate"]) for s in H_SEEDS if _home(H.get(s))}
    if len(hr) >= 2:
        v = np.array(list(hr.values()))
        mean, sd = float(v.mean()), float(v.std(ddof=1))
        stats = {"holder_n": len(v), "holder_mean": mean, "holder_sd": sd}
        if mean > 0:
            cv = sd / mean
            lo, hi = cv_interval(sd, mean, len(v) - 1)
            stats.update(cv=cv, cv_90=[lo, hi], n_at_cv=n_race(cv), n_at_cv_upper=n_race(hi))
        else:
            stats.update(cv=None, why_no_cv="holder mean is 0: no CV, no n")
        out["spread"] = stats
    else:
        out["spread"] = {"holder_n": len(hr), "why_no_cv": "fewer than 2 holder seeds home"}
    if broken:
        return {**out, "outcome": "WORLD_BROKEN",
                "why": f"relocations != meal_steps_alive in {broken}: fix the world option before any race freeze"}
    if not _home(Fc):
        return {**out, "outcome": "NO_FLOOR",
                "why": "F-blind/s3291 is LOST: no learnability line can be read; spread printed only"}
    f = float(Fc["late_rate"])
    above_f = sum(1 for s in H_SEEDS if s in hr and hr[s] > f)
    above_2f = sum(1 for s in H_SEEDS if s in hr and hr[s] > 2 * f)
    learn = {"F": f, "above_F_of_5": above_f, "above_2F_of_5": above_2f,
             "holder_mean_vs_2F": [out["spread"].get("holder_mean"), 2 * f],
             "lost_holder_seeds_count_as_not_above": 5 - len(hr),
             "vacuous_2F": f == 0.0}
    if f == 0.0:
        learn["note"] = ("F-blind ate 0 late: '2 x F' is vacuous (ruling 164) — read the "
                         "holder's absolute per-seed rates: " +
                         ", ".join(f"s{s} {hr[s]:.3f}" for s in sorted(hr)))
    out["learnability"] = learn
    if above_2f >= 4:
        return {**out, "outcome": "RUNNABLE_500K",
                "why": f"holder > 2 x F on {above_2f}/5: race at 500k runnable as drafted; "
                       "n = max(20, n_at_cv_upper) capped by the price table — the sitting writes OPEN 5"}
    return {**out, "outcome": "TAKE_1M_OR_RETURN",
            "why": f"holder > 2 x F on {above_2f}/5 (<= 3): race at 500k would most likely be NOT JUDGED "
                   "by its line 3 — the sitting takes 1M, the half row at 1M, or returns the race"}


def load(cells_dir: Path) -> dict:
    cells: dict = {}
    for f in sorted(Path(cells_dir).glob("er_*_s*.json")):
        arm, _, seed = f.stem[3:].rpartition("_s")
        cells.setdefault(arm, {})[int(seed)] = json.loads(f.read_text())
    return cells


def read(cells_dir: Path = CELLS, prereg: Path = PREREG, out: Path | None = None) -> dict:
    if not prereg_frozen(prereg):
        raise Refused("prereg eye_spread_probe.md is not FROZEN: nothing is read")
    out = Path(out) if out else Path(cells_dir).parent / "spread_read.json"
    if out.exists():
        raise Refused(f"{out} exists: the probe is read ONCE")
    v = judge(load(cells_dir))
    out.write_text(json.dumps(v, indent=1) + "\n")
    return v


if __name__ == "__main__":
    try:
        print(json.dumps(read(Path(sys.argv[1]) if len(sys.argv) > 1 else CELLS), indent=1))
    except Refused as e:
        print(f"REFUSED: {e}")
        sys.exit(2)
