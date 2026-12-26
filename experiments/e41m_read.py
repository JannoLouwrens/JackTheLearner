"""J61's 1M reader (prereg/e4_d_1m.md): does the learned ray decoder D feed him better than the mouth-named eye H at 1,000,000 decisions?

Ten D-H pairs by world seed: five fresh (both flown on this page's pin), five whose H and blind Z are home from h_1m.md.
  1. D EATS AT 1M  D > 2 x home Z, late meals a finished life, on >= 4 of the five home seeds. If not, rule 2 is not read.
  2. D BEATS H / H BEATS D  mean of ln(D rate / H rate): exact sign flips over ten seeds, one-sided p <= 0.05 each way,
     AND the winner's late starvations, summed over the ten seeds, <= the other's (ruling 276: more food must not come with more starving).
Rate = meals per 1k decisions lived in 500k-1M, every life prorated. No meal at all counts as half of one, and is named.
Reads once; only a FROZEN page.    /data/venvs/jack-std/bin/python -m experiments.e41m_read
"""
import json
import math
import os
import sys
import time
from pathlib import Path

from experiments import h1m_read, j24_chain as jc
from experiments.l7 import Refused, frozen, rate
from experiments.l7r_read import flip_p
from experiments.stay_alive import starved
from experiments.pilot_b2 import E41M_FRESH as FRESH, H1M_SEEDS as HOME

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/e4_d_1m.md"
BASE = Path("/data/jack-logs/e4/1m")
SEEDS, T, LATE_FROM = HOME + FRESH, 1_000_000, 500_000
MULT, NEED, P_MAX = 2.0, 4, 0.05


def _take(files, want: set) -> tuple:
    out, bad, pins = {}, [], set()
    for f in files:
        raw = json.loads(Path(f).read_text())
        pins.add(raw.get("pin"))
        for r in raw["cells"].values():
            c = jc.s2_cell(r)
            k = (c["arm"], c["seed"])
            if k not in want or k in out:
                bad.append(f"{k}: unknown or twice")
            elif not c["complete"] or c["T"] != T or c["late_from"] != LATE_FROM:
                bad.append(f"{k} not whole at 1M: {str(r.get('error'))[-120:]}")
            else:
                out[k] = {"late": c["late_meals_per_life"], "rate": rate(r["lives"], LATE_FROM, T),
                          "starved": round(starved(r["lives"], LATE_FROM, T) * (T - LATE_FROM) / 1e5)}
    bad += [f"{k} not home" for k in sorted(want - set(out))]
    if len(pins) != 1:
        bad.append(f"{len(pins)} pins")
    return out, bad


def load(chains: Path, home: Path = h1m_read.CHAINS) -> dict:
    new, bad = _take(sorted(Path(chains).glob("e41m_s*.json")), {("D", s) for s in SEEDS} | {("H", s) for s in FRESH})
    old, worse = _take(sorted(Path(home).glob("h1m_s*.json")), {(a, s) for a in "HZ" for s in HOME})
    if bad + worse:
        raise Refused("; ".join((bad + worse)[:6]))
    return {**new, **old}


def judge(cells: dict) -> dict:
    named, x = [], {}
    for s in SEEDS:
        v = {a: cells[(a, s)]["rate"] for a in "DH"}
        for a in "DH":
            if v[a] <= 0:
                named.append(f"{a} s{s}: no late meal, counted as half of one")
                v[a] = 1000 * 0.5 / (T - LATE_FROM)
        x[s] = math.log(v["D"] / v["H"])
    late = {(a, s): cells[(a, s)]["late"] for a in "DZ" for s in HOME}
    named += [f"{a} s{s}: no finished late life, seed counted NOT eating" for (a, s), m in late.items() if not math.isfinite(m)]
    dead = {a: sum(cells[(a, s)]["starved"] for s in SEEDS) for a in "DH"}
    eats = sum(late[("D", s)] > MULT * late[("Z", s)] for s in HOME)         # nan compares False
    out = {"D_eats_of_5": eats, "named": named, "late_starvations": dead, "D_over_H": {s: round(math.exp(x[s]), 3) for s in SEEDS},
           "per_1k": {a: {s: round(cells[(a, s)]["rate"], 3) for s in SEEDS} for a in "DH"}}
    if eats < NEED:
        return dict(out, says=f"D IS NOT RELIABLE at 1M ({eats} of 5): D against H is not read")
    d = [x[s] for s in SEEDS]
    p = {"D over H": flip_p(d), "H over D": flip_p([-i for i in d])}
    says = "NOT TOLD APART at 1M: H stays the holder"
    for a, b in ("DH", "HD"):
        if p[f"{a} over {b}"] <= P_MAX:
            says = (f"{a} BEATS {b} at 1M" if dead[a] <= dead[b] else
                    f"{a} EATS MORE BUT STARVES MORE at 1M ({dead[a]} against {dead[b]}): neither beats the other, H stays the holder")
    half = {n: sum(x[s] for s in ss) / 5 for n, ss in (("home", HOME), ("fresh", FRESH))}
    if half["home"] * half["fresh"] < 0:
        says += " (THE OLD FIVE AND THE NEW FIVE POINT OPPOSITE WAYS)"
    return dict(out, says=says, p=p, D_over_H_mean=round(math.exp(sum(d) / 10), 3), halves={n: round(math.exp(m), 3) for n, m in half.items()})


def read(base: Path = BASE, prereg: Path = PREREG, home: Path = h1m_read.CHAINS) -> dict:
    if not frozen(prereg):
        raise Refused(f"{Path(prereg).name} is not FROZEN")
    once = Path(base) / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    out = dict(judge(load(Path(base) / "chains", home)), read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as h:
        h.write(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    try:
        print(json.dumps(read(), indent=1))
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(2)
