"""J61's repeat: does E4-D (the shared ray decoder on the raw named rays) feed brain B again, on five fresh seeds?
(prereg/e4_d_repeat.md.) Late meals a life as e4b_read counts them: finished lives STARTING >= 150,000 of 300,000.

  eats       D > 2 x its own seed's fresh blind row Z, on >= 4 of 5 seeds
  sees       D > 2 x its own seed's noise twin D-N,    on >= 4 of 5
  twin eats  D-N > 2 x Z,                              on >= 3 of 5   (then the filter, not the food, feeds him)
  REPEATS    <=> eats and sees and not twin eats.
A run with no finished late life is named and wins no clause. Beside, deciding nothing: H > 2 x Z, D > H, late meals per 1k
decisions with every life prorated (LESSONS 7b). Reads once; only a FROZEN page; every cell whole, on one pin.

    /data/venvs/jack-std/bin/python -m experiments.e4r_read
"""
import json
import os
import sys
import time
from pathlib import Path

from experiments import e2b_read as E
from experiments import j24_chain as jc
from experiments.b_late_rate_probe import probe
from experiments.pilot_b2 import E4R_SEEDS as SEEDS

PREREG = E.ROOT / "docs/research/prereg/e4_d_repeat.md"
BASE = Path("/data/jack-logs/e4/r")
ARMS = ("D", "D-N", "Z", "H")
MULT, NEED, TWIN_NEED = 2.0, 4, 3
Refused = E.R.Refused


def load(chains: Path) -> dict:
    want = {(a, s) for a in ARMS for s in SEEDS}
    out, bad, pins = {}, [], set()
    for f in sorted(Path(chains).glob("e4r_s*.json")):
        raw = json.loads(f.read_text())
        pins.add(raw.get("pin"))
        for rec in raw["cells"].values():
            c = jc.s2_cell(rec)
            key = (c["arm"], int(c["seed"]))
            if key not in want or key in out:
                bad.append(f"{key} unknown or twice ({f.name})")
            elif not c["complete"] or c["T"] != E.T or c["late_from"] != E.LATE_FROM:
                bad.append(f"{key[0]} s{key[1]} not whole: {str(rec.get('error'))[:120]}")
            else:
                c["rate"] = probe(rec)["late_rate_per_1k"]
                out[key] = c
    bad += [f"{a} s{s} not home" for a, s in sorted(want - set(out))]
    if len(pins) > 1:
        bad.append(f"units ran on {len(pins)} pins")
    if bad:
        raise Refused("; ".join(bad))
    return out


def judge(cells: dict) -> dict:
    n = dict(eats=0, sees=0, twin_eats=0, H_eats=0, D_over_H=0)
    per, named = {}, []
    for s in SEEDS:
        v = {}
        for a in ARMS:
            v[a], bad = E._late({s: cells[(a, s)]}, s, a)
            named += [bad] if bad else []
        over = lambda a, b, m: v[a] is not None and v[b] is not None and v[a] > m * v[b]
        n["eats"] += over("D", "Z", MULT)
        n["sees"] += over("D", "D-N", MULT)
        n["twin_eats"] += over("D-N", "Z", MULT)
        n["H_eats"] += over("H", "Z", MULT)
        n["D_over_H"] += over("D", "H", 1.0)
        per[s] = {"late_meals_a_life": v, "per_1k": {a: cells[(a, s)].get("rate") for a in ARMS}}
    yes = n["eats"] >= NEED and n["sees"] >= NEED and n["twin_eats"] < TWIN_NEED
    return {"says": "REPEATS: he eats by the learned ray decoder at 300k" if yes else "DOES NOT REPEAT at 300k",
            "repeats": bool(yes), "seeds_of_5": n, "per_seed": per, "named": named}


def read(base: Path = BASE, prereg: Path = PREREG) -> dict:
    if not E._frozen(Path(prereg)):
        raise Refused(f"{Path(prereg).name} is not FROZEN")
    reads = Path(base) / "reads.jsonl"
    if reads.exists():
        raise Refused(f"already read once: {reads}")
    out = dict(judge(load(Path(base) / "chains")), read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    fd = os.open(reads, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


if __name__ == "__main__":
    try:
        print(json.dumps(read(), indent=1))
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(2)
