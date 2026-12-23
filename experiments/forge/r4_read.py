"""J64 / forge round 4 READER (rounds/r4/spec.json, rulings 243 / 264). Two reads, each taken ONCE:

  S      r4_s<unit>.json (j24_launch --variant r4), all 50 cells home: the ruler (B+K1's mean late sustained rate < 0.225 -> NOT
         JUDGED), then `forge.climb` unchanged. A climb names nothing: it BUYS the rerun. C5 is plain variation and buys nothing.
  rerun  r4r_s<unit>.json: the climbers of the S receipt and B+K1 on 1481-1500, judged on those seeds alone by r4_power.perm_p,
         p <= 0.05 / climbers. Only this names an arm.

Scores are r3's (`r3_read.score`, the frozen metric; a crashed, cut or short run scores 0 and is named). Refused: a spec that is not
FROZEN, moved metric code, a missing or broken judge lock, a foreign or doubled cell, a second read.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.forge.r4_read [S|rerun]
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

from experiments.forge import Refused, check_lock, climb
from experiments.forge.metric import metric_hash
from experiments.forge.r3_read import score
from experiments.forge.r4_power import ALPHA, new_arms, perm_p

ROUND = Path(__file__).resolve().parent / "rounds" / "r4"
LOGS = Path("/data/jack-logs/forge/r4")
RULER = 0.225                       # spec "ruler": half of the seat holder's 0.449 on file
T975 = {9: 2.262, 19: 2.093}        # Student's t, two-sided 95 %
ARM_ID = {"R4-BK1": "B+K1", "R4-BK1-lr0": "B+K1-lr0", "R4-P6": "P6", "R4-K1R": "K1-R", "R4-C5": "C5"}
RUN_ID = {v: k for k, v in ARM_ID.items()}


def gate(spec: dict, receipt: Path, lock_dir=ROUND) -> str:
    if not str(spec.get("status", "")).startswith("FROZEN"):
        raise Refused("r4's spec is not FROZEN: nothing is judged")
    if metric_hash() != spec["outcome"]["metric_sha256"]:
        raise Refused("metric code on disk differs from the spec's frozen hash")
    if lock_dir is not None:
        check_lock(lock_dir)
    if receipt.exists():
        raise Refused(f"already read once ({receipt}); a second read is a sitting's line")
    return spec["outcome"]["metric_sha256"]


def rows_of(files, named: set, T: int, frozen: str):
    """-> (rows for climb(), notes on zero-scored cells) or (None, how many are home)."""
    rows, notes, seen = [], [], set()
    for f in files:
        d = json.loads(Path(f).read_text())
        kh = float(d.get("kernel", {}).get("duration_s", 0.0)) / 3600 / max(len(d["cells"]), 1)
        for name, rec in d["cells"].items():
            if name not in named:
                raise Refused(f"r4_read: {name!r} ({Path(f).name}) is not a cell of this read")
            if name in seen:
                raise Refused(f"r4_read: {name!r} in two files")
            seen.add(name)
            arm, seed = name.rsplit("_s", 1)
            v, tb, note = score(name, rec, T)
            notes += [note] if note else []
            rows.append({"arm": ARM_ID[arm], "rung": "S", "seed": int(seed), "metric_sha256": frozen,
                         "score": v, "tiebreak": tb, "kernel_hours": kh, "core_hours": 0.0})
    return (rows, notes) if seen == named else (None, len(seen))


def by_arm(rows) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r["arm"], {})[r["seed"]] = r["score"]
    return out


def gaps(rows, base: str) -> dict:
    """Beside: each arm's same-seed gap to the seat, mean and 95 % interval."""
    arms = by_arm(rows)
    out = {}
    for a, v in arms.items():
        if a != base:
            g = [v[s] - arms[base][s] for s in sorted(v)]
            half = T975[len(g) - 1] * st.stdev(g) / len(g) ** 0.5
            out[a] = {"mean": round(st.mean(g), 4), "ci95": [round(st.mean(g) - half, 4), round(st.mean(g) + half, 4)]}
    return out


def keep(receipt: Path, out: dict) -> dict:
    out["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(out, indent=1) + "\n")
    return out


def read_s(spec: dict, files, receipt: Path, lock_dir=ROUND) -> dict:
    frozen = gate(spec, receipt, lock_dir)
    S, base = spec["rungs"]["S"], spec["baseline"]
    named = {f"{RUN_ID[a]}_s{s}" for a in [*S["arms"], *spec["twins"]] for s in S["seeds"]}
    rows, notes = rows_of(files, named, S["decisions"], frozen)
    if rows is None:
        return {"read": "S", "status": "NOT HOME", "home": notes, "of": len(named)}
    seat = st.mean(by_arm(rows)[base].values())
    out = {"read": "S", "seat_mean": seat, "ruler": RULER, "zero_scored": notes}
    if seat < RULER:
        return keep(receipt, dict(out, status="NOT JUDGED (ruler)", buys_rerun=[]))
    c = climb(spec, rows, "S")
    new = [a for a in c.climbers if a in new_arms(spec)]
    says = ("STOPPED: over budget" if c.status != "OK" else
            f"WORTH A RERUN, nothing named: {', '.join(new)}" if new else "NO CLIMB: K1 keeps the seat, round closed")
    return keep(receipt, dict(out, status=c.status, says=says, buys_rerun=new, climbers=c.climbers, means=c.means,
                              late_meals=c.tiebreaks, reasons=c.reasons, spent=c.spent, beside_paired_gap=gaps(rows, base)))


def read_rerun(spec: dict, files, s_receipt: Path, receipt: Path, lock_dir=ROUND) -> dict:
    frozen = gate(spec, receipt, lock_dir)
    if not s_receipt.exists():
        raise Refused("the rerun is read only after rung S")
    first = json.loads(s_receipt.read_text())
    up, base, R = first["buys_rerun"], spec["baseline"], spec["rerun"]
    if not up:
        raise Refused("rung S bought no rerun")
    named = {f"{RUN_ID[a]}_s{s}" for a in [base, *up] for s in R["seeds"]}
    rows, notes = rows_of(files, named, R["decisions"], frozen)
    if rows is None:
        return {"read": "rerun", "status": "NOT HOME", "home": notes, "of": len(named)}
    arms = {a: np.array([v[s] for s in R["seeds"]]) for a, v in by_arm(rows).items()}
    kh = first["spent"]["kernel_hours"] + sum(r["kernel_hours"] for r in rows)
    out = {"read": "rerun", "means": {a: float(v.mean()) for a, v in arms.items()}, "zero_scored": notes,
           "kernel_hours_round": round(kh, 1), "over_budget": kh > spec["budget"]["kernel_hours"],
           "beside_paired_gap": gaps(rows, base)}
    if arms[base].mean() < RULER:
        return keep(receipt, dict(out, status="NOT JUDGED (ruler)", better_than_the_seat=[]))
    p = {a: float(perm_p(arms[a], arms[base], np.random.default_rng(0), 20_000)) for a in up}
    return keep(receipt, dict(out, status="OK", p=p, line=ALPHA / len(up),
                              better_than_the_seat=[a for a in up if p[a] <= ALPHA / len(up)]))


def main(argv) -> int:
    spec = json.loads((ROUND / "spec.json").read_text())
    try:
        if argv[:1] == ["rerun"]:
            out = read_rerun(spec, sorted((LOGS / "rerun" / "chains").glob("r4r_s*.json")), LOGS / "read_S.json", LOGS / "read_rerun.json")
        else:
            out = read_s(spec, sorted((LOGS / "chains").glob("r4_s*.json")), LOGS / "read_S.json")
    except Refused as e:
        print("REFUSED:", e)
        return 2
    print(json.dumps(out, indent=1))
    return 3 if out["status"] == "NOT HOME" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
