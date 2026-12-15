"""J52 / forge round 3 READER: rung M (P2, P6 vs B+K1, its lr-0 twin, yardstick C5)
and, beside it, P7's rung-S side line. Each part is read ONCE, by the frozen spec.

Thin by design: the judge is `forge.climb` (locked, untouched). This file turns unit
files into the rows climb() reads and applies the spec's rules in this order:

  rung M  (r3_s<unit>.json, j24_launch --variant r3)
    1. refuse unless rounds/r3/spec.json exists and its status begins "FROZEN";
       refuse if the metric code on disk differs from outcome.metric_sha256;
       refuse a cell outside pilot_b2.r3_cells() or a cell in two files.
    2. not all 50 cells home -> NOT HOME, nothing read, no receipt.
    3. the ruler (spec "ruler"): B+K1's mean late sustained rate at M < 0.398
       -> NOT JUDGED, no arm read, climb() never called.
    4. climb(spec, S rows + M rows, "M"); S rows are r2's HOME rows rebuilt by
       r2_read.rows_from_units (NOT re-run) so climb names M's entrants and the
       yardstick by its own rule.
  side line P7  (r3s_s<unit>.json, j24_launch --variant r3s)
    passes iff P7's mean on 1451-1455 at 300k is STRICTLY above r2's B+K1 mean AND
    its lr-0 twin mean AND C5's mean on the same seeds (equal never passes). It
    never enters climb() and never moves M's entrants or verdict.

Score = metric.sustained_rate(lives, T, 0.5) (frozen hash). Tiebreak = late meals a
life (lives starting >= T/2, ending <= T). Per the spec's "crash" line, a crashed,
errored, NaN, short or CUT run scores 0 and counts against its arm (noted by name).
Cost = the unit's kernel duration split evenly over its cells.

Writes nothing in the repo or ledger. The only write is the read-once receipt under
/data/jack-logs/forge/r3/ (reads_M.jsonl, reads_side.jsonl): a second read of a part
is refused — that is a sitting's line.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.forge.r3_read
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
import time
from pathlib import Path

from experiments.forge import Refused, climb
from experiments.forge.metric import metric_hash, sustained_rate
from experiments.forge.r2_read import rows_from_units as r2_rows

HERE = Path(__file__).resolve().parent
SPEC = HERE / "rounds" / "r3" / "spec.json"
LOGS = Path("/data/jack-logs/forge")
M_DIR = LOGS / "r3" / "chains"
SIDE_DIR = LOGS / "r3" / "side_S" / "chains"
S_DIR = LOGS / "r2" / "chains"
READS_M = LOGS / "r3" / "reads_M.jsonl"
READS_SIDE = LOGS / "r3" / "reads_side.jsonl"

T_M, T_S = 1_000_000, 300_000
RULER_M = 0.398                     # spec "ruler": half of J32's 0.795 at 1M
ARM_ID = {"R3-BK1": "B+K1", "R3-BK1-lr0": "B+K1-lr0", "R3-P2": "P2", "R3-P6": "P6",
          "R3-C5": "C5", "R3S-P7": "P7"}
SIDE_AGAINST = ("B+K1", "B+K1-lr0", "C5")


def _late_meals(lives, T) -> float:
    t, ms = 0, []
    for l in lives:
        if l["cause"] != "unfinished" and t >= T // 2 and t + l["decisions"] <= T:
            ms.append(l["floor_meals"] + l["apples"])
        t += l["decisions"]
    return sum(ms) / len(ms) if ms else 0.0


def score(name: str, rec: dict, T: int):
    """(score, tiebreak, note). Spec 'crash': crashed / NaN / cut -> 0, counts against."""
    lives = rec.get("lives") or []
    if rec.get("cut"):
        return 0.0, 0.0, f"{name}: CUT, not home whole -> scores 0 (spec 'crash' line)"
    if (rec.get("error") or int(rec.get("rc", 0) or 0) != 0
            or sum(int(l["decisions"]) for l in lives) != T):
        return 0.0, 0.0, f"{name}: crashed / errored / not {T:,} decisions -> scores 0"
    lv = [(l["decisions"], l["cause"] == "capped", l["intake"], l["basal_drain"])
          for l in lives if l["cause"] != "unfinished"]
    v = sustained_rate(lv, T, 0.5)
    if not math.isfinite(v):
        return 0.0, 0.0, f"{name}: score not finite -> 0"
    return v, _late_meals(lives, T), None


def rows_from(files, named: set, rung: str, T: int, frozen: str):
    rows, notes, seen = [], [], set()
    for f in files:
        d = json.loads(Path(f).read_text())
        cells = d["cells"]
        kh = float(d.get("kernel", {}).get("duration_s", 0.0)) / 3600 / max(len(cells), 1)
        for name, rec in cells.items():
            if name not in named:
                raise Refused(f"r3_read: cell {name!r} ({Path(f).name}) is not a cell of this part")
            if name in seen:
                raise Refused(f"r3_read: cell {name!r} in two files")
            seen.add(name)
            arm, seed = name.rsplit("_s", 1)
            v, tb, note = score(name, rec, T)
            if note:
                notes.append(note)
            rows.append({"arm": ARM_ID[arm], "rung": rung, "seed": int(seed),
                         "metric_sha256": frozen, "score": v, "tiebreak": tb,
                         "kernel_hours": kh, "core_hours": 0.0})
    return rows, notes, seen


def _gate(spec: dict, code_hash, reads: Path, part: str) -> str:
    if not str(spec.get("status", "")).startswith("FROZEN"):
        raise Refused("r3's spec is not FROZEN: nothing is judged")
    frozen = spec["outcome"]["metric_sha256"]
    if (metric_hash() if code_hash is None else code_hash) != frozen:
        raise Refused("metric code on disk differs from the spec's frozen hash")
    if reads and reads.exists() and reads.read_text().strip():
        raise Refused(f"r3 {part} was already read once ({reads}); a second read is a sitting's line")
    return frozen


def _receipt(reads: Path, out: dict) -> None:
    if reads:
        reads.parent.mkdir(parents=True, exist_ok=True)
        with reads.open("a") as fh:
            fh.write(json.dumps(out, default=str) + "\n")


def read_m(spec: dict, m_files, s_files, *, code_hash=None, reads: Path = READS_M) -> dict:
    from experiments.pilot_b2 import r3_cells
    frozen = _gate(spec, code_hash, reads, "rung M")
    named = {f"{a}_s{s}" for a, s in r3_cells()}
    m_rows, notes, seen = rows_from(m_files, named, "M", T_M, frozen)
    if seen != named:
        return {"part": "M", "status": "NOT HOME", "home": len(seen), "of": len(named)}
    s_rows = r2_rows(s_files, frozen)
    base = [r["score"] for r in m_rows if r["arm"] == spec["baseline"]]
    bm = st.mean(base)
    out = {"part": "M", "baseline_mean": bm, "ruler": RULER_M, "zero_scored": notes,
           "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if bm < RULER_M:
        out["status"] = "NOT JUDGED (ruler)"
    else:
        c = climb(spec, s_rows + m_rows, "M", code_hash=code_hash)
        out.update(status=c.status, entrants=c.entrants, yardstick=c.yardstick,
                   climbers=c.climbers, means=c.means, tiebreaks=getattr(c, "tiebreaks", {}),
                   control_mean=c.control_mean, reasons=c.reasons, spent=c.spent)
    _receipt(reads, out)
    return out


def read_side(spec: dict, side_files, s_files, *, code_hash=None,
              reads: Path = READS_SIDE) -> dict:
    from experiments.pilot_b2 import r3s_cells
    frozen = _gate(spec, code_hash, reads, "side line P7")
    seeds = spec["side_S"]["P7"]["seeds"]
    named = {f"{a}_s{s}" for a, s in r3s_cells()}
    if {int(n.rsplit("_s", 1)[1]) for n in named} != set(seeds):
        raise Refused("r3s_cells() seeds differ from the spec's side_S.P7 seeds")
    rows, notes, seen = rows_from(side_files, named, "S", T_S, frozen)
    if seen != named:
        return {"part": "side_S.P7", "status": "NOT HOME", "home": len(seen), "of": len(named)}
    ref = {}
    for r in r2_rows(s_files, frozen):
        if r["seed"] in seeds:
            ref.setdefault(r["arm"], {})[r["seed"]] = r["score"]
    for a in SIDE_AGAINST:
        if set(ref.get(a, {})) != set(seeds):
            raise Refused(f"r2's home rows for {a} do not cover seeds {seeds}")
    means = {a: st.mean(ref[a].values()) for a in SIDE_AGAINST}
    p7 = st.mean(r["score"] for r in rows)
    beats = {a: p7 > m for a, m in means.items()}
    out = {"part": "side_S.P7", "status": "PASSES" if all(beats.values()) else "FAILS",
           "P7_mean": p7, "against": means, "strictly_above": beats,
           "P7_by_seed": {r["seed"]: r["score"] for r in rows}, "zero_scored": notes,
           "read_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _receipt(reads, out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(SPEC))
    a = ap.parse_args(argv)
    if not Path(a.spec).exists():
        print(f"REFUSED: {a.spec} does not exist (r3 not frozen)")
        return 2
    spec = json.loads(Path(a.spec).read_text())
    s_files = sorted(glob.glob(str(S_DIR / "r2_s*.json")))
    rc = 0
    for name, fn, d, pat in (("rung M", read_m, M_DIR, "r3_s*.json"),
                             ("side line P7", read_side, SIDE_DIR, "r3s_s*.json")):
        try:
            out = fn(spec, sorted(glob.glob(str(d / pat))), s_files)
        except Refused as e:
            print(f"{name}: REFUSED: {e}")
            rc = 2
            continue
        print(f"{name}:", json.dumps(out, indent=1, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
