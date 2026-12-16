"""J57's ONE reader for E3 (a teacher's labels in the critic only, actor = e2c's eye H).

PLAN stage 2, part "Eye + Learning to eat", step 4. The bars are the prereg's "The bar"
section (`docs/research/prereg/e3_teacher_labels.md`, FROZEN `0ba8a7db`, ruling 228),
copied here in code, never moved:

  Seeds 3101-3105; every clause needs >= 4 of 5 (a lost seed is read at the n left:
  4 of 4 — the count is never lowered, a seed never swapped).
  Late = finished lives STARTING in [150k, 300k); tail = starting in [300k, 360k) (E3-A).
  - E3-A eats:        E3-A late > 2 x Z late.
  - The labels teach: E3-A late > 1.5 x max(H late, E3-X late).   (carries the test)
  - Control fails:    E3-X late <= 1.5 x H late. If it fails to fail, the read is VOID.
  - Survives leaving: E3-A tail >= 0.8 x E3-A late.
  - A run with no late life (or E3-A with no tail life, for the last clause) is refused by
    name; its seed counts as neither.

Comparison rows Z / H: seeds 3101-3103 from e2c's cells (FROZEN `08af3686`, NOT re-run);
3104-3105 from E3's own units 6-7 (`E2CM-Z/H/HY`, same cell names Z / H / HY).
Cells: `j24_launch --variant e3 export` -> /data/jack-logs/e3/chains/cells/ (`jc.s2_cell`).
Read ONCE, only when FROZEN and every cell is home.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e3_read [E3_CELLS] [E2C_CELLS]
"""
import json
import math
import sys
import time
from pathlib import Path

from experiments import stage2_read as R

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/e3_teacher_labels.md"
E3_CELLS = Path("/data/jack-logs/e3/chains/cells")
E2C_CELLS = Path("/data/jack-logs/e2c/chains/cells")
READS = Path("/data/jack-logs/e3/reads.jsonl")
SEEDS = (3101, 3102, 3103, 3104, 3105)
E2C_SEEDS = (3101, 3102, 3103)            # Z / H rows taken from e2c, never re-run
OWN_CMP_SEEDS = (3104, 3105)              # Z / H rows from E3's own units 6-7
LATE_FROM, LATE_TO, TAIL_TO = 150_000, 300_000, 360_000
T = {"Z": 300_000, "H": 300_000, "E3-X": 300_000, "E3-A": 360_000}
EATS_MULT, TEACH_MULT, CONTROL_MULT, TAIL_MULT = 2.0, 1.5, 1.5, 0.8
NEED = 4                                  # ">= 4 of 5" (ruling 228); never lowered for a lost seed


def _frozen(path: Path) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _late(rec, arm: str, seed: int):
    """(late meals a life, tail meals a life or None, refusal or None)."""
    if rec is None:
        return None, None, f"{arm} s{seed}: missing"
    if not rec.get("complete"):
        return None, None, f"{arm} s{seed}: not whole"
    if int(rec.get("T") or 0) != T[arm]:
        return None, None, f"{arm} s{seed}: T {rec.get('T')} != {T[arm]:,}"
    if int(rec.get("late_from", -1)) != LATE_FROM:
        return None, None, f"{arm} s{seed}: late counted from {rec.get('late_from')}, not {LATE_FROM:,}"
    if arm.startswith("E3-") and rec.get("late_to") != LATE_TO:
        return None, None, f"{arm} s{seed}: late ends at {rec.get('late_to')}, not {LATE_TO:,}"
    v = float(rec.get("late_meals_per_life", float("nan")))
    if not math.isfinite(v) or int(rec.get("late_lives", 0) or 0) < 1:
        return None, None, f"{arm} s{seed}: no finished life starts in the late half (S21)"
    tail = None
    if arm == "E3-A":
        tv = float(rec.get("tail_meals_per_life", float("nan")))
        tail = tv if math.isfinite(tv) and int(rec.get("tail_lives", 0) or 0) >= 1 else None
    return v, tail, None


def judge(e3: dict, e2c: dict) -> dict:
    """e3 / e2c: stage2_read.load() dicts {arm: {seed: cell}}."""
    for name, cells, allowed in (("e3", e3, {"E3-A", "E3-X", "Z", "H", "HY"}),
                                 ("e2c", e2c, {"Z", "H", "HY"})):
        unknown = sorted(set(cells) - allowed)
        if unknown:
            raise R.Refused(f"{name}: unknown arms {unknown}")
    for arm in ("E3-A", "E3-X"):
        off = sorted(s for s in e3.get(arm, {}) if s not in SEEDS)
        if off:
            raise R.Refused(f"E3 {arm}: seeds outside 3101-3105: {off}")
    for arm in ("Z", "H", "HY"):
        if any(s not in OWN_CMP_SEEDS for s in e3.get(arm, {})):
            raise R.Refused(f"E3 {arm}: comparison rows on 3101-3103 are e2c's, never re-run")
    out = {"per_seed": {}, "refused": [], "counts": {}}
    n = {"eats": 0, "teaches": 0, "control_fails": 0, "survives": 0}
    for s in SEEDS:
        src = e2c if s in E2C_SEEDS else e3
        vals, row = {}, {}
        for arm, cells in (("Z", src), ("H", src), ("E3-X", e3), ("E3-A", e3)):
            v, tail, why = _late(cells.get(arm, {}).get(s), arm, s)
            if why:
                out["refused"].append(why)
            vals[arm] = v
            if arm == "E3-A":
                row["tail"] = tail
        row.update({k: vals[k] for k in vals})
        a, x, h, z = vals["E3-A"], vals["E3-X"], vals["H"], vals["Z"]
        row["eats"] = a is not None and z is not None and a > EATS_MULT * z
        row["teaches"] = a is not None and x is not None and h is not None and a > TEACH_MULT * max(h, x)
        row["control_fails"] = x is not None and h is not None and x <= CONTROL_MULT * h
        if a is not None and row["tail"] is None:
            out["refused"].append(f"E3-A s{s}: no finished life starts in the tail (300k-360k)")
        row["survives"] = a is not None and row["tail"] is not None and row["tail"] >= TAIL_MULT * a
        for k in n:
            n[k] += bool(row[k])
        out["per_seed"][s] = row
    out["counts"] = n
    c = {k: v >= NEED for k, v in n.items()}
    out["clauses"] = c
    if not c["control_fails"]:
        branch = "VOID: E3-X did not fail — the gain is width / the extra channels, not the labels"
    elif c["teaches"] and c["eats"] and c["survives"]:
        branch = "teaches: E3-A is B's training rig on H in the race draft"
    elif c["teaches"] and c["eats"]:
        branch = "tail falls: he leaned on the teacher — NOT credited (philosophy 2)"
    elif c["teaches"]:
        branch = "teaches but does not eat (> 2 x Z): NOT credited"
    elif c["eats"]:
        branch = "eats but does not teach: H stands alone as the race-eye; the teacher is closed"
    else:
        branch = "does not teach: labels in the critic do not help B on H"
    out["branch"] = branch
    out["credited"] = branch.startswith("teaches:")
    return out


def read(e3_dir: Path = None, e2c_dir: Path = None, prereg: Path = None, reads: Path = READS) -> dict:
    prereg = prereg or PREREG
    if not _frozen(prereg):
        raise R.Refused(f"{prereg.name} is not FROZEN: nothing is judged")
    if reads and reads.exists() and reads.read_text().strip():
        raise R.Refused(f"E3 was already read once ({reads}); a second read is a sitting's line")
    e3_dir, e2c_dir = Path(e3_dir or E3_CELLS), Path(e2c_dir or E2C_CELLS)
    e3 = R.load(e3_dir) if e3_dir.exists() else {}
    out = judge(e3, R.load(e2c_dir))
    gone = [r for r in out["refused"] if r.endswith(": missing")]
    if gone:   # a cell not home is not yet run — never burn the once
        raise R.Refused(f"E3 is not home ({len(gone)} cells missing, e.g. {gone[0]}): "
                        "nothing is judged and the read-once is untouched")
    out.update(read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               cells=[str(e3_dir), str(e2c_dir)])
    if reads:
        reads.parent.mkdir(parents=True, exist_ok=True)
        with reads.open("a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


def main(argv):
    try:
        out = read(Path(argv[0]) if argv else None, Path(argv[1]) if len(argv) > 1 else None)
    except R.Refused as e:
        print(f"REFUSED: {e}")
        return 2
    for s, r in out["per_seed"].items():
        print(f"  s{s}: A {r['E3-A']} (tail {r['tail']})  X {r['E3-X']}  H {r['H']}  Z {r['Z']}"
              f"  -> eats {r['eats']} teaches {r['teaches']} control_fails {r['control_fails']}"
              f" survives {r['survives']}")
    for k, v in out["counts"].items():
        print(f"{k}: {v} of 5 (need {NEED}) -> {out['clauses'][k]}")
    for r in out["refused"]:
        print("refused:", r)
    print("BRANCH:", out["branch"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
