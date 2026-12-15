"""J53's ONE reader for e2b (why seeing made B worse than blind) and e2c (MouthEye).

PLAN stage 2, part "Eye + His brain", step 1 -> 4 (an instrument check; names no brain).
The bars are the preregs' "The bar" sections, copied here in code, never moved:

  `docs/research/prereg/e2b_why_blind.md` (arms Z / N / NB / S) and
  `docs/research/prereg/e2c_mouth_eye.md` (arms Z / H / HY, "e2b's bar"):
  Per run: late meals a life, a late life STARTING at >= 150,000 decisions (T 300k).
  - An arm "eats":  late meals a life > 2 x its seed's Z, on >= 2 of 3 seeds.
  - An arm "harms": late meals a life < 0.5 x its seed's Z, on >= 2 of 3 seeds.
  - A run with no late life is refused by name (S21); its seed counts as neither.
  - e2c only: H is credited only if H eats AND HY does not eat.
  - Anything else -> "neither"; no extension without a sitting.

Cells: `j24_launch --variant e2b|e2c export` -> /data/jack-logs/<v>/chains/cells/
s2_<arm>_s<seed>.json (`jc.s2_cell`, late from `jc.E2B_LATE_FROM`; `stage2_read.load`).
A refused run (missing, not whole, not 300k, late counted from the wrong decision,
no late life) is named, never invented. Read ONCE a variant, and only when FROZEN.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e2b_read e2b|e2c [CELLS_DIR]
"""
import json
import math
import sys
import time
from pathlib import Path

from experiments import stage2_read as R

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (3101, 3102, 3103)
T = 300_000
LATE_FROM = 150_000
EATS_MULT = 2.0               # "eats": > 2 x Z
HARMS_MULT = 0.5              # "harms": < 0.5 x Z
NEED = 2                      # ">= 2 of 3 seeds"
FLOOR = "Z"
VARIANTS = {
    "e2b": {"prereg": ROOT / "docs/research/prereg/e2b_why_blind.md",
            "cells": Path("/data/jack-logs/e2b/chains/cells"),
            "reads": Path("/data/jack-logs/e2b/reads.jsonl"), "arms": ("N", "NB", "S")},
    "e2c": {"prereg": ROOT / "docs/research/prereg/e2c_mouth_eye.md",
            "cells": Path("/data/jack-logs/e2c/chains/cells"),
            "reads": Path("/data/jack-logs/e2c/reads.jsonl"), "arms": ("H", "HY")},
}


def _frozen(path: Path) -> bool:
    """The first `**STATUS:` line begins `**STATUS: FROZEN` (a DRAFT line refuses)."""
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def _late(runs: dict, seed: int, arm: str):
    """The run's late meals a life, or the reason it is refused."""
    rec = runs.get(seed)
    if rec is None:
        return None, f"{arm} s{seed}: missing"
    if not rec.get("complete"):
        return None, f"{arm} s{seed}: not whole"
    if rec.get("T") is not None and int(rec["T"]) != T:
        return None, f"{arm} s{seed}: T {rec['T']} != {T:,}"
    if int(rec.get("late_from", -1)) != LATE_FROM:
        return None, f"{arm} s{seed}: late counted from {rec.get('late_from')}, not {LATE_FROM:,}"
    v = float(rec.get("late_meals_per_life", float("nan")))
    if not math.isfinite(v) or int(rec.get("late_lives", 0) or 0) < 1:
        return None, f"{arm} s{seed}: no finished life starts in the late half (S21)"
    return v, None


def judge(cells: dict, variant: str) -> dict:
    arms = VARIANTS[variant]["arms"]
    unknown = sorted(set(cells) - {FLOOR, *arms})
    if unknown:
        raise R.Refused(f"{variant}: unknown arms {unknown}")
    for arm, runs in cells.items():
        off = sorted(s for s in runs if s not in SEEDS)
        if off:
            raise R.Refused(f"{arm}: seeds outside 3101-3103: {off}")
    out = {"variant": variant, "arms": {}, "refused": [], "Z": {}}
    zs = {}
    for s in SEEDS:
        zs[s], rz = _late(cells.get(FLOOR, {}), s, FLOOR)
        out["Z"][s] = zs[s]
        if rz:
            out["refused"].append(rz)
    for arm in arms:
        per, eats, harms = {}, 0, 0
        for s in SEEDS:
            v, rv = _late(cells.get(arm, {}), s, arm)
            if rv:
                out["refused"].append(rv)
            if rv or zs[s] is None:
                per[s] = {"v": v, "Z": zs[s], "call": "refused"}
                continue
            z = zs[s]
            call = ("eats" if v > EATS_MULT * z else "harms" if v < HARMS_MULT * z
                    else "neither")
            eats += call == "eats"
            harms += call == "harms"
            per[s] = {"v": v, "Z": z, "ratio": (v / z) if z > 0 else float("inf"), "call": call}
        verdict = "eats" if eats >= NEED else "harms" if harms >= NEED else "neither"
        out["arms"][arm] = {"verdict": verdict, "eats": eats, "harms": harms, "per_seed": per}
    if variant == "e2c":
        h, hy = out["arms"]["H"]["verdict"], out["arms"]["HY"]["verdict"]
        out["H_credited"] = h == "eats" and hy != "eats"
    return out


def read(variant: str, cells_dir: Path = None, prereg: Path = None, reads: Path = None) -> dict:
    if variant not in VARIANTS:
        raise R.Refused(f"unknown variant {variant!r}: e2b or e2c")
    v = VARIANTS[variant]
    prereg = prereg or v["prereg"]
    cells_dir = Path(cells_dir or v["cells"])
    reads = v["reads"] if reads is None else reads
    if not _frozen(prereg):
        raise R.Refused(f"{prereg.name} is not FROZEN: nothing is judged")
    if reads and reads.exists() and reads.read_text().strip():
        raise R.Refused(f"{variant} was already read once ({reads}); a second read is a sitting's line")
    out = judge(R.load(cells_dir), variant)
    gone = [r for r in out.get("refused", []) if str(r).endswith(": missing")]
    if gone:   # 12-15: a cell not home is not yet run, not a refused run — never burn the once
        raise R.Refused(f"{variant} is not home ({len(gone)} cells missing, e.g. {gone[0]}): "
                        "nothing is judged and the read-once is untouched")
    out.update(read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cells=str(cells_dir))
    if reads:
        reads.parent.mkdir(parents=True, exist_ok=True)
        with reads.open("a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    try:
        out = read(argv[0], Path(argv[1]) if len(argv) > 1 else None)
    except R.Refused as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"{out['variant']}: Z (the floor) late meals a life by seed: {out['Z']}")
    for arm, a in out["arms"].items():
        for s, p in a["per_seed"].items():
            print(f"  {arm} s{s}: {p['v']} vs Z {p['Z']} -> {p['call']}"
                  + (f"  (x{p['ratio']:.3f}; eats > {EATS_MULT}, harms < {HARMS_MULT})"
                     if "ratio" in p else ""))
        print(f"{arm}: {a['verdict'].upper()}  (eats {a['eats']}, harms {a['harms']} of 3)")
    for r in out["refused"]:
        print("refused:", r)
    if "H_credited" in out:
        print(f"H credited (H eats AND HY does not): {out['H_credited']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
