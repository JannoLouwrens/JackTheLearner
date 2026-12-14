"""J49 E2's ONE reader: does B still eat when the eye is not handed kinds?

PLAN stage 2, part "His brain + Eye", step 1 -> 4 (a prior for the race itself).
The bar is `docs/research/prereg/e2_unlabelled_eye.md` "The bar", FROZEN
2026-12-09 15:30 (`d888730c`), copied here verbatim in code, never moved:

  Per run: late meals a life (lives starting >= 500k), S1's window.
  - "falls": E2-B <= 2 x its own blind twin's late meals a life on >= 2 of 3 seeds.
  - "eats":  E2-B >  2 x its blind twin on >= 2 of 3 seeds.
  - A run with no late life is refused by name (S21); its seed counts as neither.
  - 1 of 3 each way after refusals -> "neither clear"; no extension without a sitting.
  - Also printed (ruling 206; moves no bar): E2-B's late meals a life per seed
    and mean beside theta_late 15.77 and S2-B's 33.11 (bins16/kind), and
    "no dark eye" (deviation 1b).

Cells: `j24_launch --variant e2 export` -> /data/jack-logs/e2/chains/cells/
s2_<B|F-blind>_s<seed>.json (stage2_read's contract, `stage2_read.load`).
A refused run (missing, not whole, not 1M, no late life) is named, never invented.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.e2_read [CELLS_DIR]
"""
import json
import math
import sys
import time
from pathlib import Path

from experiments import stage2_read as R

PREREG = Path(__file__).resolve().parents[1] / "docs/research/prereg/e2_unlabelled_eye.md"
CELLS = Path("/data/jack-logs/e2/chains/cells")
READS = Path("/data/jack-logs/e2/reads.jsonl")
SEEDS = (3101, 3102, 3103)
T = 1_000_000
BAR_MULT = 2.0
NEED = 2                      # ">= 2 of 3 seeds"
THETA_LATE = 15.77            # printed beside, moves no bar (ruling 206)
S2B_LATE = 33.11              # S2-B on bins16/kind, J31 read (printed beside)


def _frozen(path: Path = PREREG) -> bool:
    return any(l.startswith("**STATUS: FROZEN") for l in path.read_text().splitlines())


def _late(runs: dict, seed: int, arm: str):
    """The run's late meals a life, or the reason it is refused."""
    rec = runs.get(seed)
    if rec is None:
        return None, f"{arm} s{seed}: missing"
    if not rec.get("complete"):
        return None, f"{arm} s{seed}: not whole"
    if rec.get("T") is not None and int(rec["T"]) != T:
        return None, f"{arm} s{seed}: T {rec['T']} != {T:,}"
    v = float(rec.get("late_meals_per_life", float("nan")))
    if not math.isfinite(v) or int(rec.get("late_lives", 0) or 0) < 1:
        return None, f"{arm} s{seed}: no finished life starts in the late half (S21)"
    return v, None


def judge(cells: dict) -> dict:
    unknown = sorted(set(cells) - {"B", "F-blind"})
    if unknown:
        raise R.Refused(f"unknown arms {unknown}")
    for arm, runs in cells.items():
        off = sorted(s for s in runs if s not in SEEDS)
        if off:
            raise R.Refused(f"{arm}: seeds outside 3101-3103: {off}")
    per, refused = {}, []
    falls = eats = 0
    for s in SEEDS:
        b, rb = _late(cells.get("B", {}), s, "E2-B")
        f, rf = _late(cells.get("F-blind", {}), s, "E2-F-blind")
        if rb or rf:
            refused += [r for r in (rb, rf) if r]
            per[s] = {"B": b, "F_blind": f, "call": "refused"}
            continue
        call = "eats" if b > BAR_MULT * f else "falls"
        falls += call == "falls"
        eats += call == "eats"
        per[s] = {"B": b, "F_blind": f, "ratio": (b / f) if f > 0 else float("inf"),
                  "call": call}
    verdict = "falls" if falls >= NEED else "eats" if eats >= NEED else "neither clear"
    bs = [p["B"] for p in per.values() if p["B"] is not None]
    return {"verdict": verdict, "falls": falls, "eats": eats, "refused": refused,
            "per_seed": per, "B_mean": (sum(bs) / len(bs)) if bs else None,
            "theta_late": THETA_LATE, "s2b_bins16_kind": S2B_LATE,
            "note": "no dark eye (deviation 1b)"}


def read(cells_dir: Path = CELLS, prereg: Path = PREREG, reads: Path = READS) -> dict:
    if not _frozen(prereg):
        raise R.Refused(f"{prereg.name} is not FROZEN: nothing is judged")
    if reads is not None and reads.exists() and reads.read_text().strip():
        raise R.Refused(f"E2 was already read once ({reads}); a second read is a sitting's line")
    out = judge(R.load(Path(cells_dir)))
    out.update(read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cells=str(cells_dir))
    if reads is not None:
        reads.parent.mkdir(parents=True, exist_ok=True)
        with reads.open("a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


def main(argv):
    try:
        out = read(Path(argv[0]) if argv else CELLS)
    except R.Refused as e:
        print(f"REFUSED: {e}")
        return 2
    for s, p in out["per_seed"].items():
        print(f"s{s}: E2-B {p['B']}  E2-F-blind {p['F_blind']}  -> {p['call']}"
              + (f"  (B/blind {p['ratio']:.3f}, bar {BAR_MULT} x)" if "ratio" in p else ""))
    for r in out["refused"]:
        print("refused:", r)
    print(f"VERDICT: {out['verdict']}  (falls {out['falls']}, eats {out['eats']} of 3)")
    print(f"beside (moves no bar): E2-B mean {out['B_mean']}  theta_late {THETA_LATE}  "
          f"S2-B bins16/kind {S2B_LATE}  — {out['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
