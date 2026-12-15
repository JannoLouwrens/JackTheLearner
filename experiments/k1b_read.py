"""J55's ONE reader for k1b (does "he keeps learning" survive a bounded memory).

PLAN stage 2, part "Learning to eat + Memory", step 4. The rule is the prereg's
"Rule" section (`docs/research/prereg/k1_bounded_buffer.md`), copied here, never moved:

  Score = forge `metric.sustained_rate(lives, 1_000_000, 0.5)`, metric hash as frozen
  in r2 (ff3b4635...). A crashed / NaN / errored cell scores 0 and counts against its
  arm; a CUT cell (not home whole) is refused — re-run from its last carry, never read short.
  Gates, in this order, each independent of any arm's branch (ruling 219 (c)):
  - VOID (the world leaks)        iff the lr-0 twin's own score on 3301 >= 0.10
                                   (the twin is compared to the floor only, never to K1-W).
  - NOT JUDGED (reference starved) iff K1-W < 0.176 on >= 2 of 3 seeds.
  Either fires -> no arm is read. Both may print.
  Else per bounded arm X in {F, R}: r_X(s) = X(s) / W(s) (W = 0: r = 1 if X = 0, else inf)
  - HOLDS   r >= 0.80 on >= 2 of 3 seeds
  - FALLS   r <  0.50 on >= 2 of 3 seeds
  - else DEGRADES (mean r of the finite r said).

Records: `j24_launch --variant k1b`'s assembled unit files `k1b_s<unit>.json` in RECORDS_DIR,
each {"cells": {"<arm>_s<seed>": carried record (`pilot_arm`, `seed`, `T`, `lives`, `cut`,
`error`, `rc`, `decisions`)}}. Read ONCE, only when FROZEN.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.k1b_read [RECORDS_DIR]
"""
import json
import math
import sys
import time
from pathlib import Path

from experiments.forge.metric import metric_hash, sustained_rate

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "docs/research/prereg/k1_bounded_buffer.md"
RECORDS = Path("/data/jack-logs/k1b/chains")   # j24_launch raw_file: k1b_s<unit>.json
READS = Path("/data/jack-logs/k1b/reads.jsonl")
METRIC_SHA = "ff3b46358c5b4b738f55cc665fd866a0ece9df780a640623a1b98e238bccc953"
T = 1_000_000
SEEDS = (3301, 3302, 3303)
TWIN_SEED = 3301
VOID_FLOOR = 0.10            # 5 x r2's lr-0 twin mean 0.020
W_LINE = 0.176               # half of J32's 0.352 (r2's ruler line)
HOLDS_R, FALLS_R, NEED = 0.80, 0.50, 2
CELLS = [("K1B-W", s) for s in SEEDS] + [("K1B-F", s) for s in SEEDS] + \
        [("K1B-R", s) for s in SEEDS] + [("K1B-W-lr0", TWIN_SEED)]


class Refused(Exception):
    pass


def _frozen(path: Path) -> bool:
    for line in path.read_text().splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def score(rec: dict):
    """(score, note). Cut -> Refused (not home whole). Crash/NaN/error -> (0.0, why)."""
    name = f"{rec.get('pilot_arm')}_s{rec.get('seed')}"
    if rec.get("cut"):
        raise Refused(f"{name}: cut, not home whole — re-run from its last carry, never read short")
    lives = rec.get("lives") or []
    if (rec.get("error") or int(rec.get("rc", 0) or 0) != 0 or int(rec.get("T") or 0) != T
            or int(rec.get("decisions", -1)) != T
            or sum(int(l["decisions"]) for l in lives) != T):
        return 0.0, f"{name}: crashed / errored / not {T:,} decisions -> scores 0"
    lv = [(l["decisions"], l["cause"] == "capped", l["intake"], l["basal_drain"])
          for l in lives if l["cause"] != "unfinished"]
    v = sustained_rate(lv, T, 0.5)
    if not math.isfinite(v):
        return 0.0, f"{name}: score not finite -> 0"
    return v, None


def judge(scores: dict) -> dict:
    """`scores`: {(arm, seed): float} for exactly CELLS. Pure: the frozen rule."""
    missing = [c for c in CELLS if c not in scores]
    extra = [c for c in scores if c not in CELLS]
    if missing or extra:
        raise Refused(f"k1b not home: missing {missing}, unknown {extra}")
    twin = scores[("K1B-W-lr0", TWIN_SEED)]
    w = {s: scores[("K1B-W", s)] for s in SEEDS}
    out = {"twin": twin, "W": w, "VOID": twin >= VOID_FLOOR,
           "NOT_JUDGED": sum(w[s] < W_LINE for s in SEEDS) >= NEED, "arms": {}}
    if out["VOID"] or out["NOT_JUDGED"]:
        return out
    for arm in ("K1B-F", "K1B-R"):
        rs = {}
        for s in SEEDS:
            x = scores[(arm, s)]
            rs[s] = (1.0 if x == 0 else math.inf) if w[s] == 0 else x / w[s]
        holds = sum(r >= HOLDS_R for r in rs.values())
        falls = sum(r < FALLS_R for r in rs.values())
        fin = [r for r in rs.values() if math.isfinite(r)]
        verdict = "HOLDS" if holds >= NEED else "FALLS" if falls >= NEED else "DEGRADES"
        out["arms"][arm] = {"verdict": verdict, "r": rs, "holds": holds, "falls": falls,
                            "mean_r": (sum(fin) / len(fin)) if fin else None}
    return out


def load(records_dir: Path) -> tuple:
    scores, notes = {}, []
    for f in sorted(Path(records_dir).glob("k1b_s*.json")):
        for key, rec in json.loads(f.read_text())["cells"].items():
            arm, _, sd = key.rpartition("_s")
            cell = (arm, int(sd))
            if cell not in CELLS or rec.get("pilot_arm", arm) != arm:
                raise Refused(f"{f.name}: {key} is not a k1b cell")
            if cell in scores:
                raise Refused(f"{key} in two files")
            scores[cell], note = score({**rec, "pilot_arm": arm, "seed": int(sd)})
            if note:
                notes.append(note)
    return scores, notes


def read(records_dir: Path = None, prereg: Path = PREREG, reads: Path = READS,
         code_hash: str = None) -> dict:
    if not _frozen(prereg):
        raise Refused(f"{prereg.name} is not FROZEN: nothing is judged")
    if (code_hash or metric_hash()) != METRIC_SHA:
        raise Refused("metric code on disk differs from r2's frozen hash")
    if reads and reads.exists() and reads.read_text().strip():
        raise Refused(f"k1b was already read once ({reads}); a second read is a sitting's line")
    scores, notes = load(records_dir or RECORDS)
    out = judge(scores)      # refuses (writes nothing) while any cell is not home
    out.update(zero_scored=notes, read_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if reads:
        reads.parent.mkdir(parents=True, exist_ok=True)
        with reads.open("a") as fh:
            fh.write(json.dumps({**out, "W": {str(k): v for k, v in out["W"].items()},
                                 "arms": {a: {**d, "r": {str(k): v for k, v in d["r"].items()}}
                                          for a, d in out["arms"].items()}}) + "\n")
    return out


def main(argv):
    try:
        out = read(Path(argv[0]) if argv else None)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"lr-0 twin s{TWIN_SEED}: {out['twin']:.3f} (VOID iff >= {VOID_FLOOR}) -> "
          f"{'VOID' if out['VOID'] else 'ok'}")
    print(f"K1-W by seed: {out['W']} (NOT JUDGED iff < {W_LINE} on >= 2/3) -> "
          f"{'NOT JUDGED' if out['NOT_JUDGED'] else 'ok'}")
    for arm, a in out["arms"].items():
        print(f"{arm}: {a['verdict']}  r {a['r']}  (holds {a['holds']}, falls {a['falls']}, "
              f"mean finite r {a['mean_r']})")
    for n in out["zero_scored"]:
        print("zero-scored:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
