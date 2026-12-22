"""The one read of the water-maze row (prereg/watermaze.md). Scores a seed by its mean eval over 180k < step <= 200k.

    python -m experiments.watermaze_read DIR
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "docs/research/prereg/watermaze.md"
SEEDS, STEPS, LO = (5101, 5102, 5103, 5104, 5105), 200_000, 180_000
PUBLISHED = {"told": 105.6, "mem": 77.9, "plain": 29.1}      # their figure's curves, mean over the same window
BAR = 58.4                                                   # 0.75 x 77.9
RING = 41.4                                                  # best hand walker without memory
MARGIN, NEED = 1.5, 4
CFG = {"core": "gru", "ratio": 0.25, "chunk": [128, 32], "gamma": 0.99}


class Refused(SystemExit):
    pass


def score(rec: dict, arm: str, seed: int) -> float:
    bad = (rec.get("arm"), rec.get("seed"), rec.get("steps"), rec.get("complete")) != (arm, seed, STEPS, True)
    c = rec.get("cfg", {})
    if bad or (arm != "plain" and any(c.get(k) != v for k, v in CFG.items())):
        raise Refused(f"REFUSED: {arm} s{seed} is not whole, or not the frozen shape")
    pts = [r for n, r in rec["evals"] if LO < n <= STEPS]
    if len(pts) != 20 or len({n for n, _ in rec["evals"]}) != len(rec["evals"]):
        raise Refused(f"REFUSED: {arm} s{seed} has {len(pts)} of 20 points in the window")
    return sum(pts) / len(pts)


def judge(s: dict) -> dict:
    """s[arm][seed] -> score."""
    mean = {a: sum(v.values()) / len(v) for a, v in s.items()}
    wins = sum(s["mem"][k] >= MARGIN * s["wiped"][k] and s["mem"][k] > RING for k in s["mem"])
    if max(mean["mem"], mean["wiped"], mean["plain"]) > 107.5:
        says = "VOID: someone eats more than a walker who is told the place; the maze leaks"
    elif mean["wiped"] >= BAR:
        says = "VOID: the arm without memory reaches the bar, so the maze measures nothing"
    elif mean["mem"] >= BAR and wins >= NEED:
        says = "REPRODUCES: the race's memory learner goes back to a place it found"
    elif wins >= NEED:
        says = "REMEMBERS, BELOW THE BAND: memory pays, slower than published"
    else:
        says = "MISS: the race's memory learner does not go back to a place it found"
    return {"says": says, "mean": {a: round(m, 1) for a, m in mean.items()}, "wins": wins,
            "plain_in_published_range": 8 <= mean["plain"] <= 44,
            "seeds": {a: {str(k): round(x, 1) for k, x in v.items()} for a, v in s.items()}}


def read(d, prereg=PREREG) -> dict:
    d = Path(d)
    if not any(x.startswith("**STATUS: FROZEN") for x in Path(prereg).read_text().splitlines()):
        raise Refused("REFUSED: the prereg is not FROZEN")
    if (d / "read.json").exists():
        raise Refused("REFUSED: already read once")
    s = {}
    for a in ("mem", "wiped", "plain"):
        s[a] = {}
        for k in SEEDS:
            f = d / f"wm_{a}_s{k}.json"
            if not f.exists():
                raise Refused(f"REFUSED: {f.name} is not home")
            s[a][k] = score(json.loads(f.read_text()), a, k)
    r = dict(judge(s), read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(d / "read.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as fh:
        fh.write(json.dumps(r, indent=1) + "\n")
    return r


if __name__ == "__main__":
    print(json.dumps(read(sys.argv[1]), indent=1))
