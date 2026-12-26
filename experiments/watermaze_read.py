"""The one read of the water-maze row (prereg/watermaze.md). Scores a seed by its mean eval over 180k < step <= 200k.

    python -m experiments.watermaze_read DIR [ROW]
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

ROWS = {1: dict(prereg=PREREG, seeds=SEEDS, arms=("mem", "wiped", "plain"), cfg=CFG),
        2: dict(prereg=PREREG.with_name("watermaze2.md"), seeds=(5106, 5107, 5108, 5109, 5110),
                arms=("mem-ep", "wiped-ep"),
                cfg={"core": "gru", "ratio": 1.0, "chunk": None, "batch": 10, "gamma": 0.99})}      # the rule is row 1's


class Refused(SystemExit):
    pass


def score(rec: dict, arm: str, seed: int, cfg=CFG) -> float:
    bad = (rec.get("arm"), rec.get("seed"), rec.get("steps"), rec.get("complete")) != (arm, seed, STEPS, True)
    c = rec.get("cfg", {})
    if bad or (arm != "plain" and any(c.get(k) != v for k, v in cfg.items())):
        raise Refused(f"REFUSED: {arm} s{seed} is not whole, or not the frozen shape")
    pts = [r for n, r in rec["evals"] if LO < n <= STEPS]
    if len(pts) != 20 or len({n for n, _ in rec["evals"]}) != len(rec["evals"]):
        raise Refused(f"REFUSED: {arm} s{seed} has {len(pts)} of 20 points in the window")
    return sum(pts) / len(pts)


def judge(s: dict) -> dict:
    """s[arm][seed] -> score."""
    mean = {a: sum(v.values()) / len(v) for a, v in s.items()}
    wins = sum(s["mem"][k] >= MARGIN * s["wiped"][k] and s["mem"][k] > RING for k in s["mem"])
    if max(mean.values()) > 107.5:
        says = "VOID: someone eats more than a walker who is told the place; the maze leaks"
    elif mean["wiped"] >= BAR:
        says = "VOID: the arm without memory reaches the bar, so the maze measures nothing"
    elif mean["mem"] >= BAR and wins >= NEED:
        says = "REPRODUCES: the race's memory learner goes back to a place it found"
    elif wins >= NEED:
        says = "REMEMBERS, BELOW THE BAND: memory pays, slower than published"
    else:
        says = "MISS: the race's memory learner is under the bar"      # it can go back: watermaze.md, "Looked at"
    return {"says": says, "mean": {a: round(m, 1) for a, m in mean.items()}, "wins": wins,
            "plain_in_published_range": 8 <= mean["plain"] <= 44 if "plain" in mean else None,
            "seeds": {a: {str(k): round(x, 1) for k, x in v.items()} for a, v in s.items()}}


def read(d, prereg=None, row=1) -> dict:
    d, w = Path(d), ROWS[row]
    prereg = prereg or w["prereg"]
    if not any(x.startswith("**STATUS: FROZEN") for x in Path(prereg).read_text().splitlines()):
        raise Refused("REFUSED: the prereg is not FROZEN")
    if (d / "read.json").exists():
        raise Refused("REFUSED: already read once")
    s = {}
    for a in w["arms"]:
        b = a.removesuffix("-ep")                  # the rule names the arms mem and wiped
        s[b] = {}
        for k in w["seeds"]:
            f = d / f"wm_{a}_s{k}.json"
            if not f.exists():
                raise Refused(f"REFUSED: {f.name} is not home")
            s[b][k] = score(json.loads(f.read_text()), a, k, w["cfg"])
    r = dict(judge(s), row=row, read_at=time.strftime("%FT%TZ", time.gmtime()))
    with os.fdopen(os.open(d / "read.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as fh:
        fh.write(json.dumps(r, indent=1) + "\n")
    return r


if __name__ == "__main__":
    print(json.dumps(read(sys.argv[1], row=int(sys.argv[2]) if len(sys.argv) > 2 else 1), indent=1))
