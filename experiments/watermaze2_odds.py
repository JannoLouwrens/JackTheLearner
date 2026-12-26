"""Odds of the water maze's second row under its unmoved rule (prereg/watermaze2.md): old pairs exact, the rest 40,000 draws.

    python -m experiments.watermaze2_odds
"""
import itertools
import json
from pathlib import Path

from experiments.watermaze_read import SEEDS, judge

OLD = json.loads((Path(__file__).resolve().parent.parent /
                  "docs/research/prereg/watermaze_result/read.json").read_text())["seeds"]
PAIRS = [(OLD["mem"][str(s)], OLD["wiped"][str(s)]) for s in SEEDS]
MEM, WIPED = [m for m, _ in PAIRS], [w for _, w in PAIRS]
THEIRS = [60.0, 71.0, 80.0, 86.0, 87.0]      # five seeds between their figure's lowest and highest, mean 76.8 (published 77.9)
FALLEN = MEM[1]                              # 5102: what a seed that loses the search scores


def odds(worlds) -> dict:
    """worlds: the equally likely (mem, wiped, weight) a fresh seed may be."""
    out = {}
    for five in itertools.product(worlds, repeat=5):
        p = 1.0
        for x in five:
            p *= x[2]
        says = judge({"mem": {i: x[0] for i, x in enumerate(five)},
                      "wiped": {i: x[1] for i, x in enumerate(five)}})["says"].split(":")[0]
        out[says] = out.get(says, 0) + p
    return {k: round(100 * v, 1) for k, v in sorted(out.items())}


def table(mem, up=1.0, fall=0.0):
    """mem scores with the wiped scores (x `up`) dealt independently; each seed loses the search with chance `fall`."""
    q = 1 / (len(mem) * len(WIPED))
    w = {}
    for m, z in itertools.product(mem, WIPED):
        for v, p in ((m, 1 - fall), (min(m, FALLEN), fall)):
            if p:
                w[(v, z * up)] = w.get((v, z * up), 0) + p * q
    return montecarlo([(a, b, p) for (a, b), p in w.items()])


def montecarlo(worlds, n=40_000):
    import random
    r, out = random.Random(0), {}
    k = r.choices(range(len(worlds)), [x[2] for x in worlds], k=5 * n)
    for i in range(n):
        five = [worlds[j] for j in k[5 * i:5 * i + 5]]
        says = judge({"mem": {j: x[0] for j, x in enumerate(five)},
                      "wiped": {j: x[1] for j, x in enumerate(five)}})["says"].split(":")[0]
        out[says] = out.get(says, 0) + 100 / n
    return {a: round(v, 1) for a, v in sorted(out.items())}


if __name__ == "__main__":
    rows = {"as the old row (its five pairs)": odds([(m, w, .2) for m, w in PAIRS]),
            "as published": table(THEIRS),
            "as published, a seed in ten loses the search": table(THEIRS, fall=.1),
            "as published, a seed in five loses the search": table(THEIRS, fall=.2),
            "as published, and the wiped arm gains 1.4 x too": table(THEIRS, up=1.4),
            "halfway from the old row to the published": table([(a + b) / 2 for a, b in zip(sorted(MEM), THEIRS)]),
            "no memory: mem scores as wiped does": table(WIPED),
            "no memory, both 1.4 x": table([1.4 * x for x in WIPED], up=1.4)}
    for k, v in rows.items():
        print(f"{k:50s}", v)
