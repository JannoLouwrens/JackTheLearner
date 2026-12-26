"""Why did K1-R lose round 4: what he FORGETS, or how his batches are MIXED? Records on file, no life flown, names no arm.

K1-R differs from the seat in two ways, and the read of 12-25 credited one ("his whole life in memory matters"):
  loss  a 200k reservoir + the last 100k, so from decision 200,000 on, part of his life is gone;
  mix   half of every batch comes from the last 100k, so from decision 100,000 on, recent life is over-drawn.
Between 100k and 200k NOTHING has been discarded (Algorithm R keeps every row until the reservoir is full): only the mix differs.
Before 100k both stores hold the whole life, so the arms are the same learner in law, with other random draws.

RULE, written 2026-12-26 before any window was computed. Number: meals (floor + apples) per 1k decisions lived; a life that straddles
an edge is split by decisions; the unfinished life counts (LESSONS 7b). Gap = K1-R minus seat on the same seed, ten seeds;
p = exact two-sided sign-flip on the mean gap (1,024 flips); ratio = K1-R's sum over the seat's, 95 % by resampling seeds.
Windows: A 0-100k, B 100-200k, C 200-500k.
  0 CHECKS   A must show no gap (p > 0.05), and the never-trains twin must show one in B; else nothing is read.
  1 MIX      B is below the seat, p <= 0.05: the mix alone costs him; what forgetting adds is not shown.
  2 LOSS     B is not, C is, and B's ratio interval lies above C's ratio: the harm waits for the forgetting.
  3 NOT TOLD APART  anything else.
Whatever it says, lives before and after a window edge are one life: a harm begun by the mix may grow later without any forgetting.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.r4_mix_or_loss [selftest]
"""
from __future__ import annotations

import glob
import itertools
import json
import sys

import numpy as np

FILES = "/data/jack-logs/forge/r4/chains/r4_s*.json"
WINDOWS = {"A": (0, 100_000), "B": (100_000, 200_000), "C": (200_000, 500_000)}
SEAT, ARM, TWIN = "R4-BK1", "R4-K1R", "R4-BK1-lr0"
FLIPS = np.array(list(itertools.product((1, -1), repeat=10)))


def rate(lives, lo: int, hi: int) -> float:
    """Meals per 1k decisions lived in [lo, hi), a straddling life split by decisions."""
    t = meals = lived = 0.0
    for r in lives:
        n = r["decisions"]
        inside = max(0.0, min(t + n, hi) - max(t, lo))
        if n:
            meals += (r["floor_meals"] + r["apples"]) * inside / n
        lived += inside
        t += n
    if lived < 0.99 * (hi - lo):
        raise SystemExit(f"only {lived:.0f} of {hi - lo} decisions on file")
    return 1000 * meals / lived


def load(files=FILES) -> dict:
    out: dict = {}
    for f in sorted(glob.glob(files)):
        for name, c in json.load(open(f))["cells"].items():
            arm, seed = name.rsplit("_s", 1)
            if c["rc"] != 0:
                raise SystemExit(f"{name}: rc {c['rc']}")
            out.setdefault(arm, {})[int(seed)] = {w: rate(c["lives"], *e) for w, e in WINDOWS.items()}
    return out


def compare(arm, seat, rng) -> dict:
    a, b = np.asarray(arm, float), np.asarray(seat, float)
    g = a - b
    p = float((abs((FLIPS * g).mean(1)) >= abs(g.mean()) - 1e-12).mean())
    i = rng.integers(0, 10, (20_000, 10))
    lo, hi = np.percentile(a[i].sum(1) / np.maximum(b[i].sum(1), 1e-9), [2.5, 97.5])
    return {"arm": a.mean(), "seat": b.mean(), "gap": g.mean(), "p": p, "ratio": a.sum() / b.sum(), "lo": lo, "hi": hi,
            "below": int((g < 0).sum())}


def verdict(r: dict, twin_b: dict) -> str:
    if r["A"]["p"] <= 0.05 or not (twin_b["p"] <= 0.05 and twin_b["gap"] < 0):
        return "0 NOT READ: a check failed"
    if r["B"]["p"] <= 0.05 and r["B"]["gap"] < 0:
        return "1 MIX"
    if r["C"]["p"] <= 0.05 and r["C"]["gap"] < 0 and r["B"]["lo"] > r["C"]["ratio"]:
        return "2 LOSS"
    return "3 NOT TOLD APART"


def read(d: dict) -> tuple:
    seeds = sorted(d[SEAT])
    assert len(seeds) == 10 and all(sorted(d[a]) == seeds for a in (ARM, TWIN))
    rng = np.random.default_rng(0)
    col = lambda arm, w: [d[arm][s][w] for s in seeds]
    r = {w: compare(col(ARM, w), col(SEAT, w), rng) for w in WINDOWS}
    t = compare(col(TWIN, "B"), col(SEAT, "B"), rng)
    return r, t, verdict(r, t)


def selftest() -> None:
    """Each branch must fire on a plant, and the splitter must split."""
    L = [{"decisions": 100, "floor_meals": 10, "apples": 0}, {"decisions": 100, "floor_meals": 0, "apples": 4}]
    assert abs(rate(L, 0, 100) - 100) < 1e-9 and abs(rate(L, 50, 150) - 70) < 1e-9

    def plant(a, b, c, twin=0.05):
        rng = np.random.default_rng(1)
        base = {s: dict(zip("ABC", rng.normal((1.0, 2.0, 2.5), 0.2))) for s in range(10)}
        mul = lambda k: {s: {w: v[w] * m * rng.normal(1, 0.05) for w, m in zip("ABC", k)} for s, v in base.items()}
        return read({SEAT: base, ARM: mul((a, b, c)), TWIN: mul((twin,) * 3)})[2][0]

    got = [plant(1, .6, .6), plant(1, 1, .6), plant(1, 1, 1), plant(.5, 1, .6), plant(1, .6, .6, twin=1)]
    assert got == list("12300"), got
    print("selftest: all five plants land where they must")


def main(argv) -> None:
    selftest()
    if argv[:1] == ["selftest"]:
        return
    d = load()
    r, t, v = read(d)
    print("window | seat | K1-R | gap | p | ratio (95 %) | seeds below")
    for w, x in {**r, "B twin": t}.items():
        print(f"{w} | {x['seat']:.2f} | {x['arm']:.2f} | {x['gap']:+.2f} | {x['p']:.3f} | {x['ratio']:.2f} ({x['lo']:.2f}-{x['hi']:.2f}) | {x['below']}/10")
    print("VERDICT:", v)
    print("beside, by 50k:")
    for arm in (SEAT, ARM):
        cells = {}
        for f in sorted(glob.glob(FILES)):
            cells.update({n: c for n, c in json.load(open(f))["cells"].items() if n.rsplit("_s", 1)[0] == arm})
        print(arm, " ".join(f"{np.mean([rate(c['lives'], k, k + 50_000) for c in cells.values()]):.2f}" for k in range(0, 500_000, 50_000)))


if __name__ == "__main__":
    main(sys.argv[1:])
