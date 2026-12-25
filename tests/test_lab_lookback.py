"""python tests/test_lab_lookback.py: the judge can fail each clause alone; the placer never uses where it was born."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import lab_lookback as B  # noqa: E402
from experiments import j67_own as J  # noqa: E402
from experiments import stage2_venue as V  # noqa: E402

GOOD = {"R": 2.0, "M": 5.0, "L": 4.0, "L-x": 2.2, "L-0": 2.1}


def raw(**k):
    v = dict(GOOD, **{a.replace("_", "-"): x for a, x in k.items()})
    return {"world": J.WORLD, "cells": {f"{a}|{s}": {"world": J.WORLD, "forager": a, "seed": s, "decisions": V.N_DEC, "all_per_1k": v[a] + i / 100,
                                                      "per_1k": v[a], "deaths": 0} for a, _ in B.cells()[:5] for i, s in enumerate(B.SEEDS)}}


def test_judge():
    assert B.judge(raw())["says"] == "ALIVE"
    assert "1.5" in B.judge(raw(L=2.8, L_x=1.0, L_0=1.0))["says"]
    assert "not the place" in B.judge(raw(L_x=3.5))["says"]
    assert "network earned nothing" in B.judge(raw(L_0=3.5))["says"]
    assert B.judge(raw(M=2.5))["says"].startswith("VOID")
    bad = raw()
    bad["cells"]["L|7521"]["error"] = "x"
    try:
        B.judge(bad)
    except V.Refused:
        return
    raise AssertionError("a broken cell was read")


def test_no_true_place():
    """Same senses, another birthplace and heading: the same way back."""
    rng, net = np.random.default_rng(0), B.get(B.NETS / "own.pt")
    looks = np.clip(np.cumsum(rng.normal(0, 0.05, (60, 4, 16)), 0) + 0.4, 0, 1).astype(np.float32)
    felt = [(1.0, 0.1)] * 60
    ways = []
    for born in ((0.0, 0.0, 0.0), (3.0, -2.0, 0.0), (3.0, -2.0, math.pi / 4)):
        p = B.LookPlacer(net, 1, born=lambda: born)
        p.birth()
        path = np.array([p.step(x, f) for x, f in zip(looks, felt)])
        ways.append(B.seen_from(path, np.arange(5, 60), np.arange(0, 55)))
    assert np.abs(ways[0] - ways[1]).max() < 1e-6
    assert np.abs(ways[0] - ways[2]).max() < 0.3          # the cloud's jitter is drawn on world axes, so a turned birth differs a little


def test_steps_alone_asks_nothing():
    """L-0 must be his steps at their best: no answer of any network may move or scatter the cloud."""
    p = B.LookPlacer(None, 1)
    p.birth()
    p.say = lambda *a: 1 / 0
    look = np.random.default_rng(0).uniform(0, 1, (4, 16)).astype(np.float32)      # uneven, so a turn would show
    for _ in range(30):
        p.step(look, (1.0, 0.0))
    assert math.dist(p.pose[:2], (29 * V.DECISION_S, 0)) < 0.5, p.pose


for name, f in list(globals().items()):
    if name.startswith("test_"):
        f()
        print("ok", name)
