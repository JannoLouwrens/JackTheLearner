"""J67, Ml: the placer reads his senses only, finds him in a real life, and the reader finds every line it can say.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_j67_walls.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import j67_own as J, j67_walls as W, stage2_venue as V, stage2_venue_own as O, stage2_venue_v6 as V6  # noqa: E402


def raw(level, two=None):
    return {"world": J.WORLD, "cells": {f"{f}|{s}": dict(world=J.WORLD, forager=f, seed=s, decisions=V.N_DEC,
            all_per_1k=level.get(f, 1.0), per_1k=(two or level).get(f, 1.0)) for f, s in W.cells()}}


def test_reader():
    assert len(W.cells()) == 25
    for level, want in (({"M": 1.4, "Ml": 2}, "NOT ANSWERED"), ({"M": 3, "M-x": 1.3, "Ml": 2}, "NOT ANSWERED"), ({"M": 3, "Ml": 1.5}, "WHAT HE NEEDS"),
                        ({"M": 3, "Ml": 1.49}, "NOT SHOWN"), ({"M": 3, "Ml": 2, "Ml-x": 1.2}, "NOT SHOWN")):
        assert W.judge(raw(level))["says"].startswith(want), level
    got = W.judge(raw({"M": 3, "Ml": 2}, two={"M": 3}))              # the two rulers disagree: all meals decide
    assert got["says"].startswith("WHAT HE") and got["beside_two_food_count"]["says"].startswith("NOT SHOWN")
    r = raw({"M": 3})
    for s in W.SEEDS[:3]:
        r["cells"][f"Ml|{s}"]["all_per_1k"] = 2.0
    assert W.judge(r)["says"].endswith("close to it")
    for spoil in (lambda c: c.pop("Ml|4533"), lambda c: c["R|4531"].update(decisions=39_999), lambda c: c["M|4532"].update(error="x")):
        r = raw({"M": 3})
        spoil(r["cells"])
        try:
            W.judge(r)
        except V.Refused:
            continue
        raise AssertionError("a short record was read")


def test_quarter_is_the_only_freedom():
    pl, p = W.WallPlacer(1), np.array([(3.0, -5.0, 0.4), (-7.5, 2.0, -2.0)])
    for k in range(4):                                               # a bare square looks the same from all four
        q = np.array([W.quarter(x, k) for x in p])
        assert np.allclose(pl.expected(q), pl.expected(p), atol=1e-4)
    assert not np.allclose(pl.expected(p + [0, 0, 0.5]), pl.expected(p), atol=1e-2)


def life(n=2500, seed=4498, spoil=None):
    """Told M steers; the placer, on the observation alone, is kept beside him."""
    with V6.world(J.WORLD, J.ROOM):
        env = V.make_env(J.WORLD, seed)
    o, _ = env.reset(seed=seed)
    pol, b = V.make_forager("M", env, seed), W.WallForager("Ml", env, seed)
    pol.new_life(), b.new_life()
    err, dark, i = [], 0, 0
    for i in range(n):
        look = np.array(o)
        if i < 50 and look[:80].max() > 0:                           # the bare square is what he truly sees where nothing hides it
            t, wall = np.array([O.true_pose(env)]), look[48:64]
            free = (wall > 0) & (look[:80].reshape(5, 16)[[0, 1, 2, 4]].max(0) == 0)
            err += list(np.abs(b.placer.expected(t)[0] - wall)[free])
        dark += look[:80].max() == 0
        b.feel(spoil(look) if spoil else look)
        o, _, term, _, _ = env.step(pol.act(o))
        if term:
            o, _ = env.reset()
            pol.new_life(), b.new_life()
    return W.lost_card(b), max(err), dark


def test_he_is_found():
    card, err, dark = life()
    assert err < 1e-3, err
    assert dark > 0, "no dark spell met: the case that broke the first placer is not tested"
    assert card["within_1m"] > 0.4, card                             # 0.8 on average; one short run can lose him in the dark for long
    rng = np.random.default_rng(0)

    def shuffled(o):                                                 # must-fail: the same bins, their bearings scrambled each look
        j = rng.permutation(16)
        o[:80] = o[:80].reshape(5, 16)[:, j].reshape(-1)
        return o
    bad, _, _ = life(spoil=shuffled)
    assert bad["within_1m"] < 0.3 and bad["within_1m"] < card["within_1m"] / 2, bad
    print("  found", card, "| bearings scrambled", bad, "| dark looks", dark)


def test_cells_live_in_the_room():
    r = W.one("Ml", 4498, 1200)
    assert r["world"] == J.WORLD and r["decisions"] == 1200 and set(r["lost"]) >= {"median_m", "within_1m"}
    assert W.one("Ml-x", 4498, 600)["decisions"] == 600 and V.make_forager.__module__ == V.__name__


def test_one_runner_two_pages():
    """`j67_own.run` carries this page's cells under this page's name: a planted whole record leaves nothing to fly."""
    with tempfile.TemporaryDirectory(dir="/data/tmp" if Path("/data/tmp").exists() else None) as d:
        Path(d, W.SUMMARY).write_text(json.dumps(raw({"M": 3})))
        assert J.run(d, 1, "experiments.j67_walls", W.cells, W.SUMMARY) == 0
        out = subprocess.run([sys.executable, "-m", "experiments.j67_walls", "read", str(Path(d, W.SUMMARY))], cwd=V.ROOT, capture_output=True, text=True)
        frozen = V.frozen((V.ROOT / W.PREREG).read_text())
        assert (out.returncode == 0 and "NOT SHOWN" in out.stdout) if frozen else (out.returncode == 2 and "not FROZEN" in out.stdout), out


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
    print("test_j67_walls: ALL PASS")
