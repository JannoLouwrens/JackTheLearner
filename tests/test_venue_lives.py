"""J70: each line can miss the gate alone, today's room can break it, the door opens once, and looking at a birth changes no life.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_lives.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V              # noqa: E402
from experiments import stage2_venue_lives as L        # noqa: E402
from experiments import stage2_venue_v7 as G           # noqa: E402
from experiments import stay_alive as SA               # noqa: E402

GOOD = {("V7", "R"): 22, ("V7", "M"): 0, ("V7", "M-x"): 18, ("V7", "S"): 10, ("V7", "W"): 134, ("V0", "R"): 0, ("V0", "M"): 6}


def planted(depth=0.0, **moved) -> dict:
    """{cell: record}; an arm's starvations are dealt one a seed, round and round. moved: V7_R=30, V7_Mx=..."""
    t = dict(GOOD)
    for k, x in moved.items():
        w, f = k.split("_")
        t[(w, {"Mx": "M-x"}.get(f, f))] = x
    out = {}
    for w, f, s in L.gate_cells():
        i, n = L.SEEDS.index(s), t[(w, f)]
        k = n // 20 + (i < n % 20)
        lives = [{"decisions": 2000, "cause": "energy", "born_inside_m": depth} for _ in range(k)]
        lives.append({"decisions": V.N_DEC - 2000 * k, "cause": "unfinished", "born_inside_m": 0.0})
        out[(w, f, s)] = {"world": w, "forager": f, "seed": s, "decisions": V.N_DEC, "lives": lives, "per_1k": 1.0, "all_per_1k": 2.0}
    return out


def says(**k):
    return L.judge(planted(**k))["says"]


def refused(fn, word):
    try:
        fn()
    except V.Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused: " + word)


def test_lines():
    assert len(L.gate_cells()) == len(set(L.gate_cells())) == 140 and L.SEEDS == tuple(range(4541, 4561))
    assert says() == "PASS"
    assert says(V7_R=7, V7_M=5) == "MISS: 1_memory_over_none"
    assert says(V7_Mx=4) == "MISS: 2_true_over_scrambled", "four seeds cannot reach 95 %"
    assert says(V7_S=4) == "MISS: 3_memory_over_staying"
    assert says(V7_S=8, V7_M=6) == "MISS: 3_memory_over_staying", "fewer is not enough"
    assert says(V7_W=43) == "MISS: 4_the_room_lets_him_live" and says(V7_W=44) == "PASS"
    assert says(V0_R=10, V0_M=0).startswith("BROKEN")
    assert says(V0_R=4, V0_M=0) == "PASS"
    r = SA.pair([14.0] * 20, [20.0] * 20)                 # sure by the flips, too small a gap: only the size half stops it
    assert r["p"] < .05 and not r["keeps_him_alive"]


def test_beside():
    r = L.judge(planted(depth=.03))["beside_deciding_nothing"]
    x = r["V7 R"]
    assert x["starvations"] == 22 and x["births"] == 42 and x["other_deaths"] == 0
    assert x["born_inside"] == {k: {"births": 22, "starved": 22} for k in L.DEPTHS}
    x = L.judge(planted(depth=.005))["beside_deciding_nothing"]["V7 R"]["born_inside"]
    assert x["over_1mm"]["births"] == 22 and x["over_2cm"]["births"] == 0
    assert L.judge(planted(depth=.03))["says"] == L.judge(planted())["says"] == "PASS", "births inside decide nothing"


def test_quick():
    g = np.random.default_rng(3)
    seen = set()
    for _ in range(300):
        a, b = g.poisson(g.uniform(0, 1), 9), g.poisson(g.uniform(0, 2), 9)
        q = L.quick_pair(a, b)
        assert q == SA.pair(list(map(float, a)), list(map(float, b)))["keeps_him_alive"], (a, b)
        seen.add(q)
    assert seen == {True, False}


def test_door():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pre = d / "p.md"
        put = lambda c: (d / L.SUMMARY).write_text(json.dumps({"cells": {"|".join(map(str, k)): x for k, x in c.items()}}))
        rd = lambda: L.read(d, pre)
        c, k = planted(), ("V0", "M", 4560)
        put(c)
        pre.write_text("**STATUS: DRAFT.**\n")
        refused(rd, "FROZEN")
        pre.write_text("**STATUS: FROZEN x**\n")
        put({a: x for a, x in c.items() if a != k})
        refused(rd, "1 of 140")
        for bad in ({"error": "x"}, dict(c[k], decisions=V.N_DEC - 1), dict(c[k], seed=4559), dict(c[k], lives=c[k]["lives"][:0]),
                    dict(c[k], lives=[{"decisions": V.N_DEC, "cause": "unfinished"}])):
            put({**c, k: bad})
            refused(rd, "1 of 140")
        put({**c, ("V7", "P", 4541): c[k]})
        refused(rd, "0 of 140")
        put(c)
        assert rd()["says"] == "PASS"
        refused(rd, "already read")


def deep(env):
    """test_born_free.py's own measure, by the names in the model (that file runs whole when imported)."""
    m, out = env.w.model, [0.]
    for c in env.w.data.contact[:env.w.data.ncon]:
        n = {m.geom(int(g)).name for g in (c.geom1, c.geom2)}
        if any(x.startswith("rover") for x in n) and any(x.startswith(("stair", "ramp")) for x in n):
            out.append(-float(c.dist))
    return max(out)


def test_same_life():
    """The runner lives V7's own lives, birth for birth, and the depth agrees with one read from the model by name."""
    a, b = G.cell("V7", "W", 4498, 6000), L.cell("V7", "W", 4498, 6000)
    assert len(b["lives"]) >= 2 and all(0 <= x.pop("born_inside_m") < 1 for x in b["lives"])
    a.pop("cpu_s"), b.pop("cpu_s")
    assert a == b
    from experiments import stage2_venue_v6 as V6
    with V6.world("V7", G.WORLDS["V7"]):
        env = V.make_env("V7", 41)
    got = []
    for i in range(200):
        env.reset(seed=41 if i == 0 else None)
        env.w.respawn()                                   # reset only hands over the body the world has already placed
        got.append((L.depth(env.w), deep(env)))
    print("births > 2 cm inside:", sum(x > .02 for x, _ in got), "of 200")
    assert all(abs(x - y) < 1e-6 for x, y in got) and max(got)[0] > .02 and sum(x == 0 for x, _ in got) > 100


def test_kernel():
    with tempfile.TemporaryDirectory() as d:
        r = L.in_kernel(d, 2, [("V7", "S", 4498), ("V0", "M", 4498), ("V7", "nobody", 4498)], 200)
        assert r["V7|S|4498"]["decisions"] == r["V0|M|4498"]["decisions"] == 200 and "error" in r["V7|nobody|4498"]
        assert json.loads(Path(d, L.SUMMARY).read_text())["cells"] == r


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
