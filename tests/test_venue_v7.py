"""J67 (2), V7: each clause can fail the gate alone, the door opens once, a cut run goes on where it stopped.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_v7.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V              # noqa: E402
from experiments import stage2_venue_v7 as G           # noqa: E402

GOOD = {"P": 8.3, "R": 2.2, "M": 6.0, "M-x": 2.3, "W": 0.7, "S": 3.0}
TODAY = {"P": 7.7, "R": 4.6, "M": 5.2, "M-x": 4.5, "W": 1.3, "S": 4.0}


def planted(v7=None, few=None, today=None, rulers=tuple(G.RULERS)):
    """`few`: {(forager): (value, how many seeds)} moved in V7. `rulers`: which counts the moves are seen by."""
    if len(rulers) == 1:
        moved, still = planted(v7, few, today), planted()
        return {c: {k: (moved if k in rulers else still)[c][k] for k in G.RULERS} for c in moved}
    t = {"V0": today or TODAY, "V7": {**GOOD, **(v7 or {})}}
    c = {k: t[k[0]][k[1]] for k in G.gate_cells()}
    for f, (x, n) in (few or {}).items():
        for s in G.SEEDS[:n]:
            c[("V7", f, s)] = x
    return {k: dict.fromkeys(G.RULERS, x) for k, x in c.items()}


def fails(**kw):
    """The clauses that fail; the same ones must fail when only ONE of the two counts shows the fault."""
    said = [sorted(k for k, x in G.judge(planted(**kw, rulers=r))["worlds"]["V7"]["ok"].items() if not x)
            for r in (tuple(G.RULERS), ("two_foods",), ("all_meals",))]
    assert said[0] == said[1] == said[2], said
    return said[0]


def refused(fn, word):
    try:
        fn()
    except V.Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused: " + word)


def test_each_clause_alone():
    assert len(G.gate_cells()) == len(set(G.gate_cells())) == 120
    r = G.judge(planted())
    assert r["venues"] == ["V7"] and not r["gate_broken"] and not r["worlds"]["V0"]["passes"]
    assert fails(v7={"P": 6.5}) == ["a_headroom"]
    assert fails(v7={"R": 2.6, "M": 3.8, "S": 2.4, "M-x": 2.4}) == ["b_memory"]
    assert fails(v7={"S": 4.1}) == ["b_over_staying"], "a room where staying pays is not a memory venue"
    assert fails(v7={"M-x": 2.7}) == ["b_scrambled"]
    assert fails(v7={"M": 3.4, "S": 2.2}) == ["b_over_scrambled"]
    assert fails(v7={"M-x": 1.8}, few={"M-x": (4.1, 2)}) == []
    assert fails(v7={"M-x": 1.8}, few={"M-x": (4.1, 3)}) == ["b_over_scrambled"], "true places must beat false ones seed by seed"
    assert fails(v7={"W": 1.2}) == ["c_alive"]
    assert fails(few={"S": (5.0, 2)}) == [] and fails(few={"S": (5.0, 3)}) == ["b_over_staying"]
    assert fails(few={"M-x": (3.0, 3)}) == [], "three high seeds do not sink a control whose sum is low"
    r = G.judge(planted(today=GOOD))
    assert r["gate_broken"] and r["venues"] == []
    r = G.judge(planted(few={"M-x": (3.0, 3)}))["worlds"]["V7"]
    assert [x["beside_scrambled_vote"] for x in r["rulers"].values()] == [7, 7] and r["passes"], "printed, deciding nothing"


def test_room():
    """V7 is the food-only room of J67 (1); V0 is today's."""
    with G.V6.world("V7", G.WORLDS["V7"]):
        env = V.make_env("V7", 4498)
    assert G.WORLDS["V0"] == {} and env.food_sight_range == 1.5
    assert getattr(env, "sight_range", None) in (None, 8.0) and env.arena_size == G.V6.ROOM and G.WORLDS["V7"]["anchor_food"]


def test_door():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pre = d / "p.md"
        pre.write_text("**STATUS: DRAFT.**\n")
        rd = lambda: V.read(d, pre, G.SUMMARY, G.load, G.judge)
        refused(rd, "FROZEN")
        refused(lambda: G.run(d, 1, pre), "FROZEN")
        pre.write_text("**STATUS: FROZEN x**\n")
        c = {"|".join(map(str, k)): {"world": k[0], "forager": k[1], "seed": k[2], "decisions": V.N_DEC,
                                    "per_1k": v["two_foods"], "all_per_1k": v["all_meals"]} for k, v in planted().items()}
        put = lambda x: (d / G.SUMMARY).write_text(json.dumps({"cells": x}))
        put({k: v for k, v in c.items() if k != "V7|S|4530"})
        refused(rd, "1 of 120")
        put({**c, "V7|S|4530": {**c["V7|S|4530"], "decisions": 39_999}})
        refused(rd, "1 of 120")
        put(c)
        poor = {k: dict(v, per_1k=0.0) for k, v in c.items()}
        put(poor)
        assert G.judge(G.load(d / G.SUMMARY))["venues"] == [], "all meals alone must not pass it"
        put(c)
        assert rd()["venues"] == ["V7"]
        refused(rd, "already read")


def test_goes_on():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pre = d / "p.md"
        pre.write_text("**STATUS: FROZEN x**\n")
        kept = {"decisions": 200, "mark": "kept"}
        (d / G.SUMMARY).write_text(json.dumps({"cells": {"V7|W|4497": kept, "V7|S|4497": {"error": "cut"}}}))
        got = G.run(d, 2, pre, [("V7", "W", 4497), ("V7", "S", 4497), ("V0", "M", 4497)], 200)
        assert got["V7|W|4497"] == kept and got["V7|S|4497"]["forager"] == "S" and got["V0|M|4497"]["decisions"] == 200
        assert json.loads((d / G.SUMMARY).read_text())["cells"] == got


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k)
