"""J63 V6: `arena_size` and `anchor_food` do what they say, and default to today's world.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_v6.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import stage2_venue as V          # noqa: E402
from experiments import stage2_venue_v6 as V6      # noqa: E402


def make(seed=4497, **kw):
    V.WORLDS["T"] = kw
    try:
        return V.make_env("T", seed)
    finally:
        del V.WORLDS["T"]


def test_same_room_is_todays_world():
    """arena_size=6.0 goes through the new path and must rebuild today's world exactly."""
    a, b = make(), make(arena_size=6.0)
    oa, ob = a.reset(seed=4497)[0], b.reset(seed=4497)[0]
    rng = np.random.RandomState(0)
    for f in ("geom_pos", "geom_size", "body_mass", "dof_damping"):
        assert np.array_equal(getattr(a.w.model, f), getattr(b.w.model, f)), f
    for i in range(200):
        assert np.array_equal(oa, ob), i
        act = rng.uniform(-1, 1, a.action_space.shape[0])
        (oa, *ra), (ob, *rb) = a.step(act), b.step(act)
        assert ra[:3] == rb[:3]
    assert not a.anchor_food and a.arena_size is None


def test_bigger_room():
    a, b = make(), make(arena_size=9.0)
    m = b.w.model
    assert float(m.geom("wall2").pos[0]) == 9.0 and float(a.w.model.geom("wall2").pos[0]) == 6.0
    for g in range(m.ngeom):                 # walls, floor and the panel on the wall; nothing else
        n = m.geom(g).name
        same = np.array_equal(m.geom_pos[g], a.w.model.geom_pos[g]) and np.array_equal(
            m.geom_size[g], a.w.model.geom_size[g])
        assert same != (n.startswith("wall") or n in ("floor", "noise_panel")), n
    legal = b.w.legal_spawns()
    assert legal.max() > 8 and legal.min() < -8
    far, failed = 0, 0
    for s in range(25):
        b.w.respawn()                        # a new life lays the foods afresh
        far += sum(max(map(abs, xy)) > 6 for xy in b.last_layout.values())
    n = 25 * len(b.last_layout)
    assert far / n > 0.3, f"foods stay in the old room: {far}/{n}"
    assert b.layout_failed == 0


def drift(**kw):
    """Walk the told planner into food for 1,500 decisions: farthest any food strays from where it
    was laid in the same life, and meals."""
    e = make(arena_size=9.0, **kw)
    o, info = e.reset(seed=4497)
    pol = V.make_forager("P", e, 4497)
    worst, ate = 0.0, sum(info["ate_total"].values())
    for _ in range(1500):
        o, _, term, _, info = e.step(pol.act(o))
        assert np.isfinite(e.w.data.qpos).all()
        if term:
            o, info = e.reset()
            pol.new_life()
        for n, xy in e.last_layout.items():
            worst = max(worst, float(np.hypot(*(e.w.data.xpos[e.w.model.body(n).id][:2] - xy))))
    return worst, sum(info["ate_total"].values()) - ate


def test_anchor():
    still, meals = drift(anchor_food=True)
    loose, _ = drift(anchor_food=False)
    print("strays at most", round(still, 3), "m anchored,", round(loose, 3), "m loose; meals", meals)
    assert still < 0.25 < loose, (still, loose)
    assert meals >= 3, "anchored food must still feed him"


def test_refusals_and_table():
    for bad in (3.0, 50.0):
        try:
            make(arena_size=bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    row = lambda f, m, d: {"forager": f, "seed": 1, "floor_meals": m, "decisions": d, "deaths": 0,
                           "per_1k": 1000 * m / d}
    t = V6.pooled([row("W", 1, 1000), row("W", 0, 3000), row("P", 5, 1000)])
    assert t["W"]["per_1k"] == 0.25 and t["P"]["per_1k"] == 5.0
    assert "V6" not in V.WORLDS and len(V.all_cells()) == 100


def planted(**over):
    """Every cell of a gate where V0 fails and V6, V6s pass; `over` moves one (world, forager)."""
    base = {"V0": dict(P=5.4, R=3.2, M=3.0, W=.9, **{"M-x": 2.9})}
    base["V6"] = base["V6s"] = dict(P=5.4, R=1.5, M=4.4, W=.55, **{"M-x": 1.2})
    base = {w: dict(x) for w, x in base.items()}
    for (w, f), x in over.get("move", {}).items():
        base[w][f] = x
    return {f"{w}|{f}|{s}": {"world": w, "forager": f, "seed": s, "decisions": V.N_DEC,
                             "per_1k": base[w][f]} for w, f, s in V6.gate_cells()}


def judged(cells):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / V6.SUMMARY
        f.write_text(json.dumps({"cells": cells}))
        return V6.judge(V6.load(f))


def refused(fn, word):
    try:
        fn()
    except V.Refused as e:
        assert word in str(e), e
        return
    raise AssertionError("not refused: " + word)


def test_gate():
    assert len(V6.gate_cells()) == len(set(V6.gate_cells())) == 65
    assert not set(V6.SEEDS) & {4498, 4499, 4497, *V.SEEDS}
    r = judged(planted())
    assert r["venues"] == ["V6", "V6s"] and not r["gate_broken"]
    # each clause alone can fail a world, and only that world (P and W are shared by both sights)
    for move, left in (({("V6", "R"): 1.9}, ["V6s"]), ({("V6s", "M"): 2.2}, ["V6"]),
                       ({("V6", "M-x"): 1.9}, ["V6s"]), ({("V6", "W"): 0.8}, []),
                       ({("V6", "P"): 4.4}, [])):
        assert judged(planted(move=move))["venues"] == left, move
    good_v0 = {("V0", k): x for k, x in dict(P=5.4, R=1.5, M=4.4, W=.5, **{"M-x": 1.2}).items()}
    r = judged(planted(move=good_v0))
    assert r["gate_broken"] and r["venues"] == []
    for lost, want in ((1, ["V6", "V6s"]), (2, ["V6s"])):         # 4 of 5 passes, 3 of 5 does not
        c = planted()
        for s in V6.SEEDS[:lost]:
            c[f"V6|M|{s}"]["per_1k"] = 1.0
        assert judged(c)["venues"] == want


def test_reader_door():
    c = planted()
    for spoil in (lambda x: x.pop("V6|M|4501"), lambda x: x["V6|M|4501"].update(decisions=9),
                  lambda x: x.update({"V0|P|4503": {"error": "boom"}}),
                  lambda x: x["V6s|R|4502"].update(world="V6")):
        d = json.loads(json.dumps(c))
        spoil(d)
        refused(lambda: judged(d), "1 of 65 cells not whole")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "draft.md").write_text("**STATUS: DRAFT.** later FROZEN\n")
        (d / "ok.md").write_text("**STATUS: FROZEN today**\n")
        refused(lambda: V6.read(d, d / "draft.md"), "not FROZEN")
        refused(lambda: V6.read(d, d / "ok.md"), "not home")
        (d / V6.SUMMARY).write_text(json.dumps({"cells": c}))
        assert V6.read(d, d / "ok.md")["venues"] == ["V6", "V6s"]
        refused(lambda: V6.read(d, d / "ok.md"), "already read once")


def test_kernel_path():
    """The kernel's own runner, end to end on 60 decisions: worlds reach the cells, errors are records."""
    with tempfile.TemporaryDirectory() as d:
        r = V6.in_kernel(d, 2, [("V6s", "R", 4497), ("V0", "W", 4497), ("V6", "nobody", 4497)], 60)
        assert r["V6s|R|4497"]["decisions"] == r["V0|W|4497"]["decisions"] == 60
        assert "KeyError" in r["V6|nobody|4497"]["error"]
        assert set(json.loads((Path(d) / V6.SUMMARY).read_text())["cells"]) == set(r)
    for name, sight, room in (("V6", 2.5, 9.0), ("V6s", 1.5, 9.0), ("V0", None, None)):
        with V6.world(name, V6.GATE[name]):
            e = V.make_env(name, 4497)
        assert (e.sight_range, e.arena_size, e.anchor_food) == (sight, room, name != "V0")
    assert set(V.WORLDS) == {"V0", "V1", "V2", "V3"}


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
