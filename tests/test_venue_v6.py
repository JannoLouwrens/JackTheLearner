"""J63 V6: `arena_size` and `anchor_food` do what they say, and default to today's world.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_venue_v6.py
"""
import sys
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


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
