"""Page "ways2" (prereg/two_ways_seat.md): his self-taught mover beside the SEAT'S learner. Real short lives on exactly full memories, then the reader on planted ones.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_ways2_page.py [NAME ...]
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
from experiments import pilot_b as B, pilot_b2 as B2, two_ways as TW     # noqa: E402
from experiments.forge import plate_job as J                             # noqa: E402
from experiments.lab_turned import N as BINS, P as PUSH, spin            # noqa: E402
from experiments.lab_turned_learn import TurnedReplay, turn              # noqa: E402
import test_plate_job as Q                                               # noqa: E402
from test_ways_page import net                                           # noqa: E402

SEED, N = 1978, 5_600                                                    # the timing seed, judged by no page; brain B learns from 5,000


def flown(arm, keep=None, n=N, size=N, marks=None):
    """cell() as the kernel runs it, in a memory of `size`: the record, the learner, his mover, every push the world was really given."""
    made, movers, pushes, was, init = [], [], [], (B.make_b, B2.make_world, B2.arm_cfg), TW.TwoWays.__init__

    def make_b(*a, **k):
        assert k.get("buffer_size") is None, "the page's memory holds the whole life"
        made.append(was[0](*a, **{**k, "buffer_size": size}))
        return made[-1]

    def make_world(*a, **k):
        env = was[1](*a, **k)
        step = env.step
        env.step = lambda u: (pushes.append(np.array(u, np.float32)), step(u))[1]
        return env

    def watched(self, *a, **k):
        init(self, *a, **k)
        movers.append(self)
    B.make_b, B2.make_world, TW.TwoWays.__init__ = make_b, make_world, watched
    if marks:
        B2.arm_cfg = lambda x: dict(was[2](x), param_resets=marks)
    r = None
    try:
        r = dict(json.loads(json.dumps(J.cell("ways2", arm, SEED, n, keep))), rc=0)
    except AttributeError as e:                                          # coin off: no mover, so nothing of his to record; the life itself is over by then
        assert "trips" in str(e), e
    finally:
        B.make_b, B2.make_world, B2.arm_cfg = was
        TW.TwoWays.__init__ = init
    m = made[0][0] if isinstance(made[0], tuple) else made[0]
    return r, m, movers[0] if movers else None, np.array(pushes)


def test_one_memory_does_both():
    """Planted: the row holds the push that was MADE, and a draw turns look, motion and that push by one angle, as TurnedReplay does given the same rows."""
    from gymnasium import spaces
    kw = dict(observation_space=spaces.Box(-np.inf, np.inf, (122,), np.float32), action_space=spaces.Box(-1, 1, (8,), np.float32), device="cpu", handle_timeout_termination=True, turn_seed=3)
    both, plain, g = TW.PushedTurned(64, **kw), TurnedReplay(64, **kw), np.random.default_rng(0)
    for _ in range(64):
        o, o2, chosen, given = g.random((1, 122)), g.random((1, 122)), g.uniform(-.6, .6, (1, 8)), g.uniform(-.6, .6, 8)
        for q, a, info in ((both, chosen, {"pushed": given}), (plain, given[None], {})):
            q.add(o, o2, a, np.zeros(1), np.zeros(1), [info])
    i = np.arange(64)
    x, y = both._get_samples(i), plain._get_samples(i)
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(x[:5], y[:5]) if a is not None)
    k = np.random.default_rng([3, 1226]).integers(0, BINS, 64)
    assert len(set(k.tolist())) > 8 and np.allclose(x.observations.numpy(), turn(both.observations[:, 0], k))
    assert np.allclose(x.actions.numpy()[:, PUSH], np.clip(spin(both.actions[:, 0][:, PUSH], k), -1, 1), atol=1e-6)


def test_coin_off_is_the_seat():
    r, t, none, _ = flown("T")
    was = J.WAYS2
    try:
        J.WAYS2 = dict(was, G="off")
        _, o, two, _ = flown("G")
    finally:
        J.WAYS2 = was
    assert none is None and two.turns == [N, 0] and type(o.replay_buffer) is TW.PushedTurned and type(t.replay_buffer) is TurnedReplay
    assert np.array_equal(o.replay_buffer.actions, t.replay_buffer.actions) and np.array_equal(o.replay_buffer.rewards, t.replay_buffer.rewards)
    assert all(np.array_equal(x, y) for x, y in zip(net(o), net(t))) and t._n_updates > 0
    assert J.fault(r, "ways2", "T", SEED, N) is None, J.fault(r, "ways2", "T", SEED, N)


def test_each_arm_lives_as_it_says():
    """Whole on an exactly full memory, and G once more in one that forgot a third and redrew its nets; nets and scales kept; N is led nowhere by what it learned."""
    along = {}
    for arm, size, marks in (("G", N, None), ("W", N, None), ("N", N, None), ("G", 3_712, [5_300])):
        with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
            r, m, two, pushes = flown(arm, d, size=size, marks=marks)
            q = m.replay_buffer
            assert type(q) is TW.PushedTurned and q.full and m._n_updates > 0 and r["param_resets_done"] == bool(marks)
            why = J.fault(dict(r, param_resets_done=0), "ways2", arm, SEED, N)
            assert why is None, (arm, why)
            assert r["two_ways"] == J.WAYS2[arm] and r["turned"] and not r["marks_turned"] and r["kept"] is True and r["trips"] > 0 and len(pushes) == N
            last = np.arange(N - size, N)
            assert np.array_equal(q.actions[last % size, 0], pushes[last]), "his memory must hold the push that was really made"
            assert two.me.way.wrong is (arm == "N") and two.me.kind == ("S" if arm == "W" else "C")
            assert set(os.listdir(d)) == {f"mover_ways2_{arm}_{SEED}.pt", f"brain_ways2_{arm}_{SEED}.zip", f"actor_ways2_{arm}_{SEED}.npz"}
            J.number(r["lives"])
            if not marks:
                along[arm] = float(np.mean(two.me.off))
            print("   ", arm, "memory", size, r["turns"], "trips", r["trips"], "push along the goal", round(float(np.mean(two.me.off)), 2), f"{r['wall_s']} s", flush=True)
            for spoil in (dict(two_ways="alone"), dict(turns=[N, 0]), dict(turn=32), dict(turned=False), dict(marks_turned=True), dict(param_resets_done=5), dict(decisions=N - 32)):
                assert J.fault(dict(dict(r, param_resets_done=0), **spoil), "ways2", arm, SEED, N), spoil
    assert along["G"] > .5 and along["W"] > .5 and abs(along["N"]) < .35, along


def planted(d, better, **spoil):
    J.OUT = Path(d)
    for u in J.units("ways2"):
        cells = {}
        for a, s in J.plan("ways2", u)["cells"]:
            r = dict(Q.rec("ways2", a, s, meals=better.get(a, (10, 5))[0] + s % 3, die=better.get(a, (10, 5))[1]), param_resets_done=5, turned=True, marks_turned=False)
            if a != "T":
                t = [225_600, 74_400]
                r.update(two_ways=J.WAYS2[a], turn=128, turns=t, late_turns=[x // 2 for x in t], fed=[[200_000, 1], [10, 1], [250_000, 0]], trips=9)
            cells[f"{a}|{s}"] = dict(r, **(spoil if a == "G" else {}))
        f = J.home("ways2", u)
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"cells": cells}))


def test_read():
    keep = J.OUT
    try:
        with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
            def says(b):
                planted(d, b)
                v = J.judge("ways2", J.load("ways2"))
                return v["says"], v["his_choice"]
            assert says({}) == ("NOT SHOWN", "NOT ASKED")
            assert says({"G": (20, 2)}) == ("EATS MORE AND LIVES LONGER", "ADDS")
            assert says({"G": (20, 2), "W": (20, 2)}) == ("EATS MORE AND LIVES LONGER", "NOT SHOWN TO ADD")       # W above today refuses nothing here
            assert says({"G": (30, 1), "N": (20, 5)}) == says({"N": (10, 2)}) == ("THE CONTROL DID NOT FAIL: NO YES", "NOT ASKED")
            assert says({"G": (4, 8)}) == ("THE SECOND WAY COSTS HIM", "NOT ASKED")
            planted(d, {"G": (20, 2)})
            v = J.judge("ways2", J.load("ways2"))
            assert len(v["by_seed"]["G"]) == 17 and set(v["late_meals_per_1k_by_who_drove"]) == set("GWN") and v["judged"] == "G" and v["twin"] == "N"
            for bad in (dict(turned=False), dict(two_ways="shuffled"), dict(param_resets_done=6)):
                planted(d, {}, **bad)
                Q.refused(lambda: J.load("ways2"), "not whole")
            Q.refused(lambda: J.may("ways2"), "not priced yet")
    finally:
        J.OUT = keep


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and (not sys.argv[1:] or k in sys.argv[1:]):
            f()
            print("ok", k, flush=True)
