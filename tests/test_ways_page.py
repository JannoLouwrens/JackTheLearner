"""J75's page "ways" (experiments/forge/plate_job.py, experiments/two_ways.py): the real learner, short lives, then the reader on planted ones.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_ways_page.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
from experiments import pilot_b as B, pilot_b2 as B2, two_ways as TW     # noqa: E402
from experiments.forge import plate_job as J                             # noqa: E402
import test_plate_job as Q                                               # noqa: E402

SEED, N = 1810, 5_600                                                    # the timing seed, judged by no page; brain B learns from 5,000


def flown(arm, keep=None, n=N):
    """cell() as the kernel runs it; also the learner, and every push the world was really given."""
    made, pushes, was = [], [], (B.make_b, B2.make_world, B.run_b)

    def make_b(*a, **k):
        made.append(was[0](*a, **k))
        return made[-1]

    def make_world(*a, **k):
        env = was[1](*a, **k)
        step = env.step
        env.step = lambda u: (pushes.append(np.array(u, np.float32)), step(u))[1]
        return env
    B.make_b, B2.make_world = make_b, make_world
    try:
        r = J.cell("ways", arm, SEED, n, keep)
        assert B.make_b is make_b and B2.make_world is make_world and B.run_b is was[2], "the patches must be taken off again"
    finally:
        B.make_b, B2.make_world = was[:2]
    m = made[0] if made else None
    return dict(r, rc=0), (m[0] if isinstance(m, tuple) else m), np.array(pushes)


def net(m):
    import jax
    return [np.asarray(x) for x in jax.tree_util.tree_leaves((m.policy.actor_state.params, m.policy.qf_state.params))]


def test_mode_off_is_todays_learner():
    a, ma, pa = flown("S")
    was = J.WAYS
    try:
        J.WAYS = dict(was, O="off")
        own = TW.TwoWays.__init__
        env_only = {}

        def no_mover(self, *x, **k):
            own(self, *x, **k)
            env_only["w"] = self
            self.me_off = True
        TW.TwoWays.__init__ = no_mover
        try:
            made = []
            keep, B.make_b = B.make_b, lambda *x, **k: (made.append(keep(*x, **k)), made[-1])[1]
            try:
                J.cell("ways", "O", SEED, N)
            except AttributeError as e:                                  # no mover, so nothing of his to record: the life itself is over by then
                assert "trips" in str(e), e
            finally:
                B.make_b = keep
        finally:
            TW.TwoWays.__init__ = own
    finally:
        J.WAYS = was
    m = made[0][0] if isinstance(made[0], tuple) else made[0]
    assert type(m.replay_buffer) is TW.PushedReplay and type(ma.replay_buffer) is not TW.PushedReplay
    assert np.array_equal(m.replay_buffer.actions[:N], ma.replay_buffer.actions[:N]) and np.array_equal(m.replay_buffer.rewards[:N], ma.replay_buffer.rewards[:N])
    assert all(np.array_equal(x, y) for x, y in zip(net(m), net(ma))) and env_only["w"].turns == [N, 0]
    assert J.fault(a, "ways", "S", SEED, N) is None, J.fault(a, "ways", "S", SEED, N)


def test_each_arm_lives_as_it_says():
    with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
        for arm in "OFA":
            r, m, pushes = flown(arm, d)
            why = J.fault(r, "ways", arm, SEED, N)
            assert why is None, (arm, why)
            print("   ", arm, r["turns"], "late", r["late_turns"], "trips", r["trips"], f"{r['wall_s']} s", flush=True)
            assert r["two_ways"] == {"O": "choice", "F": "shuffled", "A": "alone"}[arm] and sum(r["late_turns"]) == N - N // 2 and r["trips"] > 0
            assert len(pushes) == N
            if arm == "A":
                assert m is None and r["turns"] == [0, N]
            else:
                assert np.array_equal(m.replay_buffer.actions[:N, 0], pushes), "his memory must hold the push that was really made"
                assert J.fault(dict(r, param_resets_done=5), "ways", arm, SEED, N)
            for spoil in (dict(two_ways="own"), dict(turns=[N, 0] if arm != "A" else [1, N - 1]), dict(turn=32), dict(decisions=N - 32)):
                assert J.fault(dict(r, **spoil), "ways", arm, SEED, N), spoil
            J_ = __import__("experiments.lab_own_choice", fromlist=["x"])
            assert J_.grown_from("S" if arm == "F" else "C", f"{d}/mover_ways_{arm}_{SEED}.pt", 1).choice.ready
        want = {f"mover_ways_{a}_{SEED}.pt" for a in "OFA"} | {f"brain_ways_{a}_{SEED}.zip" for a in "OF"} | {f"actor_ways_{a}_{SEED}.npz" for a in "OF"}
        assert set(os.listdir(d)) == want
        z = np.load(f"{d}/actor_ways_O_{SEED}.npz")
        assert z["mean"].shape == (122,) and z["Dense_0_kernel"].shape[0] == 122


def planted(d, better):
    """20 whole records an arm; meals and starvations as asked."""
    import json
    J.OUT = Path(d)
    for u in J.units("ways"):
        cells = {}
        for a, s in J.plan("ways", u)["cells"]:
            r = Q.rec("ways", a, s, meals=better.get(a, (10, 5))[0] + s % 3, die=better.get(a, (10, 5))[1])
            if a in J.WAYS:
                t = [0, J.T] if a == "A" else [225_600, 74_400]
                r.update(two_ways=J.WAYS[a], turn=128, turns=t, late_turns=[x // 2 for x in t], fed=[[200_000, 1], [10, 1], [250_000, 0]], trips=9)
            cells[f"{a}|{s}"] = dict(r, param_resets_done=None if a == "A" else 5)
        f = J.home("ways", u)
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"cells": cells}))


def test_read():
    keep = J.OUT
    try:
        with tempfile.TemporaryDirectory(dir=Q.TMP) as d:
            says = lambda b: (planted(d, b), J.judge("ways", J.load("ways")))[1]
            v = says({"O": (20, 2)})
            assert v["says"] == "EATS MORE AND LIVES LONGER" and v["judged"] == "O" and not v["alone"]["over_today"]["eats"]
            assert v["late_meals_per_1k_by_who_drove"]["O"] == dict(brain_b=round(1e3 * 20 / (20 * 112_800), 3), mover=round(1e3 * 20 / (20 * 37_200), 3))
            for b in ({"O": (20, 2), "F": (20, 2)}, {"O": (30, 1), "F": (20, 5)}, {"F": (10, 2)}):
                assert says(b)["says"] == "THE CONTROL DID NOT FAIL: NO YES", b
            assert says({})["says"] == "NOT SHOWN" and says({"O": (4, 8)})["says"] == "THE SECOND WAY COSTS HIM"
            v = says({"A": (20, 2)})
            assert v["says"] == "NOT SHOWN" and v["alone"]["over_today"]["eats"] and v["alone"]["over_today"]["lives"]
            assert says({"A": (4, 8)})["alone"]["today_over_alone"]["eats"]
    finally:
        J.OUT = keep


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
