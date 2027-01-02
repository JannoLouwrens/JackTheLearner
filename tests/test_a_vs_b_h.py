"""python -m tests.test_a_vs_b_h  (jack-std): the turn is the world's own turn, the memory is SB3's but for it, the rule can say each thing, two short real lives."""
import json
import sys

import numpy as np

from experiments import a_vs_b_h as H


def world_turns_as_the_code_says():
    """He is turned on the spot in the real room; what he then sees and feels of his own motion must be what `turn` makes of the first look."""
    import mujoco
    from experiments import pilot_b2 as b2
    R = b2.PILOT_RULE
    env = b2.pilot_world("E2CM-H", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(4111)
    env.reset(seed=4111)
    rng, n, worst = np.random.default_rng(0), 0, 0.
    for i in range(60):
        env.step(rng.uniform(-1, 1, 8))
        if i % 6:
            continue
        je = env.unwrapped
        w = je.w
        d, m = w.data, w.model
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "rover_root")
        q = m.jnt_qposadr[j]
        env.lift = lambda: np.linspace(.1, 2.6, 256).astype(np.float32)          # every look its own number, so a shifted or swapped channel cannot pass

        def sees():
            o = je._obs(w.observe_pure())
            dist, hit, codes = env._rays(o)
            v = np.empty(256, np.float32)
            v[0::2], v[1::2] = np.where(hit, 1 - dist, 0), np.where(hit, env.lift()[codes], 0)
            return np.r_[v, o[env.n_vision:]]
        keep, one = d.qpos.copy(), sees()
        for k in (1, 32, 77):
            a = -2 * np.pi * k / 128                                             # he turns right, so everything stands further left
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), keep[q + 3:q + 7])
            d.qpos[q + 3:q + 7] = quat
            mujoco.mj_kinematics(m, d)
            got, want = sees(), H.turn(one[None], [k])[0]
            same = np.abs(got[:256] - want[:256]) < .02
            worst = max(worst, 1 - same.mean())
            wrong = H.turn(one[None], [-k])[0]
            if k != 64 and np.abs(one[H.MOVES]).max() > .02:
                assert np.allclose(got[H.MOVES], want[H.MOVES], atol=.02), (k, got[H.MOVES], want[H.MOVES])
            assert same.mean() > .97, (i, k, same.mean())
            assert (np.abs(got[:256] - wrong[:256]) < .02).mean() < .9, "a turn the wrong way would pass too"
            n += 1
            d.qpos[:] = keep
            mujoco.mj_kinematics(m, d)
    print("    real room:", n, "turns on the spot; at worst", round(100 * worst, 2), "% of the eye's numbers differ")


def memory():
    from gymnasium import spaces
    from stable_baselines3.common.buffers import ReplayBuffer
    O, A, Turned = spaces.Box(-np.inf, np.inf, (298,), np.float32), spaces.Box(-1, 1, (8,), np.float32), H.replay_class()

    def fill(b):
        r = np.random.default_rng(0)
        for i in range(300):
            b.add(r.random(298).astype(np.float32)[None], r.random(298).astype(np.float32)[None], r.uniform(-.7, .7, 8)[None], np.array([i % 7]), np.array([i % 5 == 0]),
                  [{"TimeLimit.truncated": i % 10 == 0}])
        return b

    def get(b):
        np.random.seed(3)
        s = b.sample(256)
        return [np.asarray(x) for x in (s.observations, s.actions, s.next_observations, s.dones, s.rewards)], np.random.randint(1 << 30)
    plain, still = get(fill(ReplayBuffer(500, O, A, "cpu"))), get(fill(Turned(500, O, A, "cpu", still=True)))
    assert all(np.array_equal(x, y) for x, y in zip(plain[0], still[0])) and plain[1] == still[1]
    k = np.random.default_rng([5, 1226]).integers(0, 128, 256)
    for push in (True, False):
        b = fill(Turned(500, O, A, "cpu", turn_seed=5, push=push))
        (o, a, q, done, pay), _ = get(b)
        assert np.allclose(o, H.turn(plain[0][0], k)) and np.allclose(q, H.turn(plain[0][2], k)), "one moment, one angle"
        want = plain[0][1].copy()
        if push:
            want[:, 6:8] = np.clip(H.spin(want[:, 6:8], k), -1, 1)
        assert np.allclose(a, want, atol=1e-6) and np.array_equal(done, plain[0][3]) and np.array_equal(pay, plain[0][4])
        assert np.array_equal(b.observations, fill(ReplayBuffer(500, O, A, "cpu")).observations)


def rule():
    up = np.linspace(.9, 1.1, 8)
    f = lambda *a: H.rule(*(x * up for x in a))["says"]
    assert f(3, 5, 1, 20) == "A eats more and lives longer" and f(1, 20, 3, 5) == "B eats more and lives longer"
    assert f(3, 20, 1, 20) == "A eats more" and f(2, 5, 2, 20) == "A lives longer" and f(1.2, 10, 1, 10) == "NOT SHOWN"
    assert f(3, 21, 1, 20) == "NOT SHOWN" and f(1, 5, 1.1, 20) == "NOT SHOWN", "the other number points the other way"
    assert set(H.A_SEEDS) == set(__import__("experiments.brain_a.in_world", fromlist=["x"]).EYE_SEEDS)
    assert len({s + i for s in H.A_SEEDS for i in range(H.ROOMS)}) == 32 and not {s + i for s in H.A_SEEDS for i in range(H.ROOMS)} & set(H.plain())


def lives():
    """Ruling 315's lesson: real lives, learning on, his memory exactly full at the end; then one that has forgotten a third and had its nets redrawn."""
    from experiments import pilot_b as b, pilot_b2 as b2
    own, cfg, T = b.make_b, b2.arm_cfg, 5_600
    try:
        for arm, n, marks in (("B", T, None), ("X", T, None), ("B", 3_712, [5_300])):
            b.make_b = lambda *a, **k: own(*a, **{**k, "buffer_size": n})
            if marks:
                b2.arm_cfg = lambda x: dict(cfg(x), param_resets=(marks + cfg(x)["param_resets"]) if x == "E2CM-H" else cfg(x)["param_resets"])
                H.SAME_MARKS = False
            seen = []
            r = json.loads(json.dumps(H.cell(arm, 4099, T, watch=seen)))
            m, q = seen[0], seen[0].replay_buffer
            assert q.full and q.size() == n and q.pos == r["decisions"] % n and m._n_updates > 0 and r["turned"] == (arm == "B")
            assert r["param_resets_done"] == bool(marks), r["param_resets_done"]
            assert marks or H.fault(dict(r, rc=0), arm, 4099, T, gpu=False) is None, H.fault(dict(r, rc=0), arm, 4099, T, gpu=False)
            assert H.fault(dict(r, rc=0), arm, 4099, T), "a cell that was not on the T4 is refused"
            H.meals(r["lives"], 0, T), H.starved(r["lives"], 0, T)
            print("   ", arm, r["decisions"], "decisions in a memory of", n, "|", m._n_updates, "updates | redraws", r["param_resets_done"], flush=True)
    finally:
        b.make_b, b2.arm_cfg, H.SAME_MARKS = own, cfg, True


def flight():
    """The cells are the page's; a draft does not fly; the job compiles and is the T4's; a dead cell, a lost kernel, a dear price and a short week each stop it; J69 first."""
    import tempfile
    from pathlib import Path
    flat = [c for u in H.UNITS for c in H.cells(u)]
    assert len(flat) == len(set(flat)) == 36 and {s for a, s in flat if a == "B"} == {s + i for s in H.A_SEEDS for i in range(4)} and {s for a, s in flat if a == "X"} <= {s for a, s in flat if a == "B"}
    assert not {s for _, s in H.cells("timing")} & {s for _, s in flat}
    pin = "a" * 40
    draft, granted, stamped = "**STATUS: DRAFT x**", "**STATUS: DRAFT x**\n**TIMING GRANTED by y**", "**STATUS: FROZEN x**"
    for page, unit, ok in ((draft, 1, 0), (draft, "timing", 0), (granted, 1, 0), (granted, "timing", 1), (stamped, 1, 1)):
        try:
            b = H.body(unit, pin, page)
            assert ok and compile(b, "job", "exec") and "__P" not in b and "jax[cuda12]" in b and 'JACK_REQUIRE_GPU"] = "1"' in b and f"in_kernel({unit!r}, " in b
            assert b.index("torch==2.11.0") < b.index("checkout") < b.index("jax[cuda12]") < b.index("in_kernel(")
        except H.Refused:
            assert not ok, (page, unit)

    def rec(a, s, n, wall=900., **k):
        return {**dict(learner=a, seed=s, decisions=-(-n // 32) * 32, turned=a == "B", mouth_eye="H", jax_backend="gpu", rc=0, wall_s=wall, param_resets_done=(n - 1) // 50_000,
                       lives=[dict(decisions=n, floor_meals=3 if a == "B" else 1, apples=0, cause="energy")]), **k}
    assert H.fault(rec("B", 4111, H.T), "B", 4111, H.T) is None
    for k in (dict(rc=1), dict(error="x"), dict(cut=True), dict(turned=False), dict(jax_backend="cpu"), dict(param_resets_done=6), dict(mouth_eye=None), dict(decisions=299_968), dict(lives=[]), dict(learner="X"), dict(seed=1)):
        assert H.fault(rec("B", 4111, H.T, **k), "B", 4111, H.T), k

    def go(d, bad=None, lost=None, hours=30., wall=600., a_read=True):
        sent, t = [], [0.]
        Path(d, "A.json").write_text("{}") if a_read else None

        def send(u, p, h):
            sent.append(u)
            if u == lost:
                raise H.Refused("lost")
            n = H.T_TIMING if u == "timing" else H.T
            return {"cells": {f"{a}|{s}": rec(a, s, n, wall, **({"rc": 1} if u == bad and i == 2 else {})) for i, (a, s) in enumerate(H.cells(u))}}
        k = dict(out=d, left=lambda: hours, send=send, sleep=lambda x: t.__setitem__(0, t[0] + x), now=lambda: t[0], reader=lambda: sent.append("READ") or {}, a_read=Path(d, "A.json"))
        return H.fly(["timing"], pin, **k) or H.fly(list(H.UNITS), pin, **k), sent, k
    for how, rc, last, n in ((dict(), 0, "READ", 11), (dict(a_read=False), 0, 9, 10), (dict(bad=3), 1, 3, 4), (dict(lost=2), 1, 2, 3), (dict(wall=1200.), 1, "timing", 1), (dict(hours=1.2), 1, None, 0),
                             (dict(hours=2.), 1, "timing", 1)):
        with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
            got, sent, k = go(d, **how)
            assert (got, sent[-1] if sent else None, len(sent)) == (rc, last, n), (how, got, sent)
            if how in (dict(lost=2), dict(bad=3)):
                assert H.fly(list(H.UNITS), pin, **k) == 1 and len(sent) == n, "never flown twice by itself"
    A, B = {s: (3., 5.) for s in H.A_SEEDS}, {s + i: (1. + .1 * i, 20.) for s in H.A_SEEDS for i in range(4)}
    X = {s: (.5, 30.) for s in H.TWIN}
    assert H.judge(A, B, X)["says"] == "A eats more and lives longer" and H.judge(A, B, {**X, 4115: (1.01, 30.)})["says"].startswith("NOT READ")
    assert H.judge({s: A[s] for s in H.A_SEEDS[:5]}, B, X)["says"].startswith("NOT ANSWERED")
    assert H.judge(A, B, X)["by seed, A then B"][4111] == [3, 5, 1.15, 20], "B's number is the mean of his four rooms"
    for f in (H.read, lambda: H.body(1, subprocess_head())):
        try:
            f()
        except H.Refused as e:
            assert "not FROZEN" in str(e), e
        else:
            raise AssertionError("the draft opened a door")


def subprocess_head():
    import subprocess
    return subprocess.run(["git", "-C", str(H.ROOT), "rev-parse", "28b79531"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    for t in (rule, flight, memory, world_turns_as_the_code_says, lives):
        t()
        print("ok", t.__name__, flush=True)
    print("PASS")
