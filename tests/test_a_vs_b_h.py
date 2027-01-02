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
            H.meals(r["lives"], 0, T), H.starved(r["lives"], 0, T)
            print("   ", arm, r["decisions"], "decisions in a memory of", n, "|", m._n_updates, "updates | redraws", r["param_resets_done"], flush=True)
    finally:
        b.make_b, b2.arm_cfg, H.SAME_MARKS = own, cfg, True


if __name__ == "__main__":
    for t in (rule, memory, world_turns_as_the_code_says, lives):
        t()
        print("ok", t.__name__, flush=True)
    print("PASS")
