"""What he is paid for (docs/research/prereg/pay_need.md): the pay changes, the world and his body do not.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_pay_need.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments import pilot_b2 as p2             # noqa: E402
from experiments.jack_env import JackEnv           # noqa: E402

ON = dict(food_floor_only=True, eye_frame="body", motor_frame="body", native_substep=True)


def feed(env, name):
    """The coming decision ends with `name` eaten (booked as drives.substep books it, just before drives.decide closes the decision)."""
    dl, real = env.w.drives, env.w.drives.decide

    def decide():
        dl.decide = real
        dl._ate += dl._food[name][1]
        dl.ate_total[name] += 1
        return real()
    dl.decide = decide


def life(arm, plan, seed=1471, n=60):
    """plan {decision: (energy just before, foods eaten)} -> [(obs, reward, e before, e after, died)]."""
    env = p2.pilot_world(arm, **ON)(seed)
    env.reset(seed=seed)
    rng, out = np.random.default_rng(5), []
    for t in range(n):
        e, foods = plan.get(t, (None, ()))
        if e is not None:
            env.w.drives.state.e = e
        for f in foods:
            feed(env, f)
        before = env.w.drives.state.e
        o, r, died, cut, _ = env.step(rng.uniform(-1, 1, env.action_space.shape))
        out.append((o.tobytes(), r, before, env.w.drives.state.e, died))
        if died or cut:
            env.reset()
    return out, env


def test_pays_what_he_took_up():
    plan = {5: (0.2, ("obj0",)), 10: (0.69, ("obj0",)), 15: (0.9, ("obj0",)), 20: (1.0, ("obj0",)), 25: (0.8, ("obj0", "obj1")), 30: (0.1, ("obj0", "obj1"))}
    runs = {a: life(a, plan)[0] for a in ("R4-BK1", "PAY-A", "PAY-N", "PAY-S")}
    nu = life("PAY-A", {}, n=1)[1].w.drives._food["obj0"][1]
    flat, need = runs["R4-BK1"], runs["PAY-N"]
    for a, r in runs.items():                       # one world, one body: only the number called pay differs
        assert [(x[0], x[2], x[3], x[4]) for x in r] == [(x[0], x[2], x[3], x[4]) for x in flat], a
    for t in range(len(flat)):
        ate = len(plan.get(t, (0, ()))[1])
        meal = {a: runs[a][t][1] - need[t][1] for a in runs}
        assert abs(meal["R4-BK1"] - 100 * ate) < 1e-9 and abs(meal["PAY-S"] - p2.PAY_FLAT_S * ate) < 1e-9, t
        if not ate:
            assert meal["PAY-A"] == 0.0, t          # resting or walking full, no top-up is paid
            continue
        burned = need_burn(flat, t)
        want = min(ate * nu, 1.0 - flat[t][2] + burned) / nu
        assert abs(meal["PAY-A"] - 100 * want) < 1.0, (t, meal["PAY-A"], want)
    paid = {t: runs["PAY-A"][t][1] - need[t][1] for t in plan}
    assert abs(paid[5] - 100) < 1e-9 and abs(paid[30] - 200) < 1e-9, paid      # hungry: exactly today's pay
    assert paid[20] < 1.0 and 25 < paid[15] < 40, paid                          # full: nothing; nearly full: a third
    print("paid", {t: round(x, 1) for t, x in paid.items()}, "floor meal", round(nu, 3))


def need_burn(run, t):
    """Energy burned in a decision, read off the last decision before t in which he neither ate nor sat at the clip."""
    for x in reversed(run[:t]):
        if x[3] < 1.0 and x[3] < x[2]:
            return x[2] - x[3]
    return 0.0


def test_a_body_that_dies_took_up_nothing():
    env = p2.pilot_world("PAY-A", **ON)(1471)
    env.reset(seed=1471)
    feed(env, "obj0")
    dl, eat = env.w.drives, env.w.drives.decide

    def eat_and_break():
        eat()
        dl.state.i = 0.0
    dl.decide = eat_and_break
    _, r, died, _, _ = env.step(np.zeros(env.action_space.shape))
    assert died and r <= 0, (died, r)


def test_arms_differ_in_pay_alone():
    base = p2.arm_cfg("R4-BK1")
    for a, want in {"PAY-A": {"reward"}, "PAY-N": {"eat_pay"}, "PAY-S": {"eat_pay"}}.items():
        c = p2.arm_cfg(a)
        assert {k for k in set(c) | set(base) if c.get(k) != base.get(k)} == want, a


def test_refusals():
    try:
        JackEnv(seed=1, reward="dr100-absorbed")
    except ValueError as e:
        assert "reward must be one of" in str(e)
    else:
        raise AssertionError("a misspelt pay was taken")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k, flush=True)
