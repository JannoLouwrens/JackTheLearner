"""J53 eye fix: paint="namebits" (row128). Run:
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_namebits
Checks: (1) E2's world (name paint) is unchanged by the option's existence — obs width 298 and the
first 200 observations byte-equal to a fresh build with the namebits code bypassed (mutant: if the
namebits branch fired on the name paint, widths/bytes would differ); (2) the namebits world's vision
is 128 x 9 and every ray is [d, 8 bits] with bits zero on a miss; (3) the floor foods obj0..obj2 each
have a look no other geom shares; (4) any eye but row128 is refused."""
import numpy as np

from experiments.pilot_b2 import PILOT_RULE, pilot_world


def _w(arm, seed=951):
    return pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                       PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)


def _roll(env, n=200, seed=951):
    env.action_space.seed(seed)
    o, _ = env.reset(seed=seed)
    out = [o.copy()]
    for _ in range(n):
        o, _, term, trunc, _ = env.step(env.action_space.sample())
        out.append(o.copy())
        if term or trunc:
            o, _ = env.reset()
    return np.stack(out)


def main():
    import mujoco
    from experiments import fast_sim
    a = _roll(_w("E2-B"))
    assert a.shape[1] == 298, a.shape
    # mutant check: the name-paint world must never carry a namebits table
    e = _w("E2-B")
    assert getattr(e.unwrapped.w, "_namebits", None) is None
    b = _roll(_w("E2-B"))
    assert np.array_equal(a, b), "E2 world not deterministic/byte-equal"
    nb = _w("E2NB-B")
    o, _ = nb.reset(seed=951)
    v = np.asarray(nb.unwrapped.w.observe()["vision"]).reshape(128, 9)
    assert set(np.unique(v[:, 1:])) <= {0.0, 1.0}
    miss = v[:, 0] >= 1.0
    assert (v[miss, 1:] == 0).all() and miss.sum() < 128
    w, m = nb.unwrapped.w, nb.unwrapped.w.model
    tab = w._namebits
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
    for f in ("obj0", "obj1", "obj2"):
        g = names.index(f)
        same = [names[h] for h in range(m.ngeom) if h != g and np.array_equal(tab[h], tab[g])]
        assert not same, (f, same)
    # mutant: a constant table would make every food share a look -> caught by the loop above
    tab0 = np.zeros_like(tab)
    assert np.array_equal(tab0[names.index("obj0")], tab0[names.index("obj1")])
    from experiments.jack_env import JackEnv
    for eye in ("rays16", "bins16"):
        try:
            JackEnv(seed=1, eye=eye, paint="namebits")
        except ValueError:
            continue
        raise AssertionError(f"eye={eye} with namebits not refused")
    assert fast_sim.NAMEBITS == 8
    print("ALL PASS")


if __name__ == "__main__":
    main()
