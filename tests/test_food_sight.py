"""J63 (PUBLISHED_PRIORS §37): `JackEnv(food_sight_range=...)`, short sight for floor food only.

  pass     every ray whose nearest hit is far food reports exactly what one ray at a time finds once those
           foods are carried out of the room (a second method: no geom groups, `mj_ray` on a copy)
  rest     every other ray, every other sense, the body, the needs and the world's draws are today's
  hole     the easy wrong version (a far food reads as a miss) is caught by the same check
  off      no option: nothing on the world, nothing patched; nonsense is refused

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_food_sight.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import fast_sim as FS             # noqa: E402
from experiments import stage2_venue as V          # noqa: E402
from experiments import stage2_venue_v6 as V6      # noqa: E402

NEAR = 2.5
ROOM = {"arena_size": 9.0, "anchor_food": True}


def make(seed, **kw):
    with V6.world("T", dict(ROOM, **kw)):
        return V.make_env("T", seed)


def judge(env, copy, dist0, gid0):
    """What the 128 rays should say, from today's hits: far foods carried away, one ray at a time."""
    import mujoco
    from experiments import w0 as W
    w = env.w
    food = {w.model.geom(g).id for g in range(w.model.ngeom) if w._kind_of[g] == 0}
    far = [k for k in range(len(gid0)) if int(gid0[k]) in food and dist0[k] > NEAR]
    dist, gid = dist0.copy(), gid0.copy()
    if far:
        mujoco.mj_copyData(copy, w.model, w.data)
        for g in food:
            copy.geom_xpos[g][2] = -100.0
        pos = np.array(w.data.xpos[w.rover_bid], float)
        pos[2] += W.RAY_Z_OFFSET
        out = np.zeros(1, np.int32)
        for k in far:
            v = np.array(w._row_vec[3 * k:3 * k + 3])
            dist[k] = mujoco.mj_ray(w.model, copy, pos, v, W._RAY_GROUPS, 1, -1, out)
            gid[k] = out[0]
    row = np.zeros((len(gid), 1 + FS.N_KINDS), np.float32)
    row[:, 0] = 1.0
    for k in range(len(gid)):
        if gid[k] >= 0 and 0 <= dist[k] <= W.RAY_MAX_RANGE:
            row[k, 0] = dist[k] / W.RAY_MAX_RANGE
            row[k, 1 + w._kind_of[gid[k]]] = 1.0
    return row, far


def walk(seed, n):
    """Both worlds under one line of pushes (the plain forager's, on today's eye). Returns counts."""
    import mujoco
    a, b = make(seed), make(seed, food_sight_range=NEAR)
    copy = mujoco.MjData(b.w.model)
    oa, _ = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    pol = V.make_forager("R", a, seed)
    pol.new_life()
    held = b.w.model.geom_group.copy()
    passed = behind = near = lives = asleep = 0
    for i in range(n):
        want, far = judge(b, copy, a.w._row_dist.copy(), a.w._row_gid.copy())
        got = np.asarray(b.w._row_last).reshape(want.shape)
        assert np.allclose(got, want, atol=1e-6), (seed, i, "far food is not seen through")
        shut = not oa[:80].any()                 # asleep: the eye he learns from is dark in both worlds
        asleep += shut
        assert np.array_equal(ob[:80], 0 * ob[:80] if shut else FS.bins16(got)), "his eye is this row"
        assert np.array_equal(oa[80:], ob[80:]), (i, "another sense moved")
        assert np.array_equal(a.w.data.qpos, b.w.data.qpos)
        assert np.array_equal(b.w.model.geom_group, held), "the foods' group was not put back"
        seen = got[:, 1] > 0
        assert not (seen & (got[:, 0] * 8 > NEAR + 1e-5)).any(), "far food survived"
        passed += len(far)
        behind += int(sum(got[k, 0] < 1.0 for k in far))
        near += int(seen.sum())
        act = pol.act(oa)
        oa, ra, ta, _, _ = a.step(act)
        ob, rb, tb, _, _ = b.step(act)
        assert (ra, ta) == (rb, tb)
        if ta:
            oa, ob = a.reset()[0], b.reset()[0]
            pol.new_life()
            lives += 1
        assert a.w._rng.bit_generator.state == b.w._rng.bit_generator.state if hasattr(a.w._rng, "bit_generator") \
            else np.array_equal(a.w._rng.get_state()[1], b.w._rng.get_state()[1])
    assert asleep < n / 2, asleep
    return passed, behind, near, lives


def test_seen_through():
    tot = np.sum([walk(s, 700) for s in (4497, 4496)], axis=0)
    print("rays through far food", tot[0], "of which found something behind", tot[1], "; near food rays", tot[2],
          "; deaths", tot[3])
    assert tot[0] > 200 and tot[1] > 50 and tot[2] > 50, tot


def test_a_hole_is_caught():
    real = FS._past_far_food

    def hole(self, pos, d, miss):
        food = self._kind_of == 0
        far = (self._row_gid >= 0) & food[np.maximum(self._row_gid, 0)] & (self._row_dist > self._food_sight)
        return np.where(far, 1.0, d), miss | far

    FS._past_far_food = hole
    try:
        walk(4497, 700)
    except AssertionError as e:
        assert "not seen through" in str(e), e
    else:
        raise AssertionError("the hole went unnoticed")
    finally:
        FS._past_far_food = real


def test_the_hand_foragers_cannot_tell():
    """They read food bins only, and near food looks the same: every gate cell in the all-short world IS the cell
    in this one. First what they read, then whole lives, told and on their own senses."""
    from experiments import stage2_venue_own as O
    from experiments import stage2_venue_sitter as S
    held, rng = V.make_forager, np.random.RandomState(0)

    def maker(name, env, seed):
        if name == "S":
            return S.Sitter(env._meals, env.difficulty, seed)
        return O.OwnForager(name, env, seed) if name in O.ARMS else held(name, env, seed)

    class Blinkered:                                     # the same forager, shown noise for every non-food look
        def __init__(self, pol):
            self.pol, self.new_life = pol, pol.new_life

        def act(self, o):
            o = np.array(o)
            o[16:80] = rng.uniform(0, 1, 64)
            return self.pol.act(o)

    try:
        for name in ("R", "M", "M-x", "S", "Mg"):
            lives = []
            for kw, wrap in (({"sight_range": 1.5}, 0), ({"food_sight_range": 1.5}, 0), ({"food_sight_range": 1.5}, 1)):
                V.make_forager = lambda n, e, s: Blinkered(maker(n, e, s)) if wrap else maker(n, e, s)
                with V6.world("T", dict(ROOM, **kw)):
                    r = V.run_cell("T", name, 4497, 1200)
                lives.append([{k: v for k, v in x.items() if k != "recalls"} for x in r["lives"]])
            assert lives[0] == lives[1] == lives[2], (name, lives)
            print("same lives,", name, lives[0][:2])
    finally:
        V.make_forager = held


def test_off_and_refused():
    e = make(4497)
    assert e.food_sight_range is None and "_food_sight" not in e.w.__dict__
    from experiments.jack_env import JackEnv
    ok = {"eye": "row128", "paint": "kind"}
    for kw in ({"food_sight_range": 2.5}, {"food_sight_range": 2.5, "eye": "row128"}, dict(ok, food_sight_range=0.0),
               dict(ok, food_sight_range=9.0), dict(ok, food_sight_range=2.5, sight_range=2.5)):
        try:
            JackEnv(seed=1, **kw)
        except ValueError as err:
            assert "sight_range" in str(err), err
            continue
        raise AssertionError(kw)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k, flush=True)
