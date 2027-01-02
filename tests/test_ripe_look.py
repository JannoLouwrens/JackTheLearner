"""The look of an eaten food (experiments/ripe_look.py; ruling 296). Run: /data/venvs/jack-std/bin/python tests/test_ripe_look.py"""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import ripe_look as R  # noqa: E402

FOODS = ("obj0", "obj1", "obj2")
SPELL = 50.


def stub():
    d = types.SimpleNamespace(t=0., _food={f: (i, .3) for i, f in enumerate(FOODS)}, ate_total=dict.fromkeys(FOODS, 0),
                              _respawn_at=dict.fromkeys(FOODS, 0.))
    return types.SimpleNamespace(drives=d, _paint_kind=True)


def shares(mode, choose, n=60000, seed=3):
    """A creature that sees the marks meets one food every 20 decisions. Mean ready share of the marked and of the unmarked, look by look; share of food-time marked, regrowing."""
    w = stub()
    d, g = w.drives, np.random.default_rng(seed)
    L = R.Look(w, FOODS, dict.fromkeys(FOODS, SPELL), mode, seed)
    a, b, dark, away = [], [], 0, 0
    for i in range(n):
        d.t += .2
        if i % 20 == 0:
            f = choose(L.marked(), g)
            if f and d.t >= d._respawn_at[f]:
                d.ate_total[f] += 1
                d._respawn_at[f] = d.t + SPELL
        m = L.marked()
        ready = {f: d.t >= d._respawn_at[f] for f in FOODS}
        dark += sum(m.values())
        away += 3 - sum(ready.values())
        x, y = [ready[f] for f in FOODS if m[f]], [ready[f] for f in FOODS if not m[f]]
        if x and y:
            a.append(np.mean(x))
            b.append(np.mean(y))
    return np.mean(a), np.mean(b), dark / n / 3, away / n / 3


def blind(m, g):
    return FOODS[g.integers(3)] if g.random() < .15 else None


def test_true_sign_is_the_truth():
    r, u, dark, away = shares("true", blind)
    assert r == 0 and u == 1 and dark == away


def test_twin_says_nothing_to_one_who_does_not_follow_it():
    r, u, dark, away = shares("false", blind, n=400000)
    print("twin, marks ignored: ready if marked %.3f, if not %.3f; marked %.3f of food-time, regrowing %.3f" % (r, u, dark, away))
    assert abs(r - u) < .05 and abs(dark - away) < .02


def test_known_positive_the_check_sees_a_leak():
    """The OUTSIDER's twin (a WRONG food marked) must show up as a leak in the same check."""
    old = np.random.RandomState.randint
    w = stub()
    d, g = w.drives, np.random.default_rng(3)
    L = R.Look(w, FOODS, dict.fromkeys(FOODS, SPELL), "false", 3)
    last = {}

    class Wrong:
        def randint(self, n):
            return int(g.choice([i for i in range(n) if i != last["f"]]))
    L.rng = Wrong()
    a, b = [], []
    for i in range(100000):
        d.t += .2
        if i % 20 == 0:
            f = blind(None, g)
            if f and d.t >= d._respawn_at[f]:
                last["f"] = FOODS.index(f)
                d.ate_total[f] += 1
                d._respawn_at[f] = d.t + SPELL
                L.marked()
        m = L.marked()
        x, y = ([d.t >= d._respawn_at[f] for f in FOODS if m[f] == q] for q in (True, False))
        if x and y:
            a.append(np.mean(x))
            b.append(np.mean(y))
    assert np.mean(a) - np.mean(b) > .2 and old is np.random.RandomState.randint


def test_twin_leaks_to_one_who_avoids_the_marks():
    """Not a fault of the draw: he leaves marked foods alone, so they stay ready. Printed on the page."""
    r, u, _, _ = shares("false", lambda m, g: next((f for f in FOODS if not m[f]), None))
    print("twin, marks avoided: ready if marked %.3f, if not %.3f" % (r, u))
    assert r > u


def test_refusals():
    w = stub()
    for bad in (lambda: R.Look(w, FOODS, {}, "maybe", 0), lambda: R.Look(types.SimpleNamespace(drives=w.drives), FOODS, {}, "true", 0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("not refused")


def step_pair(mode, n=500, seed=20398):
    """Two rooms, the same pushes (the hand rule's on today's look): only food/obstacle readings may differ, and only while a food regrows."""
    from experiments.j24_bins_forager import BinsForager
    A, B = R.room(seed), R.room(seed)
    a, _ = A.reset(seed=seed)
    B.reset(seed=seed)
    ja, jb = A.unwrapped, B.unwrapped
    if mode:
        R.apply_ripe_look(jb.w, jb.floor_foods, R.regrow_of(jb), mode, seed)
    F, moved, on, off = BinsForager(seed), 0, 0, 0
    was = {}
    for _ in range(n):
        u = F.act(a)
        a, ra, ta, _, _ = A.step(u)
        b, rb, tb, _, _ = B.step(u)
        assert ra == rb and ta == tb and np.array_equal(ja.w.data.qpos, jb.w.data.qpos) and ja.w.drives.t == jb.w.drives.t
        same = np.ones(len(a), bool)
        same[:16] = same[32:48] = False                      # food bins, obstacle bins
        assert np.array_equal(a[same], b[same])
        if not mode:
            assert np.array_equal(a, b)
        elif mode == "true":
            d = jb.w.drives
            k = {f: jb.w._kind_of[d._food[f][0]] for f in jb.floor_foods}
            for f in k:
                away = d.t < d._respawn_at[f]
                assert (k[f] == 2) == away                    # on at the meal, off when it feeds again
                on, off = on + (away and not was.get(f, False)), off + (not away and was.get(f, False))
                was[f] = away
            if all(k[f] == 2 for f in k):
                assert not b[:16].any()
        moved += not np.array_equal(a, b)
        if ta:
            a, _ = A.reset()
            B.reset()
            F.new_life()
    return moved, on, off


def test_in_the_room():
    assert step_pair(None, 120)[0] == 0
    moved, on, off = step_pair("true")
    print("true sign: %d of 500 looks differ, goes on %d times, off %d" % (moved, on, off))
    assert moved and on and off
    assert step_pair("false")[0]


def test_the_option():
    """JackEnv(ripe_look=...) is the same patch; skipped, and said, where the option is not merged."""
    import inspect
    from experiments.jack_env import JackEnv
    if "ripe_look" not in inspect.signature(JackEnv.__init__).parameters:
        print("  SKIPPED: this tree's jack_env.py has no ripe_look")
        return
    kw = dict(seed=5, difficulty=.75, random_layout=True, eye="bins16", paint="kind", lazy_contact_audio=True)
    assert "_ripe_look" not in JackEnv(**kw).w.__dict__
    for m in R.MODES:
        L = JackEnv(ripe_look=m, **kw).w._ripe_look
        assert L.mode == m and all(abs(x - 50.2) < .3 for x in L.regrow.values())
        own = JackEnv(ripe_look=m, **dict(kw, eye="row128", paint="namebits")).w          # his own eye's unlabelled rays take the same sign (01-02)
        assert own._ripe_look.mode == m and own._ripe_look.regrow == L.regrow
    for bad in (dict(kw, ripe_look="maybe"), dict(seed=5, ripe_look="true")):
        try:
            JackEnv(**bad)
        except ValueError:
            continue
        raise AssertionError("not refused")


def test_rule():
    from experiments import ripe_page as P
    n = len(P.SEEDS)
    f = lambda m, h: np.array([(m * (1 + .01 * (i % 3)), h * (1 + .01 * (i % 3))) for i in range(n)])
    J = lambda s, x, t=f(2, 12): P.judge(s, t, x)["says"]
    seat = f(2, 12)
    assert J(f(2.6, 12), seat) == "EATS MORE" and J(f(2, 6), seat).endswith("LIVES LONGER") and J(f(2.6, 6), seat) == "EATS MORE AND LIVES LONGER"
    assert J(f(2.6, 6), f(2.6, 6)).startswith("HELPS, BUT") and J(seat, seat) == "NOT SHOWN", "a twin as good must stop the yes"
    assert J(f(2.6, 14), seat) == "NOT SHOWN", "more meals and more starvations is no yes"
    assert J(f(1.5, 14), seat) == "THE SIGN COSTS HIM"
    try:
        P.judge(seat[:3], seat, seat)
    except ValueError:
        return
    raise AssertionError("not refused")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
