"""experiments/own_eye.py and page eyes: turning his 128 rays is the seat's own turn seen finer; each arm is the learner it says; planted reads; real lives on a full memory.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_own_eye.py [fast]
"""
import functools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_plate_job as TJ                                                # noqa: E402
from experiments import learned_eye as L, own_eye as E, pilot_b as B, pilot_b2 as B2, stage2_venue as Q   # noqa: E402
from experiments.fast_sim import bins16                                    # noqa: E402
from experiments.forge import plate_job as J                               # noqa: E402
from experiments.lab_turned import P, V, spin                              # noqa: E402
from experiments.lab_turned_learn import TurnedReplay, turn as seat_turn   # noqa: E402

TMP = TJ.TMP


def both_eyes(n=400, seed=1953):
    """One life lived twice by the same pushes: what his own eye saw, what the labelled one saw, and the labelled rays its bins were made of."""
    out, rows = {}, []
    for arm in "DB":
        c = {**B2.arm_cfg(J.BRAIN), **(E.EYE if arm == "D" else {})}
        env = J.dress(B2.make_world, "eyes", arm, n, {})(seed, food_floor_only=True, eye_frame="body", motor_frame="body", native_substep=True, paint=c["paint"], eye=c["eye"], move_cost_dial=True, reward=c["reward"], terminal_obs="dying")
        g, o, seen = np.random.default_rng(0), env.reset(seed=seed)[0], []
        for t in range(n):
            if t % 20 == 0:
                push = np.r_[np.zeros(6), g.uniform(-1, 1, 2)]
            o, _, term, trunc, _ = env.step(push)
            seen.append(np.array(o, np.float32))
            if arm == "B":
                rows.append(np.array(env.unwrapped.w._row_last, np.float32))
            if term or trunc:
                env.reset()
        out[arm] = np.array(seen)
    return out["D"], out["B"], np.array(rows)


def test_one_turn_two_eyes():
    own, lab, rows = both_eyes()
    n, k = len(own), np.random.default_rng(1).integers(0, 16, len(own))
    assert own.shape == (n, E.SIZE) and lab.shape == (n, 122) and rows.reshape(n, 128, -1)[:, :, 1:].any()
    assert (own[:, E.SIGHT:] == lab[:, 80:]).all(), "behind the look, the two eyes' numbers are the same"
    assert (own.reshape(n, -1)[:, :E.SIGHT].reshape(n, 128, 9)[:, :, 0] == rows.reshape(n, 128, -1)[:, :, 0]).all(), "the same rays, in the same order"
    a, b = E.turn(own, k), seat_turn(lab, k)
    assert (a[:, E.SIGHT:] == b[:, 80:]).all() and np.abs(a[:, E.V] - own[:, E.V]).max() > .1
    # the labelled rays, turned as his are, make the bins that the seat's turn makes
    at = (np.arange(128)[None] - 8 * k[:, None]) % 128
    for i in range(n):
        assert np.array_equal(bins16(rows[i].reshape(128, -1)[at[i]]), b[i, :80])
        assert np.array_equal(a[i, :E.SIGHT].reshape(128, 9), own[i, :E.SIGHT].reshape(128, 9)[at[i]])
    assert np.allclose(E.turn(a, -k), own, atol=1e-5) and (E.turn(own, 0 * k) == own).all()
    # his eye is not blind to the turn: the decoder's sectors are four, so a turn by one bin moves what it says
    import jax
    d = L.RayDecoder()
    w = d.init(jax.random.PRNGKey(0), own[:1])
    f = lambda o: np.asarray(d.apply(w, o))[:, :64].reshape(n, 4, 16)
    assert np.allclose(f(E.turn(own, 0 * k + 4)), np.roll(f(own), 1, 1)) and not np.allclose(f(E.turn(own, 0 * k + 1)), f(own))


def test_a_draw_turns_by_one_angle():
    from gymnasium.spaces import Box
    g, n = np.random.default_rng(2), 64
    q = E.TurnedRays(n, Box(-9, 9, (E.SIZE,), np.float32), Box(-1, 1, (8,), np.float32), device="cpu", turn_seed=5)
    O, O2, A = g.normal(size=(n, E.SIZE)).astype(np.float32), g.normal(size=(n, E.SIZE)).astype(np.float32), g.uniform(-.7, .7, (n, 8)).astype(np.float32)
    for i in range(n):
        q.add(O[i][None], O2[i][None], A[i][None], np.zeros(1), np.zeros(1), [{}])
    s, used = q._get_samples(np.arange(n)), set()
    for i in range(n):
        fit = [k for k in range(16) if np.allclose(E.turn(O[i:i + 1], [k]), s.observations[i], atol=1e-5)]
        assert len(fit) == 1 and np.allclose(E.turn(O2[i:i + 1], fit), s.next_observations[i], atol=1e-5)
        assert np.allclose(s.actions[i][P], np.clip(spin(A[i][P], fit[0]), -1, 1), atol=1e-5) and np.allclose(s.actions[i][:6], A[i][:6])
        used.add(fit[0])
    assert len(used) > 8
    for cls, size in ((E.TurnedRays, 122), (TurnedReplay, E.SIZE)):
        try:
            cls(n, Box(-9, 9, (size,), np.float32), Box(-1, 1, (8,), np.float32), device="cpu")
        except AssertionError:
            continue
        raise AssertionError("another eye's look was accepted")


def good(a):
    return dict(turned=a != "U", marks_turned=False, ray_decoder=a != "B", eye="bins16" if a == "B" else "row128", paint="kind" if a == "B" else "namebits", senses=122 if a == "B" else E.SIZE, param_resets_done=5)


def test_planted_reads():
    keep, own = (J.OUT, Q.frozen), TJ.rec
    try:
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            TJ.rec = functools.wraps(own)(lambda page, a, *b, **k: dict(own(page, a, *b, **k), **good(a)))
            Q.frozen = lambda t: True
            says = lambda b: (TJ.plant(d, "eyes", b), J.judge("eyes", J.load("eyes")))[1]
            poor = {"U": (5, 9)}
            v = says(poor)
            assert v["says"] == "HIS OWN EYE KEEPS UP" and v["turning_serves_his_own_eye"] and len(v["by_seed"]["D"]) == 12
            assert says({**poor, "D": (20, 2)})["own_over_labelled"]["eats"]
            assert says({**poor, "D": (10, 7)})["says"] == "HIS OWN EYE KEEPS UP"                    # 1.4 x the starvations
            assert says({**poor, "D": (10, 8)})["says"] == "HIS OWN EYE IS BEHIND"                    # 1.6 x: the second half refuses, whatever he eats
            assert says({**poor, "D": (20, 8)})["says"] != "HIS OWN EYE KEEPS UP"
            assert says({**poor, "D": (7, 5)})["says"] == "HIS OWN EYE IS BEHIND"
            v = says({})
            assert v["says"] == "THE CONTROL DID NOT FAIL: NO YES" and not v["turning_serves_his_own_eye"]
            for spoil in (dict(turned=False), dict(marks_turned=True), dict(ray_decoder=False), dict(eye="bins16"), dict(paint="kind"), dict(param_resets_done=6), dict(senses=122), dict(rc=1)):
                TJ.plant(d, "eyes", {}, **spoil)
                TJ.refused(lambda: J.load("eyes"), "D|1945")
            TJ.refused(lambda: J.may("eyes"), "not priced yet")
            for hours, ok in ((9.0, True), (9.1, False)):
                wall = hours * 3600 * 15_000 / J.T
                J.home("eyes", "timing").write_text(json.dumps({"cells": {f"{a}|{s}": dict(own("eyes", a, s, 20_000), **dict(good(a), param_resets_done=0), wall_s=wall) for a, s in J.plan("eyes", "timing")["cells"]}}))
                assert J.may("eyes")["kernel_hours_the_page"] == 108.0 if ok else not TJ.refused(lambda: J.may("eyes"), "too dear")
    finally:
        J.OUT, Q.frozen = keep
        TJ.rec = own


def test_settings():
    a, d = B2.PILOT_R4_ARMS["R4-BK1"], B2.PILOT_E41M_ARMS["E41M-D"]
    assert {k for k in {*a, *d} if a.get(k) != d.get(k)} - {"param_resets"} == set(E.EYE) and all(d[k] == v for k, v in E.EYE.items())


def test_lives(T=5_600, seed=1953):
    """Real lives, learning on, each memory exactly full at the end; D once more with a memory that forgot and nets redrawn; and D whose turns are all zero is U, number for number."""
    import time
    own, cfg, was, seen, lives = B.make_b, B2.arm_cfg, E.TurnedRays, [], {}

    def sized(n):
        def make(*a, **k):
            assert k.get("buffer_size") is None
            seen.append(own(*a, **{**k, "buffer_size": n}))
            return seen[-1]
        return make
    still = type("Still", (was,), {"__init__": lambda q, *a, **k: was.__init__(q, *a, **{**k, "still": True})})
    try:
        for name, a, n, marks in (("D", "D", T, None), ("B", "B", T, None), ("U", "U", T, None), ("D forgot", "D", 3_712, [5_300]), ("D still", "D", T, None)):
            B.make_b, B2.arm_cfg = sized(n), (lambda x: dict(cfg(x), param_resets=marks)) if marks else cfg
            E.TurnedRays = still if name == "D still" else was
            t0 = time.process_time()
            with tempfile.TemporaryDirectory(dir=TMP) as d:
                r = json.loads(json.dumps(dict(J.cell("eyes", a, seed, T, keep=d), rc=0)))
                assert r["kept"] is True, r["kept"]
                k = np.load(Path(d, f"actor_eyes_{a}_{seed}.npz"))
                assert k["mean"].shape == k["var"].shape == (122 if a == "B" else E.SIZE,) and Path(d, f"brain_eyes_{a}_{seed}.zip").stat().st_size > 10_000
            m = seen[-1][0] if isinstance(seen[-1], tuple) else seen[-1]
            q = m.replay_buffer
            assert q.full and q.size() == n and m._n_updates > 0 and r["param_resets_done"] == bool(marks)
            if name != "D still":
                assert J.fault(dict(r, param_resets_done=0), "eyes", a, seed, T) is None, J.fault(r, "eyes", a, seed, T)
                for other in set("DBU") - {a}:
                    assert J.fault(dict(r, param_resets_done=0, plate=other), "eyes", other, seed, T), "another learner passes for it"
            assert sum(r["looks_with_food"]) > 0
            J.number(r["lives"])
            lives[name] = (r["lives"], np.array(q.observations[:n]), np.array(q.actions[:n]))
            print("   ", name, r["decisions"], "decisions |", m._n_updates, "updates | redraws", r["param_resets_done"], "| box CPU-s", round(time.process_time() - t0), flush=True)
        same = lambda x, y: all(np.array_equal(p, q) for p, q in zip(lives[x][1:], lives[y][1:]))
        assert same("D still", "U") and not same("D", "U")
    finally:
        B.make_b, B2.arm_cfg, E.TurnedRays = own, cfg, was


def test_the_empty_plate_on_his_own_rays(n=3_000, seed=1953):
    """The room that shows the empty plate (SHOWN), lived twice by the hand rule's pushes: ray by ray his own eye is told what the labelled eye is told, and no more; off, page eyes lives in today's room."""
    from experiments.j24_bins_forager import BinsForager
    was = J.SHOWN
    world = lambda arm: J.dress(B2.make_world, "eyes", arm, n, {})(seed, food_floor_only=True, eye_frame="body", motor_frame="body", native_substep=True, move_cost_dial=True, reward=B2.arm_cfg(J.BRAIN)["reward"],
                                                                   terminal_obs="dying", **({k: E.EYE[k] for k in ("eye", "paint")} if arm == "D" else dict(eye="bins16", paint="kind")))
    try:
        assert world("D").unwrapped.ripe_look is None and world("B").unwrapped.ripe_look is None
        J.SHOWN = ("eyes",)
        X, Y = world("D"), world("B")
        x, y, F = X.reset(seed=seed)[0], Y.reset(seed=seed)[0], BinsForager(seed)
        wx, wy, foods = X.unwrapped.w, Y.unwrapped.w, X.unwrapped.floor_foods
        gid = {f: int(wx.drives._food[f][0]) for f in foods}
        full = {f: np.array([(__import__("hashlib").sha256(f.encode()).digest()[0] >> b) & 1 for b in range(8)], np.float32) for f in foods}
        eaten, seen = {f: q[1] for f, q in eaten_bits_of(wx, foods, full).items()}, {"full": 0, "eaten": 0, "came back": 0}
        gone = set()
        for _ in range(n):
            u = F.act(np.asarray(y, float))
            x, rx, tx, cx, _ = X.step(u)
            y, ry, ty, cy, _ = Y.step(u)
            assert rx == ry and tx == ty and np.array_equal(x[E.SIGHT:], y[80:])
            rays, kinds = np.asarray(x[:E.SIGHT]).reshape(128, 9), np.asarray(wy._row_last).reshape(128, -1)
            assert np.array_equal(rays[:, 0], kinds[:, 0].astype(rays.dtype))
            if tx or cx:                                       # the dying look: the world has moved on under it
                X.reset(), Y.reset(), F.new_life()
                continue
            for f in foods:
                at = (wx._row_gid == gid[f]) & (rays[:, 0] < 1)
                away = wx.drives.t < wx.drives._respawn_at[f]
                assert (rays[at, 1:] == (eaten if away else full)[f]).all()
                assert (kinds[at, 1 + (2 if away else 0)] == 1).all()
                other = ~at
                assert not (rays[other, 1:] == eaten[f]).all(1).any() and not (rays[other, 1:] == full[f]).all(1).any(), "nothing else looks like it"
                seen["eaten" if away else "full"] += int(at.any())
                seen["came back"] += int(f in gone and not away)
                gone = gone | {f} if away else gone - {f}
        print("    looks", seen, "| food-decisions [marked][regrowing]", X.sign.sum(0).tolist())
        assert min(seen.values()) > 0 and J.not_shown(dict(look="true", food_decisions=X.sign.tolist()), "true") is None and J.not_shown(dict(look="true", food_decisions=X.sign.tolist()), None)
    finally:
        J.SHOWN = was


def eaten_bits_of(w, foods, full):
    """The eaten looks, with the table put back to the full ones first (a food may be regrowing now)."""
    from experiments.ripe_look import eaten_bits
    held = w._namebits.copy()
    for f in foods:
        w._namebits[int(w.drives._food[f][0])] = full[f]
    out = eaten_bits(w, foods)
    w._namebits[:] = held
    return out


def test_an_eaten_look_that_is_taken_is_refused():
    from types import SimpleNamespace as S
    from experiments.ripe_look import eaten_bits
    look = lambda s: np.array([(__import__("hashlib").sha256(s.encode()).digest()[0] >> b) & 1 for b in range(8)], np.float32)
    w = lambda *names: S(_namebits=np.array([look(x) for x in names]), drives=S(_food={"obj0": (0, .3)}))
    assert not np.array_equal(*eaten_bits(w("obj0", "wall0"), ["obj0"])["obj0"])
    try:
        eaten_bits(w("obj0", "obj0 eaten"), ["obj0"])
    except ValueError:
        return
    raise AssertionError("not refused")


def test_a_life_in_the_shown_room(T=5_600, seed=1953):
    """D and the seat live whole there, learning on, memory exactly full; each record is refused when the page is not in SHOWN, and a life from today's room when it is."""
    own, was = B.make_b, J.SHOWN
    try:
        for a in "DB":
            B.make_b = lambda *q, **k: own(*q, **{**k, "buffer_size": T})
            J.SHOWN = ("eyes",)
            with tempfile.TemporaryDirectory(dir=TMP) as d:
                r = json.loads(json.dumps(dict(J.cell("eyes", a, seed, T, keep=d), rc=0)))
            assert r["kept"] is True and J.fault(r, "eyes", a, seed, T) is None, J.fault(r, "eyes", a, seed, T)
            today = dict(r, sign=None)
            assert J.fault(today, "eyes", a, seed, T)
            J.SHOWN = ()
            assert "shows the empty plate" in J.fault(r, "eyes", a, seed, T) and J.fault(today, "eyes", a, seed, T) is None
            print("   ", a, r["decisions"], "decisions | food-decisions by half [marked][regrowing]", r["sign"]["food_decisions"], flush=True)
    finally:
        B.make_b, J.SHOWN = own, was


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and not (k in ("test_lives", "test_a_life_in_the_shown_room") and "fast" in sys.argv):
            f()
            print("ok", k, flush=True)
