"""J54 (1): brain A's world "e2" is E2's eye and nothing else, and the paired timing cell on it
differs from J50's s2 cell only in the world and the json name. Run under jack-std:
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m tests.test_in_world_e2
"""
import ast

from experiments.brain_a import in_world as iw


def test_e2_world_is_e2s_eye():
    s2, e2 = iw.make(0, world="s2"), iw.make(0, world="e2")
    o2, _ = s2.reset(seed=0)
    oe, _ = e2.reset(seed=0)
    u2, ue = s2.unwrapped, e2.unwrapped
    assert (u2.eye, u2.paint) == ("bins16", "kind"), (u2.eye, u2.paint)
    assert (ue.eye, ue.paint) == ("row128", "name"), (ue.eye, ue.paint)
    # E2's deviation 2: no dark eye on the row eye (jack_env's blackout is bins16-only)
    assert u2.eye_blackout is not None and ue.eye_blackout is None
    assert oe.shape[0] > o2.shape[0], (oe.shape, o2.shape)
    # every OTHER world setting is S2-B's
    for k in ("terminal_obs", "eye_frame", "motor_frame", "food_floor_only", "native_substep"):
        assert getattr(u2, k, None) == getattr(ue, k, None), k


def test_unknown_world_refused():
    for bad in ("E2", "row128", "s3"):
        try:
            iw.make(0, world=bad)
        except ValueError:
            continue
        raise AssertionError(f"world {bad!r} was not refused")
    try:
        iw._s2_world(0, "E2-F-blind")
    except ValueError:
        pass
    else:
        raise AssertionError("A must never be built on the blind twin's world")


def test_paired_e2_body_moves_only_world_and_name():
    b2, be = iw.paired_timing_kernel_body("s2"), iw.paired_timing_kernel_body("e2")
    ast.parse(b2)
    ast.parse(be)
    assert '_PNAME, _PWORLD = PAIRED_NAME, "s2"' in b2
    assert '_PNAME, _PWORLD = PAIRED_E2_NAME, "e2"' in be
    diff = [(a, b) for a, b in zip(b2.splitlines(), be.splitlines()) if a != b]
    assert len(b2.splitlines()) == len(be.splitlines()) and len(diff) == 2, diff
    assert iw.paired_timing_kernel_body() == b2
    try:
        iw.paired_timing_kernel_body("pilot")
    except ValueError:
        pass
    else:
        raise AssertionError("paired cell accepted a non-stage-2 world")


def test_overrides_carry_e2_and_life_log():
    o = iw.overrides(20_000, 4201, world="e2", preset="a2off", life_log="/tmp/x")
    assert "+env.wrapper.world=e2" in o and "+env.wrapper.life_log=/tmp/x" in o
    try:
        iw.overrides(20_000, 4201, world="pilot", life_log="/tmp/x")
    except ValueError:
        pass
    else:
        raise AssertionError("life_log accepted on the pilot world")


def test_e2nb_world_is_the_fixed_eye_only():
    """J54 (2): world e2nb = E2-B with J53's paint "namebits"; nothing else moves."""
    e2, nb = iw.make(0, world="e2"), iw.make(0, world="e2nb")
    oe, _ = e2.reset(seed=0)
    on, _ = nb.reset(seed=0)
    ue, un = e2.unwrapped, nb.unwrapped
    assert (un.eye, un.paint) == ("row128", "namebits"), (un.eye, un.paint)
    assert un.eye_blackout is None
    assert on.shape[0] > oe.shape[0], (on.shape, oe.shape)
    for k in ("terminal_obs", "eye_frame", "motor_frame", "food_floor_only", "native_substep", "eye"):
        assert getattr(ue, k, None) == getattr(un, k, None), k


def test_e2_pilot_body_moves_only_name_and_world():
    """the e2 pilot tail = the s2 pilot tail with the name and world swapped; seeds are the prereg's."""
    for (s_seed, e_seed, lr0) in ((4101, 4103, False), (4102, 4104, False), (4101, 4103, True)):
        bs, be = iw.pilot_kernel_body(s_seed, lr0), iw.pilot_kernel_body(e_seed, lr0, "e2")
        compile(be, "job", "exec")
        want = f"_NAME, _SEED, _LR0, _WORLD = {iw.pilot_name(e_seed, lr0, 'e2')!r}, {e_seed}, {lr0!r}, 'e2nb'\n"
        assert want in be, want
        assert '"s2"' not in be.split("_NAME, _SEED")[1].splitlines()[0]
        diff = [(a, b) for a, b in zip(bs.splitlines(), be.splitlines()) if a != b]
        assert len(bs.splitlines()) == len(be.splitlines()) and len(diff) == 1, diff
    assert iw.pilot_name(4103, True, "e2") == "a_pilot_e2_s4103_lr0"
    for bad in ((4101, False, "e2"), (4104, True, "e2"), (3101, False, "e2"), (4103, False, "e3")):
        try:
            iw.pilot_name(*bad)
        except ValueError:
            continue
        raise AssertionError(f"pilot_name accepted {bad}")
    # mutant: an e2 body that forgot to move the world must be caught by the check above
    mut = iw.pilot_kernel_body(4103, False, "e2").replace("'e2nb'\n", '"s2"\n', 1)
    assert f"{False!r}, 'e2nb'\n" not in mut


def test_overrides_carry_e2nb_life_log():
    o = iw.overrides(300_000, 4103, world="e2nb", preset="a2off", life_log="/tmp/x")
    assert "+env.wrapper.world=e2nb" in o and "+env.wrapper.life_log=/tmp/x" in o




def test_e2h_world_is_e2cm_h_exactly():
    """J58 (1): A's world "e2h" is e2c's E2CM-H (MouthEye on namebits) built by B's own pilot_world,
    so the eye A sees is H byte-for-byte; nothing else moves from e2nb but the wrapper."""
    import numpy as np
    from experiments.mouth_eye import MouthEye
    nb, h = iw.make(0, world="e2nb"), iw.make(0, world="e2h")
    onb, _ = nb.reset(seed=0)
    oh, _ = h.reset(seed=0)
    assert isinstance(h, MouthEye) and not isinstance(nb, MouthEye), (type(h), type(nb))
    assert onb.shape[0] - oh.shape[0] == 1152 - 256, (onb.shape, oh.shape)
    np.testing.assert_array_equal(onb[1152:], oh[256:])   # the rest of him passes untouched
    for k in ("terminal_obs", "eye_frame", "motor_frame", "food_floor_only", "native_substep",
              "eye", "paint", "eye_blackout"):
        assert getattr(nb.unwrapped, k, None) == getattr(h.unwrapped, k, None), k
    # the mutant: a plain e2nb world is NOT H (the check above can fail)
    assert not isinstance(iw.make(0, world="e2nb"), MouthEye)


def test_e2h_paired_cell_moves_only_name_and_world():
    e2, e2h = iw.paired_timing_kernel_body("e2"), iw.paired_timing_kernel_body("e2h")
    assert e2h.replace("PAIRED_E2H_NAME", "PAIRED_E2_NAME").replace('"e2h"', '"e2"') == e2


def test_h_pilot_body_moves_only_name_and_world():
    """J58 (a_pilot_h.md): the h pilot tail = the e2 pilot tail with the name and world swapped."""
    for seed, lr0 in ((4103, False), (4104, False), (4103, True)):
        be, bh = iw.pilot_kernel_body(seed, lr0, "e2"), iw.pilot_kernel_body(seed, lr0, "h")
        compile(bh, "job", "exec")
        want = f"_NAME, _SEED, _LR0, _WORLD = {iw.pilot_name(seed, lr0, 'h')!r}, {seed}, {lr0!r}, 'e2h'\n"
        assert want in bh, want
        diff = [(a, b) for a, b in zip(be.splitlines(), bh.splitlines()) if a != b]
        assert len(be.splitlines()) == len(bh.splitlines()) and len(diff) == 1, diff
    assert iw.pilot_name(4103, True, "h") == "a_pilot_h_s4103_lr0"
    for bad in ((4101, False, "h"), (4104, True, "h")):
        try:
            iw.pilot_name(*bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_pilot_est_hours_priced():
    # a_pilot_h.md §Price: 4.0 T4-h a life (fits W50's 4.77 + 0.5 rule); s2/e2 keep their 6.5
    assert iw.PILOT_EST_H == {"s2": 6.5, "e2": 6.5, "h": 4.0, "h2": 4.0, "hz": 4.2}   # h2, hz: added with their preregs
    assert set(iw.PILOT_EST_H) == set(iw.PILOTS)
    import inspect
    assert "est_hours=PILOT_EST_H[pilot]" in inspect.getsource(iw.main)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
