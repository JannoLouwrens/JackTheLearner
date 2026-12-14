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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
