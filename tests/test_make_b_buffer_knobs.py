"""J55 (prereg/k1_bounded_buffer.md, owed item 1): make_b's replay knobs.

Planted: (1) make_b's default call is byte-equal to the literal it made before
the knobs existed (the C5 test's OLD_DEFAULT) -- S2-B unchanged; (2) a
buffer_size changes ONLY buffer_size; (3) a replay_buffer_class adds exactly
the two class/kwargs keys; (4) under real sbx (jack-std only) the built SAC's
buffer holds the bound and is FIFO: after cap + k adds, the oldest k are gone
and the newest are present. A mutant that ignores buffer_size is caught by (2)
and (4). sbx is stubbed for 1-3."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_make_b_c5_knobs import OLD_DEFAULT, _call


def test_default_is_byte_equal():
    assert _call() == OLD_DEFAULT
    assert _call(buffer_size=None, replay_buffer_class=None,
                 replay_buffer_kwargs=None) == OLD_DEFAULT


def test_buffer_size_changes_only_itself():
    got = _call(buffer_size=100_000)
    diff = {k for k in got if got[k] != OLD_DEFAULT[k]}
    assert diff == {"buffer_size"} and got["buffer_size"] == 100_000, diff


def test_class_adds_only_its_keys():
    class Fake:  # noqa: D401 - a stand-in class, never built here
        pass
    got = _call(replay_buffer_class=Fake, replay_buffer_kwargs={"a": 1})
    extra = set(got) - set(OLD_DEFAULT)
    assert extra == {"replay_buffer_class", "replay_buffer_kwargs"}, extra
    assert got["replay_buffer_class"] is Fake and got["replay_buffer_kwargs"] == {"a": 1}
    assert {k for k in OLD_DEFAULT if got[k] != OLD_DEFAULT[k]} == set()


def test_real_sbx_bound_is_fifo():
    try:
        import sbx  # noqa: F401
        import gymnasium as gym
        import numpy as np
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError:
        print("SKIP real-sbx check (not jack-std)")
        return
    from experiments import pilot_b as pb
    venv = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
    cap = 1_000
    m = pb.make_b(venv, 7, 1_000_000, buffer_size=cap)
    rb = m.replay_buffer
    assert rb.buffer_size == cap, rb.buffer_size
    k = 250
    for i in range(cap + k):
        o = np.full((1, 3), float(i), dtype=np.float32)
        rb.add(o, o, np.zeros((1, 1), np.float32), np.zeros(1), np.zeros(1), [{}])
    held = set(rb.observations[:, 0, 0].astype(int).tolist())
    assert rb.full and len(held) == cap
    assert held == set(range(k, cap + k)), (min(held), max(held))
    # default (None) keeps the whole life: T=1M -> 1M slots, no eviction at cap
    m2 = pb.make_b(venv, 7, 60_000)
    assert m2.replay_buffer.buffer_size == 60_000


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
