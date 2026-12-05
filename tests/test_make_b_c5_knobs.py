"""J43 forge r2, control C5: batch_size / tau / learning_starts pass-through.

Planted: (1) make_b's default call to sbx is byte-equal to the literal it
made before the knobs existed; (2) each knob changes exactly its own key and
nothing else; (3) run_pilot_cell forwards an arm's knobs to run_b, and an arm
without them forwards nothing new (J32's B20 cell unchanged); (4) under real
sbx (jack-std only) the built SAC carries C5's values. sbx is stubbed for 1-3."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b as pb
from experiments import pilot_b2 as p2

# the literal make_b handed sbx BEFORE 12-05 (copied from the old source)
OLD_DEFAULT = dict(learning_rate=3e-4, buffer_size=150_000, batch_size=256,
                   tau=0.005, gamma=pb.GAMMA, learning_starts=pb.WARMUP,
                   train_freq=pb.TRAIN_FREQ, gradient_steps=pb.TRAIN_FREQ,
                   ent_coef=0.1, use_sde=True, seed=7, verbose=0,
                   policy_kwargs=dict(layer_norm=True, net_arch=[256, 256]))

C5 = {"batch_size": 256, "tau": 0.00367271, "learning_starts": 2500}


def _call(**kw):
    got = {}
    fake = types.ModuleType("sbx")
    fake.SAC = lambda policy, venv, **k: got.update(policy=policy, **k)
    real = sys.modules.get("sbx")
    sys.modules["sbx"] = fake
    try:
        pb.make_b("VENV", 7, 150_000, **kw)
    finally:
        if real is None:
            del sys.modules["sbx"]
        else:
            sys.modules["sbx"] = real
    assert got.pop("policy") == "MlpPolicy"
    return got


def test_default_is_byte_equal():
    assert _call() == OLD_DEFAULT
    assert _call(batch_size=None, tau=None, learning_starts=None) == OLD_DEFAULT


def test_each_knob_changes_only_itself():
    for k, v in (("batch_size", 512), ("tau", 0.0025), ("learning_starts", 10_000)):
        got = _call(**{k: v})
        diff = {key for key in got if got[key] != OLD_DEFAULT[key]}
        assert diff == {k} and got[k] == v, (k, diff)
    got = _call(**C5)
    assert {key for key in got if got[key] != OLD_DEFAULT[key]} == {"tau", "learning_starts"}


def test_run_pilot_cell_forwards_only_present_knobs(monkeypatch=None):
    seen = []

    def fake_run_b(seed, T, **kw):
        seen.append(kw)
        return {"lives": []}

    real_run_b = pb.run_b
    real_world = p2.pilot_world
    real_cfg = p2.arm_cfg
    pb.run_b = fake_run_b
    p2.pilot_world = lambda *a, **k: None
    base = dict(p2.arm_cfg("B20-bins16"))
    try:
        p2.arm_cfg = lambda arm: base if arm == "base" else dict(base, **C5)
        p2.run_pilot_cell("base", 1, True, T=10)
        p2.run_pilot_cell("c5", 1, True, T=10)
    finally:
        pb.run_b, p2.pilot_world, p2.arm_cfg = real_run_b, real_world, real_cfg
    assert not ({"batch_size", "tau", "learning_starts"} & set(seen[0]))
    assert {k: seen[1][k] for k in C5} == C5
    assert {k: v for k, v in seen[1].items() if k not in C5} == seen[0]


def test_real_sbx_carries_c5():
    try:
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv
        import sbx  # noqa: F401
    except ImportError:
        print("SKIP real sbx (run under /data/venvs/jack-std)")
        return
    venv = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
    m = pb.make_b(venv, 0, 10_000, **C5)
    assert (m.batch_size, m.tau, m.learning_starts) == (256, 0.00367271, 2500)
    d = pb.make_b(venv, 0, 10_000)
    assert (d.batch_size, d.tau, d.learning_starts) == (256, 0.005, pb.WARMUP)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("PASS", n)
