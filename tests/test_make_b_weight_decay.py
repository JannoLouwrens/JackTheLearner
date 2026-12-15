"""J52 forge P7: weight_decay pass-through, the rung-S arm, and the shrink.

Planted: (1) make_b's default call to sbx is byte-equal to before the knob
(no optimizer_kwargs key); weight_decay without adamw is refused; with adamw
it reaches sbx as policy_kwargs optimizer_kwargs and changes nothing else;
(2) R3S-P7 is r2's B+K1 with exactly {param_resets removed, optimizer adamw,
weight_decay 1e-2} and is not in rung M's arms or cells; (3) run_pilot_cell
forwards weight_decay and an arm without it forwards nothing new; (4) under
real sbx (jack-std only) the ZERO-GRADIENT SHRINK: 1,000 updates of the built
actor's and critics' optimizers on all-zero gradients scale EVERY leaf by
(1 - lr * wd) ** 1000 = 0.99700 at lr 3e-4, wd 1e-2 (decoupled decay, no
mask), and two mutants -- optax's default adamw (wd 1e-4, the token decay
J17 h1 ran) and plain adam -- are caught by the same check."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import pilot_b as pb
from experiments import pilot_b2 as p2

OLD_DEFAULT = dict(learning_rate=3e-4, buffer_size=150_000, batch_size=256,
                   tau=0.005, gamma=pb.GAMMA, learning_starts=pb.WARMUP,
                   train_freq=pb.TRAIN_FREQ, gradient_steps=pb.TRAIN_FREQ,
                   ent_coef=0.1, use_sde=True, seed=7, verbose=0,
                   policy_kwargs=dict(layer_norm=True, net_arch=[256, 256]))
WD, LR, N = 1e-2, 3e-4, 1000
WANT = (1 - LR * WD) ** N        # 0.997004...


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


def test_default_is_byte_equal_and_knob_is_scoped():
    assert _call() == OLD_DEFAULT
    assert _call(weight_decay=None) == OLD_DEFAULT
    try:
        _call(weight_decay=WD)
        raise AssertionError("weight_decay without adamw was not refused")
    except ValueError:
        pass
    try:
        import optax
    except ImportError:
        print("SKIP optax half (run under /data/venvs/jack-std)")
        return
    got = _call(optimizer="adamw", weight_decay=WD)
    pk = got.pop("policy_kwargs")
    assert got == {k: v for k, v in OLD_DEFAULT.items() if k != "policy_kwargs"}
    assert pk == dict(OLD_DEFAULT["policy_kwargs"], optimizer_class=optax.adamw,
                      optimizer_kwargs={"weight_decay": WD})


def arm_problems(arms) -> list:
    bad = []
    a, base = arms.get("R3S-P7"), p2.PILOT_R2_ARMS["R2-BK1"]
    if a is None:
        return ["no R3S-P7"]
    diff = {k for k in set(a) | set(base) if a.get(k, "<none>") != base.get(k, "<none>")}
    if diff != {"param_resets", "optimizer", "weight_decay"}:
        bad.append(f"P7 changes {sorted(diff)}")
    if "param_resets" in a or "life_reset_every" in a:
        bad.append("P7 carries a wipe")
    if (a.get("optimizer"), a.get("weight_decay")) != ("adamw", WD):
        bad.append(f"P7 optimizer {a.get('optimizer')!r} wd {a.get('weight_decay')!r}")
    return bad


def test_p7_arm_is_rung_s_base_minus_wipes_plus_decay():
    assert arm_problems(p2.PILOT_R3S_ARMS) == []
    assert p2.arm_cfg("R3S-P7") is p2.PILOT_R3S_ARMS["R3S-P7"]
    assert "R3S-P7" not in p2.R3_ARMS and all(a != "R3S-P7" for a, _ in p2.r3_cells())
    m = {"R3S-P7": dict(p2.PILOT_R3S_ARMS["R3S-P7"], weight_decay=1e-4)}
    assert arm_problems(m)                                   # token decay caught
    m = {"R3S-P7": dict(p2.PILOT_R3S_ARMS["R3S-P7"], param_resets=list(p2.R2_RESETS))}
    assert arm_problems(m)                                   # decay + wipes caught


def test_run_pilot_cell_forwards_weight_decay():
    seen = []

    def fake_run_b(seed, T, **kw):
        seen.append(kw)
        return {"lives": []}

    real_run_b, real_world, real_cfg = pb.run_b, p2.pilot_world, p2.arm_cfg
    pb.run_b = fake_run_b
    p2.pilot_world = lambda *a, **k: None
    base = dict(p2.arm_cfg("B20-bins16"))
    try:
        p2.arm_cfg = lambda arm: base if arm == "base" else dict(
            base, optimizer="adamw", weight_decay=WD)
        p2.run_pilot_cell("base", 1, True, T=10)
        p2.run_pilot_cell("p7", 1, True, T=10)
    finally:
        pb.run_b, p2.pilot_world, p2.arm_cfg = real_run_b, real_world, real_cfg
    assert not ({"optimizer", "weight_decay"} & set(seen[0]))
    assert (seen[1]["optimizer"], seen[1]["weight_decay"]) == ("adamw", WD)
    assert {k: v for k, v in seen[1].items() if k not in ("optimizer", "weight_decay")} == seen[0]


def shrink(model, n=N) -> dict:
    """n optimizer updates on all-zero gradients, through the built model's
    OWN tx for the actor and the critics; returns, per net, the min and max
    over leaves of |new| / |old| (leaves with |old| == 0 skipped)."""
    import jax
    import numpy as np
    out = {}
    for name, st in (("actor", model.policy.actor_state), ("qf", model.policy.qf_state)):
        params, opt = st.params, st.opt_state
        p0 = params
        for _ in range(n):
            g = jax.tree_util.tree_map(lambda x: x * 0.0, params)
            upd, opt = st.tx.update(g, opt, params)
            params = jax.tree_util.tree_map(lambda p, u: p + u, params, upd)
        r = [float(np.linalg.norm(np.asarray(b)) / np.linalg.norm(np.asarray(a)))
             for a, b in zip(jax.tree_util.tree_leaves(p0), jax.tree_util.tree_leaves(params))
             if float(np.linalg.norm(np.asarray(a))) > 0]
        out[name] = (min(r), max(r), len(r))
    return out


def shrink_ok(s: dict) -> bool:
    return all(abs(lo - WANT) < 1e-4 and abs(hi - WANT) < 1e-4 for lo, hi, _ in s.values())


def test_real_zero_gradient_shrink():
    try:
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv
        import sbx  # noqa: F401
    except ImportError:
        print("SKIP real sbx (run under /data/venvs/jack-std)")
        return
    venv = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
    cfg = p2.PILOT_R3S_ARMS["R3S-P7"]
    m = pb.make_b(venv, 0, 10_000, lr=LR, optimizer=cfg["optimizer"],
                  weight_decay=cfg["weight_decay"])
    s = shrink(m)
    print("P7 shrink", {k: (round(lo, 6), round(hi, 6), n) for k, (lo, hi, n) in s.items()},
          "want", round(WANT, 6))
    assert shrink_ok(s), s
    # mutants: optax's default adamw (wd 1e-4) and plain adam must FAIL the check
    tok = shrink(pb.make_b(venv, 0, 10_000, lr=LR, optimizer="adamw"))
    adam = shrink(pb.make_b(venv, 0, 10_000, lr=LR))
    print("token adamw", tok, "adam", adam)
    assert not shrink_ok(tok) and not shrink_ok(adam)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("PASS", n)
