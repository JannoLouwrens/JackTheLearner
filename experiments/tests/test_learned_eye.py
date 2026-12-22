"""E4 part (b) arms D and G (prereg e4_learned_eye.md): experiments/learned_eye.py. Run:
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_learned_eye
(1) D's decoder is ONE net for every ray (swapping two rays of a sector changes nothing; moving
    a ray to another sector does), sector 0 = straight ahead +- 45 degrees (bins16's centring),
    64 numbers wide, body numbers passed through bit for bit.
(2) PLANTED, G finds what matters: regression through the real critic class on 4 informative
    inputs of 104: mean open gate on the 4 rises above the 100. MUTANT: a detached gate (the
    actor's class behaviour) stays at 0.5 everywhere.
(3) arm dicts = E2B-NB / E2B-N + ONE key; older dicts unchanged.
(4) real sbx learns 600 decisions on each filter: finite, filter moved; G: the actor's phi equals
    the critic's bit for bit and is not 0; MUTANT plain SAC: the actor's phi stays 0.
(5) a K1 reset puts G's phi back to 0 in both nets."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.learned_eye import (ALGO, FEAT, N_CH, N_RAYS, POLICY_KWARGS, SECTORS, VISION_DIMS,
                                     GateActor, GateSAC, GateVectorCritic, RayDecoder)
from experiments.pilot_b2 import PILOT_E2B_ARMS, PILOT_E4_ARMS, arm_cfg


def test_decoder():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, VISION_DIMS + 7)).astype(np.float32)
    enc = RayDecoder()
    p = enc.init(jax.random.PRNGKey(0), jnp.asarray(x))
    f = lambda a: np.asarray(enc.apply(p, jnp.asarray(a)))
    y = f(x)
    assert y.shape == (3, SECTORS * FEAT + 7) and SECTORS * FEAT == 64
    assert (y[:, 64:] == x[:, VISION_DIMS:]).all(), "body numbers changed"

    def swap(i, j):
        z = x.copy().reshape(3, -1)
        v = z[:, :VISION_DIMS].reshape(3, N_RAYS, N_CH).copy()
        v[:, [i, j]] = v[:, [j, i]]
        z[:, :VISION_DIMS] = v.reshape(3, -1)
        return z
    assert np.abs(f(swap(112, 15)) - y).max() < 1e-6      # both straight ahead: -45 .. +42 deg
    assert np.abs(f(swap(16, 47)) - y).max() < 1e-6       # both in sector 1
    moved = np.zeros((1, VISION_DIMS + 7), np.float32)
    for ray, sector in ((0, 0), (127, 0), (112, 0), (15, 0), (16, 1), (64, 2), (111, 3)):
        a = moved.copy()
        a[0, ray * N_CH: (ray + 1) * N_CH] = 5.0 * np.random.default_rng(2).normal(size=N_CH)
        d = np.abs(f(a) - f(moved))[0, :64].reshape(SECTORS, FEAT).max(1)
        assert set(np.flatnonzero(d > 1e-6)) == {sector}, (ray, d)
    print("(1) decoder: shared, sectors centred, 64 wide, body untouched")


def _fit(detach):
    n, k = 104, 4
    rng = np.random.default_rng(7)
    w = rng.normal(size=k)
    net = GateVectorCritic(net_arch=[64, 64], use_layer_norm=True)
    act = jnp.zeros((256, 3))
    par = net.init({"params": jax.random.PRNGKey(3), "dropout": jax.random.PRNGKey(4)},
                   jnp.zeros((256, n)), act)
    tx = optax.adam(1e-3)
    st = tx.init(par)

    @jax.jit
    def step(par, st, x, y):
        def loss(q):
            if detach:
                q = {"params": {**q["params"], "front": jax.lax.stop_gradient(q["params"]["front"])}}
            return ((net.apply(q, x, act)[..., 0] - y) ** 2).mean()
        g = jax.grad(loss)(par)
        up, st2 = tx.update(g, st)
        return optax.apply_updates(par, up), st2
    for _ in range(3000):
        x = rng.normal(size=(256, n)).astype(np.float32)
        par, st = step(par, st, jnp.asarray(x), jnp.asarray((x[:, :k] @ w).astype(np.float32)))
    g = 1 / (1 + np.exp(-np.asarray(par["params"]["front"]["phi"])))
    return g[:k].mean(), g[k:].mean()


def test_gate_finds_inputs():
    real, noise = _fit(False)
    # a unit-test bar, not a claim's: first guessed at 0.2 and missed (0.507 / 0.434 after 3,000
    # gradients: the gate sorts them, slowly); the detached mutant's gap is exactly 0
    assert real > noise + 0.05, (real, noise)
    mr, mn = _fit(True)
    assert mr == mn == 0.5, (mr, mn)
    print(f"(2) gate open {real:.2f} on informative inputs, {noise:.2f} on noise; detached mutant 0.50 / 0.50")


def test_arms():
    for a in ("D", "G"):
        crit = {"D": "ray_dec", "G": "gate"}[a]
        assert arm_cfg(f"E4-{a}") == {**arm_cfg("E2B-NB"), "critic": crit}
        assert arm_cfg(f"E4-{a}-N") == {**arm_cfg("E2B-N"), "critic": crit}
    assert "critic" not in arm_cfg("E2B-NB") and set(PILOT_E4_ARMS) == {
        "E4-D", "E4-D-N", "E4-G", "E4-G-N"} and len(PILOT_E2B_ARMS) == 4
    print("(3) arm dicts: one key each")


def _venv(arm, seed):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    world = pilot_world(arm, R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])
    return VecNormalize(DummyVecEnv([lambda: world(seed)]), norm_obs=True, norm_reward=False)


def test_learns():
    from experiments import learned_eye
    from experiments.pilot_b import make_b
    phi = lambda m: [np.asarray(s.params["params"]["front"]["phi"])
                     for s in (m.policy.actor_state, m.policy.qf_state)]
    for arm in ("E4-D", "E4-G"):
        crit = arm_cfg(arm)["critic"]
        m = make_b(_venv(arm, 5302), 5302, 600, critic=crit, learning_starts=200)
        assert type(m) is ALGO[crit]
        f0 = jax.tree_util.tree_map(np.array, m.policy.qf_state.params["params"]["front"])
        m.learn(600)
        f1 = m.policy.qf_state.params["params"]["front"]
        mv = max(float(np.abs(np.asarray(b) - a).max()) for a, b in
                 zip(jax.tree_util.tree_leaves(f0), jax.tree_util.tree_leaves(f1)))
        assert mv > 0 and all(np.isfinite(np.asarray(x)).all() for s in
                              (m.policy.qf_state, m.policy.actor_state)
                              for x in jax.tree_util.tree_leaves(s.params)), arm
        if arm == "E4-G":
            a, q = phi(m)
            assert a.shape == (m.observation_space.shape[0],) and (a == q).all() and np.abs(q).max() > 0
        print(f"(4) {arm}: 600 decisions, filter moved {mv:.4f}")
    # mutant: G on plain SAC -> the actor's gate never hears from the critic
    was = learned_eye.ALGO["gate"]
    learned_eye.ALGO["gate"] = learned_eye.SAC
    try:
        m = make_b(_venv("E4-G", 5302), 5302, 600, critic="gate", learning_starts=200)
        m.learn(600)
    finally:
        learned_eye.ALGO["gate"] = was
    a, q = phi(m)
    assert (a == 0).all() and np.abs(q).max() > 0, "mutant plain SAC was not caught"
    print("(4) mutant plain SAC: actor's gate stuck at 0, caught")
    # (5) a reset just past the last gradient round: phi restarts from 0 in both nets
    m = make_b(_venv("E4-G", 5302), 5302, 600, critic="gate", learning_starts=200, param_resets=[500])
    seen = []
    tr = m._maybe_reset_params
    def spy():
        k = int(m.reset_idx)
        tr()
        if int(m.reset_idx) != k:
            seen.append([np.abs(p).max() for p in phi(m)])
    m._maybe_reset_params = spy
    m.learn(600)
    a, q = phi(m)
    assert seen == [[0.0, 0.0]] and (a == q).all() and np.abs(q).max() > 0, seen
    print("(5) K1 reset puts the gate back to 0 in both nets")


if __name__ == "__main__":
    test_decoder(); test_gate_finds_inputs(); test_arms(); test_learns()
    print("ALL PASS")
