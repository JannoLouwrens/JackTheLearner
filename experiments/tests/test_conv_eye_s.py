"""J53 step 3 arm S (prereg e2b_why_blind): experiments/conv_eye_s.py. Run:
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_conv_eye_s
Checks: (1) PLANTED: rolling the 128 rays by one azimuth rolls the encoder's (128, 16) map by
exactly one (circular, shared weights), for k = 1 and k = 5, and the map is NOT roll-invariant
(it would be if the encoder ignored position); (2) the body/needs numbers after the eye reach the
MLP unchanged: an actor whose eye is held fixed changes its output when only obs[1152:] moves, and
the critic's output depends on the eye; (3) actor and critic each own an encoder; the critic's is
ONE outside the Q-head vmap; (4) E2B-S = E2NB-B + critic "conv_s" exactly, E2B-NB/Z/N unchanged;
(5) a real sbx SAC on E2B-S's world builds with the classes and learns 600 decisions (300 past a
200-decision warm-up) with finite params, and the critic encoder moved."""
import numpy as np
import jax
import jax.numpy as jnp

from experiments.conv_eye_s import (CircRayEncoder, ConvSActor, ConvSVectorCritic, N_RAYS, N_CH,
                                    VISION_DIMS, WIDTH)
from experiments.pilot_b2 import arm_cfg, PILOT_E2B_ARMS


def _roll_rays(v, k):
    return np.roll(v.reshape(-1, N_RAYS, N_CH), k, axis=1).reshape(len(v), VISION_DIMS)


def main():
    rng = np.random.default_rng(5301)
    v = rng.normal(size=(4, VISION_DIMS)).astype(np.float32)
    enc = CircRayEncoder()
    p = enc.init(jax.random.PRNGKey(0), jnp.asarray(v))
    f0 = np.asarray(enc.apply(p, jnp.asarray(v))).reshape(4, N_RAYS, WIDTH)
    for k in (1, 5):
        fk = np.asarray(enc.apply(p, jnp.asarray(_roll_rays(v, k)))).reshape(4, N_RAYS, WIDTH)
        err = np.abs(fk - np.roll(f0, k, axis=1)).max()
        assert err < 1e-5, (k, err)
        assert np.abs(fk - f0).max() > 1e-2, "map roll-invariant: position lost"
    print("(1) circular shift equivariance OK (k=1,5)")

    n_rest, adim = 40, 3
    obs = jnp.asarray(rng.normal(size=(4, VISION_DIMS + n_rest)).astype(np.float32))
    act = jnp.asarray(rng.uniform(-1, 1, (4, adim)).astype(np.float32))
    actor = ConvSActor(net_arch=[64, 64], action_dim=adim)
    pa = actor.init(jax.random.PRNGKey(1), obs)
    assert "encoder" in pa["params"] and "head" in pa["params"]
    obs2 = obs.at[:, VISION_DIMS:].add(1.0)
    m1 = np.asarray(actor.apply(pa, obs).mode()); m2 = np.asarray(actor.apply(pa, obs2).mode())
    assert np.abs(m1 - m2).max() > 1e-4, "body numbers do not reach the actor"
    critic = ConvSVectorCritic(net_arch=[64, 64], use_layer_norm=True)
    pc = critic.init(jax.random.PRNGKey(2), obs, act)
    assert set(pc["params"]) == {"encoder", "heads"}, pc["params"].keys()
    assert pc["params"]["encoder"]["conv0"]["kernel"].ndim == 3   # one encoder, not vmapped
    q1 = np.asarray(critic.apply(pc, obs, act))
    obs3 = obs.at[:, :VISION_DIMS].set(jnp.asarray(_roll_rays(np.asarray(obs[:, :VISION_DIMS]), 7)))
    assert q1.shape == (2, 4, 1) and np.abs(q1 - np.asarray(critic.apply(pc, obs3, act))).max() > 1e-5
    print("(2)(3) body numbers reach the heads; own encoders; one critic encoder OK")

    nb = arm_cfg("E2NB-B")
    assert arm_cfg("E2B-S") == {**nb, "critic": "conv_s"}
    assert arm_cfg("E2B-NB") == nb and "critic" not in nb
    assert set(PILOT_E2B_ARMS) == {"E2B-Z", "E2B-N", "E2B-NB", "E2B-S"}
    print("(4) arm dicts OK")

    # (4b) 12-14: CircConv1D (unfold + matmul, fast inside sbx's fori_loop) IS
    # nn.Conv(padding="CIRCULAR"): same param tree, bit-equal init, same output.
    import flax.linen as nn
    from experiments.conv_eye_s import CircConv1D
    xr = jax.random.normal(jax.random.PRNGKey(3), (4, 128, 9))
    for k in (5, 3, 4):
        ref, new = nn.Conv(16, (k,), padding="CIRCULAR"), CircConv1D(16, k)
        pr, pn = ref.init(jax.random.PRNGKey(9), xr), new.init(jax.random.PRNGKey(9), xr)
        assert jax.tree_util.tree_structure(pr) == jax.tree_util.tree_structure(pn)
        assert all(bool((a == b).all()) for a, b in
                   zip(jax.tree_util.tree_leaves(pr), jax.tree_util.tree_leaves(pn))), k
        d = float(jnp.abs(ref.apply(pr, xr) - new.apply(pr, xr)).max())
        assert d < 1e-5, (k, d)
    print("(4b) CircConv1D == nn.Conv CIRCULAR (k 5/3/4): init bit-equal, out < 1e-5")

    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from experiments.pilot_b import make_b
    from experiments.pilot_b2 import PILOT_RULE, pilot_world
    world = pilot_world("E2B-S", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                        PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])
    venv = VecNormalize(DummyVecEnv([lambda: world(5302)]), norm_obs=True, norm_reward=False)
    assert venv.observation_space.shape[0] > VISION_DIMS
    model = make_b(venv, 5302, 600, critic="conv_s", learning_starts=200)
    from experiments.conv_eye_s import ConvSActor as A, ConvSVectorCritic as C
    assert isinstance(model.policy.actor, A) and isinstance(model.policy.qf, C)
    e0 = np.asarray(model.policy.qf_state.params["params"]["encoder"]["conv0"]["kernel"]).copy()
    model.learn(600)
    e1 = np.asarray(model.policy.qf_state.params["params"]["encoder"]["conv0"]["kernel"])
    leaves = jax.tree_util.tree_leaves(model.policy.qf_state.params) + \
        jax.tree_util.tree_leaves(model.policy.actor_state.params)
    assert all(np.isfinite(np.asarray(x)).all() for x in leaves)
    assert np.abs(e1 - e0).max() > 0, "critic encoder never trained"
    print(f"(5) sbx learn 600 on E2B-S OK; critic encoder moved {np.abs(e1 - e0).max():.4g}")
    print("ALL PASS")


if __name__ == "__main__":
    main()
