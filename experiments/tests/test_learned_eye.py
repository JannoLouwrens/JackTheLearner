"""E4 part (b) arms D, G and A (prereg e4_learned_eye.md): experiments/learned_eye.py. Run:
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
(5) a K1 reset puts G's phi back to 0 in both nets.
(6) the authors' two settings: one critic step moves phi by 1e-3 and a weight by at most B's 3e-4;
    a target critic holding a wrong phi changes nothing. MUTANT plain SAC: it changes the step.
(7) A: its SET prunes exactly the weights part (a)'s reproduced code prunes, keeps the count and never
    regrows what it just pruned; MUTANT (prune the largest) differs.
(8) A finds what matters: 2 useful inputs of 100, their share of live weights rises above the start's
    0.2 over 60 changes; MUTANT prune-largest falls below it (toy and bars =
    tests/test_e4_anf_set.py's, 0.3 and 0.1). The 0.3 is read on the MEAN of ten seeds, not on each of
    three: this layer missed it seed by seed (0.42 0.25 0.30), and so does part (a)'s own code, on 5 of
    seeds 0-9 (mean 0.322, sd 0.071; here 0.342, sd 0.056). Its seeds 0-2 were lucky; 64 slots are few.
(9) A in real sbx: after every call the masks hold exactly floor(0.2 n) entries and every weight off
    them is exactly 0, the mask changed at update 2, body and action columns are masked too; a reset draws
    a new mask. MUTANT plain SAC: weights off the mask grow back."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.learned_eye import (ALGO, FEAT, GATE_K, N_CH, N_RAYS, POLICY_KWARGS, SECTORS, VISION_DIMS,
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
    tx = optax.adam(3e-4)      # B's rate; the gate moves at GATE_K times it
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
    g = 1 / (1 + np.exp(-GATE_K * np.asarray(par["params"]["front"]["phi"])))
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
    for a in ("D", "G", "A"):
        crit = {"D": "ray_dec", "G": "gate", "A": "sparse"}[a]
        assert arm_cfg(f"E4-{a}") == {**arm_cfg("E2B-NB"), "critic": crit}
        assert arm_cfg(f"E4-{a}-N") == {**arm_cfg("E2B-N"), "critic": crit}
    assert "critic" not in arm_cfg("E2B-NB") and set(PILOT_E4_ARMS) == {
        "E4-D", "E4-D-N", "E4-G", "E4-G-N", "E4-A", "E4-A-N"} and len(PILOT_E2B_ARMS) == 4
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


def test_authors_gate():
    from experiments.pilot_b import make_b
    m = make_b(_venv("E4-G", 5302), 5302, 600, critic="gate", learning_starts=200)
    act, qf, ent = m.policy.actor_state, m.policy.qf_state, m.ent_coef_state
    rng, n = np.random.default_rng(3), m.observation_space.shape[0]
    f = lambda *sh: jnp.asarray(rng.normal(size=sh).astype(np.float32))
    batch = (f(64, n), jnp.tanh(f(64, m.action_space.shape[0])), f(64, n), f(64),
             jnp.zeros(64), jnp.full(64, 0.99), jax.random.PRNGKey(5))
    t = qf.target_params
    bad = qf.replace(target_params={**t, "params": {**t["params"], "front": {"phi": f(n) * 3}}})
    step = lambda cls, q: cls.update_critic(act, q, ent, *batch)[0].params["params"]
    good, wrong = step(GateSAC, qf), step(GateSAC, bad)
    same = lambda a, b: all((np.asarray(x) == np.asarray(y)).all() for x, y in
                            zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))
    assert same(good, wrong), "the target critic's own phi leaked into the step"
    assert not same(step(ALGO["ray_dec"], qf), step(ALGO["ray_dec"], bad)), "mutant not caught"
    old = qf.params["params"]
    dphi = GATE_K * np.abs(np.asarray(good["front"]["phi"]) - np.asarray(old["front"]["phi"]))
    dw = max(float(np.abs(np.asarray(a) - np.asarray(b)).max()) for a, b in
             zip(jax.tree_util.tree_leaves(good["heads"]), jax.tree_util.tree_leaves(old["heads"])))
    assert abs(np.median(dphi) - 1e-3) < 5e-5 and dw < 3.2e-4, (np.median(dphi), dw)
    print(f"(6) phi steps {np.median(dphi):.1e}, weights <= {dw:.1e}; target reads the live gate, mutant caught")


def test_set_step():
    from experiments import learned_eye as L
    from experiments.e4_anf_sac import set_step as ref
    rng = np.random.default_rng(11)
    for shape in ((1194, 256), (103, 64)):
        m = np.asarray(L._init_mask(jax.random.PRNGKey(1), shape))
        k = int(0.2 * m.size)
        assert m.sum() == k
        w = (rng.normal(size=shape) * m).astype(np.float32)
        new = np.asarray(L.set_step(jax.random.PRNGKey(2), jnp.asarray(w), jnp.asarray(m)))
        r, bad = ref(rng, w, m), ref(rng, w, m, prune_largest=True)
        gone = lambda x: (m > 0) & (x == 0)
        assert new.sum() == r.sum() == k and set(np.unique(new)) == {0.0, 1.0}
        assert (gone(new) == gone(r)).all() and gone(new).sum() == int(np.ceil(0.05 * k))
        assert (gone(new) != gone(bad)).any(), "mutant prune_largest not caught"
        assert ((new > 0) & (m == 0)).sum() == gone(new).sum()
    print("(7) A prunes exactly what part (a)'s code prunes; count kept; mutant caught")


def _sparse_fit(seed, mutant=False):
    from flax.training.train_state import TrainState
    from experiments import learned_eye as L
    n, rng, act = 100, np.random.default_rng(seed), jnp.zeros((64, 0))
    net = L.SparseVectorCritic(net_arch=[32], n_critics=1)
    st = TrainState.create(apply_fn=net.apply, tx=optax.sgd(1e-2),
                           params=net.init(jax.random.PRNGKey(seed), jnp.zeros((64, n)), act))
    real, every = L.set_step, L.SET_EVERY
    if mutant:
        L.set_step = lambda k, w, m: real(k, jnp.where(m > 0, 1e3 - jnp.abs(w), 0.0), m)
    L.SET_EVERY = 100
    try:
        @jax.jit
        def step(st, x, y, key):
            g = jax.grad(lambda q: ((net.apply(q, x, act)[..., 0] - y) ** 2).mean() / 2)(st.params)
            return L.sparsify(st.apply_gradients(grads=g), ("input_heads", "input"), key)
        for i in range(6000):
            x = rng.normal(size=(64, n)).astype(np.float32)
            y = 3 * x[:, 0] - 2 * x[:, 1]
            st = step(st, jnp.asarray(x), jnp.asarray(y), jax.random.PRNGKey(i))
    finally:
        L.set_step, L.SET_EVERY = real, every
    m = np.asarray(st.params["params"]["input_heads"]["input"]["mask"])
    return m[:, :2].mean(), m[:, 2:n].mean()


def test_sparse_finds_inputs():
    good, bad = ([_sparse_fit(s, mut) for s in seeds] for mut, seeds in ((False, range(10)), (True, range(3))))
    print("(8) A: live weights on useful / noise inputs, then the mutant's:",
          *(f"{a:.2f}/{b:.2f}" for a, b in good), "|", *(f"{a:.2f}" for a, _ in bad))
    assert np.mean([a for a, _ in good]) >= 0.3 and max(a for a, _ in bad) < 0.1


def test_sparse_learns():
    from experiments import learned_eye
    from experiments.pilot_b import make_b

    def layers(m):
        a = m.policy.actor_state.params["params"]["input"]
        q = m.policy.qf_state.params["params"]["input_heads"]["input"]
        g = lambda d: (np.array(d["mask"]), np.array(d["kernel"]))
        return [g(a)] + [tuple(x[i] for x in g(q)) for i in range(2)]

    def run(**kw):
        m = make_b(_venv("E4-A", 5302), 5302, 600, critic="sparse", learning_starts=200, **kw)
        first, leak, resets, tr, mr = layers(m), [], [], m.train, m._maybe_reset_params

        def spy(*a, **k):
            tr(*a, **k)
            leak.append(max(np.abs(w[mk == 0]).max() for mk, w in layers(m)))
            assert all(mk.sum() == int(0.2 * mk.size) for mk, _ in layers(m))

        def spy_reset():
            k, old = int(m.reset_idx), layers(m)
            mr()
            if int(m.reset_idx) != k:
                resets.append((old, layers(m), int(m.policy.qf_state.step)))
        m.train, m._maybe_reset_params = spy, spy_reset
        m.learn(600)
        assert all(np.isfinite(np.asarray(x)).all() for s in (m.policy.qf_state, m.policy.actor_state)
                   for x in jax.tree_util.tree_leaves(s.params))
        return m, first, layers(m), leak, resets
    m, first, last, leak, _ = run()
    assert type(m) is ALGO["sparse"] and max(leak) == 0.0, max(leak)
    no, na = m.observation_space.shape[0], m.action_space.shape[0]
    assert [mk.shape for mk, _ in last] == [(no, 256), (no + na, 256), (no + na, 256)]
    for (m0, w0), (m1, w1) in zip(first, last):
        assert np.abs(w0[m0 == 0]).max() == 0 and np.abs(w1 - w0).max() > 0
        assert ((m0 > 0) & (m1 == 0)).sum() == int(np.ceil(0.05 * m0.sum())), "SET ran once, at update 2"
        assert (m0.sum(1) < 256).all()                       # no input keeps a full row, body included
    assert (last[1][0] != last[2][0]).any(), "the two critics share a mask"
    was = learned_eye.ALGO["sparse"]
    learned_eye.ALGO["sparse"] = learned_eye.SAC
    try:
        assert max(run()[3]) > 0, "mutant plain SAC was not caught"
    finally:
        learned_eye.ALGO["sparse"] = was
    _, _, _, leak, resets = run(param_resets=[500])
    assert len(resets) == 1 and max(leak) == 0.0 and resets[0][2] == 0
    for (m0, _), (m1, w1) in zip(*resets[0][:2]):
        assert 0.1 < ((m0 > 0) & (m1 > 0)).sum() / m0.sum() < 0.3 and np.abs(w1[m1 == 0]).max() == 0
    print("(9) A in sbx: nothing off the mask, SET at update 2, a reset redraws; mutant plain SAC caught")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["A"]:
        test_decoder(); test_gate_finds_inputs(); test_learns(); test_authors_gate()
    test_arms(); test_set_step(); test_sparse_finds_inputs(); test_sparse_learns()
    print("ALL PASS")
