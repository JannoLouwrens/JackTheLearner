"""python -m tests.test_lab_ringborn  (jack-std; no judged life)"""
import jax
import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd

from experiments import lab_ringborn as B, lab_turned as L


def page():
    import os
    import subprocess
    import tempfile
    from experiments import stage2_venue as Q
    flat = [c for u in B.UNITS for c in B.cells(u)]
    assert len(flat) == len(set(flat)) == 16 and all(len(B.cells(u)) == 8 for u in B.UNITS)
    f = lambda m, h=5.: {s: (m * (1 + .01 * (s % 3)), h) for s in B.SEEDS}
    J = lambda *a: B.judge(*a)["says"]
    assert J(f(4), f(.5), f(3), f(1.5)) == "ALIVE" and J(f(4, 6.), f(.5), f(3), f(1.5)) == "THIN" and J(f(3.1), f(.5), f(3), f(1.5)) == "THIN"
    assert J(f(3), f(.5), f(3), f(1.5)) == "DEAD" and J(f(4), f(2), f(3), f(1.5)).startswith("NOT READ") and J(f(4), f(5), f(3), f(1.5)).startswith("NOT READ")
    t, s = B.filed()
    assert sorted(t) == sorted(s) == list(B.SEEDS)
    real, head = Q.frozen, subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    Q.frozen = lambda _: False
    for go in (B.read, lambda: B.submit(1, head)):
        try:
            go()
        except Q.Refused as e:
            assert "FROZEN" in str(e)
        else:
            raise AssertionError("a draft flew")
    Q.frozen = real
    with tempfile.TemporaryDirectory() as d:                  # the waiter: holds behind round 5 and the swap test, then asks for a seat
        r5 = os.path.join(d, "r5"); os.mkdir(r5)
        env = dict(os.environ, TURNED_DRY="1", TURNED_OUT=d, TURNED_R5=r5, TURNED_SWAP=d + "/swap", JACK_SEATS="99")
        say = lambda: subprocess.run(["bash", "scripts/turned_wait.sh", head, "rb-1"], env=env, capture_output=True, text=True).stdout
        assert "would wait" in say()
        open(d + "/swap", "w").write("x")
        assert "round 5" in say()
        for k in range(1, 7):
            open(f"{r5}/r5_turned_{k}.json", "w").write("x")
        assert "would submit" in say()


def main():
    r = np.random.default_rng(0)
    o, a = r.normal(size=122).astype(np.float32), r.uniform(-1, 1, 8).astype(np.float32)
    O = L.turned(o).astype(np.float32)
    k = np.arange(16)
    A = np.repeat(a[None], 16, 0)
    A[:, 6:8] = L.spin(A[:, 6:8], k)
    for n in (256, 512):
        for actor, critic, turns in ((B.RingActor, B.RingVectorCritic, True), (B.StillActor, B.StillVectorCritic, False)):
            m = actor(net_arch=[n, n], action_dim=8)
            d = m.apply(m.init(jax.random.PRNGKey(1), O[:1]), O).distribution
            mu, sd = np.asarray(d.loc), np.asarray(d.stddev())
            want = np.repeat(mu[:1], 16, 0)
            if turns:
                want[:, 6:8] = L.spin(want[:, 6:8], k)
                assert np.hypot(*mu[0, 6:8]) > .01
            assert np.allclose(mu, want, atol=1e-5) and np.allclose(sd, sd[:1], atol=1e-5), "turn him, his push turns"
            c = critic(net_arch=[n, n], use_layer_norm=True)
            p = c.init(jax.random.PRNGKey(2), O[:1], A[:1])
            q, lone = np.asarray(c.apply(p, O, A)), np.asarray(c.apply(p, O, np.repeat(a[None], 16, 0)))
            assert q.shape == (2, 16, 1) and abs(q[0, 0] - q[1, 0]) > 1e-4, "two critics, not one"
            assert np.allclose(q, q[:, :1], atol=1e-4) == turns and np.allclose(lone, lone[:, :1], atol=1e-4) != turns, "worth is the same from every side"
            if n == 256:
                print(actor.__name__, "free weights", sum(x.size for x in jax.tree.leaves(m.init(jax.random.PRNGKey(1), O[:1]))))
    raw, tied = RunningMeanStd(shape=(122,)), B.RingStats(RunningMeanStd(shape=(122,)))
    X = r.normal(size=(4000, 122)) * r.uniform(.5, 2, 122) + r.normal(size=122)
    for i in range(0, 4000, 50):
        raw.update(X[i:i + 50]); tied.update(X[i:i + 50])
    assert np.allclose(tied.mean[80:114], raw.mean[80:114]) and np.allclose(tied.var[116:], raw.var[116:])
    assert np.allclose(tied.mean[:16], X[:, :16].mean(), atol=1e-3) and np.allclose(tied.var[16:32], X[:, 16:32].var(), rtol=1e-2)
    assert (tied.mean[114:116] == 0).all() and np.allclose(tied.var[114:116], (X[:, 114:116] ** 2).mean(), rtol=1e-2)
    f = lambda z: (z - tied.mean) / np.sqrt(tied.var)
    assert np.allclose(f(L.turned(o)), L.turned(f(o)), atol=1e-6), "scaled then turned = turned then scaled"
    import tempfile
    from types import SimpleNamespace as NS
    from experiments.hungry_strong import Actor
    for actor in (B.RingActor, B.StillActor):
        m = actor(net_arch=[256, 256], action_dim=8)
        p = m.init(jax.random.PRNGKey(3), O[:1])
        with tempfile.TemporaryDirectory() as d:
            B.grown(NS(policy=NS(actor_state=NS(params=p), net_arch_pi=[256, 256]), _vec_normalize_env=NS(obs_rms=tied)), d + "/b.npz")
            z = dict(np.load(d + "/b.npz"))
        x = np.clip(f(o), -10, 10)[None].astype(np.float32)
        dist = m.apply(p, x).distribution
        got = Actor(z, np.random.default_rng(4)).act(o)
        want = np.tanh(np.asarray(dist.loc)[0] + np.asarray(dist.stddev())[0] * np.random.default_rng(4).standard_normal(8))
        assert np.allclose(got, want, atol=1e-4), "the saved brain is the brain"
    page()
    print("PASS")


if __name__ == "__main__":
    main()
