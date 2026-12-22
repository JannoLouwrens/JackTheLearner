"""Toy, not evidence about Jack: how far does G's gate open in the 50,000 gradients between two K1
resets? Regression through B's critic shape (GateVectorCritic, 2 x 256 + LN, batch 256, Adam 3e-4) on
10 informative of 1194 N(0,1) inputs. `on` = the gate learns, `off` = it is held at 0.5.
Prints mean gate on informative / other inputs and held-out error (1.0 = learned nothing).
    PYTHONPATH=. taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python docs/research/prereg/e4_probe/gate_speed_probe.py on"""
import sys, time
import jax, jax.numpy as jnp, numpy as np, optax
from experiments.learned_eye import GATE_K, GateVectorCritic

N, K, STEPS = 1194, 10, 50_000
off = sys.argv[1] == "off"
w = jnp.asarray(np.random.default_rng(7).normal(size=K)); w = w / jnp.linalg.norm(w)
net = GateVectorCritic(net_arch=[256, 256], use_layer_norm=True)
act = jnp.zeros((256, 3))
par = net.init({"params": jax.random.PRNGKey(3), "dropout": jax.random.PRNGKey(4)}, jnp.zeros((256, N)), act)
tx = optax.adam(3e-4); st = tx.init(par)
y = lambda x: jnp.tanh(x[:, :K] @ w)

def one(c, key):
    par, st = c
    x = jax.random.normal(key, (256, N))
    def loss(q):
        if off:
            q = {"params": {**q["params"], "front": jax.lax.stop_gradient(q["params"]["front"])}}
        return ((net.apply(q, x, act)[..., 0] - y(x)) ** 2).mean()
    up, st = tx.update(jax.grad(loss)(par), st)
    return (optax.apply_updates(par, up), st), None

@jax.jit
def many(c, key):
    return jax.lax.scan(one, c, jax.random.split(key, 1000))[0]

xt = jax.random.normal(jax.random.PRNGKey(99), (2048, N)); yt = y(xt)
c, t0 = (par, st), time.time()
for i in range(STEPS // 1000):
    c = many(c, jax.random.PRNGKey(1000 + i))
    if i + 1 in (1, 3, 5, 10, 20, 30, 40, 50):
        g = jax.nn.sigmoid(GATE_K * c[0]["params"]["front"]["phi"])
        e = ((net.apply(c[0], xt, jnp.zeros((2048, 3)))[..., 0] - yt) ** 2).mean() / yt.var()
        print(f"{sys.argv[1]} {(i+1)*1000:6d} gate {float(g[:K].mean()):.3f} / {float(g[K:].mean()):.3f} err {float(e):.3f} {time.time()-t0:.0f}s", flush=True)
    if time.time() - t0 > 400:
        break
