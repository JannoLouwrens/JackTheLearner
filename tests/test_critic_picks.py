"""python -m tests.test_critic_picks (jack-std): the critic in numpy is sbx's own; a planted critic steers and its twin does not; every answer
of the read is reachable; wrong files are refused. No judged life is lived."""
import numpy as np

from experiments import critic_picks as c
from experiments import hand_over as t
from experiments import hungry_strong as h

g = np.random.default_rng(0)

# 1. numpy critic == sbx's VectorCritic on the same weights, all four brains
import jax.numpy as jnp
from sbx.common.policies import VectorCritic

net = VectorCritic(net_arch=[256, 256], use_layer_norm=True, n_critics=2)
for b in t.BRAINS:
    z, q = c.brain(b)
    p = {}
    for k in c.LAYERS:
        p[k] = {w: jnp.asarray(q[f"q_{k}_{w}"]) for w in (("scale", "bias") if "Norm" in k else ("kernel", "bias"))}
    o = z["mean"] + np.sqrt(z["var"]) * g.standard_normal(122) * 2
    U = c.sixteen(g.uniform(-1, 1, 8))
    x = np.clip((o - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -10, 10)
    want = np.asarray(net.apply({"params": {"VmapContinuousCritic_0": p}}, jnp.asarray(np.repeat(x[None], 16, 0), jnp.float32), jnp.asarray(U, jnp.float32)))[..., 0].min(0)
    got = c.scores(z, q, o, U)
    assert np.allclose(got, want, rtol=1e-3, atol=1e-2), (b, abs(got - want).max())
print("critic: numpy is sbx's, 4 brains")

# 2. the ruler: luck is a quarter for sixteen headings as for a free push; blind looks do not count
o = np.zeros(122)
assert c.toward(o, 0.) is None
o[5] = .7
assert np.mean([c.toward(o, w) for w in c.WAYS]) == .25 and c.toward(o, c.WAYS[5]) == 1 and c.toward(o, c.WAYS[7]) == .5 and c.toward(o, c.WAYS[8]) == 0
U = c.sixteen(np.array([.1, .2, .3, .4, .5, .6, 1., 1.]))
assert np.allclose(np.hypot(U[:, 6], U[:, 7]), 1) and np.allclose(U[:, :6], [.1, .2, .3, .4, .5, .6])

# 3. a planted critic that loves the food bin steers him at the food; the twin with its scores dealt out does not; before `dry` nothing moves
z, q = c.brain(1464)
real = c.scores
c.scores = lambda z, q, o, U: np.array([np.cos(np.arctan2(u[7], u[6]) - c.WAYS[int(np.argmax(o[:16]))]) for u in U])
T = {x: [] for x in "WCR"}
try:
    d = c.life(z, q, 20003, "W", "W", cap=140, trace=[])["dry"] or 40
    old = h.life(z, 20003, "W", cap=140, trace=T["W"])
    L = {x: c.life(z, q, 20003, "W", x, dry=None, cap=140, trace=T[x]) for x in "CR"}
finally:
    c.scores = real
assert L["C"]["looks"] and L["C"]["pick_on"] == L["C"]["looks"] and L["R"]["pick_on"] < .5 * L["R"]["looks"], L
w = c.life(z, q, 20003, "W", "W", cap=140)
assert all(w[f] == old[f] for f in ("end", "n", "e")), "asking the critic changed the life"
e = {x: [] for x in ("file", "C")}
a = h.life(z, 20003, "W", e0=.27, cap=140, trace=e["file"], then="WB")
keep = h.life
h.life = lambda zz, s, of, **k: keep(zz, s, of, e0=.27, **k)
try:
    r = c.life(z, q, 20003, "W", "C", dry=a["dry"], cap=140, trace=e["C"])
finally:
    h.life = keep
n = a["dry"]
assert n and r["dry"] == n and all(np.array_equal(x[1], y[1]) for x, y in zip(e["file"][:n], e["C"][:n]))
assert not all(np.array_equal(x[1], y[1]) for x, y in zip(e["file"][n:], e["C"][n:]))
print("steering: planted critic", L["C"]["pick_on"] / L["C"]["looks"], "twin", round(L["R"]["pick_on"] / L["R"]["looks"], 2), "· his own life to decision", n)

# 4. the read
old = t.filed()


def planted(cb, rb, seed):
    g = np.random.default_rng(seed)
    return [dict(r, arm=x, end="ate" if g.random() < p else "energy", looks=10, pick_on=5, own_on=2) for r in old.values() for x, p in (("CB", cb), ("RB", rb))]


def share(word, *p):
    return np.mean([c.read(planted(*p, i), old)["READ"] == word for i in range(300)])


odds = {f"true {p}": {w: round(share(w, p, .125), 2) for w in ("ACTOR", "BETWEEN", "CRITIC")} for p in (.125, .3, .5, .75, .9)}
print("odds:", odds)
assert odds["true 0.125"]["ACTOR"] < .02 and odds["true 0.9"]["ACTOR"] > .9 and odds["true 0.125"]["CRITIC"] > .9 and share("ACTOR", .9, .9) < .06


def raises(x):
    try:
        c.read(x, old)
    except ValueError:
        return True


rows = planted(.5, .1, 0)
assert raises(rows[1:]) and raises(rows + rows[:1]) and raises([dict(rows[0], dry=1)] + rows[1:])

# 5. the known answer
F = c.fed_births()
assert len(F) == 17 and all(r["end"] == "ate" for r in F)
k = lambda pick, own, **x: c.known_read([dict(r, looks=10, pick_on=pick, own_on=own, **x) for r in F], F)["KNOWN"]
assert k(5, 4) == "PASS" and k(4, 4) == "PASS" and k(3, 4) == "FAIL" and k(5, 4, n=1).startswith("VOID")
print("read and known answer: ok")
