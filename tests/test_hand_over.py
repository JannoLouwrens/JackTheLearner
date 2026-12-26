"""python -m tests.test_hand_over : the read on planted lives (each answer reachable, a wrong file refused); the hand-over itself on a wandering brain."""
import numpy as np

from experiments import hand_over as t
from experiments import hungry_strong as h

old = t.filed()
assert len(old) == 24 and len({k[1] for k in old}) == 15 and not any(k[0] == 1469 for k in old)


def planted(hb, xb, hh, seed=0):
    g, rows = np.random.default_rng(seed), []
    for (b, s, of), r in old.items():
        rows.append(dict(r))
        rows += [dict(r, arm=x, end="ate" if g.random() < p else "energy") for x, p in (("HB", hb), ("XB", xb))]
    return rows + [dict(brain=b, seed=s, of="H", arm="H", dry=None, n=50, end="ate" if g.random() < hh else "energy") for b, s in sorted({k[:2] for k in old})]


def share(word, *p):
    return np.mean([t.read(planted(*p, i), old)["read"] == word for i in range(300)])


luck = share("FREED", .125, .125, .9)
assert luck < .02 and share("FREED", .85, .1, .9) > .9 and share("HELD", .125, .1, .9) > .9 and share("HELD", .125, .1, .3) < .05
assert np.mean([t.read(planted(.85, .85, .9, i), old)["by_seeing"] for i in range(300)]) < .06
rows = planted(.8, .1, .9)


def raises(x):
    try:
        t.read(x, old)
    except ValueError:
        return True


assert raises(rows[1:]) and raises(rows + rows[:1]) and raises([dict(rows[1], dry=1)] + rows[:1] + rows[2:])
assert t.read([dict(rows[0], n=rows[0]["n"] - 1)] + rows[1:], old)["read"].startswith("VOID")
print(f"read: ok (FREED by luck {luck:.3f})")

z = dict(np.load(f"{t.FILED}/brains/1464.npz"))
z = dict(z, **{k: z[k] * 0 for k in ("Dense_2_kernel", "Dense_2_bias", "Dense_3_kernel")}, Dense_3_bias=z["Dense_3_bias"] * 0 - 1)
T = {x: [] for x in ("WB", "HB", "XB")}
A = {x: h.life(z, 20003, "W", e0=.27, cap=140, trace=T[x], then=x) for x in T}
d = A["WB"]["dry"]
assert d and all(a["dry"] == d for a in A.values()), A
for x in ("HB", "XB"):
    assert all(np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1]) for p, q in zip(T[x][:d], T["WB"][:d]))      # his own life until dry
    u = np.array([q[1] for q in T[x][d:]])
    assert np.allclose(np.hypot(u[:, 6], u[:, 7]), 1) and (u[:, :6] == u[0, :6]).all()                               # then the rule's pushes
    assert A[x]["gear"] < .8
print("hand-over: ok, dry at", d)
