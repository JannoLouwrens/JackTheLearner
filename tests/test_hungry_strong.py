"""python -m tests.test_hungry_strong [BRAIN.npz] : the read on planted lives; with a brain, the bodies and the branch too."""
import sys

import numpy as np

from experiments import hungry_strong as h


def planted(p, seed=0, dry_p=(.2, .2)):
    """p: chance each arm eats; dry_p: chance WB / NB eat."""
    g, rows = np.random.default_rng(seed), []
    for b in h.BRAINS:
        for s in h.births(b):
            for arm in h.ARMS:
                ate = bool(g.random() < p[arm])
                r = dict(brain=b, seed=s, of=arm, arm=arm, dry=None if ate else 500, end="ate" if ate else "energy", n=100, speed=1.)
                rows.append(r)
                if not ate and arm in ("W", "W2"):
                    rows += [dict(r, arm=x, end="ate" if g.random() < q else "energy") for x, q in zip(("WB", "NB"), dry_p)]
    return rows


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


same = dict(W=.7, W2=.7, N=.7, F=.7)
R = [h.read(planted(same, i)) for i in range(400)]
false_yes = np.mean([r["BIRTH"].startswith("weakness") for r in R]), np.mean([r["DRY"].startswith("weakness") for r in R])
assert max(false_yes) < .06, false_yes
assert np.mean([r["BIRTH"] == "cannot tell" for r in R]) > .85                      # blind to strength: never "not shown"
real = dict(W=.7, W2=.7, N=.92, F=.5)
R = [h.read(planted(real, i, (.2, .6))) for i in range(200)]
power = np.mean([r["BIRTH"].startswith("weakness") for r in R]), np.mean([r["DRY"].startswith("weakness") for r in R])
assert min(power) > .75, power
assert h.read(planted(dict(real, W2=.2)))["BIRTH"] == "VOID"
assert h.read(planted(dict(W=.7, W2=.7, N=.7, F=.2)))["BIRTH"] == "not shown"
rows = planted(real)
assert raises(lambda: h.read(rows[1:])) and raises(lambda: h.read(rows + rows[:1]))
i = next(i for i, r in enumerate(rows) if r["arm"] == "NB")
assert raises(lambda: h.read(rows[:i] + rows[i + 1:]))
assert raises(lambda: h.read(rows[:i] + [dict(rows[i], dry=501)] + rows[i + 1:]))
assert len({s for b in h.BRAINS for s in h.births(b)}) == 70
print(f"read: ok (a yes by luck {false_yes[0]:.3f} / {false_yes[1]:.3f}; a 70 -> 92 % and 20 -> 60 % effect found {power[0]:.2f} / {power[1]:.2f})")

if len(sys.argv) > 1:
    from experiments import drives
    z = dict(np.load(sys.argv[1]))
    dead = dict(z, Dense_2_kernel=z["Dense_2_kernel"] * 0, Dense_2_bias=z["Dense_2_bias"] * 0, Dense_3_kernel=z["Dense_3_kernel"] * 0,
                Dense_3_bias=z["Dense_3_bias"] * 0 - 1)                              # wanders on small noise: goes dry, seldom eats
    t = {x: [] for x in ("W", "N", "WB", "NB")}
    a = {x: h.life(dead, 20003, x, e0=.27, cap=140, trace=t[x]) for x in ("W", "N")}
    a |= {x: h.life(dead, 20003, "W", e0=.27, cap=140, trace=t[x], then=x) for x in ("WB", "NB")}
    d = a["W"]["dry"]
    assert d and a["WB"]["dry"] == a["NB"]["dry"] == d < 135, a

    def same_to(p, q):
        return next((i for i, (x, y) in enumerate(zip(t[p], t[q])) if (x[0] != y[0]).any() or (x[1] != y[1]).any()), None)
    assert same_to("W", "WB") == same_to("W", "NB") == d                             # one life until dry, then new noise at once
    assert (t["WB"][d][1] == t["NB"][d][1]).all() and (t["WB"][d][0] != t["NB"][d][0]).any()      # same push, another strength
    assert (t["W"][0][1] == t["N"][0][1]).all() and same_to("W", "N") == 0
    assert (t["W"][0][0][[116, 119]] == t["N"][0][0][[116, 119]]).all() or abs(t["W"][0][0][116] - t["N"][0][0][116]) < .01   # still feels it

    class W:
        class drives:
            state = drives.DriveState(e=.1, i=.8)
            gear_scale = staticmethod(lambda: drives.gear_scale(.1, .8))
    for arm, want in (("W", .46), ("N", .88), ("F", .4)):
        w = W()
        w.drives = W.drives()
        h.weaken(w, arm)
        assert abs(w.drives.gear_scale() - want) < 1e-9, arm
    print("bodies and branch: ok, dry at", d)
