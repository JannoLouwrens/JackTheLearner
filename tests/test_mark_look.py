"""The look must see a planted brain that turns from marked food, one that goes to it, and refuse one that does not read the marks."""
import numpy as np

from experiments import mark_look as K


def looks(n=200, seed=0):
    g, out = np.random.default_rng(seed), []
    for _ in range(n):
        o = np.zeros(138)
        i, j = g.integers(16), 0
        j = (i + g.integers(4, 13)) % 16
        o[i], o[j], o[122 + i] = g.uniform(.3, .9), g.uniform(.3, .9), g.uniform(.4, 1)
        out.append(o)
    return np.array(out)


def planted(food, mark, gate=False):
    """A net whose push is sum over bins of direction x (food x nearness - mark x mark); gate: the mark counts only where food is."""
    D0, D1, D2 = np.zeros((138, 256)), np.eye(256), np.zeros((256, 8))
    for k in range(16):
        D0[k, k] = 1
        D0[122 + k, 16 + k] = 1
        if gate:                                              # relu(near + mark - 1): > 0 only with both
            D0[k, 16 + k] = 1
        D2[k, 6:8], D2[16 + k, 6:8] = food * K.UNIT[k], -mark * K.UNIT[k]
    b = np.zeros(256)
    if gate:
        b[16:32] = -1
    return dict(Dense_0_kernel=D0, Dense_0_bias=b, Dense_1_kernel=D1, Dense_1_bias=np.zeros(256), Dense_2_kernel=D2, Dense_2_bias=np.zeros(8),
                mean=np.zeros(138), var=np.ones(138), eps=0., clip=10.)


def verdict(z):
    return K.judge([K.sums(z, looks(seed=s)) for s in range(20)])


def test_verdicts():
    assert verdict(planted(.5, .8, gate=True))["says"] == "HE STEERS BY IT"
    assert verdict(planted(.5, 0))["says"] == "NOT SHOWN"
    assert verdict(planted(.5, -.8, gate=True))["says"] == "HE GOES TO IT"
    assert K.judge([K.sums(planted(.5, .8), looks(20))] * 20)["says"] == "VOID"
    assert K.need(20) == 15
    bare = [K.sums(planted(.5, .8, gate=g), looks())['flees_bare_mark'] for g in (False, True)]
    assert bare[0] > .1 and bare[1] == 0


def test_variants_change_marks_only():
    for o in looks(50):
        v = K.variants(o)
        i, j, e, Z, X, E = v
        for a in (Z, X, E):
            assert (a[:122] == o[:122]).all()
        assert not Z[122:].any() and X[122 + j] == o[122 + i] and X[122 + i] == 0
        new = np.flatnonzero(E[122:] != o[122:])
        assert len(new) == np.count_nonzero(X[122:]) and not o[new].any()


def test_mark_scales_come_back():
    g = np.random.default_rng(1)
    x = np.where(g.random((400_000, 16)) < .05, 251 / (251 + g.integers(0, 500, (400_000, 16))), 0.)
    m, s = x.mean(0), x.std(0)
    raw = np.zeros(16)
    raw[3] = .7
    gm, gs = K.mark_scales((raw - m) / s, raw)
    assert np.allclose(gm, m, rtol=.05) and np.allclose(gs, s, rtol=.05)


if __name__ == "__main__":
    for f in (test_verdicts, test_variants_change_marks_only, test_mark_scales_come_back):
        f()
        print("ok", f.__name__)
