"""python -m tests.test_lab_turned  (jack-std)"""
import numpy as np

from experiments import lab_turned as L


def net(kernel):
    """a 2-layer stand-in: relu(+x), relu(-x) -> kernel; so any linear push can be planted."""
    I = np.eye(122)
    return dict(mean=np.zeros(122), var=np.ones(122), eps=0., clip=10., Dense_0_kernel=np.hstack([I, -I]), Dense_0_bias=np.zeros(244),
                Dense_1_kernel=np.eye(244), Dense_1_bias=np.zeros(244), Dense_2_kernel=np.vstack([kernel, -kernel]), Dense_2_bias=np.zeros(8),
                Dense_3_kernel=np.zeros((244, 8)), Dense_3_bias=np.full(8, -20.))


def aim(a):
    return np.arctan2(a[7], a[6])


def main():
    az = 2 * np.pi * np.arange(16) / 16
    good = np.zeros((122, 8)); good[:16, 6], good[:16, 7] = .5 * np.cos(az), .5 * np.sin(az)      # walks at food on every bearing
    half = good.copy(); half[8:11] = 0; half[8:11, 6] = .5                                         # knows only some bearings; walks "ahead" on the others
    r = lambda: np.random.default_rng(0)
    for j in range(16):
        o = np.zeros(122); o[j] = .8
        d = lambda a: abs((aim(a) - az[j] + np.pi) % (2 * np.pi) - np.pi)
        assert d(L.Turned(net(good), r()).act(o)) < 1e-3, "a brain that knows every bearing must be left as it is"
        assert d(L.Turned(net(half), r()).act(o)) < np.pi / 8, "what it knows of one bearing must serve the others"
    o = np.zeros(122); o[9] = .8
    assert abs((aim(L.h.Actor(net(half), r()).act(o)) - az[9] + np.pi) % (2 * np.pi) - np.pi) > np.pi / 4, "planted fault not there"
    w = L.Turned(net(good), r(), wrong=np.random.default_rng(1))
    off = [abs((aim(w.act(o)) - az[9] + np.pi) % (2 * np.pi) - np.pi) < np.pi / 4 for _ in range(400)]
    assert .15 < np.mean(off) < .35, f"the twin must aim by luck: {np.mean(off)}"
    T = L.turned(np.arange(122.))
    assert np.array_equal(T[0], np.arange(122.)) and T[3, 3] == 0 and T[3, 80:114].tolist() == list(range(80, 114))
    v = np.zeros(122); v[114] = 1
    assert np.allclose(L.turned(v)[4, 114:116], [0, 1]), "a quarter turn of 'ahead' is 'left'"
    # the reader
    old = {(1, s, "W"): dict(end="energy", n=9, dry=1) for s in range(8)}
    def rows(tb, qb, wb="energy"):
        R = [dict(brain=1, seed=s, of="W", arm=x, end=e, n=9, dry=1, looks=1, on=0) for s in range(8) for x, e in (("WB", wb), ("TB", tb), ("QB", qb))]
        return R + [dict(brain=1, seed=50, of="W", arm=x, end="ate", n=9, dry=None, looks=1, on=0) for x in "WTQ"]
    R = lambda *a: L.read(rows(*a), old, [(1, 50)])["READ"]
    assert (R("ate", "energy"), R("ate", "ate"), R("energy", "energy")) == ("ALIVE", "DEAD", "DEAD")
    assert R("ate", "energy", "ate").startswith("VOID")
    print("PASS")


if __name__ == "__main__":
    main()
