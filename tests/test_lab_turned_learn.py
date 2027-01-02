"""python -m tests.test_lab_turned_learn  (jack-std; no life flown)"""
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer

from experiments import lab_turned as L, lab_turned_learn as M

O, A = spaces.Box(-np.inf, np.inf, (122,), np.float32), spaces.Box(-1, 1, (8,), np.float32)


def fill(b, n=300):
    r = np.random.default_rng(0)
    for i in range(n):
        o, q, a = r.random(122).astype(np.float32), r.random(122).astype(np.float32), r.uniform(-.7, .7, 8)
        b.add(o[None], q[None], a[None], np.array([i % 7]), np.array([i % 5 == 0]), [{"TimeLimit.truncated": i % 10 == 0}])
    return b


def draw(b, seed=3):
    np.random.seed(seed)
    s = b.sample(256)
    return [np.asarray(x) for x in (s.observations, s.actions, s.next_observations, s.dones, s.rewards)], np.random.randint(1 << 30)


def main():
    plain, still = draw(fill(ReplayBuffer(500, O, A, "cpu"))), draw(fill(M.TurnedReplay(500, O, A, "cpu", still=True)))
    assert all(np.array_equal(x, y) for x, y in zip(plain[0], still[0])) and plain[1] == still[1], "unturned must be SB3's buffer, same dice"
    for push in (True, False):
        b = fill(M.TurnedReplay(500, O, A, "cpu", turn_seed=5, push=push))
        k = np.random.default_rng([5, 1226]).integers(0, 16, 256)
        assert len(set(k)) == 16
        got, _ = draw(b)
        for i in range(256):
            for j in (0, 2):
                assert np.allclose(got[j][i], L.turned(plain[0][j][i])[k[i]], atol=1e-5), "one moment, one angle"
            want = plain[0][1][i].copy()
            if push:
                want[6:8] = np.clip(L.spin(want[6:8], k[i]), -1, 1)
            assert np.allclose(got[1][i], want, atol=1e-5)
        assert all(np.array_equal(got[j], plain[0][j]) for j in (3, 4)), "pay and deaths do not turn"
        assert np.array_equal(b.observations, fill(ReplayBuffer(500, O, A, "cpu")).observations), "what he lived stays as lived"
    # food at bin j and a push at it stay a push at it
    o = np.zeros((16, 122)); o[:, 4] = 1
    t = M.turn(o, np.arange(16))
    p = L.spin(np.repeat([[0., 1.]], 16, 0), np.arange(16))
    assert np.allclose(np.cos(np.arctan2(p[:, 1], p[:, 0]) - 2 * np.pi * t[:, :16].argmax(1) / 16), 1)
    # page again: 16 marks worn beside the eye turn with it, so a mark stays on its food; the 122 others turn as they did, by the same dice
    wide, r = spaces.Box(-np.inf, np.inf, (138,), np.float32), np.random.default_rng(1)
    seen = np.zeros((200, 138), np.float32)
    seen[:, :122] = r.random((200, 122))
    seen[:, 122:] = seen[:, :16]                                                  # each bin's mark is its food's own number: they must agree after any turn
    k = r.integers(0, 16, 200)
    got = M.turn(seen, k, marks=True)
    assert np.array_equal(got[:, 122:], got[:, :16]) and np.array_equal(got[:, :122], M.turn(seen[:, :122], k)) and not np.array_equal(got, seen)
    a, b = M.TurnedReplay(300, O, A, "cpu", turn_seed=7), M.TurnedReplay(300, wide, A, "cpu", turn_seed=7, marks=True)
    for i in range(199):
        act = r.uniform(-.7, .7, 8)
        for buf, n in ((a, 122), (b, 138)):
            buf.add(seen[i, :n][None], seen[i + 1, :n][None], act[None], np.array([0.]), np.array([False]), [{}])
    (x, _), (y, _) = draw(a), draw(b)
    assert all(np.array_equal(x[j], y[j][:, :122]) and np.array_equal(y[j][:, 122:], y[j][:, :16]) for j in (0, 2)) and np.array_equal(x[1], y[1])
    for space, kw in ((wide, {}), (O, dict(marks=True))):
        try:
            M.TurnedReplay(300, space, A, "cpu", **kw)
        except AssertionError:
            continue
        raise AssertionError("added numbers that nobody called a ring were taken")
    flat = M.cells(1) + M.cells(2)
    assert len(flat) == len(set(flat)) == 16 and len(M.cells(1)) == len(M.cells(2)) == 8
    assert {s for a, s in flat if a == "T"} == set(M.SEEDS) and {s for a, s in flat if a == "X"} == set(M.TWIN)
    f = lambda m, h=100.: {s: (m * (1 + .01 * (s % 3)), h) for s in M.SEEDS}
    J = lambda *a: M.judge(*a)["says"]
    assert (J(f(3), f(1), f(1.5)), J(f(3, 101.), f(1), f(1.5)), J(f(3), f(3.5), f(1.5)), J(f(1.6), f(1), f(1.5)), J(f(1), f(1), f(1.5))) == \
        ("ALIVE", "THIN", "THIN", "DEAD", "DEAD")
    s = {k: M.number(c["lives"]) for k, c in M.seat().items()}
    assert sorted(s) == list(M.SEEDS) and 1 < np.mean([v[0] for v in s.values()]) < 2.2
    assert not M.whole(dict(turned="T", seed=1471, decisions=199_999, rc=0), "T", 1471)
    print("PASS")


if __name__ == "__main__":
    main()
