"""The two J71 drafts: each answer of each rule can be reached, the must-fail control fails, practice lives leave the count, wrong inputs are refused.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_j71_drafts.py
"""
import numpy as np

from experiments import critic_known as K
from experiments.forge import r5_hard as H
from experiments.stay_alive import flip_p, meals, starved


def refused(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("not refused")


def test_flip_is_the_house_flip():
    g = np.random.default_rng(0)
    for _ in range(50):
        d = g.integers(-3, 4, 11)
        assert abs(K.flip(d) - flip_p(d)) < 1e-12, d
    assert K.flip([0, 0]) == 1


def test_known_answer():
    n = K.PER_BRAIN * K.BRAINS
    some = lambda k: (np.arange(n) < k).astype(int)
    J = lambda *a: K.judge(*map(some, a))["says"].split(":")[0]
    assert J(70, 70, 15) == "PASS" and J(70, 40, 15) == "MISS" and J(20, 20, 18) == "CANNOT TELL"
    assert J(70, 15, 15) == "MISS", "the twin in the critic's place must fail"
    refused(lambda: K.judge([1], [1], [0]))


def test_practice_lives_leave_the_count():
    L = lambda n, cause, m=0, **k: dict(decisions=n, cause=cause, floor_meals=m, apples=0, **k)
    plain = [L(300_000, "capped", 600), L(100_000, "energy", 100), L(100_000, "unfinished", 50)]
    assert np.allclose(H.number(plain), (meals(plain, H.LATE, H.T_DEC), starved(plain, H.LATE, H.T_DEC)))
    p = [plain[0], L(100_000, "energy", 999, practice=True), plain[2]]
    assert np.allclose(H.number(p), (1000 * 150 / 150_000, 0)), "a practice death or meal was counted"
    refused(lambda: H.number(plain[:2]))


def test_race():
    f = lambda m, h: {s: (m * (1 + .01 * (s % 3)), h * (1 + .01 * (s % 3))) for s in H.SEEDS}
    J = lambda h, t, s=f(3, 7): H.judge(h, t, s)["says"]
    seat = f(3, 7)
    assert J(f(3.1, 3), seat) == "HARD STARTS KEEP HIM ALIVE" and J(f(3.1, 3), f(3.1, 3)).startswith("PRACTICE")
    assert J(seat, seat) == J(f(3.1, 6), seat) == J(f(2.9, 3), seat) == "NOT SHOWN" and J(f(3, 9), seat) == "HARD STARTS COST LIVES"
    assert H.judge(f(3.1, 3), f(3.1, 3), seat)["twin_keeps_him_alive_too"]
    refused(lambda: H.judge({1501: (1, 1)}, seat, seat))


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
