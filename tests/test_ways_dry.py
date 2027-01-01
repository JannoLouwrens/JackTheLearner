"""ways_dry.py: the lives on file repeat through a copied world, one actor's life leaves no trace in the next, and the rule can fail. Run: jack-std python tests/test_ways_dry.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from experiments import hand_over as t
from experiments import ways_dry as W


def test_a_life_on_file_repeats_from_a_copy_and_nothing_leaks():
    old = t.filed()
    for k in ((1465, 20183, "W"), (1468, 20241, "W2")):                      # two that ate, 62 and 154 decisions on
        start, own = W.to_dry(old[k]), W.actor(f"{t.FILED}/brains/{k[0]}.npz")
        first = W.go_on(start, own, old[k])
        other = W.go_on(start, W.actor(f"{t.FILED}/brains/1469.npz"), old[k])
        again = W.go_on(start, own, old[k])
        assert first == again and (first["end"], first["n"]) == (old[k]["end"], old[k]["n"]), (first, again, old[k])
        assert (other["end"], other["n"]) != (first["end"], first["n"])          # another net is another life


def rows(fed, newborn=1, spoil=None):
    """fed: {arm: lives fed by unit}"""
    old, R = sorted(t.filed().items()), []
    for q, (k, r) in enumerate(old):
        base = dict(brain=k[0], seed=k[1], of=k[2], dry=r["dry"])
        R += [dict(base, unit=u, arm=a, end="ate" if q < fed[a][u - 1] else "energy", n=900) for u in W.UNITS for a in W.ARMS]
        R += [dict(base, unit=0, arm="N", end="ate" if q < newborn else "energy", n=900), dict(base, unit=0, arm="WB", end=r["end"], n=r["n"])]
    return spoil(R) if spoil else R


def test_the_sign_flip_is_the_pages_own():
    from experiments.stay_alive import flip_p
    rng = np.random.default_rng(3)
    for n in (1, 6, 12):
        for _ in range(20):
            d = rng.integers(-5, 7, n)
            assert abs(W.flip(d) - flip_p(d)) < 1e-9, d


def test_the_rule():
    n, rng = len(W.UNITS), np.random.default_rng(0)
    lo, hi = rng.integers(3, 7, n), rng.integers(10, 15, n)
    say = lambda s, o, f, **k: W.read_rows(rows(dict(S=s, O=o, F=f), **k))["says"]
    assert say(lo, hi, lo) == "B LEARNED FROM IT, FROM THE CHOICE"
    assert say(lo, hi, hi) == "B LEARNED FROM IT, the choice is not shown to add"
    assert say(hi, lo, lo) == "B IS POORER FOR IT"
    assert say(lo, lo, hi) == "NOT SHOWN"                                       # the twin alone never makes a yes
    assert say(lo, lo, lo, newborn=9) == "CANNOT TELL"


def test_void():
    f = dict(S=[3] * 20, O=[9] * 20, F=[3] * 20)

    def moved(R):
        next(r for r in R if r["arm"] == "WB")["n"] += 1
        return R
    assert W.read_rows(rows(f))["says"].startswith("B LEARNED")
    for spoil in (lambda R: R[:-1], lambda R: R + R[:1], moved):
        assert W.read_rows(rows(f, spoil=spoil))["says"].startswith("VOID")


def test_the_door(tmp=Path("/data/tmp/ways_dry_door")):
    tmp.mkdir(parents=True, exist_ok=True)
    was, W.WAYS = W.WAYS, tmp
    try:
        for f in (W.fetch, W.read):
            try:
                f()
            except SystemExit as e:
                assert "not read yet" in str(e)
            else:
                raise AssertionError("an unread page was opened")
    finally:
        W.WAYS = was


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
