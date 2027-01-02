"""python tests/test_senses_hidden.py (jack-std): planted answers the look must give, and one development birth (20001)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments import hungry_strong as h, senses_hidden as s


def rows(cost=None, drop=None):
    g, out = np.random.default_rng(3), []
    for b in s.BRAINS:
        for k in s.births(b):
            for a in s.HIDE:
                out.append(dict(brain=b, seed=k, arm=a, end="ate", n=int(60 + g.integers(20) + (cost or {}).get(a, 0))))
    return out[:drop]


def test_judge():
    r = s.read_rows(rows(dict(eye=200, motion=90, three=90)))
    assert r["says"] == dict(eye="HE USES IT", ear="NOT SHOWN", touch="NOT SHOWN", motion="HE USES IT", needs="NOT SHOWN"), r
    assert "CANNOT TELL" in s.read_rows(rows(dict(motion=90)))["says"]
    assert "nothing hidden differ" in s.read_rows(rows(dict(eye=200, T2=90)))["says"]
    assert "nothing hidden differ" in s.read_rows(rows(dict(eye=200, T2=-40)))["says"]
    assert "missing" in s.read_rows(rows(dict(eye=200), -1))["says"]
    assert "missing" in s.read_rows(rows() + rows()[:1])["says"]
    assert s.wait(dict(end="integrity", n=12)) == s.CAP
    assert s.flip([1] * 10) == 2 ** -10 and s.flip([0, 0]) == 1


def test_hide():
    assert [s.SENSE[k] for k in s.SENSE] == [(0, 80), (80, 96), (96, 104), (104, 116), (116, 122)]
    o, d = np.zeros(122), np.ones(122)
    for a, n in dict(T=0, T2=0, eye=80, ear=16, touch=8, motion=12, needs=6, three=30).items():
        assert s.hide(o, a, d).sum() == n and not o.any()


def test_life():
    from experiments.jack_env import SENSES
    assert SENSES == ("vision", "audio", "touch", "proprio", "needs")
    z = dict(np.load(f"{s.FILED}/brains/1461.npz"))
    r, looks = s.life(z, 20001, "T")
    f = h.life(z, 20001, "W", cap=s.CAP)
    assert (r["n"], r["end"]) == (f["n"], f["end"]) and len(looks) == r["n"]          # the filed tool's own life
    for a in ("eye", "ear", "touch", "motion", "needs"):                                # his own looks, in step, hide nothing
        class Own:                                                                      # a bank that answers with the same moment
            def __len__(self): return 1 << 30
            def __getitem__(self, i): return looks[(i - at) % len(looks)]
        at = int(np.random.default_rng([20001, 7]).integers(1 << 30))
        assert s.life(z, 20001, a, Own())[0]["n"] == r["n"], a
    far = s.life(z, 20001, "eye", np.zeros((5, 122)))[0]
    print("true", r, "eye dark", far)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(k, "ok", flush=True)
