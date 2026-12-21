"""J61 step 5: E4 part (a)'s reader applies the frozen rule exactly (>= 4 of 5 paired wins AND
both means inside +-25 % of 2302.06548's 1M numbers) and refuses anything it cannot score
honestly. Planted records only - nothing here reads the real seeds."""
import json
import tempfile
from pathlib import Path

from experiments import e4_anf_chain as ch
from experiments import e4_anf_read as r


class _raises:
    """No pytest in the project venv: assert a Refused whose text contains `match`."""
    def __init__(self, exc, match):
        self.exc, self.match = exc, match

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        assert et is not None, f"expected {self.exc.__name__} ({self.match}), nothing raised"
        assert issubclass(et, self.exc) and self.match in str(ev), (et, ev)
        return True


def _cell(arm, last, early=0.0):
    ev = [{"t": 5000 * (i + 1), "ret": early if i < 180 else last} for i in range(200)]
    return {"arm": arm, "T": ch.T, "jax_backend": "gpu", "evals": ev,
            "score_last10pct": float(last)}


def _plant(d: Path, per_seed: dict, pin=r.PIN):
    for s, (a, b) in per_seed.items():
        raw = {"cells": {"anf": _cell("anf", a), "dense": _cell("dense", b)}}
        (d / ch.summary_name(s)).write_text(json.dumps({"seed": s, "pin": pin, "raw": raw}))


def _read(per_seed, **kw):
    with tempfile.TemporaryDirectory() as t:
        _plant(Path(t), per_seed, **kw)
        return r.verdict(r.load(Path(t)))


GOOD = {3101: (9000, 6000), 3102: (9500, 6200), 3103: (8800, 6300), 3104: (9900, 5900),
        3105: (5000, 6100)}                           # 4 of 5 wins, means 8440 / 6100


def test_reproduces_at_exactly_four_wins():
    v = _read(GOOD)
    assert v["wins"] == 4 and v["branch"] == "REPRODUCES", v
    assert abs(v["mean"]["anf"] - 8440.0) < 1e-9     # last 10 % only: the early zeros ignored


def test_three_wins_does_not_reproduce():
    bad = {**GOOD, 3104: (5800, 5900)}
    v = _read(bad)
    assert v["wins"] == 3 and v["branch"] == "DOES NOT REPRODUCE"
    assert v["failed"] == ["anf_beats_dense_ge4"]


def test_band_edges_bind_both_arms():
    low = {s: (8000, 4000) for s in ch.SEEDS}         # dense 4000 < 0.75 x 6124.3 = 4593.2
    assert _read(low)["failed"] == ["dense_mean_in_band"]
    high = {s: (12000, 6000) for s in ch.SEEDS}       # anf 12000 > 1.25 x 9250.4 = 11563.0
    assert _read(high)["failed"] == ["anf_mean_in_band"]
    edge = {s: (1.25 * 9250.4, 0.75 * 6124.3) for s in ch.SEEDS}
    assert _read(edge)["branch"] == "REPRODUCES"      # the band is closed at both ends


def test_refusals():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _plant(d, {s: GOOD[s] for s in list(ch.SEEDS)[:4]})
        with _raises(r.Refused, match="not home"):
            r.load(d)
    with _raises(r.Refused, match="frozen pin"):
        _read(GOOD, pin="c" * 40)
    with tempfile.TemporaryDirectory() as t:              # kernel score disagrees with its evals
        d = Path(t)
        _plant(d, GOOD)
        f = d / ch.summary_name(3101)
        rec = json.loads(f.read_text())
        rec["raw"]["cells"]["anf"]["score_last10pct"] = 99999.0
        f.write_text(json.dumps(rec))
        with _raises(r.Refused, match="recomputed"):
            r.load(d)
    with tempfile.TemporaryDirectory() as t:              # a cut life is not whole
        d = Path(t)
        _plant(d, GOOD)
        f = d / ch.summary_name(3102)
        rec = json.loads(f.read_text())
        rec["raw"]["cells"]["dense"] = {"capped_at_s": ch.CAP_S}
        f.write_text(json.dumps(rec))
        with _raises(r.Refused, match="not whole"):
            r.load(d)
    with tempfile.TemporaryDirectory() as t:              # a short series is refused
        d = Path(t)
        _plant(d, GOOD)
        f = d / ch.summary_name(3103)
        rec = json.loads(f.read_text())
        rec["raw"]["cells"]["anf"]["evals"] = rec["raw"]["cells"]["anf"]["evals"][:150]
        f.write_text(json.dumps(rec))
        with _raises(r.Refused, match="frozen grid"):
            r.load(d)


def test_reads_once():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _plant(d, GOOD)
        assert r.main(["--out", str(d)]) == 0
        assert json.loads((d / "read" / "read.json").read_text())["branch"] == "REPRODUCES"
        assert r.main(["--out", str(d)]) == 3


def test_rule_constants_match_the_frozen_line():
    text = ch.prereg_at(r.PIN).decode()               # the rule AT the pin, not today's file
    assert ch.stamped(text.encode())
    frozen = text[text.index("**STATUS-A: FROZEN"):text.index("Part (b) stays DRAFT")]
    for s in ("venue\nT4", "9250.4", "6124.3", "[0.75, 1.25]", "3101", "3105", "4 of 5",
              "last 10 %"):
        assert s in frozen, s
    assert r.PUB == {"anf": 9250.4, "dense": 6124.3} and r.BAND == (0.75, 1.25)
    assert r.NEED_WINS == 4 and r.LAST_K == 20 and r.N_EVALS == 200


if __name__ == "__main__":  # no pytest in the project venv
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("PASS", k)
    print(f"{n} PASS")
