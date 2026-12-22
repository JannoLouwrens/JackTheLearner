"""J65 (prereg/h_1m.md): arms, launcher variant, reader and carry-probe gate, on planted records.

  golden   e2c's three job bodies at its frozen pin, byte-equal to before J65 (sha below)
  reader   4 of 5 -> RELIABLE; 3 -> COIN; exactly 2 x Z is not eating; blind like bins16 on two
           seeds -> VOID; no finished late life -> named, NOT eating; missing / cut / wrong-T /
           two-pin rounds refuse; read once; a DRAFT refuses
  mutants  late from e2c's 150k, and a reader that pools seeds' Z, must change a planted verdict

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_h1m.py
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import h1m_carry_probe as cp   # noqa: E402
from experiments import h1m_read as R           # noqa: E402
from experiments import j24_chain as jc         # noqa: E402
from experiments import j24_launch as jl        # noqa: E402
from experiments import pilot_b2 as P           # noqa: E402

E2C_PIN = "837b11c71cfe62db7171b9fd14347c8321c97bad"
E2C_JOBS = "edd4f8218f8aee7fde55ebc35c906656cbf6f19627981206db2f6a9eb87459a0"


def refused(fn, word=""):
    try:
        fn()
    except (R.Refused, jl.rr.Refused) as e:
        assert word in str(e), str(e)
        return True
    return False


def _life(n, meals, cause="starved"):
    return {"decisions": n, "cause": cause, "floor_meals": meals, "apples": 0}


def _rec(arm, seed, late, early=0, last_unfinished=False, **over):
    """20 lives of 50k; `early` meals each before 500k, `late` after."""
    lives = [_life(50_000, early if i < 10 else late) for i in range(20)]
    if last_unfinished:       # one life from 450k to the end: no FINISHED late life
        lives = lives[:9] + [_life(550_000, late, "unfinished")]
    return {"pilot_arm": f"H1M-{arm}", "seed": seed, "T": 1_000_000, "decisions": 1_000_000,
            "rc": 0, "lives": lives, **over}


def _round(d, h, z, edit=None, pins=None):
    for u, s in enumerate(R.SEEDS, 1):
        cells = {f"H1M-H_s{s}": _rec("H", s, h[u - 1]), f"H1M-Z_s{s}": _rec("Z", s, z[u - 1])}
        if edit:
            edit(u, s, cells)
        (Path(d) / f"h1m_s{u}.json").write_text(json.dumps(
            {"pin": pins[u - 1] if pins else "p", "cells": cells}))
    return Path(d)


def test_arms_and_variant():
    for a, b in (("H1M-Z", "E2CM-Z"), ("H1M-H", "E2CM-H")):
        assert P.arm_cfg(a) == P.arm_cfg(b)
        assert P.arm_cfg(a)["param_resets"] == list(range(50_000, 1_000_000, 50_000))
        assert "eye_blackout" not in P.arm_cfg(a)
    try:
        jl.set_variant("e2c")
        got = hashlib.sha256("".join(jl.job_body(u, E2C_PIN) for u in (1, 2, 3)).encode())
        assert got.hexdigest() == E2C_JOBS, "e2c's frozen jobs moved"
        jl.set_variant("h1m")
        assert (jl.RUN_T, jl.MAX_SEGS, jl.VENUE) == (1_000_000, 4, "kaggle-cpu")
        assert [jl.cells(u) for u in jl.SEEDS] == [[("H1M-Z", s), ("H1M-H", s)] for s in R.SEEDS]
        assert jl.raw_file(1) == R.CHAINS / "h1m_s1.json"
        assert refused(lambda: jl.job_body(1, E2C_PIN), "not FROZEN")
    finally:
        jl.set_variant("j24")


def test_reader():
    Z = (4, 4, 4, 4, 4)
    with tempfile.TemporaryDirectory() as t:
        v = lambda h, z=Z, **k: R.judge(R.load(_round(t, h, z, **k)))
        o = v((9, 9, 9, 9, 1))
        assert (o["verdict"], o["eats"]) == ("RELIABLE", 4)
        assert abs(o["per_seed"][3201]["H"]["rate"] - 9 / 50) < 1e-9
        assert v((9, 9, 9, 8, 1))["verdict"] == "COIN"          # 8 = exactly 2 x 4
        assert v((99,) * 5, (21, 21, 4, 4, 4))["verdict"] == "VOID"
        assert v((99,) * 5, (21, 4, 4, 4, 4))["verdict"] == "RELIABLE"

        def unfinished(u, s, c):
            if u == 1:
                c[f"H1M-H_s{s}"] = _rec("H", s, 90, last_unfinished=True)
        o = v((9, 9, 9, 9, 1), edit=unfinished)
        assert o["verdict"] == "COIN" and "H s3201" in o["named"][0]
        assert o["per_seed"][3201]["H"]["rate"] > 0.1           # printed beside, not lost

        for over, word in (({"cut": True}, "not whole"), ({"rc": 1}, "not whole"),
                           ({"error": "x"}, "not whole"), ({"seed": 3101}, "not whole")):
            def broken(u, s, c, over=over):
                if u == 2:
                    c[f"H1M-Z_s{s}"].update(over)
            _round(t, Z, Z, edit=broken)
            assert refused(lambda: R.load(Path(t)), word), over
        _round(t, Z, Z, pins=list("aaaab"))
        assert refused(lambda: R.load(Path(t)), "2 pins")
        _round(t, Z, Z)
        (Path(t) / "h1m_s3.json").unlink()
        assert refused(lambda: R.load(Path(t)), "unit 3 (s3203) not home")


def test_once_and_frozen():
    with tempfile.TemporaryDirectory() as t:
        d, pre, once = Path(t), Path(t) / "p.md", Path(t) / "reads.jsonl"
        _round(d, (9,) * 5, (4,) * 5)
        pre.write_text("**STATUS: DRAFT\n**STATUS: FROZEN\n")
        assert refused(lambda: R.read(d, pre, once), "not FROZEN") and not once.exists()
        pre.write_text("**STATUS: FROZEN x**\n")
        assert R.read(d, pre, once)["eats"] == 5
        assert refused(lambda: R.read(d, pre, once), "already read")


def test_mutants():
    with tempfile.TemporaryDirectory() as t:
        def early_eater(u, s, c):       # ate at 150-500k, stopped after: must NOT count
            c[f"H1M-H_s{s}"] = _rec("H", s, 1, early=30)
        _round(t, (1,) * 5, (4,) * 5, edit=early_eater)
        assert R.judge(R.load(Path(t)))["verdict"] == "COIN"
        keep, keepf = jc.S2_LATE_FROM, R.LATE_FROM
        jc.S2_LATE_FROM = R.LATE_FROM = 150_000
        try:
            assert R.judge(R.load(Path(t)))["verdict"] == "RELIABLE", "late window untested"
        finally:
            jc.S2_LATE_FROM, R.LATE_FROM = keep, keepf
        # own-seed pairing: a pooled Z (mean 4) would call 5 of 5
        _round(t, (9,) * 5, (1, 1, 6, 6, 6))
        o = R.judge(R.load(Path(t)))
        assert (o["verdict"], o["eats"]) == ("COIN", 2)


def test_probe_gate():
    cell = lambda n, src: {"decisions": n, "resumable": True, "rc": 0, "error": None,
                           "segments": [{"resumed_from": src}]}
    leg = lambda n, src: {"carry_gb": {"a": 9.6, "b": 2.4}, "cells": {"Z": cell(n, src), "H": cell(n, src)}}
    good = lambda: {"cut": leg(20_000, None), "resume": leg(40_000, "/x")}
    assert cp.ok(good())[0]
    for f in (lambda r: r["resume"]["cells"]["Z"].update(rc=-9),
              lambda r: r["resume"]["cells"]["Z"].update(decisions=20_000),
              lambda r: r["resume"]["cells"]["H"].update(segments=[{"resumed_from": None}]),
              lambda r: r["cut"].update(carry_gb={"a": 19.5}),
              lambda r: r["cut"].update(carry_gb={}),
              lambda r: r.pop("resume")):
        r = good()
        f(r)
        assert not cp.ok(r)[0]
    import ast
    ast.parse(cp.body("a" * 40))
    assert "__" not in cp.body("a" * 40).replace("__PIN__", "?") and 975 not in R.SEEDS
    with tempfile.TemporaryDirectory() as t:
        q = Path(t) / "q"
        q.write_text("a|b")
        assert cp.queue_rows("c|d\ne|f\n", q) == 2 and cp.queue_rows("c|d\n", q) == 0
        assert q.read_text() == "a|b\nc|d\ne|f\n"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
