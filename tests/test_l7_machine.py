"""J72: the page's kernel runs l7r's commit, a draft flies nothing, and the reader finds every line.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_l7_machine.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import j24_launch as jl, l7_machine as M  # noqa: E402
from experiments.forge import r1_run as rr  # noqa: E402

PIN = "a" * 40


def test_door():
    jl.set_variant("l7m")
    assert sorted(s for u in jl.PACK.values() for _, s in u) == sorted(M.OLD + M.NEW) and jl.RUN_T == 300_000 and jl.VENUE == "kaggle-cpu"
    real = jl.prereg_at
    try:
        jl.prereg_at = lambda pin: b"**STATUS: DRAFT.**"
        try:
            jl.job_body(1, PIN)
            raise AssertionError("a draft built a kernel")
        except rr.Refused:
            pass
        jl.prereg_at = lambda pin: b"**STATUS: FROZEN x**"
        b = jl.job_body(1, PIN)
        assert f"_PIN = {M.CODE!r}" in b and PIN not in b and "l7_places.md" in b and "('L7-B', 5221)" in b
        import hashlib, subprocess
        page = subprocess.run(["git", "show", f"{M.CODE}:docs/research/prereg/l7_places.md"], cwd=M.ROOT, capture_output=True, check=True).stdout
        assert hashlib.sha256(page).hexdigest() in b
        jl.set_variant("l7r")                                     # the pin swap must not leak into another variant
        assert jl.CODE_PIN is None and f"_PIN = {PIN!r}" in jl.job_body(1, PIN) and M.CODE not in jl.job_body(1, PIN)
    finally:
        jl.prereg_at = real


def test_judge():
    j, la, t4 = M.judge, [1.0] * 5, [2.0] * 5
    assert j([1.4] * 5, la, [2.0] * 5, t4) == "MACHINE"
    assert j([1.2] * 5, la, [2.0] * 5, t4) == "SEEDS"             # same way on all five, too small
    assert j([3, 3, 3, 3, .9], la, [1.9] * 5, t4) == "CANNOT TELL"   # large, but one seed the other way
    assert j([1.0] * 5, la, [1.2] * 5, t4) == "MACHINE"           # the T4 pair, downwards
    assert j([1.9] * 4 + [.9], la, [2.1] * 4 + [1.9], t4) == "CANNOT TELL"


def test_reader():
    cells = json.loads(M.LAPTOP.read_text())["cells"]
    src = cells["L7-B|5201"]
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        d = Path(d)
        (d / "chains").mkdir()
        page = d / "p.md"

        def plant(pin=M.CODE, **kw):
            for i, u in enumerate(M.UNITS):
                c = {f"L7-B_s{s}": dict(src, seed=s, **(kw if s == 5203 else {})) for s in u}
                (d / "chains" / f"l7m_s{i + 1}.json").write_text(json.dumps({"pin": pin, "cells": c}))

        def refused(why):
            try:
                M.read(d, page)
            except M.Refused as e:
                assert why in str(e), e
                return
            raise AssertionError("read " + why)
        plant()
        page.write_text("**STATUS: DRAFT**\n")
        refused("not FROZEN")
        page.write_text("**STATUS: FROZEN**\n")
        for kw, why in ((dict(cut=True), "5203"), (dict(rc=1), "5203"), (dict(blind=True), "settings"), (dict(jax_backend="gpu"), "not a CPU"),
                        (dict(pin=PIN), "ran aaaa")):
            plant(**kw)
            refused(why)
        plant()
        (d / "chains/l7m_s4.json").rename(d / "x")
        refused("5205 not home")
        plant()
        r = M.read(d, page)
        assert r["says"] in ("MACHINE", "SEEDS", "CANNOT TELL") and abs(r["old seeds, cpu over laptop"]["cpu"][0] - 2.611) < 1e-3
        assert r["new over old, both cpu"] == 1.0
        refused("already read once")


def test_pairs():
    """Where two lives part is found, and five pairs all one way can never say more than 2 in 32."""
    a = [{"decisions": n, "reward": -float(n)} for n in (3000, 2000, 4000)]
    b = a[:2] + [dict(a[2], reward=-1.0)]
    assert M.shared(a, b) == (2, 5000) and M.shared(a, a) == (3, 9000) and M.shared(a, [dict(a[0], decisions=1)]) == (0, 0)
    assert M.flip([1, 2, 3, 4, 5]) == 2 / 32 and M.flip([1, -1]) == 1.0


if __name__ == "__main__":
    test_door()
    test_judge()
    test_reader()
    test_pairs()
    print("test_l7_machine: ALL PASS")
