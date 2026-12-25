"""E4 (b)'s reader on planted cells; the only real numbers are the held blind and noise rows.
  known rows   e2c's H eats, e2b's NB harms, e2b's N does NOT filter, a blind creature flown again
               does, against both held Z's; with the higher Z that blind one fails (why the lower)
  credit       a twin that eats, or a twin not read on a seed, takes the credit away
  mutants      twin ignored / eats read against the lower Z / NEED 1: each changes a planted verdict
  load, read   raw units through jc.s2_cell; missing, cut or two-pin units refuse; DRAFT refuses even
               with STATUS-A frozen; the second read refuses
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_e4b_read.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import e2b_read as E      # noqa: E402
from experiments import e4b_read as X      # noqa: E402
from experiments import j24_chain as jc    # noqa: E402
from experiments import j24_launch as jl   # noqa: E402
from experiments import stage2_read as R   # noqa: E402

BLIND = {3101: (2.0, 3.0), 3102: (1.0, 2.0), 3103: (2.0, 2.0)}


def cells(**rows):
    return {a.replace("_", "-"): {s: {"late_meals_per_life": v, "late_lives": 9 if v == v else 0,
                                      "complete": True, "T": E.T, "late_from": E.LATE_FROM}
                                  for s, v in zip(X.SEEDS, vs)} for a, vs in rows.items()}


def refused(fn, match):
    try:
        fn()
    except X.Refused as e:
        assert match in str(e), e
        return
    raise AssertionError(f"not refused: {match}")


def held(v, arm):
    return [E._late(R.load(E.VARIANTS[v]["cells"])[arm], s, arm)[0] for s in X.SEEDS]


def test_known_rows():
    b = X.blind_rows()
    assert all(lo < hi for lo, hi in b.values())
    c = cells(D=held("e2c", "H"), D_N=held("e2b", "N"), G=held("e2b", "NB"), G_N=held("e2b", "Z"))
    a = X.judge(c, b)["arms"]
    assert a["D"]["verdict"] == "eats" and a["D"]["filters"] is False and a["D"]["credited"]
    assert a["G"]["verdict"] == "harms" and a["G"]["filters"] is True and not a["G"]["credited"]
    for z in ("e2b", "e2c"):
        assert X.judge(cells(D=held("e2b", "S"), D_N=held(z, "Z"), G=held("e2b", "NB"),
                             G_N=held(z, "Z")), b)["arms"]["D"]["filters"] is True
    top = {s: (hi, hi) for s, (lo, hi) in b.items()}
    assert X.judge(cells(D=held("e2b", "S"), D_N=held("e2c", "Z"), G=held("e2b", "NB"),
                         G_N=held("e2c", "Z")), top)["arms"]["D"]["filters"] is False


def test_credit_and_mutants():
    nan = float("nan")
    ok = cells(D=(7, 5, 1), D_N=(2, 1, 2), G=(7, 5, 5), G_N=(5, 3, 1))
    a = X.judge(ok, BLIND)["arms"]
    assert a["D"]["credited"] and a["D"]["n"]["eats"] == 2
    assert a["G"]["verdict"] == "eats" and a["G"]["twin_eats"] and not a["G"]["credited"]
    unread = X.judge(cells(D=(7, 5, 5), D_N=(2, 1, nan), G=(7, 5, 5), G_N=(2, 1, 2)), BLIND)
    assert not unread["arms"]["D"]["credited"] and unread["arms"]["G"]["credited"]
    assert any("D-N s3103" in n for n in unread["named"])
    half = cells(D=(5, 3, 1), D_N=(2, 1, 2), G=(7, 1, 1), G_N=(2, 1, 2))   # eats only vs the lower Z
    assert X.judge(half, BLIND)["arms"]["D"]["verdict"] == "neither"
    low = {s: (lo, lo) for s, (lo, hi) in BLIND.items()}
    assert X.judge(half, low)["arms"]["D"]["credited"], "mutant lower-Z not visible"
    keep, X.NEED = X.NEED, 1
    try:
        assert X.judge(half, BLIND)["arms"]["G"]["verdict"] == "eats", "mutant NEED 1 not visible"
    finally:
        X.NEED = keep
    blindtwin = {k: v for k, v in ok.items() if k != "G-N"} | {"G-N": ok["D-N"]}
    assert X.judge(blindtwin, BLIND)["arms"]["G"]["credited"], "the twin carries the refusal"


def _units(d, pin=lambda u: "p", cut=None):
    life = lambda n, m, c="starved": {"decisions": n, "cause": c, "floor_meals": m, "apples": 0}
    jl.set_variant("e4b")
    try:
        for u in jl.SEEDS:
            cl = {}
            for a, s in jl.cells(u):
                m = 2 if a.endswith("-N") else 30
                r = {"pilot_arm": a, "seed": s, "T": E.T, "decisions": E.T, "rc": 0, "lives":
                     [life(150_000, 0), life(100_000, m), life(50_000, 50, "unfinished")]}
                if (a, s) == cut:
                    r["cut"] = True
                cl[f"{a}_s{s}"] = r
            (d / f"{jl.TAG}_s{u}.json").write_text(json.dumps({"pin": pin(u), "cells": cl}))
            assert jl.raw_file(u).name == f"{jl.TAG}_s{u}.json" and jl.raw_file(u).parent == X.CHAINS
    finally:
        jl.set_variant("j24")


def test_load_and_read_once():
    real = X.READS.read_bytes() if X.READS.exists() else None
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "chains"
        d.mkdir()
        pre, reads = Path(t) / "p.md", Path(t) / "reads.jsonl"
        draft = "**STATUS-A: FROZEN x**\n**STATUS-B: DRAFT x**\n"
        pre.write_text(draft)
        _units(d)
        refused(lambda: X.read(d, pre, reads), "not FROZEN")
        pre.write_text(draft.replace("DRAFT", "FROZEN"))
        got = X.load(d)
        assert got["D"][3101]["late_meals_per_life"] == 30 and got["D"][3101]["late_from"] == 150_000
        assert abs(got["D"][3101]["rate"] - 80 / 150) < 1e-9       # the unfinished life is in the rate
        _units(d, cut=("E4-G", 3102))
        refused(lambda: X.read(d, pre, reads), "G s3102 not whole")
        _units(d, pin=lambda u: str(u))
        refused(lambda: X.read(d, pre, reads), "pins")
        _units(d)
        (d / "e4b_s4.json").rename(d / "gone")
        refused(lambda: X.read(d, pre, reads), "not home")
        assert not reads.exists()
        (d / "gone").rename(d / "e4b_s4.json")
        assert all(a["credited"] for a in X.read(d, pre, reads)["arms"].values())
        refused(lambda: X.read(d, pre, reads), "already read once")
    assert (X.READS.read_bytes() if X.READS.exists() else None) == real, "the test touched the real read"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
    print("ALL PASS")
