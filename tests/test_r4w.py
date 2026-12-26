"""J64's W50 (prereg/r4w_forget_or_mix.md): one number away from K1-R, the same buffer until something is dropped, a reader that can say each line.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_r4w.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments import j24_launch as jl, pilot_b2 as p2   # noqa: E402
from experiments.forge import r4w_read as R                # noqa: E402


def refused(f, words):
    try:
        f()
    except BaseException as e:          # noqa: BLE001  (SystemExit too)
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


def test_arm_is_k1r_but_for_one_number():
    w, k = p2.arm_cfg("R4-W50"), p2.arm_cfg("R4-K1R")
    assert {x for x in set(w) | set(k) if w.get(x) != k.get(x)} == {"reservoir_size"}
    assert w["reservoir_size"] == p2.R4_T == R.T and tuple(p2.R4_SEEDS) == R.SEEDS


def test_buffer_same_until_the_first_drop_then_keeps_everything():
    from gymnasium.spaces import Box
    from experiments.reservoir_buffer import FifoReservoirBuffer
    box = Box(-1e9, 1e9, (1,), np.float32)
    small, whole = (FifoReservoirBuffer(100, box, box, "cpu", reservoir_size=n, seed=7) for n in (200, 500))

    def draw(b, n):
        np.random.seed(n)
        return b.sample(64).observations.numpy()[:, 0]
    for i in range(500):
        for b in (small, whole):
            x = np.full((1, 1), i, np.float32)
            b.add(x, x, x, np.zeros(1), np.zeros(1), [{}])
        if i + 1 in (50, 150, 200):
            assert (draw(small, i) == draw(whole, i)).all(), i
    assert (draw(small, 500) != draw(whole, 500)).any(), "a dropped memory changed nothing"
    assert whole.res_filled == 500 and sorted(whole.reservoir.observations[:, 0, 0]) == list(range(500)), "a row was lost"
    assert (draw(whole, 9)[0::2] >= 400).all(), "half of each batch is the last 100"


def test_variant():
    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    jl.set_variant("r4w")
    real = jl.prereg_at
    try:
        flat = [c for u in jl.SEEDS for c in jl.cells(u)]
        assert len(jl.SEEDS) == 4 and flat == [("R4-W50", s) for s in R.SEEDS] and jl.RUN_T == R.T and jl.VENUE == "kaggle-cpu"
        assert str(jl.raw_file(1)) == R.W50_FILES.replace("*", "1")
        jl.prereg_at = lambda p: b"**STATUS: DRAFT x**\n"
        refused(lambda: jl.job_body(1, pin), "not FROZEN")
        jl.prereg_at = lambda p: b"**STATUS: FROZEN x**\n"
        for u in jl.SEEDS:
            compile(jl.job_body(u, pin), f"r4w_{u}", "exec")
    finally:
        jl.prereg_at = real
        jl.set_variant("j24")


def plant(p, c):
    """W50 at p x K1-R early and c late, between K1-R (2.0) and the seat (3.0)."""
    n = np.random.default_rng(3).normal(1, 0.04, (4, 10))
    row = lambda e, l, k: {s: {"P": e * n[0][i], "C": l * n[k][i]} for i, s in enumerate(R.SEEDS)}
    return {R.SEAT: row(1.5, 3.0, 1), R.KEPT: row(1.5, 2.0, 2), R.W50: row(1.5 * p, c, 3)}


def test_each_line_fires():
    got = [R.read(plant(*x))[3][0] for x in ((.7, 3.0), (1, 3.0), (1, 2.0), (1, 2.5), (1, 4.0))]
    assert got == list("01231"), got
    noisy = plant(1, 2.5)
    for a, m in ((R.SEAT, 2.5), (R.KEPT, 2.5)):
        for i, s in enumerate(R.SEEDS):
            noisy[a][s]["C"] = m + (-1) ** i * 0.5
    assert R.read(noisy)[3][0] == "4"


def test_headline_claims_only_the_larger_cause():
    r = plant(1, 3.0)
    v = R.read(r)[3]
    h = R.headline(v, r, 3)
    assert v[0] == "1" and "the larger cost seen; a cost of the mix is not excluded" in h and R.NO_MATCH not in h
    assert "a cost of forgetting is not excluded" in R.headline("2 MIX", r, 3) and R.NO_MATCH in R.headline(v, r, 0)
    assert "W50 minus K1-R" in h and "W50 minus the seat" in h and set(R.MEANS) == set("01234")
    lo, hi = R.gap_interval([r[R.W50][s]["C"] for s in R.SEEDS], [r[R.KEPT][s]["C"] for s in R.SEEDS])
    assert 0.8 < lo < 1.0 < hi < 1.2, (lo, hi)         # planted gap 1.0
    page = (REPO / "docs/research/prereg/r4w_forget_or_mix.md").read_text()
    assert all(" ".join(R.MEANS[n].split(".")[0].split()) in page for n in "12"), "page and reader say different things"


def test_reader_refuses_and_same_lives():
    life = lambda n, m: {"decisions": n, "floor_meals": m, "apples": 0}
    a = [life(90_000, 5), life(100_000, 7), life(310_000, 9)]
    assert R.same_lives(a, a[:2] + [life(310_000, 1)]) and not R.same_lives(a, [a[0], life(100_000, 8), a[2]])
    assert not R.same_lives([life(500_000, 3)], [life(500_000, 3)]), "no ended life is no evidence"
    with tempfile.TemporaryDirectory() as d:
        def write(**bad):
            rows = {f"R4-W50_s{s}": {"rc": 0, "decisions": R.T, "lives": a} for s in R.SEEDS}
            rows["R4-W50_s1475"].update(bad)
            Path(d, "r4w_s1.json").write_text(json.dumps({"cells": {k: v for k, v in rows.items() if not v.get("gone")}}))
            return lambda: R.cells(d + "/r4w_s*.json", (R.W50,))
        assert len(write()()[R.W50]) == 10
        for bad in ({"rc": 1}, {"cut": True}, {"decisions": 499_999}):
            refused(write(**bad), "not one whole cell")
        refused(write(gone=True), "has seeds")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
    print("ALL PASS")
