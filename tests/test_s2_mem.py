"""J31 (2): B-mem carried in S2-B's world — apparatus checks, not a reading.
Synthetic run only (seed 7, never a race seed). Run: python -m tests.test_s2_mem"""
import tempfile
from pathlib import Path

import torch

from experiments import s2_mem as sm

SEED, T, CUT, WARM, RESETS = 7, 360, 230, 120, (200,)
C = sm.mem_cfg(chunk=(16, 4), batch=2)


def _env(seed):
    return sm.s2_world(seed, cap=50)          # short lives so lives end, store and update


def _run(carry=None, stop_at=None, c=C):
    return sm.run_mem_cell(SEED, T, carry=carry, stop_at=stop_at, warmup=WARM,
                           resets=RESETS, c=c, make_env=_env)


def _final(carry):
    blob = torch.load(Path(carry) / "brain.pt", weights_only=False)["brain"]
    return blob


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a) and a.keys() == b.keys()


def test_carry_round_trip_bit_equal_and_k1_fires():
    with tempfile.TemporaryDirectory() as d:
        whole = _run(carry=f"{d}/w", stop_at=T - 1)             # one run, saved at T-1
        cut = _run(carry=f"{d}/c", stop_at=CUT)                 # cut at CUT ...
        assert cut["cut"] and cut["decisions"] == CUT
        res = _run(carry=f"{d}/c", stop_at=T - 1)               # ... resumed to T-1
        for k in ("decisions", "updates", "resets_done", "lives_ended"):
            assert whole[k] == res[k], (k, whole[k], res[k])
        assert whole["resets_done"] == 1 and whole["updates"] > 0 and whole["lives_ended"] >= 4, whole
        A, B = _final(f"{d}/w"), _final(f"{d}/c")
        for m in ("actor", "critic", "critic_t"):
            assert _same(A[m], B[m]), m
        assert torch.equal(A["log_alpha"], B["log_alpha"])
        assert len(A["eps"]) == len(B["eps"]) and all(
            torch.equal(x["o"], y["o"]) and torch.equal(x["ha"][0], y["ha"][0])
            for x, y in zip(A["eps"], B["eps"]))
        assert A["eps"][0]["o"].shape[-1] == 122 and A["eps"][0]["a"].shape[-1] == 8


def test_mutant_reset_draw_caught():
    """Planted: a resumed run whose K1 reset draws from a different RNG state differs."""
    with tempfile.TemporaryDirectory() as d:
        _run(carry=f"{d}/w", stop_at=T - 1)
        _run(carry=f"{d}/c", stop_at=CUT - 40)                  # cut BEFORE the reset at 200
        orig = sm.k1_reset

        def bad(b):
            torch.manual_seed(12345); orig(b)
        sm.k1_reset = bad
        try:
            _run(carry=f"{d}/c", stop_at=T - 1)
        finally:
            sm.k1_reset = orig
        assert not _same(_final(f"{d}/w")["actor"], _final(f"{d}/c")["actor"])


def test_refuses_another_runs_carry():
    with tempfile.TemporaryDirectory() as d:
        _run(carry=f"{d}/c", stop_at=60)
        try:
            sm.run_mem_cell(SEED, T + 1, carry=f"{d}/c", warmup=WARM, resets=RESETS, c=C,
                            make_env=_env)
        except ValueError as e:
            assert "another run's" in str(e)
        else:
            raise AssertionError("a carry with another T was accepted")


def test_chain_cell_deadline_cut_resume_equals_whole_and_reads_as_bmem():
    """J31 (2): the chain shape — a deadline cut saved to segment 1's carry, resumed
    from it (`resume_from`) into segment 2's dir, equals one whole run; the record
    reads in stage2_read's contract as arm B-mem, complete, lives summing to T."""
    from experiments import j24_chain as jc
    every = sm.DEADLINE_EVERY
    sm.DEADLINE_EVERY = 10
    try:
        def clock_from(k=[0]):
            def f():
                k[0] += 1
                return float(k[0])
            return f
        kw = dict(make_env=_env, c=C, warmup=WARM, resets=list(RESETS))
        with tempfile.TemporaryDirectory() as d:
            whole = sm.run_mem_cell_carried(SEED, T, carry_dir=f"{d}/w", **kw)
            cut = sm.run_mem_cell_carried(SEED, T, carry_dir=f"{d}/s1", deadline=25.0,
                                          clock=clock_from([0]), **kw)
            assert cut["cut"] and cut["decisions"] == 220 and cut["carry"].endswith("S2-Bmem_s7"), cut
            # 12-04: the chain's find_carry read every carry by r1's sbx file list, so a
            # real B-mem carry looked broken and segment 2 could never be seated.
            import shutil
            from experiments import j24_launch as jl
            from experiments.forge import r1_run as rr
            assert cut["carry"] == jc.carry_name("S2-Bmem", SEED)
            assert jc.carry_whole("S2-Bmem", f"{d}/s1"), "B-mem's own carry reads whole"
            assert not rr.carry_whole(f"{d}/s1"), "r1's sbx rule cannot see it (the gap)"
            home = Path(d) / "root" / "k1" / cut["carry"]
            shutil.copytree(f"{d}/s1", home)
            assert jl.find_carry(Path(d) / "root", "S2-Bmem", SEED) == home
            (home / "brain.pt").unlink()                         # planted: a torn carry
            assert not jc.carry_whole("S2-Bmem", home)
            try:
                jl.find_carry(Path(d) / "root", "S2-Bmem", SEED)
                raise AssertionError("a torn B-mem carry was found whole")
            except rr.Refused:
                pass
            fresh = sm._fresh

            def no_fresh(*a, **k):                # a resume that silently restarted would
                raise AssertionError("resumed segment started fresh")   # also equal `whole`
            sm._fresh = no_fresh
            try:
                res = sm.run_mem_cell_carried(SEED, T, carry_dir=f"{d}/s2",
                                              resume_from=f"{d}/s1", **kw)
            finally:
                sm._fresh = fresh
            assert not res["cut"] and res["decisions"] == T
            for k in ("updates", "resets_done", "skipped_lives"):
                assert whole[k] == res[k], (k, whole[k], res[k])
            assert whole["lives"] == res["lives"]
            assert sum(int(l["decisions"]) for l in res["lives"]) == T
            assert res["lives"][-1]["cause"] == "unfinished" or len(res["lives"]) >= 1
            cell = jc.s2_cell(res)
            assert cell["arm"] == "B-mem" and cell["complete"], cell
            bad = dict(res, lives=res["lives"][:-1])             # planted: a life lost
            assert not jc.s2_cell(bad)["complete"]
    finally:
        sm.DEADLINE_EVERY = every


def test_default_shape_is_ruling_188_and_ratio_counts():
    """Ruling 188: B-mem = B-7d's shape (GRU, 0.25 updates a decision, chunk 128/32).
    Planted: until 12-06 the default was LSTM 64/32 and the loop ignored `ratio` —
    ratio 0.25 must give a quarter of ratio 1.0's updates on the same lives, and
    the credit must carry through a cut so resumed == whole."""
    d0 = sm.mem_cfg()
    assert d0["core"] == "gru" and d0["ratio"] == 0.25 and tuple(d0["chunk"]) == (128, 32), d0
    with tempfile.TemporaryDirectory() as d:
        one = _run(carry=f"{d}/a", stop_at=T - 1, c=sm.mem_cfg(chunk=(16, 4), batch=2, ratio=1.0))
        qtr = _run(carry=f"{d}/q", stop_at=T - 1)
        assert C["ratio"] == 0.25 and qtr["updates"] > 0, qtr
        assert qtr["updates"] == one["updates"] // 4, (qtr["updates"], one["updates"])
        _run(carry=f"{d}/c", stop_at=CUT + 1)          # a cut with credit mid-way
        res = _run(carry=f"{d}/c", stop_at=T - 1)
        assert res["updates"] == qtr["updates"], (res["updates"], qtr["updates"])
        assert _same(_final(f"{d}/q")["actor"], _final(f"{d}/c")["actor"])


def test_carried_record_carries_a_segment_rate():
    """INBOX 12-06 16:30: j24_launch's timing harvest read `decisions_per_s` and got
    null for every B-mem cell. The rate is THIS segment's decisions ÷ its wall — a
    resume (decisions cumulative from 220) must not be credited with all T."""
    import time as _t
    real_run, real_time = sm.run_mem_cell, _t.time
    ticks = iter([100.0, 110.0, 200.0, 210.0])
    try:
        _t.time = lambda: next(ticks)
        sm.run_mem_cell = lambda *a, **k: dict(decisions=1000, updates=0, resets_done=0,
                                               cut=False, skipped_lives=0, lives=[],
                                               segment_start=0)
        whole = sm.run_mem_cell_carried(SEED, 1000, carry_dir="unused", resets=[])
        sm.run_mem_cell = lambda *a, **k: dict(decisions=1000, updates=0, resets_done=0,
                                               cut=False, skipped_lives=0, lives=[],
                                               segment_start=220)
        res = sm.run_mem_cell_carried(SEED, 1000, carry_dir="unused", resets=[])
    finally:
        sm.run_mem_cell, _t.time = real_run, real_time
    assert whole["decisions_per_s"] == 100.0, whole
    assert res["decisions_per_s"] == 78.0, res      # (1000 - 220) / 10, not 1000 / 10


def test_real_cell_reports_its_rate_and_segment_start():
    with tempfile.TemporaryDirectory() as d:
        r = sm.run_mem_cell_carried(SEED, T, carry_dir=f"{d}/w", make_env=_env, c=C,
                                    warmup=WARM, resets=list(RESETS))
    assert r["decisions_per_s"] and r["decisions_per_s"] > 0, r


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
