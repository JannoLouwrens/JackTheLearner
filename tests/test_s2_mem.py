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


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
