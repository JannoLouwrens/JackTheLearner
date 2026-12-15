"""S39 (ruling 222): Kaggle only by default — a capacity refusal makes no Colab call.

Planted: Kaggle refuses with its real capacity message. Default submit() must
return that refusal by name and never call Colab, also for prefer="colab". The
mutant (allow_colab=True, the old behaviour) must reach Colab, or the probe is
blind. The COLAB_HOLD half lives in test_stage3_hold.py. Mocked end to end: no network, no real budget, journal or stdout dir.
"""
import tempfile
from pathlib import Path

from experiments import gpu

CAPACITY = "push failed: Maximum batch GPU session count of 2 reached"


def _tried(**kw) -> tuple:
    tried, saved = [], (gpu.run_on_kaggle, gpu.run_on_colab, gpu.STDOUT_DIR)
    gpu.run_on_kaggle = lambda *a, **k: (tried.append("kaggle")
                                         or gpu.JobResult("kaggle", False, message=CAPACITY))
    gpu.run_on_colab = lambda *a, **k: (tried.append("colab")
                                        or gpu.JobResult("colab", False, message="mock colab"))
    try:
        with tempfile.TemporaryDirectory() as td:
            gpu.STDOUT_DIR = Path(td) / "out"
            script = Path(td) / "job.py"
            script.write_text("print(1)\n")
            res = gpu.submit(script, budget=gpu.Budget(Path(td) / "b.json"),
                             journal=Path(td) / "j.jsonl", **kw)
    finally:
        gpu.run_on_kaggle, gpu.run_on_colab, gpu.STDOUT_DIR = saved
    return tried, res


def test_capacity_refusal_makes_no_colab_call():
    for kw in ({}, {"prefer": "kaggle"}, {"prefer": "colab"}):
        tried, res = _tried(**kw)
        assert tried == ["kaggle"], (kw, tried)
        assert not res.ok and "Maximum batch GPU session count" in res.message, res.message


def test_mutant_allow_colab_reaches_colab():
    tried, _ = _tried(prefer="kaggle", allow_colab=True)
    assert tried == ["kaggle", "colab"], tried


if __name__ == "__main__":
    test_capacity_refusal_makes_no_colab_call()
    test_mutant_allow_colab_reaches_colab()
    print("ALL PASS")
