"""S7(3) planted test: JACK_REUSE_KERNEL applies to the first submission only.

(a) The first ask for a slug is granted; (b) planted: a second ask for the
same slug (bare or user/slug) is refused through `run_on_kaggle` itself, before
any Kaggle call; (c) a different slug is still granted; (d) no env → no-op.
Control that must fail: with the claim forgotten (the old behaviour, where the
env var alone decided), the second ask is granted — else (b) measured nothing.

(e) Pushes in one second get one name each (J73, 2027-01-01): eight processes
push a stub Kaggle at one frozen time. Control: named by `int(t0)`, all share one.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments import gpu

PUSH = """import sys, time; from pathlib import Path; from experiments import gpu
d = Path(sys.argv[1]); gpu.KAGGLE = str(d / 'kaggle'); gpu.NAME_CLOCK = d / 'clock'; gpu.JOB_ROOT = str(d / 'jobs')
if sys.argv[2] == 'old': gpu._own_second = int
time.time = lambda: 1700000000.5
print(gpu.run_on_kaggle(d / 'job.py', cpu=True).job_id)"""


def names(rule: str) -> set:
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        Path(d, "job.py").write_text("pass\n")
        Path(d, "kaggle").write_text('#!/bin/sh\n[ "$1" = config ] && echo "- username: u" || echo "error: stub"\n')
        Path(d, "kaggle").chmod(0o755)
        kids = [subprocess.Popen([sys.executable, "-c", PUSH, d, rule], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True) for _ in range(8)]
        said = [k.communicate()[0].strip() for k in kids]
        ids = {json.loads(p.read_text())["id"] for p in Path(d, "jobs").glob("*/kernel-metadata.json")}
    assert set(said) == ids, (said, ids)
    return ids


def main():
    gpu._REUSED_SLUGS.clear()
    assert gpu._claim_reuse("u/jack-cpu-1700000000") is None, "(a)"
    os.environ["JACK_REUSE_KERNEL"] = "jack-cpu-1700000000"
    try:
        res = gpu.run_on_kaggle(Path("/nonexistent.py"), cpu=True)
    finally:
        os.environ.pop("JACK_REUSE_KERNEL", None)
    assert not res.ok and "already used" in res.message, f"(b) {res}"
    assert gpu._claim_reuse("jack-cpu-1700000001") is None, "(c)"
    assert gpu._claim_reuse("") is None and "" not in gpu._REUSED_SLUGS, "(d)"
    gpu._REUSED_SLUGS.clear()  # control: the old, env-only rule
    assert gpu._claim_reuse("jack-cpu-1700000000") is None, "control"
    gpu._REUSED_SLUGS.clear()
    assert names("new") == {f"u/jack-cpu-{1700000000 + i}" for i in range(8)}, "(e)"
    assert names("old") == {"u/jack-cpu-1700000000"}, "(e) control"
    print("PASS test_reuse_kernel_once: 5/5")


if __name__ == "__main__":
    main()
