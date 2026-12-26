"""S35 (c): a read-only GPU spec (T2.01 reads kernels already home) needs no
projection and no JACK_REUSE_KERNEL — and a spec that DOES submit cannot use
the exemption to hide a spend: `gpu.submit` refuses before any backend runs.

    /data/venvs/jackthelearner/bin/python tests/test_read_only_gpu.py   (no network)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import dispatch_guard as dg, gpu  # noqa: E402


def submit_as(spec_id, ro, argv=None):
    calls = []
    real = (gpu.run_on_kaggle, gpu.STDOUT_DIR, dict(os.environ))

    def kaggle(*a, **k):
        calls.append(1)
        return gpu.JobResult("kaggle-cpu", True, job_id="u/k")
    gpu.run_on_kaggle = kaggle
    real_argv, sys.argv = sys.argv, argv or sys.argv
    os.environ.update({"JACK_SPEC_ID": spec_id, dg.READ_ONLY_ENV: ro})
    with tempfile.TemporaryDirectory() as d:
        gpu.STDOUT_DIR = Path(d) / "out"
        b = Path(d) / "b.json"
        b.write_text(json.dumps({"weeks": {}, "charged_jobs": {}}))
        try:
            gpu.submit(Path(d) / "job.py", prefer="kaggle-cpu", budget=gpu.Budget(b),
                       journal=Path(d) / "subs.jsonl")
            err = None
        except RuntimeError as e:
            err = str(e)
        else:
            rows = [json.loads(x) for x in (Path(d) / "subs.jsonl").read_text().splitlines()]
            calls.append({r["spec"] for r in rows})
        finally:
            gpu.run_on_kaggle, gpu.STDOUT_DIR = real[0], real[1]
            sys.argv = real_argv
            os.environ.clear(); os.environ.update(real[2])
    return err, calls


def main():
    bad = 0

    def check(ok, what, got):
        nonlocal bad
        bad += not ok
        print("PASS" if ok else "FAIL", what, got)

    env = {}
    ok, why, _ = dg.runner_preflight("T2.01", env=env, record=False)
    check(ok and env.get(dg.READ_ONLY_ENV) == "T2.01",
          "T2.01 clears with no projection and no reattach; the run is marked read-only:", (ok, why, env))
    env = {dg.READ_ONLY_ENV: "T2.01"}
    ok, why, _ = dg.runner_preflight("T1.14", env=env, record=False)
    check(not ok and dg.READ_ONLY_ENV not in env,
          "control: a submitting GPU spec gets no exemption and clears a stale mark:", (ok, why))
    err, n = submit_as("T2.01", "T2.01")
    check(err is not None and "read-only" in err and not n,
          "a read-only spec that submits is refused before any backend runs:", (err, n))
    err, n = submit_as("T1.14", "T2.01")
    check(err is None and n == [1, {"T1.14"}], "another spec in the same process still submits:", (err, n))
    _, n = submit_as("", "", ["/x/j24_launch.py", "chain", "--variant", "l7r"])
    check(n[1:] == [{"run:j24_launch chain --variant l7r"}],
          "a race launcher without a spec is named on both receipt rows (S48):", n)
    _, n = submit_as("", "", ["-c"])
    check(n[1:] == [{""}], "control: an anonymous call stays unnamed, so the counter can grow:", n)
    print("RESULT", json.dumps({"failed": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
