"""S23: a watcher must not abandon a kernel Kaggle is still going to run.

Seed 12 sat QUEUED 6.2 h; the watcher quit at its 37.8 ks timeout, called the
submit failed, fell over to Colab, and the kernel then ran whole, unharvested.
1. QUEUED for longer than the timeout -> RUNNING -> COMPLETE is harvested
   (queue time does not count against the timeout)
2. RUNNING past the timeout -> ABANDONED, Colab never called
3. QUEUED past QUEUE_MAX_S -> ABANDONED, Colab never called, billed 0
4. RUNNING -> 429 for 4.5 h -> COMPLETE is harvested (12-03 J36: a 429 burst
   ended the watch as status-failed and a COMPLETE kernel went unharvested)
Control: a true ERROR still fails over to Colab.

Run: python -m tests.test_gpu_watcher_queue  (CLI, clock and backends stubbed)
"""
import json
import sys
import time as _time
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import gpu  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def __getattr__(self, name):          # strftime, gmtime: the real module
        return getattr(_time, name)


def answers(seq):
    it = iter(seq)
    last = [None]

    def run(cmd, timeout):
        last[0] = next(it, last[0])
        if last[0] == "429":            # the CLI's real text, 12-03 wait_s2k.log
            return 1, "", ("429 Client Error: Too Many Requests for url: https://api."
                           "kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus")
        return 0, f'has status "KernelWorkerStatus.{last[0]}"', ""
    return run


def through_submit(seq, timeout_s, artifacts=None):
    """submit(prefer=kaggle) with run_on_kaggle reduced to the real poll."""
    clock, colab_calls = Clock(), []
    real = (gpu.time, gpu._run, gpu.run_on_kaggle, gpu.run_on_colab, gpu.STDOUT_DIR)
    gpu.time, gpu._run = clock, answers(seq)

    def kaggle(script, timeout_s, *a, **k):
        st, bill, note = gpu._kaggle_poll("u/jack-ladder-1", timeout_s, clock.t)
        return gpu.JobResult("kaggle", st == "complete", job_id="u/jack-ladder-1",
                             billable_s=bill, artifacts=dict(artifacts or {}),
                             message="" if st == "complete" else f"status={st}")

    def colab(*a, **k):
        colab_calls.append(1)
        return gpu.JobResult("colab", False, message="stub")
    gpu.run_on_kaggle, gpu.run_on_colab = kaggle, colab
    with tempfile.TemporaryDirectory() as d:
        gpu.STDOUT_DIR = Path(d) / "out"
        b = Path(d) / "b.json"
        b.write_text(json.dumps({"weeks": {}, "charged_jobs": {}}))
        journal = Path(d) / "subs.jsonl"
        try:
            res = gpu.submit(Path(d) / "job.py", prefer="kaggle", est_hours=0.1,
                             timeout_s=timeout_s, budget=gpu.Budget(b), journal=journal,
                             allow_colab=True)   # S23's no-failover must hold even where Colab is allowed
        finally:
            gpu.time, gpu._run, gpu.run_on_kaggle, gpu.run_on_colab, gpu.STDOUT_DIR = real
        phases = [json.loads(l)["phase"] for l in journal.read_text().splitlines()]
        res.billed_h = sum(j["hours"] for j in json.loads(b.read_text())["charged_jobs"].values())
    return res, len(colab_calls), phases


def main():
    bad = 0

    def check(ok, what, got):
        nonlocal bad
        bad += not ok
        print(("PASS" if ok else "FAIL"), what, got)

    # 1: 300 polls x 20 s = 6000 s queued against a 1000 s timeout
    res, colab, _ = through_submit(["QUEUED"] * 300 + ["RUNNING"] * 10 + ["COMPLETE"], 1000)
    check(res.ok and colab == 0, "queued beyond the timeout then complete is harvested:",
          (res.ok, res.message[:60], colab))
    # 2: running forever against a 1000 s timeout
    res, colab, ph = through_submit(["RUNNING"], 1000)
    check(not res.ok and colab == 0 and res.message.startswith("ABANDONED u/jack-ladder-1 status=running")
          and "abandoned" in ph, "running past the timeout is abandoned, no failover:",
          (res.message[:50], colab, round(res.billed_h, 3)))
    # 3: queued forever
    res, colab, ph = through_submit(["QUEUED"], 1000)
    check(not res.ok and colab == 0 and "status=queued" in res.message and "abandoned" in ph
          and res.billed_h == 0.0,
          "queued past QUEUE_MAX_S is abandoned, no failover:",
          (res.message[:50], colab, res.billed_h))
    # 4: 429 burst (20 polls, ~4.5 h blind, backing off to 900 s) between RUNNING and COMPLETE
    res, colab, _ = through_submit(["RUNNING"] * 5 + ["429"] * 20 + ["COMPLETE"], 30000)
    check(res.ok and colab == 0, "a 429 burst backs off and harvests the complete kernel:",
          (res.ok, res.message[:60], colab))
    # control: a true error fails over
    res, colab, ph = through_submit(["QUEUED"] * 3 + ["RUNNING"] * 2 + ["ERROR"], 1000)
    check(not res.ok and colab == 1 and "abandoned" not in ph,
          "control: a true error still fails over to colab:", (res.message[:60], colab))
    # S35 (e): an ERROR kernel's id and fetched files survive "all backends failed"
    res, colab, _ = through_submit(["RUNNING", "ERROR"], 1000, artifacts={"r.json": "/x/r.json"})
    check(not res.ok and res.message.startswith("all backends failed")
          and res.job_id == "u/jack-ladder-1" and res.artifacts == {"r.json": "/x/r.json"},
          "an errored kernel's job_id + artifacts reach the caller:",
          (res.backend, res.job_id, res.artifacts))
    print("RESULT", json.dumps({"failed": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
