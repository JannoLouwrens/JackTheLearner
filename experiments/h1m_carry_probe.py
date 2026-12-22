"""J65: does a 1M-decision cell on the 1194-wide eye survive a Kaggle cut? (no learner seed)

e2c carried Z once, at T 300k. At 1M the replay arrays are 9.6 GB (Z) + 2.4 GB (H), saved whole
at every cut: ten times any 1M carry so far, against Kaggle's 20 GB output and ~30 GB RAM. The
probe runs both cells on seed 975 through the chain's own path — one 20k chunk, cut, save, then
a resume from that carry for one more chunk and a second save — and records sizes, RAM, rates.
OK = both cells resumed, sit at 40,000, rc 0, and the carry is under 19 GB.

    python -m experiments.h1m_carry_probe submit --pin SHA [--queue ROWS_FILE]
`--queue`: only if OK, append ROWS_FILE's lines to the seat queue (once).
"""
import json
import sys
from pathlib import Path

OUT = Path("/data/jack-logs/h1m/carry_probe.json")
QUEUE = Path("/data/jack-logs/seat_queue.txt")
SEED = 975
CAP_GB = 19.0
NAME = "h1m_carry_probe.json"


def in_kernel(out_root: str, tmp_root: str, T: int) -> dict:
    """Runs on Kaggle. Two legs through j24_launch.run_parallel."""
    import os
    import resource
    import shutil
    import time
    from experiments import j24_chain as jc
    from experiments.j24_launch import run_parallel
    cells = [(a, SEED) for a in jc.H1M_ONLY]
    first, second = Path(out_root) / "carry", Path(tmp_root) / "carry2"
    r = {"nproc": os.cpu_count(), "T": T, "disk_free_gb":
         {p: shutil.disk_usage(p).free / 1e9 for p in (out_root, tmp_root)}}
    try:
        r["ram_gb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError):
        r["ram_gb"] = None
    for leg, carry, src in (("cut", first, None), ("resume", second, first)):
        t = time.time()
        # past start-up and the 12 GB load, short of two chunks (a chunk is >= 640 s at e2c's
        # best 31 dec/s): the cell runs exactly one, then saves itself
        rec = run_parallel(cells, Path(tmp_root) / leg, T, carry_root=carry,
                           resume_root=src, deadline=time.time() + 600)
        size = {d.name: sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e9
                for d in sorted(carry.iterdir()) if d.is_dir()} if carry.exists() else {}
        r[leg] = {"wall_s": time.time() - t, "carry_gb": size,
                  "child_maxrss_gb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
                  "cells": {k: {x: c.get(x) for x in ("decisions", "cut", "resumable", "rc",
                                                      "error", "wall_s", "segments")}
                            for k, c in rec.items()}}
    return r


def ok(r: dict) -> tuple:
    bad = []
    for leg, n in (("cut", 20_000), ("resume", 40_000)):
        cells = (r.get(leg) or {}).get("cells") or {}
        if len(cells) != 2:
            bad.append(f"{leg}: {len(cells)} cells")
        for k, c in cells.items():
            if c.get("rc") != 0 or c.get("error") or not c.get("resumable") \
                    or c.get("decisions") != n:
                bad.append(f"{leg} {k}: rc {c.get('rc')}, decisions {c.get('decisions')}, "
                           f"{str(c.get('error'))[:200]}")
            elif leg == "resume" and not (c.get("segments") or [{}])[-1].get("resumed_from"):
                bad.append(f"resume {k}: did not resume")
        gb = sum(((r.get(leg) or {}).get("carry_gb") or {}).values())
        if not 0 < gb < CAP_GB:
            bad.append(f"{leg}: carry {gb:.1f} GB (cap {CAP_GB})")
    return not bad, bad


def body(pin: str) -> str:
    from experiments.j24_launch import _JOB
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40:
        raise ValueError("full sha")
    head = _JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    head = head.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin))
    return head + (
        "from experiments.h1m_carry_probe import in_kernel\n"
        "os.makedirs('/tmp/h1mprobe', exist_ok=True)\n"
        "r = in_kernel(os.environ['JACK_OUT'], '/tmp/h1mprobe', 1000000)\n"
        "r['pin'] = _PIN\n"
        f"json.dump(r, open(os.path.join(os.environ['JACK_OUT'], {NAME!r}), 'w'))\n"
        "print('DONE', flush=True)\n")


def queue_rows(rows: str, q: Path = QUEUE) -> int:
    have = q.read_text() if q.exists() else ""
    new = [x for x in rows.splitlines() if x.strip() and x not in have.splitlines()]
    if new:
        with open(q, "a") as f:
            f.write(("" if not have or have.endswith("\n") else "\n") + "\n".join(new) + "\n")
    return len(new)


def main(argv) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["job", "submit"])
    p.add_argument("--pin", required=True)
    p.add_argument("--queue")
    a = p.parse_args(argv)
    if a.cmd == "job":
        print(body(a.pin))
        return 0
    from experiments.gpu import build_job, result_json, submit
    if OUT.exists():
        print(f"REFUSED: {OUT} is home")
        return 2
    sub = submit(build_job(body(a.pin)), prefer="kaggle-cpu", est_hours=1.0,
                 timeout_s=3 * 3600, fetch=[NAME], fetch_only=True)
    if not (sub.ok and NAME in sub.artifacts):
        print("PROBE FAILED, nothing queued:", sub.message, flush=True)
        return 1
    r = result_json(sub, NAME)
    good, bad = ok(r)
    r.update(job_id=sub.job_id, duration_s=sub.duration_s, ok=good, bad=bad)
    OUT.write_text(json.dumps(r, indent=1) + "\n")
    print("PROBE", "OK" if good else f"NOT OK, nothing queued: {bad}", flush=True)
    if good and a.queue:
        print("queued rows:", queue_rows(Path(a.queue).read_text()), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
