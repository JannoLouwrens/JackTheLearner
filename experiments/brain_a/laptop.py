"""The owner's laptop (ruling 249, docs/research/LAPTOP_KIT.md): brain A's known-answer row and one timing
cell, on one local NVIDIA GPU. Nothing here is a new rule: runs, unit check, stop rule and band are
`a2_off`'s, the timing cell is `in_world`'s. No price table reads its output until a sitting has.

    python -m experiments.brain_a.laptop check           is this GPU usable by this torch? versions
    python -m experiments.brain_a.laptop a2off --out D   seeds 30-32 + the never-trains twin, then the band
    python -m experiments.brain_a.laptop timing --out D  20,000 decisions of A in his world (rates only)

`a2off` skips a run already whole in D, so a laptop that slept or was closed loses one run, not all;
a cut run is never kept as a result (ruling 163): it is run again from its start, same seed.
The laptop freezes this job whenever tradelab wants the GPU (owner, 12-22): `AwakeClock` leaves that time
out of the first-hour stop rule, and every rate is printed with the seconds frozen (not 0 -> not a timing).
"""
from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time

from experiments.brain_a import a2_off

PLAN = [(30, True)] + [(s, False) for s in a2_off.SEEDS]     # the twin first: minutes, and it tests the install


class AwakeClock:
    """Seconds this job was allowed to run. The freezer stops every process of the job at once, so a tick
    that comes `gap` s or more late was a freeze (or a sleeping laptop); a shorter one counts as running,
    which can only make our rate look slower.
    It reads the raw hardware clock: on this laptop `time.time()` leaps +5.2 s and back 5.7 s every 5.5 s (12-23),
    and each leap a tick met was booked as a 6.2 s freeze that never happened."""

    def __init__(self, gap: float = 5.0, tick: float = 1.0, now=lambda: time.clock_gettime(time.CLOCK_MONOTONIC_RAW)):
        self.awake, self.frozen, self.gap, self.tick, self.now = 0.0, 0.0, gap, tick, now
        self._last = now()
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _step(self):
        with self._lock:
            now = self.now()
            dt, self._last = now - self._last, now
            if dt >= self.gap:
                self.frozen += dt
            else:
                self.awake += max(dt, 0.0)
            return self.awake

    def _run(self):
        while True:
            time.sleep(self.tick)
            self._step()

    __call__ = _step


def apart(fn, *args):
    """fn in a process that then ends, so this one never holds torch: the laptop gives all of Jack's jobs
    1.9 GB, and seed 30's compile was killed there with a torch-laden parent beside it (12-22)."""
    with multiprocessing.get_context("spawn").Pool(1) as p:
        return p.apply(fn, args)


def check() -> dict:
    import importlib.metadata as md
    import platform

    import torch
    v = {"python": platform.python_version(), "cpus": os.cpu_count()}
    for p in ("torch", "sheeprl", "lightning", "dm_control", "mujoco", "gymnasium", "numpy"):
        try:
            v[p] = md.version(p)
        except md.PackageNotFoundError:
            v[p] = "missing"
    v["cuda"] = torch.cuda.is_available()
    if v["cuda"]:
        arch = "sm_%d%d" % torch.cuda.get_device_capability(0)
        v.update(gpu=torch.cuda.get_device_name(0), arch=arch, kernels=arch in torch.cuda.get_arch_list(),
                 vram_mib=torch.cuda.get_device_properties(0).total_memory >> 20)
        if v["kernels"]:
            x = torch.ones(64, 64, device="cuda")
            v["matmul_ok"] = float((x @ x).sum()) == 64.0 ** 3
    v["ok"] = bool(v["cuda"] and v.get("kernels") and v.get("matmul_ok"))
    return v


def a2off(out: str, run_one=None, size=functools.partial(apart, a2_off.build_and_measure)) -> dict:
    clock = AwakeClock()
    run_one = run_one or functools.partial(a2_off.run_one, clock=clock)
    os.makedirs(out, exist_ok=True)
    runs = {}
    for seed, twin in PLAN:
        f = os.path.join(out, a2_off.fetch_name(seed, twin))
        rec = json.load(open(f)) if os.path.exists(f) else None
        if rec is None or a2_off.run_lost(rec):
            sz = size(seed, twin)
            if not sz["ok"]:
                raise SystemExit("REFUSED: the built model is not size 1M:\n" + "\n".join(a2_off.size_report_lines(sz)))
            shutil.rmtree(os.path.join(out, f"logs_{a2_off.TAG}_s{seed}" + ("_twin" if twin else "")), ignore_errors=True)
            f0 = clock.frozen
            rec = run_one(seed, twin, out, "cuda", None)
            rec["frozen_s"] = round(clock.frozen - f0, 1)
            with open(f + ".tmp", "w") as h:
                json.dump(rec, h)
            os.replace(f + ".tmp", f)
        runs[(seed, twin)] = rec
        print("HOME", seed, "twin" if twin else "", a2_off.run_lost(rec) or "whole", rec.get("wall_s"), "s, of it frozen", rec.get("frozen_s"),
              flush=True)
        if a2_off.run_lost(rec):
            break                                    # say so and stop; do not spend hours after a broken run
    lost = {("twin" if t else s): a2_off.run_lost(r) for (s, t), r in runs.items() if a2_off.run_lost(r)}
    eps = {k: [(e[0], e[1]) for e in r["episodes"]] for k, r in runs.items() if not a2_off.run_lost(r)}
    v = a2_off.judge({s: e for (s, t), e in eps.items() if not t}, eps.get((30, True)), lost)
    v["wall_s"] = {str(s) + ("_twin" if t else ""): r.get("wall_s") for (s, t), r in runs.items()}
    v["frozen_s"] = {str(s) + ("_twin" if t else ""): r.get("frozen_s") for (s, t), r in runs.items()}
    return v


def _peak_mib(stop, peak):
    while not stop.wait(5):
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout.split()
            peak.append(max(int(x) for x in o if x.isdigit()))
        except Exception:                            # unknown is not zero: no reading, no number
            pass


def timing_answer(r: dict, frozen: float, peak: list) -> dict:
    """A rate only from a cell that lived its decisions, never frozen. The first try died at start and still
    said timing_valid and 1,941 decisions a second (planned decisions over ten seconds, 12-23)."""
    done = bool(r["verdict"]["done"])
    return {"rc": r["rc"], "cut": r["cut"], "wall_s": r["wall_s"], "last_step": r["last_step"],
            "decisions_per_s": r.get("reached_decisions_per_s") if done else None, "clauses": r["verdict"]["clauses"],
            "done": done, "frozen_s": round(frozen, 1), "timing_valid": done and frozen == 0,
            "gpu_mib_in_use_peak": max(peak) if peak else "not read", "T4": {"decisions_per_s": 15.21, "mib": 1071}}


def timing(out: str) -> dict:
    from experiments.brain_a import in_world as iw
    clock = AwakeClock()
    stop, peak = threading.Event(), []
    threading.Thread(target=_peak_mib, args=(stop, peak), daemon=True).start()
    r = iw.run(out, total=iw.TIMING_DECISIONS, seed=0, device="cuda", deadline_s=iw.TIMING_DEADLINE_S,
               name=iw.TIMING_NAME, preset="a2off", world="s2")
    stop.set()
    return timing_answer(r, clock.frozen, peak)


def life(out: str, seed: int, world: str, total: int = 0) -> dict:
    """One life of A as Kaggle flies it (in_world._PILOT_TAIL: a2off preset, life log, raw lives in the record),
    here. Differences: no wall deadline short of 40 h (tradelab's freezes are not his running time) and the brain
    alone saved 12 times for the owner's window. Reads nothing: meals are the prereg's reader's."""
    from experiments.brain_a import in_world as iw
    total = total or iw.PILOT_N
    name, clock = f"life_{world}_s{seed}", AwakeClock()
    rec, lives = os.path.join(out, name + ".json"), os.path.join(out, "lives_" + name)
    if os.path.exists(rec) or os.path.exists(lives):
        raise SystemExit(f"REFUSED: {name} was begun in {out}; a life is flown once, a worker looks first")
    r = iw.run(out, total=total, seed=seed, device="cuda", deadline_s=40 * 3600, name=name, preset="a2off",
               world=world, life_log=lives, watch_every=max(1000, total // 12))
    raw = [json.loads(x) for f in sorted(os.listdir(lives)) for x in open(os.path.join(lives, f)) if x.strip()]
    with open(rec) as h:
        d = json.load(h)
    d.update(lives=raw, lr0=False, seed=seed, frozen_s=round(clock.frozen, 1), venue="laptop")
    with open(rec, "w") as h:
        json.dump(d, h, default=str)
    awake = r["wall_s"] - clock.frozen
    return {"name": name, "rc": r["rc"], "cut": r["cut"], "last_step": r["last_step"], "wall_s": r["wall_s"],
            "frozen_s": d["frozen_s"], "lives_logged": len(raw),
            "decisions_per_awake_s": round(r["last_step"] / awake, 2) if r["last_step"] and awake > 0 else None}


def aside(out: str, cmd: str) -> None:
    """An earlier try's result is not this run's: chain_a2off.sh greps the file by name (12-22)."""
    f = os.path.join(out, f"RESULT_{cmd}.json")
    if os.path.exists(f):
        os.replace(f, f + ".prev")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "a2off", "timing", "life"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--world", choices=("e2h", "e2hz"))
    ap.add_argument("--total", type=int, default=0, help="life: decisions, 0 = the pilots' 300,000")
    ap.add_argument("--out", default=os.path.expanduser("~/jack-out"))
    a = ap.parse_args(argv)
    if a.cmd == "life" and (a.seed is None or a.world is None):
        ap.error("life needs --seed and --world")
    v = apart(check)
    print("CHECK", json.dumps(v), flush=True)
    if not v["ok"]:
        print("REFUSED: this torch has no working kernels for this GPU. Nothing was run.")
        return 3
    if a.cmd == "check":
        return 0
    os.environ.setdefault("MUJOCO_GL", "disable")
    # torch.compile starts a worker per core (24 here, 4 on the T4), each with its own torch: compile in line
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.makedirs(a.out, exist_ok=True)
    aside(a.out, a.cmd)
    res = (life(a.out, a.seed, a.world, a.total) if a.cmd == "life" else
           a2off(a.out) if a.cmd == "a2off" else timing(a.out))
    res["versions"] = v
    with open(os.path.join(a.out, f"RESULT_{a.cmd}.json"), "w") as h:
        json.dump(res, h, indent=1, default=str)
    print(a.cmd.upper(), json.dumps(res, default=str), flush=True)
    if a.cmd == "life":
        return 0 if res["rc"] == 0 and not res["cut"] else 1
    return 0 if a.cmd == "a2off" or res["timing_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
