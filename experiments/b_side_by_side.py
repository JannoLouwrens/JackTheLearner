"""How many of brain B's lives fit side by side on one machine: a speed and a memory reading, nothing about Jack.

    python -m experiments.b_side_by_side WORKDIR OUT.json [T]

Flies 2, 3, then 4 cells of e2c's E2CM-H / E2CM-Z at once (timing seeds 973 and 974, no meals printed or kept), T decisions each
(20,000). Every second it reads each cell's own memory from the kernel (`Pss_Anon` + swap: what the cell
alone costs; the libraries' file pages are shared and can be dropped). A stage in which a cell dies is
written down with its error and ends the run: that is the reading "this many do not fit"."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

STAGES = (("E2CM-H", 973), ("E2CM-Z", 973)), \
         (("E2CM-H", 973), ("E2CM-Z", 973), ("E2CM-H", 974)), \
         (("E2CM-H", 973), ("E2CM-Z", 973), ("E2CM-H", 974), ("E2CM-Z", 974))


def own_mb(pid: int, proc="/proc") -> float:
    """The memory only this process needs, in MB (anonymous share + what it has in swap)."""
    kb = {}
    for line in Path(proc, str(pid), "smaps_rollup").read_text().splitlines():
        k, _, v = line.partition(":")
        if v.strip().endswith("kB"):
            kb[k] = int(v.split()[0])
    return (kb["Pss_Anon"] + kb["SwapPss"]) / 1024


def cell_of(argv: list) -> str | None:
    """`ARM_sSEED` when argv is one of j24_launch's cell children."""
    if "experiments.j24_launch" not in argv or "cell" not in argv:
        return None
    return f"{argv[argv.index('--arm') + 1]}_s{argv[argv.index('--seed') + 1]}"


class Watch(threading.Thread):
    """Peak memory of each child cell, and of all together, once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.together, self.stop, self.reads = {}, 0.0, threading.Event(), 0

    def look(self):
        now = {}
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                if int((p / "stat").read_text().rpartition(")")[2].split()[1]) != os.getpid():
                    continue
                name = cell_of((p / "cmdline").read_text().split("\0"))
                if name:
                    now[name] = own_mb(int(p.name))
            except (OSError, KeyError, IndexError, ValueError):
                continue                      # the process ended while we looked
        for k, v in now.items():
            self.peak[k] = max(self.peak.get(k, 0.0), v)
        self.together = max(self.together, sum(now.values()))
        self.reads += bool(now)

    def run(self):
        while not self.stop.wait(1.0):
            self.look()


def stage(cells, workdir, T: int) -> dict:
    from experiments import j24_launch as jl
    w, t0, m0 = Watch(), time.time(), time.monotonic()
    w.start()
    r = jl.run_parallel(list(cells), workdir, T, carry_root=str(Path(workdir) / "carry"))
    w.stop.set()
    w.join()
    keep = ("decisions", "wall_s", "cpu_s", "decisions_per_s", "rc", "error")
    out = {"n": len(cells), "T": T, "wall_s": round(time.time() - t0, 1), "steady_clock_s": round(time.monotonic() - m0, 1),
           "cells": {k: {**{q: c.get(q) for q in keep}, "own_peak_mb": round(w.peak.get(k, float("nan")), 1)}
                     for k, c in r.items()},
           "together_peak_mb": round(w.together, 1), "memory_reads": w.reads}
    out["whole"] = all(c["decisions"] == T and c["rc"] == 0 and not c["error"] for c in out["cells"].values())
    return out


def main(argv) -> int:
    from experiments import brain_b as b
    work, out, T = Path(argv[0]), Path(argv[1]), int(argv[2]) if len(argv) > 2 else 20_000
    res = {"versions": b.versions(), "stages": []}
    for i, cells in enumerate(STAGES):
        s = stage(cells, work / f"stage{i}", T)
        res["stages"].append(s)
        print("STAGE", json.dumps(s, default=str), flush=True)
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(res, indent=1, default=str))
        os.replace(tmp, out)
        if not s["whole"]:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
