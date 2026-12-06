"""J43 / forge round 2: run the frozen reader ONCE, by itself, when all ten units are home.

Why: the usage stop may leave no agent on the box for days (ORDERS 12-06), and
J43's rule is "nothing read until all 10 home, then `r2_read` ONCE". This waiter
does exactly that and nothing else — it never relaunches a unit, never appends
to `reads.jsonl`, never commits (repo dirt would trip other lanes' launch
guards). The next agent appends its output by `scripts/forge_append_read.py`.

Gate (anchored on status lines, never on a phrase anywhere in a log):
  1. every `chain_r2_*.log` has a line that STARTS with `CHAIN DONE ` whose JSON
     maps each of its units to exactly "home"; the union of units is 1..10;
     a unit with any other value -> LOST (stop; one relaunch is a human act);
  2. `r2_s1.json` … `r2_s10.json` hold exactly `r2_cells()`'s 30 cells, once
     each, every cell's lives summing to the rung's 300,000 decisions;
     a cell short or extra after all chains said home -> NOT WHOLE (stop);
  3. the reader's own files are clean in git (`experiments/forge`,
     `experiments/pilot_b2.py`) — dirty -> wait, never read on dirt.
Once: the output file is created with O_EXCL; if it exists the waiter refuses
and exits, so a second launch cannot read twice.

    python -m experiments.forge.r2_waiter [--once] [--poll 300] [--hours 48]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAINS = Path("/data/jack-logs/forge/r2/chains")
OUT = Path("/data/jack-logs/forge/r2/reads/read1.txt")
UNITS = set(range(1, 11))
DECISIONS = 300_000
PY_STD = "/data/venvs/jack-std/bin/python"
READER_FILES = ["experiments/forge", "experiments/pilot_b2.py"]


def chain_status(chains: Path) -> tuple[str, str]:
    """('HOME'|'WAIT'|'LOST', reason) from the CHAIN DONE status lines only."""
    logs = sorted(chains.glob("chain_r2_*.log"))
    if not logs:
        return "WAIT", "no chain log"
    home, waiting = set(), []
    for lg in logs:
        done = [l for l in lg.read_text(errors="replace").splitlines()
                if l.startswith("CHAIN DONE ")]
        if not done:
            waiting.append(lg.name)
            continue
        try:
            units = json.loads(done[-1][len("CHAIN DONE "):])
        except json.JSONDecodeError:
            return "LOST", f"{lg.name}: CHAIN DONE line is not JSON: {done[-1][:120]}"
        for u, v in units.items():
            if v != "home":
                return "LOST", f"{lg.name}: unit {u} {str(v)[:200]}"
            home.add(int(u))
    if waiting:
        return "WAIT", "no CHAIN DONE yet in " + ", ".join(waiting)
    if home != UNITS:
        return "WAIT", f"units home {sorted(home)}; missing {sorted(UNITS - home)}"
    return "HOME", "units 1-10 home by CHAIN DONE"


def whole(chains: Path, named: set) -> tuple[bool, str]:
    files = sorted(chains.glob("r2_s*.json"))
    want = {f"r2_s{u}.json" for u in UNITS}
    have = {f.name for f in files}
    if have != want:
        return False, f"unit files {sorted(have)} != r2_s1..r2_s10"
    seen = set()
    for f in files:
        for name, rec in json.loads(f.read_text())["cells"].items():
            if name not in named:
                return False, f"{f.name}: cell {name} is not an r2 cell"
            if name in seen:
                return False, f"{f.name}: cell {name} twice"
            seen.add(name)
            tot = sum(l["decisions"] for l in rec["lives"])
            if tot != DECISIONS:
                return False, f"{f.name}: {name} lived {tot} decisions, not {DECISIONS}"
    if seen != named:
        return False, f"cells missing: {sorted(named - seen)}"
    return True, f"{len(seen)} cells whole at {DECISIONS}"


def reader_clean(repo: Path) -> tuple[bool, str]:
    r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *READER_FILES],
                       capture_output=True, text=True)
    dirt = r.stdout.strip()
    return (r.returncode == 0 and not dirt), (dirt or r.stderr.strip() or "clean")


def default_reader(chains: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["nice", "-n", "19", PY_STD, "-m", "experiments.forge.r2_read",
                           "--raw", str(chains)], cwd=REPO, capture_output=True, text=True,
                          timeout=900)


def step(chains: Path, out: Path, named: set, *, reader=default_reader,
         clean=lambda: reader_clean(REPO), head=lambda: "") -> str:
    """One poll. Returns READ / ALREADY / WAIT:… / STOP:…; writes `out` only on READ."""
    if out.exists():
        return "ALREADY: " + str(out)
    st, why = chain_status(chains)
    if st == "LOST":
        return "STOP: " + why
    if st == "WAIT":
        return "WAIT: " + why
    ok, why = whole(chains, named)
    if not ok:
        return "STOP: not whole — " + why
    ok, why = clean()
    if not ok:
        return "WAIT: reader files dirty — " + why
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # the once-guard
    with os.fdopen(fd, "w") as fh:
        try:
            r = reader(chains)
        except Exception as e:          # recorded, never retried: the once is spent
            fh.write(f"# r2_waiter: reader raised {type(e).__name__}: {e}\n")
            return f"READ: reader raised {type(e).__name__} -> {out}"
        fh.write(r.stdout)
        if r.returncode != 0 or r.stderr.strip():
            fh.write(f"\n# r2_waiter: reader rc={r.returncode} head={head()} stderr:\n"
                     + r.stderr[-2000:])
    return f"READ: rc={r.returncode} -> {out}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="one poll, print, exit")
    ap.add_argument("--poll", type=float, default=300.0)
    ap.add_argument("--hours", type=float, default=48.0)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO))
    from experiments.pilot_b2 import r2_cells
    named = {f"{x}_s{s}" for x, s in r2_cells()}
    head = lambda: subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=10", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
    end, last = time.time() + a.hours * 3600, None
    while True:
        msg = step(CHAINS, OUT, named, head=head)
        if msg != last:
            print(time.strftime("%FT%TZ", time.gmtime()), "R2_WAITER", msg, flush=True)
            last = msg
        if a.once or not msg.startswith("WAIT"):
            return 0 if msg.startswith(("READ", "ALREADY")) else (1 if a.once else 2)
        if time.time() > end:
            print(time.strftime("%FT%TZ", time.gmtime()), "R2_WAITER STOP: deadline,", msg,
                  flush=True)
            return 2
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
