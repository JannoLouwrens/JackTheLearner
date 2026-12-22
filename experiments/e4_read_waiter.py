"""J61 step 5, unattended: run E4 part (a)'s frozen reader ONCE, the poll after all five
seeds are home and whole. Does nothing else.

The last seed lands on a Kaggle CPU seat ~12-22 15Z; the usage stop has left the box with
no agent for days before (12-17..12-21), so the read must not wait for a worker. Same
pattern as `forge/r3_waiter` (which read round 3 unattended, 12-21):

  * the reader is run UNPATCHED as a subprocess (`python -m experiments.e4_anf_read`), so
    its own once-receipt (`read/read.json`) lands where it binds it;
  * it is fired only when `e4_anf_read.load()` accepts all five seeds in-process (home, at
    the pin, whole, 200 evals, kernel score == recomputed) — the scores are NOT printed;
  * the reader's file must be clean in git AND unchanged since the waiter was armed
    (`--reader-rev`, the last commit touching it): nobody may move the rule while it waits;
  * once: `read/waiter_read.txt` is created with O_EXCL before the reader runs; it or the
    reader's receipt existing -> ALL DONE, never a second read. A reader that raises or
    exits non-zero is recorded there and is NOT retried — a worker looks.

It never relaunches a seed, never writes the prereg, never commits. A seed that is home but
not whole is printed by name (ruling 197's one relaunch is a worker's) and the wait goes on.

    python -m experiments.e4_read_waiter --reader-rev <sha> [--once] [--poll 600] [--until T]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments import e4_anf_chain as ch
from experiments import e4_anf_read as ea

REPO = Path(__file__).resolve().parents[1]
READER = "experiments/e4_anf_read.py"
READER_DEPS = [READER, "experiments/e4_anf_chain.py", "experiments/e4_anf_timing.py"]


def out_file(out: Path) -> Path:
    return out / "read" / "waiter_read.txt"


def receipt(out: Path) -> Path:
    return out / "read" / "read.json"


def reader_rev(repo: Path = REPO) -> str:
    r = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", READER],
                       capture_output=True, text=True)
    return r.stdout.strip()


def reader_ok(want_rev: str, repo: Path = REPO) -> tuple[bool, str]:
    r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *READER_DEPS],
                       capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip():
        return False, f"reader files dirty: {r.stdout.strip() or r.stderr.strip()}"
    rev = reader_rev(repo)
    if rev != want_rev:
        return False, f"reader moved since armed: {rev[:12]} != {want_rev[:12]}"
    return True, "clean"


def default_reader() -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO))
    return subprocess.run(["nice", "-n", "19", sys.executable, "-m", "experiments.e4_anf_read"],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=900)


def step(out: Path, *, reader=default_reader, ok=lambda: (True, "clean")) -> str:
    """One poll: 'ALL DONE…' / 'WAIT…' / 'READ…'. Writes a file only on READ."""
    if receipt(out).exists() or out_file(out).exists():
        return "ALL DONE: part (a) was read once already"
    home = [s for s in ch.SEEDS if (out / ch.summary_name(s)).exists()]
    if len(home) < len(ch.SEEDS):
        return f"WAIT: home {home}; not home {[s for s in ch.SEEDS if s not in home]}"
    try:
        ea.load(out)                   # refusals only; scores are never printed here
    except ea.Refused as e:
        return f"WAIT: all five present but the reader would refuse: {e}"
    good, why = ok()
    if not good:
        return "WAIT: " + why
    f = out_file(out)
    f.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)       # the once-guard
    with os.fdopen(fd, "w") as fh:
        fh.write(f"# e4_read_waiter fired {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        try:
            r = reader()
        except Exception as e:                 # recorded, never retried: the once is spent
            fh.write(f"# reader raised {type(e).__name__}: {e}\n")
            return f"READ: reader raised {type(e).__name__} -> {f}"
        fh.write(r.stdout)
        if r.returncode != 0 or r.stderr.strip():
            fh.write(f"\n# reader rc={r.returncode} stderr:\n{r.stderr[-2000:]}")
    return f"READ: rc={r.returncode} -> {f}"


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader-rev", required=True,
                    help="last commit touching e4_anf_read.py when armed (git log -1 -- it)")
    ap.add_argument("--poll", type=float, default=600)
    ap.add_argument("--until", type=float, default=time.time() + 7 * 86400)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--out", default=str(ch.OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    while True:
        msg = step(out, ok=lambda: reader_ok(a.reader_rev))
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)
        if a.once or msg.startswith(("ALL DONE", "READ")):
            return 0
        if time.time() + a.poll > a.until:
            print("GIVE UP: deadline reached, nothing read", flush=True)
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
