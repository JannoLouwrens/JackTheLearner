"""J52 / forge round 3: run the frozen reader by itself, ONCE per part, when that part is home.

r3 has two parts, each read once by `r3_read` (locked, not edited here):
  M     rung M, 17 units (`chain_r3_<n>.log`, `chains/r3_s<n>.json`, 50 cells at 1,000,000)
  side  P7's rung-S side line, 2 units (`chain_r3s_<n>.log`, `side_S/chains/r3s_s<n>.json`,
        5 cells at 300,000)
Units 5-17 and the side line are seated over days as seats free, and the usage stop can
leave no agent on the box; this waiter reads each part when it is home and does nothing
else — it never relaunches a unit, never appends to `reads.jsonl`, never commits. The
next forge slot appends its output by `scripts/forge_append_read.py`.

The reader is run UNPATCHED as a subprocess (`python -m experiments.forge.r3_read`), so
its read-once receipts land where the frozen file binds them (ORDERS J52: "any waiter
calls `r3_read.main()` unpatched or passes `reads=` explicitly"). Tests inject a fake
reader and never reach the real receipts.

A part is
  DONE    its receipt (`reads_M.jsonl` / `reads_side.jsonl`) is non-empty, or a waiter
          output for it exists — never read again;
  READY   (a) every unit 1..n is `home` on a line that STARTS with `CHAIN DONE ` (any of
          the part's chain logs; a unit some log calls failed/refused and none calls home
          is LOST and waits for ruling 197's one relaunch), (b) unit files are exactly
          1..n, holding exactly the part's cells once each, every cell rc 0, no error,
          not cut, its lives summing to the rung's decisions;
  ABSENT  not every cell of the part is in a unit file — `r3_read` prints NOT HOME for
          it, reads nothing and writes no receipt;
  WAIT    anything else (cells all present but a unit not home, lost, or not whole).
`r3_read.main()` reads BOTH parts in one call, so it is fired only when at least one
part is READY and every other part is DONE, READY or ABSENT — never while a part's
cells are all present but not whole (that read would score a dead cell 0 for good).
The reader's own files must be clean in git, else wait.

Once: the output `reads/read_<parts>.txt` is created with O_EXCL; it exists -> no read.

    python -m experiments.forge.r3_waiter [--once] [--poll 600] [--hours 168]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R3 = Path("/data/jack-logs/forge/r3")
PY_STD = "/data/venvs/jack-std/bin/python"
READER_FILES = ["experiments/forge", "experiments/pilot_b2.py"]


class Part:
    def __init__(self, key, logs_glob, files_dir, file_tag, units, decisions, named, receipt):
        self.key, self.logs_glob, self.files_dir = key, logs_glob, Path(files_dir)
        self.file_tag, self.units, self.decisions = file_tag, set(units), decisions
        self.named, self.receipt = set(named), Path(receipt)


def parts(root: Path = R3, named_m=None, named_side=None) -> list:
    if named_m is None or named_side is None:
        sys.path.insert(0, str(REPO))
        from experiments.pilot_b2 import r3_cells, r3s_cells
        named_m = {f"{a}_s{s}" for a, s in r3_cells()}
        named_side = {f"{a}_s{s}" for a, s in r3s_cells()}
    return [Part("M", ["chain_r3_*.log"], root / "chains", "r3", range(1, 18), 1_000_000,
                 named_m, root / "reads_M.jsonl"),
            Part("side", ["chain_r3s_*.log", "side_S/chain_r3s_*.log"],
                 root / "side_S" / "chains", "r3s", range(1, 3), 300_000,
                 named_side, root / "reads_side.jsonl")]


def chain_status(root: Path, p: Part) -> tuple[str, str]:
    """('HOME'|'WAIT'|'LOST', why) from lines that START with 'CHAIN DONE ' only."""
    logs = sorted(l for g in p.logs_glob for l in root.glob(g))
    home, bad = set(), {}
    for lg in logs:
        for line in lg.read_text(errors="replace").splitlines():
            if not line.startswith("CHAIN DONE "):
                continue
            try:
                units = json.loads(line[len("CHAIN DONE "):])
            except json.JSONDecodeError:
                bad[lg.name] = f"CHAIN DONE line is not JSON: {line[:120]}"
                continue
            for u, v in units.items():
                if v == "home":
                    home.add(int(u))
                else:
                    bad[int(u)] = f"{lg.name}: unit {u} {str(v)[:200]}"
    lost = {u: w for u, w in bad.items() if u not in home}
    if lost:
        return "LOST", "; ".join(str(w) for w in lost.values()) + " (ruling 197: one relaunch)"
    if home != p.units:
        return "WAIT", f"units home {sorted(home)}; missing {sorted(p.units - home)}"
    return "HOME", f"units {min(p.units)}-{max(p.units)} home by CHAIN DONE"


def cells_present(p: Part) -> set:
    seen = set()
    for f in p.files_dir.glob(f"{p.file_tag}_s*.json"):
        try:
            seen |= set(json.loads(f.read_text())["cells"])
        except (OSError, ValueError, KeyError):
            pass
    return seen


def whole(p: Part) -> tuple[bool, str]:
    files = sorted(p.files_dir.glob(f"{p.file_tag}_s*.json"))
    want = {f"{p.file_tag}_s{u}.json" for u in p.units}
    have = {f.name for f in files}
    if have != want:
        return False, f"unit files {sorted(have)} != {p.file_tag}_s1..{max(p.units)}"
    seen = set()
    for f in files:
        for name, rec in json.loads(f.read_text())["cells"].items():
            if name not in p.named:
                return False, f"{f.name}: cell {name} is not a {p.key} cell"
            if name in seen:
                return False, f"{f.name}: cell {name} twice"
            seen.add(name)
            if rec.get("cut") or rec.get("error") or int(rec.get("rc", 0) or 0) != 0:
                return False, (f"{f.name}: {name} cut/errored (rc={rec.get('rc')}, "
                               f"error={str(rec.get('error'))[:80]}) (ruling 197)")
            tot = sum(int(l["decisions"]) for l in rec.get("lives") or [])
            if tot != p.decisions:
                return False, f"{f.name}: {name} lived {tot} decisions, not {p.decisions}"
    if seen != p.named:
        return False, f"cells missing: {sorted(p.named - seen)}"
    return True, f"{len(seen)} cells whole at {p.decisions:,}"


def out_path(root: Path, keys) -> Path:
    return root / "reads" / f"read_{'+'.join(keys)}.txt"


def done(root: Path, p: Part) -> bool:
    if p.receipt.exists() and p.receipt.read_text().strip():
        return True
    return any(out_path(root, ks).exists() for ks in ([p.key], ["M", "side"]))


def state(root: Path, p: Part) -> tuple[str, str]:
    if done(root, p):
        return "DONE", "read once already"
    st, why = chain_status(root, p)
    if st == "HOME":
        ok, w = whole(p)
        return ("READY", w) if ok else ("WAIT", "not whole — " + w)
    if st == "LOST":
        why = "LOST " + why
    if p.named - cells_present(p):
        return "ABSENT", why
    return "WAIT", why


def reader_clean(repo: Path) -> tuple[bool, str]:
    r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *READER_FILES],
                       capture_output=True, text=True)
    dirt = r.stdout.strip()
    return (r.returncode == 0 and not dirt), (dirt or r.stderr.strip() or "clean")


def default_reader() -> subprocess.CompletedProcess:
    """The frozen reader, unpatched: its receipts go where r3_read binds them."""
    env = dict(os.environ, PYTHONPATH=str(REPO))
    return subprocess.run(["nice", "-n", "19", PY_STD, "-m", "experiments.forge.r3_read"],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=900)


def step(root: Path, ps: list, *, reader=default_reader,
         clean=lambda: reader_clean(REPO), head=lambda: "") -> str:
    """One poll. READ / ALL DONE / WAIT:… ; writes an output file only on READ."""
    sts = {p.key: state(root, p) for p in ps}
    desc = "; ".join(f"{k} {s}: {w}" for k, (s, w) in sts.items())
    if all(s == "DONE" for s, _ in sts.values()):
        return "ALL DONE: " + desc
    ready = [k for k, (s, _) in sts.items() if s == "READY"]
    if not ready:
        return "WAIT: " + desc
    if any(s == "WAIT" for s, _ in sts.values()):
        return "WAIT (a part is present but not home; the reader reads both): " + desc
    ok, why = clean()
    if not ok:
        return "WAIT: reader files dirty — " + why
    out = out_path(root, ready)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # the once-guard
    with os.fdopen(fd, "w") as fh:
        try:
            r = reader()
        except Exception as e:          # recorded, never retried: the once is spent
            fh.write(f"# r3_waiter: reader raised {type(e).__name__}: {e}\n")
            return f"READ {'+'.join(ready)}: reader raised {type(e).__name__} -> {out}"
        fh.write(r.stdout)
        if r.returncode != 0 or r.stderr.strip():
            fh.write(f"\n# r3_waiter: reader rc={r.returncode} head={head()} stderr:\n"
                     + r.stderr[-2000:])
    return f"READ {'+'.join(ready)}: rc={r.returncode} -> {out}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="one poll, print, exit (reads if ready)")
    ap.add_argument("--status", action="store_true", help="print each part's state; never reads")
    ap.add_argument("--poll", type=float, default=600.0)
    ap.add_argument("--hours", type=float, default=168.0)
    a = ap.parse_args(argv)
    ps = parts()
    if a.status:
        for p in ps:
            print(p.key, *state(R3, p))
        return 0
    head = lambda: subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=10", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
    end, last = time.time() + a.hours * 3600, None
    while True:
        msg = step(R3, ps, head=head)
        if msg != last:
            print(time.strftime("%FT%TZ", time.gmtime()), "R3_WAITER", msg, flush=True)
            last = msg
        if msg.startswith("ALL DONE") or a.once:
            return 0
        if time.time() > end:
            print(time.strftime("%FT%TZ", time.gmtime()), "R3_WAITER STOP: deadline", flush=True)
            return 2
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
