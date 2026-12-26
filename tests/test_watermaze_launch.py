"""The water-maze launcher: nothing is submitted here.

  freeze    a pin whose prereg is a draft builds no job; a frozen one compiles and names the seed.
  segments  a cut seed goes on from the kernel it names; a seed that errors twice is lost; a pushed kernel whose
            watcher died is held, never bought again; a full Kaggle leaves the seed queued.
  chain     never more than SEATS kernels counting the other chains; reads once, only when all five are home.
  resume    a real kernel body's run_seed, cut and mounted, ends on the unbroken curve (small, real learner).

    /data/venvs/jack-std/bin/python tests/test_watermaze_launch.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import watermaze_launch as L  # noqa: E402

PIN = "a" * 40
REAL = subprocess.run


def git_says(status):
    def run(cmd, *a, **k):
        if cmd[:1] == ["git"] and "show" in cmd:
            return NS(returncode=0, stdout=f"x\n**STATUS: {status} y**\n".encode())
        return REAL(cmd, *a, **k)
    return run


def refused(f):
    try:
        f()
    except L.Refused:
        return True
    return False


def cells(mem=0, whole=True):
    return {a: {"rc": mem if a == "mem" else 0, "whole": whole or a != "mem", "stderr": ""} for a in L.ARMS}


def test_freeze():
    L.subprocess.run = git_says("DRAFT")
    try:
        assert refused(lambda: L.job_body(5101, PIN))
        L.subprocess.run = git_says("FROZEN")
        b = L.job_body(5102, PIN, 1)
        compile(b, "job", "exec")
        assert "run_seed(5102, _O, resume='/kaggle/input')" in b and "__P" not in b and "__S" not in b
        assert "resume=None" in L.job_body(5102, PIN)
        assert refused(lambda: L.job_body(5106, PIN)) and refused(lambda: L.job_body(5101, "a" * 10))
    finally:
        L.subprocess.run = REAL


def test_segments():
    L.subprocess.run = git_says("FROZEN")
    got = []

    def sub(c, message=""):
        def f(body, **k):
            got.append(k["kernel_sources"])
            if c is None:
                return NS(artifacts={}, message=message)
            s = L.OUT / "home.json"
            s.write_text(json.dumps({"cells": c, "pin": PIN}))
            return NS(artifacts={L.SUMMARY: str(s)}, job_id=f"u/k{len(got)}", duration_s=1.0, message="")
        return f
    try:
        with tempfile.TemporaryDirectory() as d:
            L.OUT = Path(d)
            assert L.kernel(5101, PIN, 0, sub(None, "Maximum batch CPU session count of 5 reached")) == L.NO_SEAT
            assert L.state(5101) == ("next", 0)
            assert L.kernel(5101, PIN, 0, sub(cells("cut", False))) == 0 and L.state(5101) == ("next", 1)
            assert refused(lambda: L.kernel(5101, "b" * 40, 1, sub(cells())))
            assert L.kernel(5101, PIN, 1, sub(cells())) == 0 and L.state(5101)[0] == "home" and got[-1] == ["u/k2"]
            assert refused(lambda: L.kernel(5101, PIN, 0, sub(cells())))
            L.kernel(5102, PIN, 0, sub(cells(1, False)))
            assert L.state(5102) == ("next", 1)                       # its one relaunch
            L.kernel(5102, PIN, 1, sub(cells(1, False)))
            assert L.state(5102)[0] == "lost"
            assert L.kernel(5103, PIN, 0, sub(None, "poll timed out")) == 1 and L.state(5103)[0] == "held"
    finally:
        L.subprocess.run = REAL


def fly(busy, code=0, lose=None):
    """The chain against planted kernels, each home after 3 polls. -> (peak seats in use, reads, what it says)."""
    L.subprocess.run, peak, reads, live, tick = git_says("FROZEN"), [0], [], set(), [0]
    try:
        with tempfile.TemporaryDirectory() as d:
            L.OUT = Path(d)
            (L.OUT / "segments").mkdir()

            def spawn(s, n):
                live.add(s)
                peak[0], end = max(peak[0], busy(tick[0]) + len(live)), tick[0] + 3

                def poll():
                    if tick[0] < end:
                        return None
                    live.discard(s)
                    p.returncode = code if tick[0] < 10 else 0
                    if not p.returncode:
                        c = cells(1, False) if s == lose else cells()
                        L.seg_file(s, n).write_text(json.dumps({"cells": c, "pin": PIN, "job_id": "u/k"}))
                    return p.returncode
                p = NS(poll=poll, returncode=None)
                return p
            says = L.chain(PIN, sleep=lambda _: tick.__setitem__(0, tick[0] + 1), spawn=spawn,
                           others=lambda: busy(tick[0]), read=lambda o: reads.append(o) or {"says": "x"})
            return peak[0], len(reads), says
    finally:
        L.subprocess.run = REAL


def test_chain():
    p, n, _ = fly(lambda t: 5 if t < 20 else 3)
    assert p == 5 and n == 1
    assert fly(lambda t: 0, code=L.NO_SEAT)[1] == 1                   # refused seats are tried again, then home
    p, n, says = fly(lambda t: 4, lose=5103)
    assert n == 0 and says.startswith("STOP") and "errored twice" in says


def test_row_2():
    """Two arms, five fresh seeds, its own page; nothing flies before the timing kernel is home and under the stop."""
    keep = {k: getattr(L, k) for k in ("ROW", "PREREG", "SEEDS", "ARMS", "OUT", "MAX_SEGS")}
    L.subprocess.run = git_says("FROZEN")
    try:
        L.use(2)
        from experiments.watermaze_read import ROWS
        assert not set(L.SEEDS) & set(keep["SEEDS"]) and L.ARMS == ROWS[2]["arms"] and L.MAX_SEGS == 4
        b, t = L.job_body(5106, PIN), L.job_body(None, PIN)
        for x in (b, t):
            compile(x, "job", "exec")
            assert "watermaze2.md" in x and "_L.use(2)" in x and "__P" not in x and "__S" not in x and "__R" not in x
        assert "if not None:" in t and refused(lambda: L.job_body(5101, PIN))
        at = lambda h: {"mem-ep": {"est_cpu_h_200k": h}, "wiped-ep": {"est_cpu_h_200k": h / 2}}
        assert L.price(at(18)) == 100.5 and L.price(at(21)) <= L.STOP_H < L.price(at(22))
        with tempfile.TemporaryDirectory() as d:
            L.OUT = Path(d)
            home = lambda h: (L.OUT / "timing.json").write_text(json.dumps({"kernel_h": h})) and 0
            naps, codes = [], [L.NO_SEAT, 0]

            def run():
                c = codes.pop(0)
                return c or home(100.5)
            assert L.timed(PIN, naps.append, lambda: 5 if not naps else 4, 300, run) == "" and naps == [300, 1800]
            home(130)
            assert "over 120" in L.timed(PIN, naps.append, lambda: 0, 300, None)
            says = L.chain(PIN, sleep=naps.append, spawn=lambda *a: 1 / 0, others=lambda: 0, read=lambda o: 1 / 0)
            assert says.startswith("STOP, nothing flown")
            (L.OUT / "timing.json").unlink()
            assert "did not come home" in L.timed(PIN, naps.append, lambda: 0, 300, lambda: 1)

            def sub(ok, message=""):
                def f(body, **k):
                    s = L.OUT / "home.json"
                    s.write_text(json.dumps({"timing": at(18), "pin": PIN}))
                    return NS(artifacts={L.SUMMARY: str(s)} if ok else {}, job_id="u/k", message=message)
                return f
            assert L.timing(PIN, sub(False, "Maximum batch CPU session count")) == L.NO_SEAT
            assert L.timing(PIN, sub(False, "poll timed out")) == 1
            assert refused(lambda: L.timing(PIN, sub(True)))              # pushed and lost: never bought again
            (L.OUT / "timing.flying").unlink()
            assert L.timing(PIN, sub(True)) == 0
            assert json.loads((L.OUT / "timing.json").read_text())["kernel_h"] == 100.5
            assert refused(lambda: L.timing(PIN, sub(True)))
    finally:
        L.subprocess.run = REAL
        for k, v in keep.items():
            setattr(L, k, v)
    assert refused(lambda: L.job_body(None, PIN))                         # row 1 has no timing kernel


def test_resume():
    from experiments import watermaze as W
    with tempfile.TemporaryDirectory() as d:
        keep, L.ARMS = L.ARMS, ("mem",)
        W0 = W.WARMUP["mem"]
        try:
            # the child is a fresh process at the real warmup (10,000 steps): 10,400 steps is mostly walking
            one = L.run_seed(5101, d + "/whole", steps=10_400, cut=5000)
            Path(d, "mount").mkdir()
            two = L.run_seed(5101, d + "/mount", wall=1, steps=10_400, cut=5000)
            assert two["mem"]["rc"] == "cut" and not two["mem"]["whole"], two
            REAL([sys.executable, "-c", "import sys; from experiments import watermaze as W, s2_mem as sm\n"
                  "k = sm.run_mem_cell\n"
                  "def f(*a, stop_at=None, **q):\n"
                  "    if stop_at is None: raise SystemExit(0)\n"
                  "    return k(*a, stop_at=stop_at, **q)\n"
                  "sm.run_mem_cell = f\nW.cell('mem', 5101, 10_400, sys.argv[1], cut=5000)", d + "/mount"],
                 cwd=L.REPO, check=True)
            assert (Path(d) / "mount/carry_mem_s5101/carry.json").is_file()
            res = L.run_seed(5101, d + "/on", resume=d + "/mount", steps=10_400, cut=5000)
            a, b = (json.loads(Path(d, k, L.name("mem", 5101)).read_text()) for k in ("whole", "on"))
            assert one["mem"]["whole"] and res["mem"]["whole"] and a["evals"] == b["evals"]
            assert a["final_updates"] == b["final_updates"] > 50 and "cpu_before" in b
            assert W.WARMUP["mem"] == W0
        finally:
            L.ARMS = keep


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
