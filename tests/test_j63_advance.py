"""experiments/j63_advance.py against a planted laptop: each end is reached, nothing is read twice.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_j63_advance.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import j63_advance as A           # noqa: E402
from experiments import stage2_venue as V          # noqa: E402
from experiments import stage2_venue_repeat as P   # noqa: E402
from experiments import stage2_venue_v6 as V6      # noqa: E402
from tests.test_venue_own import planted as repeat_table   # noqa: E402
from tests.test_venue_v6 import planted as gate_table      # noqa: E402


class Laptop:
    """Answers `sh` and the launch: rc files, the two result files, a prereg that freezes on ask N."""
    def __init__(self, gate, codes, freeze_at=0):
        self.gate, self.codes, self.freeze_at = gate, {k: list(v) for k, v in codes.items()}, freeze_at
        self.launched, self.asks = [], 0

    def sh(self, args, timeout=0):
        cmd = " ".join(args)
        if args[0] == "scp":
            t = {"cells": self.gate} if "v6_gate" in cmd else repeat_table(self.launched[-1][1])
            Path(args[-1]).write_text(json.dumps(t))
            return 0, ""
        if "laprun j63-repeat" in cmd:
            w = cmd.split(" repeat 2 ")[1].split()
            self.launched.append((cmd.split()[-(3 + len(w))], *w))
            return 0, "STARTED"
        if "is-active" in cmd:
            c = self.codes["j63-v6" if "j63-v6" in cmd else "j63-repeat"]
            x = c.pop(0) if len(c) > 1 else c[0]
            return (255, "ssh: timed out") if x == "silent" else (0, x)
        if args[:2] == ["git", "log"]:
            return 0, "a" * 40
        if args[:2] == ["git", "rev-parse"]:
            return 0, "b" * 40
        if args[:2] == ["git", "show"] and "stage2_venue_own" in cmd:
            self.asks += 1
            return 0, "**STATUS: FROZEN x**" if self.asks > self.freeze_at else "**STATUS: DRAFT.** later FROZEN"
        return 0, "script"


def drive(lap, deadline=1e12):
    with tempfile.TemporaryDirectory() as d:
        held = A.sh, A.time.sleep, A.subprocess.run, V6.OUT, P.OUT, V.frozen, P.read, V6.read
        A.sh, A.time.sleep = lap.sh, lambda s: None
        A.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})()
        V6.OUT, P.OUT = Path(d) / "gate", Path(d) / "rep"
        ok = Path(d) / "ok.md"
        ok.write_text("**STATUS: FROZEN**\n")
        V6.read = lambda: held[7](V6.OUT, ok)
        P.read = lambda w: held[6](w, P.OUT, V6.OUT, ok)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    rc = A.go(deadline)
                except V.Refused as e:
                    rc = f"refused {e}"
            return rc, out.getvalue(), sorted(p.name for p in Path(d).rglob("read*.json"))
        finally:
            A.sh, A.time.sleep, A.subprocess.run, V6.OUT, P.OUT, V.frozen, P.read, V6.read = held


def test_all_the_way():
    lap = Laptop(gate_table(), {"j63-v6": ["RUNS", "silent", "RUNS", "RC 0"],
                                "j63-repeat": ["GONE", "RUNS", "RC 0"]}, freeze_at=2)
    rc, out, reads = drive(lap)
    assert rc == 0 and lap.launched == [("a" * 40, "V6")], (rc, lap.launched, out)
    assert reads == ["read.json", "read_own.json", "read_venue.json"] and "SILENT" in out


def test_the_ends():
    v0 = {("V0", k): x for k, x in dict(P=5.4, R=1.5, M=4.4, W=.5, **{"M-x": 1.2}).items()}
    dull = {("V6", "R"): 1.9, ("V6s", "R"): 1.9}
    for table, word in ((gate_table(move=dull), "no candidate"), (gate_table(move=v0), "V0 passes")):
        lap = Laptop(table, {"j63-v6": ["RC 0"], "j63-repeat": ["GONE"]})
        rc, out, reads = drive(lap)
        assert rc == 0 and word in out and not lap.launched and reads == ["read.json"], out
    for code in ("RC 1", "GONE"):
        lap = Laptop(gate_table(), {"j63-v6": [code], "j63-repeat": ["GONE"]})
        rc, out, reads = drive(lap)
        assert rc == 1 and not reads and not lap.launched, out
    short = gate_table()
    short.pop("V6|M|4501")
    rc, out, reads = drive(Laptop(short, {"j63-v6": ["RC 0"], "j63-repeat": ["GONE"]}))
    assert "not whole" in str(rc) and not reads


def test_a_draft_does_not_hold_the_repeat_for_ever():
    lap = Laptop(gate_table(move={("V6", "R"): 1.9}), {"j63-v6": ["RC 0"], "j63-repeat": ["GONE", "RC 0"]},
                 freeze_at=10 ** 9)
    drive(lap, deadline=0)
    assert lap.launched == [("b" * 40, "V6s", "venue")], lap.launched


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
