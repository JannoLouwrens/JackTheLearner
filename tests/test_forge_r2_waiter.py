"""Planted cases for the r2 read-once waiter (experiments/forge/r2_waiter.py)."""
import json
import subprocess
from pathlib import Path


from experiments.forge import r2_waiter as w

NAMED = {f"{a}_s{1450 + (u + 1) // 2}" for u in range(1, 11)
         for a in (("R2-BK1", "R2-P0", "R2-P2") if u % 2 else ("R2-P6", "R2-C5", "R2-BK1-lr0"))}
CHAINS = {"1-3": (1, 2, 3), "4-6": (4, 5, 6), "7-8": (7, 8), "9-10": (9, 10)}


def unit_cells(u):
    s = 1450 + (u + 1) // 2
    arms = ("R2-BK1", "R2-P0", "R2-P2") if u % 2 else ("R2-P6", "R2-C5", "R2-BK1-lr0")
    return [f"{a}_s{s}" for a in arms]


def plant(tmp: Path, *, home=range(1, 11), done=CHAINS, status=None, short=None):
    d = tmp / "chains"
    d.mkdir()
    for u in home:
        cells = {c: {"lives": [{"decisions": 100_000}, {"decisions": 200_000 - (c == short)}]}
                 for c in unit_cells(u)}
        (d / f"r2_s{u}.json").write_text(json.dumps({"cells": cells, "kernel": {}}))
    for name, units in CHAINS.items():
        lines = [f"LAUNCH 2026 cmd: wait for CHAIN DONE {{\"1\": \"home\"}} in chain_r2_{name}.log"]  # phrase, not a line start
        lines += [f"CHAIN r2 s{u}: home" for u in units]
        if name in done:
            st = {str(u): (status or {}).get(u, "home") for u in units}
            lines.append("CHAIN DONE " + json.dumps(st))
        (d / f"chain_r2_{name}.log").write_text("\n".join(lines) + "\n")
    return d


class Reader:
    def __init__(self):
        self.calls = 0

    def __call__(self, chains):
        self.calls += 1
        return subprocess.CompletedProcess([], 0, stdout='{"status": "PLANTED"}\n', stderr="")


def run(d, out, reader, clean=True):
    return w.step(d, out, NAMED, reader=reader, clean=lambda: (clean, "x"))


def test_names_match_the_real_cell_list():
    from experiments.pilot_b2 import r2_cells
    assert NAMED == {f"{a}_s{s}" for a, s in r2_cells()}


def test_all_home_reads_once_and_never_twice(tmp_path):
    d, out, r = plant(tmp_path), tmp_path / "reads" / "read1.txt", Reader()
    assert run(d, out, r).startswith("READ")
    assert out.read_text() == '{"status": "PLANTED"}\n'
    assert run(d, out, r).startswith("ALREADY")
    assert r.calls == 1


def test_pushed_not_returned_waits(tmp_path):
    # units 8/10 pushed (their chain logs carry no CHAIN DONE), files of 7/9 home
    d = plant(tmp_path, home=range(1, 10), done={k: v for k, v in CHAINS.items() if k in ("1-3", "4-6")})
    out, r = tmp_path / "read1.txt", Reader()
    msg = run(d, out, r)
    assert msg.startswith("WAIT") and "chain_r2_7-8.log" in msg
    assert r.calls == 0 and not out.exists()


def test_phrase_in_launch_header_is_not_a_status_line(tmp_path):
    d = plant(tmp_path, done={})   # every log quotes '^CHAIN DONE' in its header only
    assert run(d, tmp_path / "o", Reader()).startswith("WAIT")


def test_lost_unit_stops_without_reading(tmp_path):
    d = plant(tmp_path, status={8: "failed: kernel ERROR"})
    out, r = tmp_path / "o", Reader()
    msg = run(d, out, r)
    assert msg.startswith("STOP") and "unit 8" in msg and r.calls == 0 and not out.exists()


def test_home_but_file_missing_stops(tmp_path):
    d = plant(tmp_path, home=[u for u in range(1, 11) if u != 10])
    msg = run(d, tmp_path / "o", Reader())
    assert msg.startswith("STOP") and "r2_s1..r2_s10" in msg


def test_short_cell_stops(tmp_path):
    d = plant(tmp_path, short="R2-C5_s1455")
    msg = run(d, tmp_path / "o", Reader())
    assert msg.startswith("STOP") and "R2-C5_s1455" in msg and "299999" in msg


def test_dirty_reader_files_wait(tmp_path):
    d, out, r = plant(tmp_path), tmp_path / "o", Reader()
    assert run(d, out, r, clean=False).startswith("WAIT")
    assert r.calls == 0 and not out.exists()


def test_reader_crash_is_recorded_not_retried(tmp_path):
    d, out = plant(tmp_path), tmp_path / "o"

    def boom(_):
        raise subprocess.TimeoutExpired("r2_read", 900)
    assert run(d, out, boom).startswith("READ")
    assert "TimeoutExpired" in out.read_text()
    assert run(d, out, Reader()).startswith("ALREADY")


def test_reader_nonzero_rc_keeps_stderr(tmp_path):
    d, out = plant(tmp_path), tmp_path / "o"
    bad = lambda _: subprocess.CompletedProcess([], 1, stdout="", stderr="Refused: metric hash")
    run(d, out, bad)
    assert "rc=1" in out.read_text() and "Refused: metric hash" in out.read_text()


if __name__ == "__main__":
    import inspect
    import sys
    import tempfile
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                with tempfile.TemporaryDirectory(dir="/data/tmp") as t:
                    fn(Path(t)) if inspect.signature(fn).parameters else fn()
                print("PASS", name)
            except Exception as exc:
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
