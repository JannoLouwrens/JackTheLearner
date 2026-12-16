"""Planted cases for the r3 read-once waiter (experiments/forge/r3_waiter.py).

Every test runs on a scratch root with a fake reader; the real receipts
/data/jack-logs/forge/r3/reads_{M,side}.jsonl are asserted untouched.
"""
import json
import os
import subprocess
from pathlib import Path

from experiments.forge import r3_waiter as w
from experiments.j24_launch import r3_pack, r3s_pack

REAL = [Path("/data/jack-logs/forge/r3/reads_M.jsonl"),
        Path("/data/jack-logs/forge/r3/reads_side.jsonl")]
M_PACK = {int(u): [f"{a}_s{s}" for a, s in cells] for u, cells in r3_pack().items()}
S_PACK = {int(u): [f"{a}_s{s}" for a, s in cells] for u, cells in r3s_pack().items()}


def _snap():
    return [(p.exists(), p.stat().st_mtime if p.exists() else None) for p in REAL]


def write_units(root, tag, pack, T, home, sub, bad=None, short=None):
    d = root / sub
    d.mkdir(parents=True, exist_ok=True)
    for u in home:
        cells = {}
        for c in pack[u]:
            rec = {"rc": 0, "lives": [{"decisions": T // 2}, {"decisions": T // 2 - (c == short)}]}
            if c == bad:
                rec.update(rc=1, error="Traceback")
            cells[c] = rec
        (d / f"{tag}_s{u}.json").write_text(json.dumps({"cells": cells, "kernel": {}}))


def write_log(path, units, status=None, done=True):
    lines = [f"LAUNCH 2026 cmd: waiter greps for CHAIN DONE {{\"1\": \"home\"}}"]  # phrase, not a line start
    lines += [f"CHAIN r3 s{u}: home" for u in units]
    if done:
        lines.append("CHAIN DONE " + json.dumps({str(u): (status or {}).get(u, "home") for u in units}))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def plant(root, *, m_home=range(1, 18), m_done=range(1, 18), side_home=(), side_done=(),
          m_status=None, bad=None, short=None, side_in_subdir=False):
    write_units(root, "r3", M_PACK, 1_000_000, m_home, "chains", bad=bad, short=short)
    write_units(root, "r3s", S_PACK, 300_000, side_home, "side_S/chains")
    for u in range(1, 18):
        if u in m_home or u in m_done or (m_status or {}).get(u):
            write_log(root / f"chain_r3_{u}.log", [u], status=m_status,
                      done=u in m_done or u in (m_status or {}))
    for u in side_home:
        p = root / ("side_S" if side_in_subdir else "") / f"chain_r3s_{u}.log"
        write_log(p, [u], done=u in side_done)
    return w.parts(root)


class Reader:
    def __init__(self, root=None, receipts=()):
        self.calls, self.root, self.receipts = 0, root, receipts

    def __call__(self):
        self.calls += 1
        for name in self.receipts:          # what the real reader does on a read
            (self.root / name).write_text('{"part": "x"}\n')
        return subprocess.CompletedProcess([], 0, stdout='rung M: {"status": "PLANTED"}\n',
                                           stderr="")


def run(root, ps, reader, clean=True):
    return w.step(root, ps, reader=reader, clean=lambda: (clean, "x"))


def test_cells_match_the_real_lists():
    from experiments.pilot_b2 import r3_cells, r3s_cells
    ps = w.parts()
    assert ps[0].named == {f"{a}_s{s}" for a, s in r3_cells()} and len(ps[0].named) == 50
    assert ps[1].named == {f"{a}_s{s}" for a, s in r3s_cells()} and len(ps[1].named) == 5
    assert set(M_PACK) == set(range(1, 18)) and set(S_PACK) == {1, 2}


def test_today_one_unit_home_waits_and_reads_nothing(tmp_path):
    snap = _snap()
    ps, r = plant(tmp_path, m_home=[1], m_done=[1]), Reader()
    msg = run(tmp_path, ps, r)
    assert msg.startswith("WAIT") and "missing" in msg and r.calls == 0
    assert not (tmp_path / "reads").exists() and _snap() == snap


def test_m_home_reads_once_and_never_twice(tmp_path):
    snap = _snap()
    ps = plant(tmp_path)
    r = Reader(tmp_path, ["reads_M.jsonl"])
    msg = run(tmp_path, ps, r)
    assert msg.startswith("READ M:"), msg
    assert (tmp_path / "reads" / "read_M.txt").read_text().startswith("rung M:")
    # side never launched: ABSENT, so M done + side absent -> wait, no second read
    assert run(tmp_path, ps, r).startswith("WAIT") and r.calls == 1
    assert _snap() == snap


def test_once_guard_holds_without_a_receipt(tmp_path):
    ps = plant(tmp_path)
    r = Reader()                                   # a refusing reader writes no receipt
    run(tmp_path, ps, r)
    assert run(tmp_path, ps, r).startswith("WAIT") and r.calls == 1


def test_side_first_then_m_each_read_once(tmp_path):
    ps = plant(tmp_path, m_home=range(1, 5), m_done=range(1, 5),
               side_home=(1, 2), side_done=(1, 2), side_in_subdir=True)
    r = Reader(tmp_path, ["reads_side.jsonl"])
    assert run(tmp_path, ps, r).startswith("READ side:")
    assert (tmp_path / "reads" / "read_side.txt").exists()
    plant(tmp_path)                                # units 5-17 come home later
    r2 = Reader(tmp_path, ["reads_M.jsonl"])
    assert run(tmp_path, ps, r2).startswith("READ M:")
    assert run(tmp_path, ps, r2).startswith("ALL DONE") and r2.calls == 1


def test_both_home_in_one_poll_read_together(tmp_path):
    ps = plant(tmp_path, side_home=(1, 2), side_done=(1, 2))
    r = Reader(tmp_path, ["reads_M.jsonl", "reads_side.jsonl"])
    assert run(tmp_path, ps, r).startswith("READ M+side:")
    assert run(tmp_path, ps, r).startswith("ALL DONE") and r.calls == 1


def test_side_waits_while_m_present_but_not_home(tmp_path):
    # all 17 M files present, unit 17's chain has not said CHAIN DONE: the reader
    # would read M too, so the side line must not fire
    ps = plant(tmp_path, m_done=range(1, 17), side_home=(1, 2), side_done=(1, 2))
    r = Reader()
    msg = run(tmp_path, ps, r)
    assert msg.startswith("WAIT (a part is present") and r.calls == 0, msg


def test_phrase_in_launch_header_is_not_a_status_line(tmp_path):
    ps = plant(tmp_path, m_done=())
    assert run(tmp_path, ps, Reader()).startswith("WAIT")


def test_lost_unit_waits_then_relaunch_home_reads(tmp_path):
    ps = plant(tmp_path, m_status={8: "failed: SEGMENT 1 FAILED"})
    r = Reader()
    msg = run(tmp_path, ps, r)
    assert msg.startswith("WAIT") and "unit 8" in msg and "LOST" in msg and r.calls == 0
    write_log(tmp_path / "chain_r3_8b.log", [8])   # ruling 197's one relaunch, home
    assert run(tmp_path, ps, r).startswith("READ M:")


def test_errored_cell_in_a_home_unit_waits(tmp_path):
    ps = plant(tmp_path, bad="R3-P6_s1465")
    r = Reader()
    msg = run(tmp_path, ps, r)
    assert msg.startswith("WAIT") and "R3-P6_s1465" in msg and "197" in msg and r.calls == 0


def test_short_cell_waits(tmp_path):
    ps = plant(tmp_path, short="R3-C5_s1470")
    msg = run(tmp_path, ps, Reader())
    assert msg.startswith("WAIT") and "R3-C5_s1470" in msg and "999999" in msg


def test_home_but_unit_file_missing_waits(tmp_path):
    ps = plant(tmp_path, m_home=[u for u in range(1, 18) if u != 12])
    msg = run(tmp_path, ps, Reader())
    assert msg.startswith("WAIT") and "r3_s1..17" in msg


def test_dirty_reader_files_wait(tmp_path):
    ps, r = plant(tmp_path), Reader()
    assert run(tmp_path, ps, r, clean=False).startswith("WAIT: reader files dirty")
    assert r.calls == 0 and not (tmp_path / "reads").exists()


def test_reader_crash_is_recorded_not_retried(tmp_path):
    ps = plant(tmp_path)

    def boom():
        raise subprocess.TimeoutExpired("r3_read", 900)
    assert run(tmp_path, ps, boom).startswith("READ M:")
    assert "TimeoutExpired" in (tmp_path / "reads" / "read_M.txt").read_text()
    r = Reader()
    run(tmp_path, ps, r)
    assert r.calls == 0


def test_reader_nonzero_rc_keeps_stderr(tmp_path):
    ps = plant(tmp_path)
    bad = lambda: subprocess.CompletedProcess([], 2, stdout="rung M: REFUSED: x\n",
                                              stderr="Refused: metric hash")
    run(tmp_path, ps, bad)
    t = (tmp_path / "reads" / "read_M.txt").read_text()
    assert "rc=2" in t and "Refused: metric hash" in t


def test_default_reader_runs_the_frozen_module_unpatched():
    import inspect
    src = inspect.getsource(w.default_reader)
    assert '"-m", "experiments.forge.r3_read"' in src and "reads" not in src.split('"""')[2]


def test_status_on_the_real_folder_reads_nothing():
    import contextlib
    import io
    snap, buf = _snap(), io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert w.main(["--status"]) == 0
    out = buf.getvalue()
    assert out.startswith("M ") and "\nside " in out
    assert _snap() == snap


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
