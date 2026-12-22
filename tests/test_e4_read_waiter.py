"""J61: the E4 read waiter fires the frozen reader exactly once, only after all five seeds
are home AND whole, only with the rule unmoved — and never prints a score before that.
Planted records in a temp dir only; the real seeds are never touched."""
import subprocess
import tempfile
from pathlib import Path

from experiments import e4_anf_chain as ch
from experiments import e4_read_waiter as w
from tests.test_e4_anf_read import GOOD, _plant


class _Reader:
    def __init__(self, rc=0, out="READ OUTPUT\n"):
        self.calls, self.rc, self.out = 0, rc, out

    def __call__(self):
        self.calls += 1
        return subprocess.CompletedProcess(["x"], self.rc, stdout=self.out, stderr="")


def _dir(seeds):
    t = tempfile.TemporaryDirectory()
    _plant(Path(t.name), {s: GOOD[s] for s in seeds})
    return t


def test_four_home_waits_and_never_reads():
    with _dir(list(ch.SEEDS)[:4]) as t:
        rd = _Reader()
        msg = w.step(Path(t), reader=rd)
        assert msg.startswith("WAIT") and "3105" in msg and rd.calls == 0, msg
        assert not w.out_file(Path(t)).exists()


def test_five_whole_reads_once_then_all_done():
    with _dir(ch.SEEDS) as t:
        rd = _Reader()
        msg = w.step(Path(t), reader=rd)
        assert msg.startswith("READ: rc=0") and rd.calls == 1, msg
        assert "READ OUTPUT" in w.out_file(Path(t)).read_text()
        msg2 = w.step(Path(t), reader=rd)
        assert msg2.startswith("ALL DONE") and rd.calls == 1, msg2


def test_receipt_alone_means_done():
    with _dir(ch.SEEDS) as t:
        (Path(t) / "read").mkdir()
        w.receipt(Path(t)).write_text("{}")
        rd = _Reader()
        assert w.step(Path(t), reader=rd).startswith("ALL DONE") and rd.calls == 0


def test_not_whole_seed_waits_by_name():
    with _dir(ch.SEEDS) as t:
        _plant(Path(t), {3103: GOOD[3103]}, pin="c" * 40)       # one seed at a foreign pin
        rd = _Reader()
        msg = w.step(Path(t), reader=rd)
        assert msg.startswith("WAIT") and "3103" in msg and rd.calls == 0, msg
        assert str(GOOD[3101][0]) not in msg                    # no score leaks into the log


def test_moved_or_dirty_rule_waits():
    with _dir(ch.SEEDS) as t:
        rd = _Reader()
        msg = w.step(Path(t), reader=rd, ok=lambda: (False, "reader moved since armed"))
        assert msg.startswith("WAIT") and "moved" in msg and rd.calls == 0
        assert not w.out_file(Path(t)).exists()


def test_failed_reader_is_recorded_not_retried():
    with _dir(ch.SEEDS) as t:
        rd = _Reader(rc=2, out="REFUSED: x\n")
        assert w.step(Path(t), reader=rd).startswith("READ: rc=2")
        assert "rc=2" in w.out_file(Path(t)).read_text()
        assert w.step(Path(t), reader=rd).startswith("ALL DONE") and rd.calls == 1


def test_reader_ok_sees_a_moved_rev():
    ok, why = w.reader_ok("0" * 40)
    assert not ok and ("moved" in why or "dirty" in why), why


if __name__ == "__main__":  # no pytest in the project venv
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("PASS", k)
    print(f"{n} PASS")
