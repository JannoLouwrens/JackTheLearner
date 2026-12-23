"""The memory reader of b_side_by_side sees memory a process really holds, and only counts cells."""
import os
import subprocess
import sys

from experiments import b_side_by_side as f


def test_reads_the_memory_a_child_holds():
    code = "import sys; b = bytearray(int(sys.argv[1])); b[::4096] = b'x' * len(b[::4096]); print('up', flush=True); sys.stdin.read()"
    got = []
    for size in (1, 120_000_000):
        p = subprocess.Popen([sys.executable, "-c", code, str(size)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p.stdout.readline()
        got.append(f.own_mb(p.pid))
        p.communicate(b"")
    assert 105 < got[1] - got[0] < 125, got


def test_the_watch_finds_a_cell_child_and_no_other():
    hold = "import sys; print('up', flush=True); sys.stdin.read()"
    a = subprocess.Popen([sys.executable, "-c", hold, "experiments.j24_launch", "cell", "--arm", "E2CM-Z", "--seed", "973"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    b = subprocess.Popen([sys.executable, "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    a.stdout.readline(), b.stdout.readline()
    w = f.Watch()
    w.look()
    a.communicate(b""), b.communicate(b"")
    assert set(w.peak) == {"E2CM-Z_s973"} and w.together == w.peak["E2CM-Z_s973"] > 1


if __name__ == "__main__":
    test_reads_the_memory_a_child_holds()
    test_the_watch_finds_a_cell_child_and_no_other()
    print("ok")
