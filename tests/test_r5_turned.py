"""prereg/r5_turned.md: no flight on a draft, every cell flown once, each way of the rule seen, the read refuses what is not whole, and the waiter reads once.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_r5_turned.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import stage2_venue as Q            # noqa: E402
from experiments.forge import r5_turned as R         # noqa: E402

PIN = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()


def refused(f, words):
    try:
        f()
    except (R.Refused, Q.Refused) as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not refused: {words}")


def test_cells():
    flat = [c for u in R.UNITS for c in R.cells(u)]
    assert len(flat) == len(set(flat)) == 24 and all(len(R.cells(u)) == 4 for u in R.UNITS)
    assert {s for a, s in flat if a == "T"} == set(range(1481, 1501)) and {s for a, s in flat if a == "X"} == set(R.TWIN)


def test_a_draft_does_not_fly():
    real = Q.frozen
    try:
        Q.frozen = lambda t: False
        refused(lambda: R.body(1, PIN), "not FROZEN")
        refused(R.read, "not FROZEN")
        Q.frozen = lambda t: True
        for u in R.UNITS:
            b = R.body(u, PIN)
            compile(b, str(u), "exec")
            assert f"in_kernel({u}, os.environ['JACK_OUT'])" in b and "__P" not in b
        refused(lambda: R.body(7, PIN), "no unit")
    finally:
        Q.frozen = real


def test_rule():
    f = lambda m, h: {s: (m * (1 + .01 * (s % 3)), h * (1 + .01 * (s % 3))) for s in R.SEEDS}
    J = lambda t, s, x=f(.4, 26): R.judge(t, s, x)["says"]
    seat = f(3, 6)
    assert J(f(4, 3), seat) == "EATS MORE AND LIVES LONGER"
    assert J(f(4, 5), seat) == "EATS MORE" and J(f(3, 3), seat) == "LIVES LONGER"
    assert J(f(4, 7), seat) == "NOT SHOWN" and J(f(2, 3), seat) == "EATS LESS" and J(seat, seat) == "NOT SHOWN"
    assert J(f(4, 3), seat, f(3.5, 6)).startswith("NOT READ") and J(f(4, 3), seat, f(4.5, 1)).startswith("NOT READ")


def life(m, dies, n):
    return [dict(decisions=5000, floor_meals=m, apples=0, cause="energy" if dies else "capped")] * (n // 5000)


def plant(d, seat_seeds=R.SEEDS, spoil=None):
    d = Path(d)
    for u in R.UNITS:
        c = {f"{a}|{s}": dict(turned=a, seed=s, decisions=500_000, rc=0, lives=life(20 if a == "T" else 1, a == "X", 500_000)) for a, s in R.cells(u)}
        if spoil in c:
            c[spoil]["decisions"] = 499_999
        (d / f"r5_turned_{u}.json").write_text(json.dumps({"cells": c}))
    (d / "r4r_s1.json").write_text(json.dumps({"cells": {f"R4-BK1_s{s}": dict(decisions=500_000, rc=0, lives=life(10, s % 2, 500_000)) for s in seat_seeds}}))


def test_read():
    keep = (R.OUT, R.SEAT, R.seat.__defaults__, Q.frozen)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/data/tmp")) as d:
        try:
            R.OUT, Q.frozen = Path(d), lambda t: True
            R.seat.__defaults__ = (d + "/r4r_s*.json",)
            plant(d)
            r = R.read()
            assert r["says"] == "EATS MORE AND LIVES LONGER" and r["meals"] == [4.0, 2.0], r
            plant(d, spoil="T|1490")
            refused(R.read, "T|1490")
            plant(d, seat_seeds=R.SEEDS[:7])
            refused(R.read, "the seat is home on 7 of 20")
        finally:
            R.OUT, R.SEAT, R.seat.__defaults__, Q.frozen = keep


def test_waiter():
    """A stand-in python: a unit 'comes home', the reader says the seat is late once, then reads; the second waiter does not read again."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/data/tmp")) as d:
        fake = Path(d, "py")
        fake.write_text(f'''#!/bin/bash
echo "$*" >> {d}/calls
case "$*" in *submit*) u=${{4#r5-}}; echo '{{}}' > {d}/r5_turned_$u.json; echo HOME;;
 *read) [ -e {d}/late ] && echo READ || {{ touch {d}/late; echo "REFUSED: the seat is home on 7 of 20 seeds"; exit 1; }};; esac
''')
        fake.chmod(0o755)
        Path(d, "j70").write_text("READ ONCE\n")
        env = dict(os.environ, TURNED_PY=str(fake), TURNED_OUT=d, TURNED_J70=d + "/j70", JACK_SEAT_LOCK=d + "/lock", JACK_SEATS="99", TURNED_HOLD_S="0", TURNED_POLL_S="0")
        go = lambda u: subprocess.run(["bash", "scripts/turned_wait.sh", PIN, u], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
        a, b, c = go("r5a"), go("r5b"), go("r5b")
        assert a.returncode == 0 and a.stdout.strip().endswith("HOME, the other reads"), a
        assert "READ ONCE" in b.stdout and b.returncode == 0, b
        assert c.stdout.strip().endswith("HOME, read already"), c
        calls = Path(d, "calls").read_text().splitlines()
        assert [x.split()[3] for x in calls if "submit" in x][:6] == ["r5-1", "r5-3", "r5-5", "r5-2", "r5-4", "r5-6"] and sum(x.endswith("read") for x in calls) == 2, calls


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
