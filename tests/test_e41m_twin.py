"""e41m_twin: the two-pin check of H, on planted records and (with `smoke`) on real short lives of both checkouts.
    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_e41m_twin.py [smoke]"""
import copy
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from experiments import e41m_twin as X      # noqa: E402

OLD_WT = Path("/data/wt/jack-h1m")
GOOD = {"decisions": 60_000, "resets": 1, "nets": "aa", "net_arrays": 9, "rows": [f"r{i}" for i in range(60)],
        "lives": [{"decisions": 60_000, "floor_meals": 3}]}


def test_each_difference_alone_is_caught():
    assert X.compare(GOOD, copy.deepcopy(GOOD))["says"] == "SAME"
    for key, val in (("nets", "ab"), ("rows", GOOD["rows"][:41] + ["x"] + GOOD["rows"][42:]), ("lives", [{"decisions": 60_000, "floor_meals": 4}])):
        for a, b in ((GOOD, dict(GOOD, **{key: val})), (dict(GOOD, **{key: val}), GOOD)):
            r = X.compare(a, b)
            assert r["says"] == "DIFFERENT" and r["differs_in"] == [key], (key, r)
            assert r["rows_part_in_block_from"] == (41_000 if key == "rows" else None)


def test_a_check_that_did_not_run_is_never_same():
    for bad in ({"error": "rc 1: boom"}, dict(GOOD, decisions=40_000), dict(GOOD, resets=0), dict(GOOD, net_arrays=0),
                dict(GOOD, rows=[]), dict(GOOD, lives=[]), {}):
        assert X.compare(bad, copy.deepcopy(bad))["says"] == "NOT READ", bad      # equal to itself, still not a yes


def test_job_and_guards():
    from experiments.pilot_b2 import E41M_FRESH, H1M_SEEDS
    assert X.SPEC["seed"] not in E41M_FRESH + H1M_SEEDS
    b = X.body("a" * 40)
    compile(b, "job", "exec"), compile(X.CHILD, "child", "exec")
    assert X.OLD in b and "a" * 40 in b and "__OLD__" not in b and "__NEW__" not in b and "__PINS__" not in b
    try:
        X.body("abc")
        raise AssertionError("a short pin passed")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as t:
        read, home = Path(t) / "read.txt", Path(t) / "home.json"
        assert "not read yet" in X.may_fly(read, home)
        read.write_text('{"says": "DOES NOT REPEAT at 300k"}')
        assert "void" in X.may_fly(read, home)
        read.write_text('{\n "says": "REPEATS: he eats"}')
        assert X.may_fly(read, home) is None
        home.write_text("{}")
        assert "already home" in X.may_fly(read, home)


def smoke():
    """Real lives, 960 decisions, warm-up 300, one death by hunger at 500, nets redrawn at 640. old = new; a redraw moved by 32 decisions must be caught."""
    spec = dict(X.SPEC, seed=951, chunk=320, chunks=3, warmup=300, resets=[640], starve=[500])
    with tempfile.TemporaryDirectory(dir="/data/tmp") as t:
        r = X.run({"old": OLD_WT, "new": REPO}, t, spec, block=32)
        r |= X.run({"moved": (REPO, {"resets": [672]})}, t, spec, block=32)
    print({k: {q: (v if q != "rows" else len(v)) for q, v in x.items() if q != "lives"} for k, x in r.items()})
    same, moved = X.compare(r["old"], r["new"], 960, 32), X.compare(r["old"], r["moved"], 960, 32)
    print("old / new", same, "\nold / redraw moved", moved)
    assert same["says"] == "SAME" and moved["says"] == "DIFFERENT" and "nets" in moved["differs_in"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
    if sys.argv[1:] == ["smoke"]:
        smoke()
        print("ok smoke")
