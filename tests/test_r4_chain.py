"""J64 forge r4: K1-R in round 4's world, cut and carried on, IS the unbroken cell.

The other arms' changes were shown to survive a cut in r3 (tests/test_r3_chain.py); K1-R's bounded replay was shown only on the dark-eye
cell (tests/test_k1b_chain.py). Same method, both stores shrunk so they overflow inside the smoke. Planted: a carry whose reservoir is
emptied must differ; one that forgot its count, and one read as the base arm, are refused. T 576, seed 951: nothing about eating.

    nice -n 19 /data/venvs/jack-std/bin/python tests/test_r4_chain.py [W50]
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import test_j24_chain as tj   # noqa: E402

ARM, FIFO, RES = "R4-K1R", 200, 150
if "W50" in sys.argv:                 # J64's W50 (prereg/r4w_forget_or_mix.md): nothing dropped, so a reservoir of the smoke's length
    ARM, RES = "R4-W50", tj.T
    sys.argv.remove("W50")


def _child(argv):
    from experiments.pilot_b2 import PILOT_R4_ARMS, PILOT_R4W_ARMS
    A = {**PILOT_R4_ARMS, **PILOT_R4W_ARMS}
    for a in A.values():
        a["param_resets"] = list(tj.K1_SHORT)
    A[ARM].update(buffer_size=FIFO, reservoir_size=RES)
    tj._child(argv)


def _run(*args):
    return subprocess.run([sys.executable, __file__, "child", *(["W50"] if ARM == "R4-W50" else []), *map(str, args)], cwd=REPO, capture_output=True, text=True)


def _seg(*args):
    p = _run(*args)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[5]).read_text())


def _carried(work, tag, *plant):
    d = work / f"carry_{tag}"
    a = _seg("carried", ARM, tj.SEED, d, 1, work / f"{tag}_0.json")
    b = _seg("carried", ARM, tj.SEED, d, 1, work / f"{tag}_1.json", *plant)
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * tj.CHUNK
    return _seg("carried", ARM, tj.SEED, d, "-", work / f"{tag}_2.json")


def test_k1r_identity_and_planted():
    with tj._scratch("r4chain_") as work:
        u = _seg("unbroken", ARM, tj.SEED, "-", "-", work / "u.json")
        c = _carried(work, "c")
        su, sc = tj._strip(u), tj._strip(c)
        assert su == sc, sorted(k for k in set(su) | set(sc) if su.get(k) != sc.get(k))
        assert u["_actor"] == c["_actor"], "actor weights differ"
        assert c["decisions"] == tj.T and c["param_resets_done"] == 3 and c["terminal_obs"] == "dying"
        assert (c["buffer_size"], c["reservoir_size"], c["reservoir_seen"]) == (FIFO, RES, tj.T)
        print("identity", ARM, len(u["lives"]), "lives", flush=True)
        assert _carried(work, "p", "fresh_reservoir")["_actor"] != u["_actor"], "planted: an emptied reservoir changed nothing"
        d = work / "carry_seen"
        _seg("carried", ARM, tj.SEED, d, 1, work / "s_0.json")
        r = _run("carried", ARM, tj.SEED, d, 1, work / "s_1.json", "drop_seen")
        assert r.returncode != 0 and "lost its reservoir count" in r.stderr, r.stderr[-800:]
        r = _run("carried", "R4-BK1", tj.SEED, d, 1, work / "s_2.json")
        assert r.returncode != 0, "a K1-R carry was read as the base arm"
        print("three planted faults caught", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(sys.argv[2:])
    else:
        test_k1r_identity_and_planted()
        print("ALL PASS", flush=True)
