"""J55 owed item 3 (rest): a K1B cell cut and carried on IS the unbroken cell.

  identity  K1B-R (100k FIFO + 200k reservoir, shrunk here to FIFO 200 +
            reservoir 150 so BOTH stores overflow inside the smoke) and K1B-F
            (FIFO shrunk to 200): `pilot_b2.run_pilot_cell` unbroken ==
            `j24_chain.run_cell_carried` cut after chunk 1 and 2, each segment
            a NEW process — every life row, trace row, actor weight, the
            reservoir's seen-count. K1's resets moved to 160 / 300 / 420 so one
            fires in each segment, reading replay that crossed a carry.
  planted   a carry whose reservoir is emptied on load must NOT be identical
            (else identity proves nothing about the reservoir); a carry whose
            seen-count is zeroed is REFUSED; a K1B-R carry loaded as K1B-F is
            REFUSED (another run's cfg).

Short runs (T 576 = 3 chunks of 192, warm-up 150, smoke seed 951 — never the
race seeds 3301-3303 or the timing seeds 3391-3393): they say nothing about
eating. Box budget:

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_k1b_chain.py
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import test_j24_chain as tj   # noqa: E402

FIFO, RES = 200, 150


def _child(argv):
    from experiments import pilot_b2
    for a in pilot_b2.PILOT_K1B_ARMS.values():
        a["param_resets"] = list(tj.K1_SHORT)
        if "buffer_size" in a:
            a["buffer_size"] = FIFO
        if "reservoir_size" in a:
            a["reservoir_size"] = RES
    tj._child(argv)


def _run(*args):
    return subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                          capture_output=True, text=True)


def _seg(*args):
    p = _run(*args)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[5]).read_text())


def _carried(work, arm, *plant):
    tag = arm + "".join("_" + p for p in plant)
    d = work / f"carry_{tag}"
    a = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{tag}_0.json")
    b = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{tag}_1.json", *plant)
    c = _seg("carried", arm, tj.SEED, d, "-", work / f"c_{tag}_2.json")
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * tj.CHUNK
    return c


def test_k1b_identity_and_planted():
    with tj._scratch("k1bchain_") as work:
        for arm in ("K1B-R", "K1B-F"):
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            assert u["buffer_size"] == c["buffer_size"] == FIFO, arm
            assert u["param_resets_done"] == c["param_resets_done"] == 3, arm
            if arm == "K1B-R":
                assert u["reservoir_size"] == c["reservoir_size"] == RES
                assert u["reservoir_seen"] == c["reservoir_seen"] == tj.T
            # the carried path alone scores the dark (MF path: eye_blackout +
            # memfloor; its identity is test_memfloor_chain's); everything else
            # must match key for key
            strip_u = tj._strip(u)
            strip_c = {k: v for k, v in tj._strip(c).items()
                       if k not in ("eye_blackout", "memfloor")}
            assert strip_u == strip_c, (arm, sorted(k for k in set(strip_u) | set(strip_c)
                                                    if strip_u.get(k) != strip_c.get(k)))
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            print(f"identity {arm}: {len(u['lives'])} lives, {len(u.get('trace', []))} trace "
                  f"rows, resets {u['param_resets_done']}", flush=True)
        uR = json.loads((work / "u_K1B-R.json").read_text())
        uF = json.loads((work / "u_K1B-F.json").read_text())
        assert uR["_actor"] != uF["_actor"], "the reservoir changed nothing in the smoke"
        # planted 1: the reservoir emptied at the second load -> a different learner
        p = _carried(work, "K1B-R", "fresh_reservoir")
        assert p["_actor"] != uR["_actor"], "planted: an emptied reservoir changed nothing"
        print("planted fresh_reservoir differs", flush=True)
        # planted 2: the seen-count zeroed -> refused
        d = work / "carry_seen"
        _seg("carried", "K1B-R", tj.SEED, d, 1, work / "s_0.json")
        r = _run("carried", "K1B-R", tj.SEED, d, 1, work / "s_1.json", "drop_seen")
        assert r.returncode != 0 and "lost its reservoir count" in r.stderr, r.stderr[-800:]
        print("planted drop_seen refused", flush=True)
        # planted 3: the same carry read as another arm -> refused (cfg differs)
        r = _run("carried", "K1B-F", tj.SEED, d, 1, work / "s_2.json")
        assert r.returncode != 0 and "another run's" in r.stderr, r.stderr[-800:]
        print("planted cross-arm load refused", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        test_k1b_identity_and_planted()
        print("ALL PASS", flush=True)
