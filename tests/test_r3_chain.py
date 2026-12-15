"""J52 forge r3, build 2: an r3 cell cut and carried on IS the unbroken cell.

  identity  R3-BK1 (K1's resets shortened to test_j24_chain.K1_SHORT so they fire
            inside the smoke, across both cuts), R3-P2 (life-boundary wipe, period
            shortened to SHORT_EVERY) and R3-C5 (warm-up shortened to WARM so it
            trains): `pilot_b2.run_pilot_cell` unbroken == `j24_chain.
            run_cell_carried` cut after chunk 1 and 2, each segment a NEW process —
            lives, trace, actor weights, reset schedule, terminal_obs.
  planted   a carry whose param_resets_done is rewritten is REFUSED (R3-BK1); a
            carry whose life_resets_at is rewritten is REFUSED (R3-P2).

Short runs (T 576, chunk 192, smoke seed 951 — never 1461-1470); they say
nothing about eating. Box budget (~7 CPU-min, measured 6m34s):

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_r3_chain.py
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

SHORT_EVERY = 120


def _child(argv):
    from experiments import pilot_b2
    pilot_b2.PILOT_R3_ARMS["R3-BK1"]["param_resets"] = list(tj.K1_SHORT)
    pilot_b2.PILOT_R3_ARMS["R3-P2"]["life_reset_every"] = SHORT_EVERY
    pilot_b2.PILOT_R3_ARMS["R3-C5"]["learning_starts"] = tj.WARM
    tj._child(argv)


def _seg(*args):
    p = subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[5]).read_text())


def _carried(work, arm):
    d = work / f"carry_{arm}"
    a = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{arm}_0.json")
    b = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{arm}_1.json")
    c = _seg("carried", arm, tj.SEED, d, "-", work / f"c_{arm}_2.json")
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * tj.CHUNK
    return c


def _refused(work, arm, d, out):
    p = subprocess.run([sys.executable, __file__, "child", "carried", arm, str(tj.SEED),
                        str(d), "-", str(work / out)], cwd=REPO, capture_output=True, text=True)
    return p.returncode != 0 and "lost its reset schedule" in p.stderr, p.stderr[-800:]


def test_r3_identity_and_planted():
    with tj._scratch("r3chain_") as work:
        for arm in ("R3-BK1", "R3-P2", "R3-C5"):
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            assert tj._strip(u) == tj._strip(c), (arm, {k for k in set(u) | set(c)
                                                       if tj._strip(u).get(k) != tj._strip(c).get(k)})
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            assert c["terminal_obs"] == "dying" and c["pilot_arm"] == arm, arm
            if arm == "R3-BK1":   # every short reset fired, the two cuts between them
                assert c["param_resets"] == tj.K1_SHORT and c["param_resets_done"] == 3, c
            elif arm == "R3-P2":  # one unfinished life: P2 cannot fire (see test_r2_chain)
                assert u["life_resets_at"] == c["life_resets_at"], arm
                assert "param_resets" not in u and u["life_reset_every"] == SHORT_EVERY
            else:
                assert (u["tau"], u["learning_starts"], u["batch_size"]) == \
                    (0.00367271, tj.WARM, 256)
            print(f"identity {arm}: {len(u['lives'])} lives, resets "
                  f"{u.get('param_resets_done', u.get('life_resets_at'))}", flush=True)
        for arm, key, bad in (("R3-BK1", "param_resets_done", lambda m: m + 1),
                              ("R3-P2", "life_resets_at", lambda m: m + [2 * tj.CHUNK])):
            d = work / f"carry_tamper_{arm}"
            _seg("carried", arm, tj.SEED, d, 2, work / f"t_{arm}_0.json")
            m = json.loads((d / "carry.json").read_text())
            assert key in m, sorted(m)
            m[key] = bad(m[key])
            (d / "carry.json").write_text(json.dumps(m) + "\n")
            ok, err = _refused(work, arm, d, f"t_{arm}_1.json")
            assert ok, err
            print(f"planted {arm}: a rewritten {key} is refused", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        test_r3_identity_and_planted()
        print("ALL PASS", flush=True)
