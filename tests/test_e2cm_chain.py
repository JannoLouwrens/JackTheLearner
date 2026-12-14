"""J53 ruling 216: an E2CM cell (prereg/e2c_mouth_eye.md, DRAFT) cut and carried on IS the
unbroken cell.

  identity  E2CM-H (MouthEye: its meal/base tables, recent ring and rng must cross the carry)
            and E2CM-HY (YokedMouthEye: the yoke draws from the eye's own rng):
            `pilot_b2.run_pilot_cell` unbroken == `j24_chain.run_cell_carried` cut after
            chunk 1 and 2, each segment a NEW process — every life row, trace row and
            actor weight.
  planted   an E2CM-H carry whose mouth tables are zeroed on load must NOT be identical
            (else identity proves nothing about the tables crossing the carry).

Short runs (T 576 = 3 chunks of 192, smoke seed 951 — never the prereg's seeds 3101-3103
or a timing seed): they say nothing about eating.

PRE-IMPRINT (test only, found 12-14 16:27): 576 smoke decisions eat 0 meals, so the lift table
stays all-zero, the eye's lift channel is 0 whatever is carried, and the first planted run
"changed nothing". Every child here therefore starts each fresh MouthEye with one meal on every
look (`meal[:] = 1`, both paths alike — a loaded carry never calls __init__): the lift is then
1 / (256 · P(look)), driven by the base counts the carry must hold, and a carry that forgets the
tables reads lift 0. HY's yoke rng is drawn only at a real meal, so its crossing is NOT exercised
here (0 meals); it rides the same pickle as H's tables.

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_e2cm_chain.py [H|HY]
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


def test_e2cm_identity_and_planted(arms=("E2CM-H", "E2CM-HY"), planted=True):
    with tj._scratch("e2cmchain_") as work:
        for arm in arms:
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            assert u.get("mouth_eye") == arm.split("-")[1], arm
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            strip_u = tj._strip(u)
            strip_c = {k: v for k, v in tj._strip(c).items()
                       if k not in ("eye_blackout", "memfloor")}
            assert strip_u == strip_c, (arm, sorted(k for k in set(strip_u) | set(strip_c)
                                                    if strip_u.get(k) != strip_c.get(k)))
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            meals = sum(r.get("floor_meals", 0) + r.get("apples", 0) for r in u["lives"])
            print(f"identity {arm}: {len(u['lives'])} lives, {meals} meals, "
                  f"{len(u.get('trace', []))} trace rows", flush=True)
        if not planted:
            return
        if "E2CM-H" not in arms:
            _seg("unbroken", "E2CM-H", tj.SEED, "-", "-", work / "u_E2CM-H.json")
        uH = json.loads((work / "u_E2CM-H.json").read_text())
        p = _carried(work, "E2CM-H", "forget_mouth")
        assert p["_actor"] != uH["_actor"], "planted: zeroed mouth tables changed nothing"
        print("planted forget_mouth differs", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        from experiments import mouth_eye as me
        _init = me.MouthEye.__init__

        def _pre_imprinted(self, *a, **k):     # test only: see PRE-IMPRINT above
            _init(self, *a, **k)
            self.meal[:] = 1
        me.MouthEye.__init__ = _pre_imprinted
        tj._child(sys.argv[2:])
    else:
        part = sys.argv[1] if len(sys.argv) > 1 else "all"
        if part == "H":
            test_e2cm_identity_and_planted(("E2CM-H",), planted=True)
        elif part == "HY":
            test_e2cm_identity_and_planted(("E2CM-HY",), planted=False)
        else:
            test_e2cm_identity_and_planted()
        print(f"ALL PASS ({part})", flush=True)
