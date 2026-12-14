"""J53: an E2B cell (prereg/e2b_why_blind.md, DRAFT) cut and carried on IS the unbroken cell.

  identity  E2B-N (NoiseEye: its own stream must cross the carry) and E2B-S
            (NB + the conv_s critic: the one carried `critic` key):
            `pilot_b2.run_pilot_cell` unbroken == `j24_chain.run_cell_carried`
            cut after chunk 1 and 2, each segment a NEW process — every life
            row, trace row and actor weight.
  planted   an E2B-N carry whose noise stream is re-seeded on load must NOT be
            identical (else identity proves nothing about N's stream).

Short runs (T 576 = 3 chunks of 192, smoke seed 951 — never the prereg's
seeds 3101-3103 or a timing seed): they say nothing about eating.

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_e2b_chain.py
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


def test_e2b_identity_and_planted(arms=("E2B-N", "E2B-S"), planted=True):
    with tj._scratch("e2bchain_") as work:
        for arm in arms:
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            strip_u = tj._strip(u)
            strip_c = {k: v for k, v in tj._strip(c).items()
                       if k not in ("eye_blackout", "memfloor")}
            assert strip_u == strip_c, (arm, sorted(k for k in set(strip_u) | set(strip_c)
                                                    if strip_u.get(k) != strip_c.get(k)))
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            print(f"identity {arm}: {len(u['lives'])} lives, {len(u.get('trace', []))} trace rows",
                  flush=True)
        if not planted:
            return
        if "E2B-N" not in arms:
            _seg("unbroken", "E2B-N", tj.SEED, "-", "-", work / "u_E2B-N.json")
        uN = json.loads((work / "u_E2B-N.json").read_text())
        p = _carried(work, "E2B-N", "reseed_noise")
        assert p["_actor"] != uN["_actor"], "planted: a re-seeded noise stream changed nothing"
        print("planted reseed_noise differs", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        tj._child(sys.argv[2:])
    else:
        # optional: `S` = E2B-S identity only, `N` = E2B-N identity + planted (box budget split)
        part = sys.argv[1] if len(sys.argv) > 1 else "all"
        if part == "S":
            test_e2b_identity_and_planted(("E2B-S",), planted=False)
        elif part == "N":
            test_e2b_identity_and_planted(("E2B-N",), planted=True)
        else:
            test_e2b_identity_and_planted()
        print(f"ALL PASS ({part})", flush=True)
