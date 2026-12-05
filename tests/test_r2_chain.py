"""J43 forge r2 (iii): an r2 cell cut and carried on IS the unbroken cell.

  identity  R2-P2 (life-boundary wipe, period shortened to SHORT_EVERY; the
            smoke has no life end, see below) and R2-C5 (warm-up shortened to WARM so it
            trains): `pilot_b2.run_pilot_cell` unbroken == `j24_chain.
            run_cell_carried` cut after chunk 1 and 2, each segment a NEW
            process — lives, trace, actor weights, life_resets_at.
  planted   a carry whose life_resets_at is rewritten is REFUSED. The smoke
            is one unfinished life, so P2 cannot fire in it; the firing across
            chunks and carries is test_life_resets_p2's chunked test.

Short runs (T 576, chunk 192, smoke seed 951 — never 1451-1455); they say
nothing about eating. Box budget:

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_r2_chain.py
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
    pilot_b2.PILOT_R2_ARMS["R2-P2"]["life_reset_every"] = SHORT_EVERY
    pilot_b2.PILOT_R2_ARMS["R2-C5"]["learning_starts"] = tj.WARM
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


def test_r2_identity_and_planted():
    with tj._scratch("r2chain_") as work:
        for arm in ("R2-P2", "R2-C5"):
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            assert tj._strip(u) == tj._strip(c), (arm, {k for k in set(u) | set(c)
                                                       if tj._strip(u).get(k) != tj._strip(c).get(k)})
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            if arm == "R2-P2":   # a 576-decision smoke is ONE unfinished life: P2
                # cannot fire here; its firing across chunks/carries is
                # test_life_resets_p2.test_chunked_learn_equals_one_learn
                assert u["life_resets_at"] == c["life_resets_at"], arm
                assert "param_resets" not in u and u["life_reset_every"] == SHORT_EVERY
            else:
                assert (u["tau"], u["learning_starts"]) == (0.00367271, tj.WARM)
            print(f"identity {arm}: {len(u['lives'])} lives, resets {u.get('life_resets_at')}",
                  flush=True)
        d = work / "carry_tamper"
        _seg("carried", "R2-P2", tj.SEED, d, 2, work / "t_0.json")
        m = json.loads((d / "carry.json").read_text())
        assert "life_resets_at" in m, sorted(m)
        m["life_resets_at"] = m["life_resets_at"] + [2 * tj.CHUNK]   # a reset that never fired
        (d / "carry.json").write_text(json.dumps(m) + "\n")
        p = subprocess.run([sys.executable, __file__, "child", "carried", "R2-P2", str(tj.SEED),
                            str(d), "-", str(work / "t_1.json")], cwd=REPO,
                           capture_output=True, text=True)
        assert p.returncode != 0 and "lost its reset schedule" in p.stderr, p.stderr[-800:]
        print("planted: a rewritten life_resets_at is refused", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        test_r2_identity_and_planted()
        print("ALL PASS", flush=True)
