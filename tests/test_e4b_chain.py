"""E4 part (b) (prereg/e4_learned_eye.md, part (b) DRAFT; J61): a cut-and-carried filter cell IS
the unbroken one.

  identity  E4-D-N, E4-G-N and E4-A-N (the filter's weights AND the noise eye's stream cross the carry):
            unbroken == cut after chunk 1 and 2, each segment a NEW process, every life row,
            trace row and actor weight.
  planted   an E4-G carry loaded as plain sbx SAC (the critic's gate no longer handed to the
            actor), or an E4-A one (nothing re-masks its input layer), must NOT be identical.

Short runs (T 576, smoke seed 951): they say nothing about eating. One arm a call (box budget):
    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_e4b_chain.py D|G|A
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import test_e2b_chain as te   # noqa: E402
import test_j24_chain as tj   # noqa: E402


def test_e4b(part="D"):
    arm = f"E4-{part}-N"
    with tj._scratch("e4bchain_") as work:
        u = te._seg("unbroken", arm, tj.SEED, "-", "-", work / "u.json")
        c = te._carried(work, arm)
        assert u["decisions"] == c["decisions"] == tj.T
        su = tj._strip(u)
        sc = {k: v for k, v in tj._strip(c).items() if k not in ("eye_blackout", "memfloor")}
        assert su == sc, sorted(k for k in set(su) | set(sc) if su.get(k) != sc.get(k))
        assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
        assert u["critic"] == {"D": "ray_dec", "G": "gate", "A": "sparse"}[part] and u["eye_noise"]
        print(f"identity {arm}: {len(u['lives'])} lives, {len(u.get('trace', []))} trace rows", flush=True)
        if part in "GA":
            p = te._carried(work, arm, "plain_sac")
            assert p["_actor"] != u["_actor"], "planted: a carry on plain SAC changed nothing"
            print("planted plain_sac differs", flush=True)


if __name__ == "__main__":
    test_e4b(sys.argv[1] if len(sys.argv) > 1 else "D")
    print("ALL PASS", flush=True)
