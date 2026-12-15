"""E3 (prereg/e3_teacher_labels.md, DRAFT, ruling 227): an E3 cell cut and carried on IS the
unbroken cell.

  identity  E3-A (TeacherLabels on MouthEye(H); its teacher clock `t` must cross the carry —
            the teacher LEAVES at decision 300 here, between the cut at 192 and the end, so the
            labels go to zero at the same decision on both paths) and E3-X (the 10k ring, its
            count and its derangement must cross): `pilot_b2.run_pilot_cell` unbroken ==
            `j24_chain.run_cell_carried` cut after chunk 1 and 2, each segment a NEW process —
            every life row, trace row and actor weight.
  planted   E3-A whose clock restarts at the second load (labels stop at 492, not 300) and
            E3-X whose ring is zeroed at the second load must NOT be identical (else identity
            proves nothing about the clock / the ring crossing the carry).

Short runs (T 576 = 3 chunks of 192, smoke seed 951 — never the prereg's seeds 3101-3103 or a
timing seed): they say nothing about eating. `teacher_leaves_at` is set to 300 in every child
alike (test only; the arm's own value is 300k). The mouth is pre-imprinted as in
test_e2cm_chain.py (meal[:] = 1, both paths alike) so the actor's eye is not all-zero.

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_e3_chain.py [A|X]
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

LEAVES_SHORT = 300


def _seg(*args):
    p = subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[5]).read_text())


def _carried(work, arm, *plant):
    tag = arm + "".join("_" + p for p in plant)
    d = work / f"carry_{tag}"
    a = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{tag}_0.json")
    b = _seg("carried", arm, tj.SEED, d, 1, work / f"c_{tag}_1.json")
    c = _seg("carried", arm, tj.SEED, d, "-", work / f"c_{tag}_2.json", *plant)
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * tj.CHUNK
    return c


PLANT = {"E3-A": "reset_teacher_clock", "E3-X": "forget_ring"}


def test_e3_identity_and_planted(arms=("E3-A", "E3-X")):
    with tj._scratch("e3chain_") as work:
        for arm in arms:
            u = _seg("unbroken", arm, tj.SEED, "-", "-", work / f"u_{arm}.json")
            assert u.get("teacher") == arm.split("-")[1] and u.get("mouth_eye") == "H", arm
            if arm == "E3-A":
                assert u.get("teacher_leaves_at") == LEAVES_SHORT, u.get("teacher_leaves_at")
            c = _carried(work, arm)
            assert u["decisions"] == c["decisions"] == tj.T, arm
            strip_u = tj._strip(u)
            strip_c = {k: v for k, v in tj._strip(c).items()
                       if k not in ("eye_blackout", "memfloor")}
            assert strip_u == strip_c, (arm, sorted(k for k in set(strip_u) | set(strip_c)
                                                    if strip_u.get(k) != strip_c.get(k)))
            assert u["_actor"] == c["_actor"], f"{arm}: actor weights differ"
            assert u["_teacher"] == c["_teacher"], f"{arm}: teacher state differs"
            print(f"identity {arm}: {len(u['lives'])} lives, teacher {u['_teacher']}", flush=True)
            p = _carried(work, arm, PLANT[arm])
            assert p["_actor"] != u["_actor"], f"planted {PLANT[arm]} changed nothing"
            print(f"planted {PLANT[arm]} differs", flush=True)


def _child(argv):
    from experiments import mouth_eye as me
    from experiments import pilot_b2
    _init = me.MouthEye.__init__

    def _pre_imprinted(self, *a, **k):     # test only: see the module doc
        _init(self, *a, **k)
        self.meal[:] = 1
    me.MouthEye.__init__ = _pre_imprinted
    pilot_b2.PILOT_E3_ARMS["E3-A"]["teacher_leaves_at"] = LEAVES_SHORT
    # record the wrapper's own state at the end, beside the actor (tj._child writes `out`)
    from experiments import teacher_labels as tl
    seen = []
    _tinit = tl.TeacherLabels.__init__

    def _keep(self, *a, **k):
        _tinit(self, *a, **k)
        seen.append(self)
    tl.TeacherLabels.__init__ = _keep
    import sbx
    orig = sbx.SAC.learn
    holder = {}

    def learn(self, *a, **k):
        holder["m"] = self
        return orig(self, *a, **k)
    sbx.SAC.learn = learn
    tj._child(argv)
    e = holder["m"].env.envs[0]
    while not hasattr(e, "leaves_at"):
        e = e.env
    out = Path(argv[5])
    rec = json.loads(out.read_text())
    rec["_teacher"] = {"t": int(e.t), "n": int(e.n), "ring_sum": float(e.ring.sum()),
                       "perm_head": None if e.perm is None else [int(x) for x in e.perm[:5]]}
    out.write_text(json.dumps(rec))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        part = sys.argv[1] if len(sys.argv) > 1 else "all"
        test_e3_identity_and_planted({"A": ("E3-A",), "X": ("E3-X",)}.get(part, ("E3-A", "E3-X")))
        print(f"ALL PASS ({part})", flush=True)
