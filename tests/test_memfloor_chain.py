"""J34 build 1 (prereg/memory_floor.md "Builds owed" 1): the memfloor runner.

  identity   MF-bins16 run unbroken (one process) == carried in 3 segments
             (1 chunk, 1 chunk, rest; each a NEW process): brain DarkScorer
             rows, keep-heading shadow rows, lives, actor weights all equal.
  inert      the shadow + scorers touch no learner state: the same cell with
             the memfloor callback replaced by a no-op has equal actor
             weights and lives.
  planted    a carry whose memfloor.pkl is deleted is REFUSED.
  lit act    (build 2) on EVERY step, the shadow's lit act applied to the
             brain's own obs equals the action the brain took; the mutant
             (deterministic mean) is caught.

Short runs (T 960 = 5 chunks of 192, warm-up 150, smoke seed 951 — never
2101-2103), with the blackout made dense (rho 1/30, D 8/16) so windows occur;
they say nothing about memory.

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_memfloor_chain.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SEED, T, WARM, CHUNK, TRACE = 951, 960, 150, 192, 64
ARM = "MF-bins16"


def _child(argv):
    """child <carry> <max_chunks|-> <out> [noop|check|det]"""
    from experiments import pilot_b as pb
    pb.WARMUP, pb.TRACE_EVERY = WARM, TRACE
    from experiments import pilot_b2, j24_chain
    pilot_b2.PILOT_MF_ARMS[ARM]["param_resets"] = [400, 800]
    pilot_b2.PILOT_MF_ARMS[ARM]["eye_blackout"] = [1 / 30, [8, 16]]
    if argv[4:] == ["noop"]:
        from stable_baselines3.common.callbacks import BaseCallback

        class Noop(BaseCallback):
            def _on_step(self):
                return True
        j24_chain._mf_callback = lambda *a: Noop()
    if argv[4:] in (["check"], ["det"]):
        j24_chain.MF_CHECK_LIT = True
        j24_chain.MF_LIT_DETERMINISTIC = argv[4:] == ["det"]
    import sbx
    keep, orig = {}, sbx.SAC.learn

    def learn(self, *a, **k):
        keep["model"] = self
        return orig(self, *a, **k)
    sbx.SAC.learn = learn
    carry, mc, out = argv[1:4]
    rec = j24_chain.run_cell_carried(ARM, SEED, T, carry_dir=carry, chunk=CHUNK,
                                     max_chunks=None if mc == "-" else int(mc))
    import jax
    import numpy as np
    rec["_actor"] = [float(x) for x in np.concatenate(
        [np.asarray(l, dtype=np.float64).ravel()
         for l in jax.tree_util.tree_leaves(keep["model"].policy.actor_state.params)])]
    Path(out).write_text(json.dumps(rec))


def _seg(*args, ok=True):
    p = subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    if not ok:
        return p
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[2]).read_text())


def _strip(rec):
    drop = {"wall_s", "cpu_s", "decisions_per_s", "decisions_per_cpu_s", "segments"}
    r = {k: v for k, v in rec.items() if k not in drop}
    r["lives"] = [{k: v for k, v in L.items() if not k.endswith("_s")} for L in r["lives"]]
    return r


def main():
    import shutil
    work = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    u = _seg(work / "cu", "-", work / "u.json")
    n = _seg(work / "cn", "-", work / "n.json", "noop")
    d = work / "cc"
    a = _seg(d, 1, work / "a.json")
    b = _seg(d, 1, work / "b.json")
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * CHUNK
    shutil.copytree(d, work / "cm")
    c = _seg(d, "-", work / "c.json")
    mf = u["memfloor"]
    nb, nk = len(mf["brain"]["rows"]), len(mf["keep_heading"]["rows"])
    print(f"windows scored: brain {nb} (unseen {mf['brain']['unseen']}, cut "
          f"{mf['brain']['cut']}, touching {mf['brain']['touching']}), keep-heading {nk}")
    assert nb + mf["brain"]["unseen"] + mf["brain"]["touching"] > 0, "no window opened"
    ok_id = _strip(u) == _strip(c)
    print("identity (unbroken == carried 3 segments):", "PASS" if ok_id else "FAIL")
    ok_inert = u["_actor"] == n["_actor"] and _strip(u)["lives"] == _strip(n)["lives"]
    print("inert (no-op callback: same actor + lives):", "PASS" if ok_inert else "FAIL")
    k = _seg(work / "ck", "-", work / "k.json", "check")["memfloor"]["lit_check"]
    m = _seg(work / "cd", "-", work / "d.json", "det")["memfloor"]["lit_check"]
    ok_lit = k[0] == T - WARM and k[1] == k[0] and m[1] < m[0]
    print(f"lit act: shadow == brain's action {k[1]}/{k[0]}; deterministic mutant "
          f"{m[1]}/{m[0]}:", "PASS" if ok_lit else "FAIL")
    (work / "cm" / "memfloor.pkl").unlink()
    p = _seg(work / "cm", "-", work / "m.json", ok=False)
    ok_ref = p.returncode != 0 and "memfloor.pkl" in p.stderr
    print("planted (carry without memfloor.pkl refused):", "PASS" if ok_ref else "FAIL")
    shutil.rmtree(work, ignore_errors=True)
    assert ok_id and ok_inert and ok_ref and ok_lit
    print("PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(sys.argv[1:])
    else:
        main()
