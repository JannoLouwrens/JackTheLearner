"""J38 item 3 (prereg/eye_race.md, DRAFT): the race arms through J24's carried chain.

  identity   C-hind run unbroken (one process) == carried in 3 segments
             (1 chunk, 1 chunk, rest; each a NEW process): lives, actor
             weights and the race counter all equal.
  inert      the counter touches no learner state: the same cell with the
             counter callback replaced by a no-op has equal actor + lives.
  counts     the counter's meals / relocations == the world's own cumulative
             counts (`env_meals`, `env_relocations`), meals > 0, and every
             living meal step relocated (the reader's line 1 holds).
  contract   `er_cell` of the record carries the reader's keys; late_rate =
             1000 x late meals / (T - T//2); a cut record is complete False.
  planted    a carry whose racecount.json is deleted is REFUSED.
  scripted   (fast, `... scripted`) the counter on scripted steps: a 2-food
             decision, a meal on the death decision, a meal on a capped (alive)
             decision, the late boundary; the
             short world run above holds ONE meal, so these paths live here.

Short runs (T 960 = 5 chunks of 192, warm-up 150, smoke seed SEED — never
3201-3220); they say nothing about eating.

    nice -n 19 /data/venvs/jack-std/bin/python tests/test_eye_race_chain.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SEED, T, WARM, CHUNK, TRACE = 3299, 960, 150, 192, 64
ARM = "C-hind"


def _child(argv):
    """child <carry> <max_chunks|-> <out> [noop]"""
    from experiments import pilot_b as pb
    pb.WARMUP, pb.TRACE_EVERY = WARM, TRACE
    from experiments import pilot_b2, j24_chain
    pilot_b2.PILOT_ER_ARMS[ARM]["param_resets"] = [400, 800]
    if argv[4:] == ["noop"]:
        from stable_baselines3.common.callbacks import BaseCallback

        class Noop(BaseCallback):
            def _on_training_start(self):
                pass

            def _on_step(self):
                return True
        j24_chain._er_callback = lambda *a: Noop()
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
    rec["_cell"] = j24_chain.er_cell(rec)
    Path(out).write_text(json.dumps(rec))


def _seg(*args, ok=True):
    p = subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    if not ok:
        return p
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[2]).read_text())


def _strip(rec):
    drop = {"wall_s", "cpu_s", "decisions_per_s", "decisions_per_cpu_s", "segments", "_cell"}
    r = {k: v for k, v in rec.items() if k not in drop}
    r["lives"] = [{k: v for k, v in L.items() if not k.endswith("_s")} for L in r["lives"]]
    return r


def scripted():
    """The counter on scripted steps (no world): a 2-food decision, a meal on the
    death decision, the late boundary (index late_from is early, +1 is late), a
    window edge; an info without `relocated` and a falling meal count refused."""
    from types import SimpleNamespace as NS
    from experiments import j24_chain as jc
    from experiments.forge import r1_run as rr
    st = jc._er_fresh(1000)                       # late_from 500
    env = NS(envs=[NS(unwrapped=NS(_meals=lambda: 3))])
    model = NS(env=env, num_timesteps=0)
    cb = jc._er_callback(model, st)
    cb._on_training_start()
    assert st["prev"] == 3
    # (decision index, cumulative meals, relocated, done, truncated)
    steps = [(10, 3, 0, False, False), (11, 5, 1, False, False), (500, 6, 1, False, False),
             (501, 7, 1, False, False), (502, 8, 0, True, False),   # 502: death
             (503, 9, 1, True, True),                                 # 503: cap, alive
             (900, 10, 1, False, False)]
    for n, m, rel, done, trunc in steps:
        model.num_timesteps = n
        cb.locals = {"infos": [{"meals": m, "relocated": rel, "TimeLimit.truncated": trunc}],
                     "dones": [done]}
        assert cb._on_step()
    want = {"meals": 7, "late_meals": 4, "meal_steps": 6, "meal_steps_alive": 5,
            "relocated": 5, "eats_on_death": 1, "windows": {"0": 7}}
    got = {k: st[k] for k in want}
    assert got == want, got
    cell = jc.er_cell({"T": 1000, "decisions": 1000, "race": st, "pilot_arm": "C-hind",
                       "seed": 1, "hindsight": "live"})
    assert cell["complete"] and cell["late_rate"] == 1000.0 * 4 / 500
    assert cell["relocations"] == cell["meal_steps_alive"] != cell["meals"]
    model.num_timesteps = 901
    cb.locals = {"infos": [{"meals": 8, "relocated": 0}], "dones": [False]}
    try:
        cb._on_step()
        raise AssertionError("a falling meal count was not refused")
    except RuntimeError:
        pass
    cb.locals = {"infos": [{"meals": 9}], "dones": [False]}
    try:
        cb._on_step()
        raise AssertionError("an info without relocated was not refused")
    except rr.Refused:
        pass
    assert not jc.er_cell({"T": 1000, "decisions": 1000, "pilot_arm": "x"})["complete"], \
        "a record without a race counter is never complete"
    print("scripted counter: PASS")


def main():
    import shutil
    scripted()
    work = Path(tempfile.mkdtemp(dir="/data/tmp" if Path("/data/tmp").is_dir() else None))
    u = _seg(work / "cu", "-", work / "u.json")
    n = _seg(work / "cn", "-", work / "n.json", "noop")
    d = work / "cc"
    a = _seg(d, 1, work / "a.json")
    b = _seg(d, 1, work / "b.json")
    assert a["cut"] and b["cut"] and b["decisions"] == 2 * CHUNK
    assert a["_cell"]["complete"] is False, "a cut record is never complete"
    shutil.copytree(d, work / "cm")
    c = _seg(d, "-", work / "c.json")
    r = u["race"]
    print(f"race counter: {json.dumps(r)}")
    ok_id = _strip(u) == _strip(c)
    print("identity (unbroken == carried 3 segments):", "PASS" if ok_id else "FAIL")
    ok_inert = u["_actor"] == n["_actor"] and _strip(u)["lives"] == _strip(n)["lives"]
    print("inert (no-op counter: same actor + lives):", "PASS" if ok_inert else "FAIL")
    ok_cnt = (r["meals"] > 0 and r["meals"] == r["env_meals"]
              and r["relocated"] == r["env_relocations"] == r["meal_steps_alive"]
              and r["meals"] == sum(r["windows"].values()) and r["late_from"] == T // 2
              and r["meal_steps_alive"] + (r["eats_on_death"] > 0) <= r["meal_steps"] <= r["meals"])
    print("counts (counter == world's own, meals > 0):", "PASS" if ok_cnt else "FAIL")
    cl = u["_cell"]
    ok_con = (cl["complete"] is True and cl["meals"] == r["meals"]
              and cl["relocations"] == r["relocated"]
              and abs(cl["late_rate"] - 1000.0 * r["late_meals"] / (T - T // 2)) < 1e-12
              and cl["hindsight"] == "live" and c["_cell"] == cl)
    print("contract (er_cell keys, late rate, carried == unbroken):", "PASS" if ok_con else "FAIL")
    (work / "cm" / "racecount.json").unlink()
    p = _seg(work / "cm", "-", work / "m.json", ok=False)
    ok_ref = p.returncode != 0 and "racecount.json" in p.stderr
    print("planted (carry without racecount.json refused):", "PASS" if ok_ref else "FAIL")
    shutil.rmtree(work, ignore_errors=True)
    assert ok_id and ok_inert and ok_cnt and ok_con and ok_ref
    print("PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(sys.argv[1:])
    elif sys.argv[1:2] == ["scripted"]:
        scripted()
    else:
        main()
