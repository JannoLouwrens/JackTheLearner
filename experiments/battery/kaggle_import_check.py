"""J46: does the battery's world import and score inside a Kaggle CPU kernel?

The box smokes ran bsuite 0.3.6 from an overlay venv (`/data/tmp/j46/venv`);
the battery would fly on Kaggle, where nothing was checked. One kernel, no
brain, no score kept as evidence:

  1. `pip install bsuite==0.3.6` (with its deps) — rc, versions of what came in;
  2. the scorer's two ends on the whole memory_len sweep (23 ids x 10k
     episodes): random agent and the env-reading oracle -> `memory_len.score`.
     Box values: random 0.0, oracle 1.0 (sheet (d), 09:40Z);
  3. the repo's adapter (`experiments/battery/bsuite_env.py`): BsuiteGym on
     memory_len/15, A's shape (Discrete) and B's shape (ArgmaxAction, Box(2)),
     1,000 random steps each.

Writes /data/jack-logs/j46/kaggle_import.json. Run from a CLEAN worktree at a
pushed HEAD (build_job pins HEAD):

    JACK_WATCHER=cpu scripts/launch_detached.sh /data/jack-logs/j46/kaggle_import.log \
        /data/venvs/jackthelearner/bin/python -m experiments.battery.kaggle_import_check
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("/data/jack-logs/j46/kaggle_import.json")
SUMMARY = "j46_kaggle_import.json"

BODY = r'''
import json, os, subprocess, sys, time, platform
T0 = time.time()
res = {"python": platform.python_version(), "nproc": os.cpu_count()}
p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bsuite==0.3.6"],
                   capture_output=True, text=True)
res["pip_rc"] = p.returncode
res["pip_tail"] = (p.stdout + p.stderr)[-1500:]
res["install_s"] = round(time.time() - T0, 1)
def save():
    json.dump(res, open(os.path.join(os.environ["JACK_OUT"], __SUMMARY__), "w"), indent=1)
import importlib.metadata as md
res["versions"] = {}
for k in ["bsuite", "dm-env", "pandas", "numpy", "scipy", "scikit-image", "plotnine",
          "matplotlib", "gymnasium", "torch"]:
    try:
        res["versions"][k] = md.version(k)
    except Exception:
        res["versions"][k] = None
try:
    import numpy as np, bsuite
    from bsuite.logging import csv_load
    from bsuite.experiments.memory_len import analysis as ml, sweep
    ids = [f"memory_len/{i}" for i in range(len(sweep.SETTINGS))]
    def inner(e):
        while not hasattr(e, "_context"):
            e = e._environment
        return e
    sc = {}
    for arm in ["random", "oracle"]:
        t = time.time(); rng = np.random.default_rng(0)
        for bid in ids:
            env = bsuite.load_and_record_to_csv(bid, results_dir=f"/tmp/bs/{arm}", overwrite=True)
            core = inner(env)
            for _ in range(env.bsuite_num_episodes):
                ts = env.reset()
                while not ts.last():
                    a = int(core._context[core._query]) if arm == "oracle" else int(rng.integers(2))
                    ts = env.step(a)
        df, _ = csv_load.load_bsuite(f"/tmp/bs/{arm}")
        sc[arm] = {"ids": int(df.bsuite_id.nunique()), "score": round(float(ml.score(df)), 4),
                   "wall_s": round(time.time() - t, 1)}
    res["scorer"] = sc
except Exception as e:
    import traceback; res["scorer_err"] = traceback.format_exc()[-1500:]
save()
try:
    import numpy as np
    from experiments.battery.bsuite_env import BsuiteGym, ArgmaxAction
    ad = {}
    for name, mk in [("A_discrete", lambda: BsuiteGym("memory_len/15")),
                     ("B_argmax", lambda: ArgmaxAction(BsuiteGym("memory_len/15")))]:
        env = mk(); env.action_space.seed(0); env.reset(seed=0)
        n_ep = 0; rew = 0.0
        for _ in range(1000):
            o, r, term, trunc, _i = env.step(env.action_space.sample())
            rew += r
            if term or trunc:
                n_ep += 1; env.reset()
        ad[name] = {"steps": 1000, "episodes": n_ep, "reward_sum": rew,
                    "obs_shape": list(env.observation_space.shape),
                    "action_space": str(env.action_space)}
    res["adapter"] = ad
except Exception as e:
    import traceback; res["adapter_err"] = traceback.format_exc()[-1500:]
res["wall_s"] = round(time.time() - T0, 1)
save()
print("DONE", json.dumps({k: res.get(k) for k in ("pip_rc", "scorer", "adapter", "wall_s")}), flush=True)
'''.replace("__SUMMARY__", repr(SUMMARY))


def main() -> int:
    from experiments.gpu import build_job, result_json, submit
    if OUT.exists():
        print(f"refused: {OUT} already home")
        return 2
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub = submit(build_job(BODY), prefer="kaggle-cpu", est_hours=0.3,
                 timeout_s=3600, fetch=[SUMMARY], fetch_only=True)
    rec = {"job_id": sub.job_id, "ok": sub.ok, "message": sub.message,
           "duration_s": sub.duration_s}
    if sub.ok and SUMMARY in sub.artifacts:
        rec["result"] = result_json(sub, SUMMARY)
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec)[:3000], flush=True)
    return 0 if sub.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
