"""J56 (a), ruling 223: ONE try at Kaggle's free TPU, on the new evidence of kaggle-cli #1197.

D58 closed "TPU unreachable" after two pushes ran on a CPU box (11-20, `tpu_probe.py`).
PUBLISHED_PRIORS §11 found the cause may be the CLI: #1197 (TPU pushes forwarded a CPU/GPU
image pin), fixed by PR #1219 on git main (not in 2.2.4/2.2.5). This probe changes exactly that:
  - the CLI is git main (`/data/venvs/kaggle-git`, PR #1219 code present: `machine_shape` read
    from metadata, `enable_tpu` inferred from it, image pins dropped); `/data/venvs/kaggle` untouched;
  - metadata names `machine_shape: TpuV5E8` (the documented default TPU), `enable_tpu` on,
    `enable_gpu` off, fresh slug, no docker image.
The kernel prints nproc, RAM, `jax.devices()` (the image's own jax, no install), then steps his
world (`e2nb`, the eye J56 (b) would time) with random actions, 2k decisions, on 1 process and on
one process per core. Budget ≤ 0.1 TPU-h (the kernel caps itself at 5 min of stepping).

TPU or not is decided by the session's `jax.devices()` AND Kaggle's own `kaggle quota` TPU line
moving (PRIORS §11: a probe must show both). No second try on any outcome (ruling 223).

    python -m experiments.brain_a.tpu_reach push      # records /data/jack-logs/tpu/reach.json
    python -m experiments.brain_a.tpu_reach harvest   # polls once; on COMPLETE fetches + reads
"""
import json
import subprocess
import sys
import time
from pathlib import Path

KAGGLE = "/data/venvs/kaggle-git/bin/kaggle"
OUT = Path("/data/jack-logs/tpu")
REC = OUT / "reach.json"
SHAPE = "TpuV5E8"
N_DEC = 2000

_BODY = r'''
import json, os, subprocess as sp, sys, time, multiprocessing as mp
OUT = "/kaggle/working"; res = {"pin": __PIN__}
def save(): json.dump(res, open(os.path.join(OUT, "tpu_reach.json"), "w"), indent=1)
def sh(c, t=900):
    try:
        p = sp.run(c, capture_output=True, text=True, timeout=t)
        return {"rc": p.returncode, "out": p.stdout[-3000:], "err": p.stderr[-3000:]}
    except Exception as e:
        return {"rc": "EXC", "err": repr(e)}
res["nproc"] = os.cpu_count()
try:
    res["mem_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
except Exception as e:
    res["mem_gb"] = repr(e)
res["jax"] = sh([sys.executable, "-c",
    "import jax; d=jax.devices(); print(jax.__version__, len(d), d[0].platform, d[0].device_kind, d)"], 600)
res["torch"] = sh([sys.executable, "-c", "import torch; print(torch.__version__)"], 300)
res["env_accel"] = {k: v for k, v in os.environ.items() if "TPU" in k or "ACCELERATOR" in k}
print("PROBE", json.dumps({k: res[k] for k in ("nproc", "mem_gb")}), res["jax"], flush=True); save()
res["clone"] = sh(["git", "clone", "-q", "--depth", "50", __URL__, "/tmp/jack"], 600)
if sh(["git", "-C", "/tmp/jack", "checkout", "-q", __PIN__])["rc"]:
    sh(["git", "-C", "/tmp/jack", "fetch", "-q", "--depth", "1", "origin", __PIN__])
    sh(["git", "-C", "/tmp/jack", "checkout", "-q", "FETCH_HEAD"])
res["cloned_head"] = sh(["git", "-C", "/tmp/jack", "rev-parse", "HEAD"])["out"].strip()
need = ["mujoco==3.17.0", "gymnasium"]
if res["torch"]["rc"] != 0:
    need += ["torch", "--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple"]
res["deps"] = sh([sys.executable, "-m", "pip", "install", "-q"] + need, 1200); save()
STEP = r"""
import sys, time, json, os
os.environ["MUJOCO_GL"] = "disabled"; sys.path.insert(0, "/tmp/jack"); os.chdir("/tmp/jack")
from experiments.pilot_b2 import PILOT_RULE, pilot_world
seed = int(sys.argv[2])
env = pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                  PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)
env.action_space.seed(seed); env.reset(seed=seed)
n, t0, d = int(sys.argv[1]), time.time(), 0
for i in range(n):
    o, _, te, tr, _ = env.step(env.action_space.sample())
    if te or tr: d += 1; env.reset()
    if time.time() - t0 > 300: n = i + 1; break
dt = time.time() - t0
print("STEP " + json.dumps({"n": n, "s": round(dt, 2), "steps_per_s": round(n / dt, 1), "deaths": d}))
"""
def run_many(k):
    t0 = time.time()
    ps = [sp.Popen([sys.executable, "-c", STEP, str(__N__), str(7302 + i)], stdout=sp.PIPE, stderr=sp.PIPE, text=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}) for i in range(k)]
    outs = [p.communicate(timeout=900) for p in ps]
    rows = []
    for o, e in outs:
        l = [x for x in o.splitlines() if x.startswith("STEP ")]
        rows.append(json.loads(l[-1][5:]) if l else {"err": e[-1500:]})
    wall = time.time() - t0
    tot = sum(r.get("n", 0) for r in rows)
    return {"procs": k, "wall_s": round(wall, 1), "per_proc": rows, "aggregate_steps_per_s": round(tot / wall, 1),
            "sum_proc_steps_per_s": round(sum(r.get("steps_per_s", 0) for r in rows), 1)}
res["step_1"] = run_many(1); print("ONE", res["step_1"], flush=True); save()
res["step_all"] = run_many(os.cpu_count() or 1); print("ALL", res["step_all"]["aggregate_steps_per_s"], flush=True); save()
print("DONE", flush=True)
'''


def _sh(cmd, t=300):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=t)
    return p.returncode, p.stdout + p.stderr


def _quota() -> str:
    return _sh([KAGGLE, "quota"])[1]


def _user() -> str:
    cfg = _sh([KAGGLE, "config", "view"])[1]
    return next(l.split(":", 1)[1].strip() for l in cfg.splitlines() if l.strip().startswith("- username"))


def push() -> dict:
    if REC.exists():
        raise SystemExit(f"refused: {REC} exists — ruling 223 grants ONE try")
    from experiments.gpu import REPO_URL as url
    head = _sh(["git", "rev-parse", "HEAD"])[1].strip()
    rc, st = _sh(["git", "status", "--porcelain", "--", "experiments/brain_a/tpu_reach.py",
                  "experiments/pilot_b2.py", "experiments/jack_env.py"])
    if st.strip():
        raise SystemExit("refused: probe or world code uncommitted")
    if _sh(["git", "branch", "-r", "--contains", head])[1].strip() == "":
        raise SystemExit("refused: HEAD not pushed")
    user, slug = _user(), f"jack-tpu5-{int(time.time())}"
    work = OUT / slug
    work.mkdir(parents=True)
    body = (_BODY.replace("__PIN__", repr(head)).replace("__URL__", repr(url)).replace("__N__", str(N_DEC)))
    (work / "kernel.py").write_text(body)
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": True,
            "machine_shape": SHAPE, "enable_internet": True, "kernel_sources": []}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    q0 = _quota()
    rc, out = _sh([KAGGLE, "kernels", "push", "-p", str(work)])
    rec = {"slug": f"{user}/{slug}", "head": head, "pushed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "cli": _sh([KAGGLE, "--version"])[1].strip(), "meta": meta, "push_rc": rc, "push_out": out[-1500:],
           "quota_before": q0}
    REC.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("slug", "head", "push_rc", "push_out")}, indent=1))
    return rec


def harvest() -> dict:
    rec = json.loads(REC.read_text())
    if rec.get("result"):
        print(json.dumps(rec["result"], indent=1)); return rec
    rc, st = _sh([KAGGLE, "kernels", "status", rec["slug"]])
    print(st.strip())
    if "COMPLETE" not in st.upper() and "ERROR" not in st.upper() and "CANCEL" not in st.upper():
        return rec
    d = OUT / (rec["slug"].split("/")[1] + "_out")
    d.mkdir(exist_ok=True)
    _sh([KAGGLE, "kernels", "output", rec["slug"], "-p", str(d)], 600)
    f = d / "tpu_reach.json"
    r = json.loads(f.read_text()) if f.exists() else {"missing": sorted(p.name for p in d.iterdir())}
    rec["status"], rec["quota_after"] = st.strip(), _quota()
    jo = (r.get("jax") or {}).get("out", "").lower()
    rec["on_tpu"] = "tpu" in jo
    rec["result"] = {"nproc": r.get("nproc"), "mem_gb": r.get("mem_gb"), "jax": (r.get("jax") or {}).get("out", "").strip(),
                     "jax_err": (r.get("jax") or {}).get("err", "")[-300:],
                     "steps_1": (r.get("step_1") or {}).get("aggregate_steps_per_s"),
                     "steps_all": (r.get("step_all") or {}).get("aggregate_steps_per_s"),
                     "procs_all": (r.get("step_all") or {}).get("procs"),
                     "steps_1_clean": (r.get("step_1") or {}).get("sum_proc_steps_per_s"),
                     "steps_all_clean": (r.get("step_all") or {}).get("sum_proc_steps_per_s"),
                     "cloned_head": r.get("cloned_head"), "on_tpu": rec["on_tpu"]}
    REC.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec["result"], indent=1)); print(rec["quota_after"])
    return rec


if __name__ == "__main__":
    {"push": push, "harvest": harvest}.get(sys.argv[1] if sys.argv[1:] else "", lambda: sys.exit(__doc__))()
