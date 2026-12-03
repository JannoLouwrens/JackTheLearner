"""Row W-1 kernel — the body's known-answer row on Playground `WalkerWalk` Brax PPO
(`docs/research/prereg/w1_walkerwalk.md`, DRAFT; ruling 133 reserves its freeze to a sitting).

BUILT UNLAUNCHED (Director's 12-03 01:55 answer): `main` refuses to submit while the prereg's
STATUS line is not FROZEN. Nothing here runs a seed on its own.

Published recipe, code only (no weights): `playground==0.2.0` (imports as `mujoco_playground`),
`dm_control_suite_params.brax_ppo_config(env)` UNCHANGED, through `brax.training.agents.ppo.train` +
`wrapper.wrap_for_brax_training` (the public `learning/train_jax_ppo.py` path), env loaded with
`config_overrides={"impl": "jax"}` (0.2.0's walker and humanoid default to impl="warp"). The install
line is J33's box-verified, Kaggle-run triple (`mjx_timing.PINS`, `52d4a1a7`).

What the kernel prints (each a line the offline checker reads):
    VERSIONS {...}         installed package versions
    IMPL <enum>            must read JAX, else the seed is VOID (the rule)
    CONFIG {...}           the composed trainer config as passed to ppo.train
    TRUE_STEPS_EXPECTED n  brax 0.14.2's rounding of num_timesteps (88,473,600 for WalkerWalk)
    EVAL {...}             every eval point: true step, wall s, eval/episode_reward (+ std)
    FINAL {...}            the last eval's reward and step — the quantity the band reads
The kernel compares CONFIG against REFERENCE (a snapshot of 0.2.0's own file, read from the wheel
12-03 — not re-derived from the installed package, so the check is not a tautology): any key that
differs, other than the declared lr-0 twin's learning_rate, makes the seed VOID.

Settings that differ from the published recipe: none in the config. Hardware (Kaggle T4, not A100),
the public trainer path, and 3 (+2) seeds are the draft's "Differs" table.

    python -m experiments.body.w1_walker kernel --seed 0 [--lr 0] [--env HumanoidStand]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from experiments.body.mjx_timing import PINS

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "docs/research/prereg/w1_walkerwalk.md"
OUT = Path("/data/jack-logs/body/w1")
EST_HOURS = 1.5          # ~73 T4-min a session (J33's measured rate, an upper bound) + install
ENVS = ("WalkerWalk", "HumanoidStand")

# playground 0.2.0 wheel, mujoco_playground/config/dm_control_suite_params.py `brax_ppo_config`:
# the base dict, no per-env override for either env; episode_length from walker.py / humanoid.py
# default_config (both 1000). Read 12-03 from playground-0.2.0-py3-none-any.whl.
_BASE = dict(num_timesteps=60_000_000, num_evals=10, reward_scaling=10.0, episode_length=1000,
             normalize_observations=True, action_repeat=1, unroll_length=30, num_minibatches=32,
             num_updates_per_batch=16, discounting=0.995, learning_rate=1e-3, entropy_cost=1e-2,
             num_envs=2048, batch_size=1024, num_resets_per_eval=10)
REFERENCE = {"WalkerWalk": dict(_BASE), "HumanoidStand": dict(_BASE)}


def expected_true_steps(cfg) -> int:
    """brax 0.14.2 ppo/train.py: steps an eval epoch rounded up to whole training steps."""
    per_step = cfg["batch_size"] * cfg["unroll_length"] * cfg["num_minibatches"] * cfg["action_repeat"]
    evals_after_init = max(cfg["num_evals"] - 1, 1)
    resets = max(cfg["num_resets_per_eval"], 1)
    per_epoch = math.ceil(cfg["num_timesteps"] / (evals_after_init * per_step * resets))
    return evals_after_init * per_epoch * per_step * resets


def fetch_name(env: str, seed: int, lr) -> str:
    return "w1_%s_s%d%s.json" % (env, seed, "_lr0" if lr == 0 else "")


def local_name(env: str, seed: int, lr, venue: str = "any") -> str:
    """Where the harvested record lands on this box. `--venue kaggle` (ruling 162) gets its own
    file, because the off-venue Colab s2 (launched 07:09 by the old code) writes the plain name —
    the judged Kaggle seed must never be overwritten by, or mistaken for, the beside run."""
    f = fetch_name(env, seed, lr)
    return f[:-len(".json")] + ".kaggle.json" if venue == "kaggle" else f


def check_lines(lines, env: str, lr=None) -> list:
    """Offline + in-kernel apparatus check on the printed lines. Returns VOID reasons ([] = valid).
    The rule's two VOID clauses only: IMPL other than jax; a CONFIG key differing from 0.2.0's file
    (the lr-0 twin's learning_rate is the one declared difference). A missing print is VOID too —
    an unread clause cannot pass."""
    void = []
    impl = [l[5:].strip() for l in lines if l.startswith("IMPL ")]
    if not impl:
        void.append("no IMPL line")
    elif impl[-1].split(".")[-1].lower() != "jax":
        void.append("IMPL %s is not jax" % impl[-1])
    cfgl = [l[7:] for l in lines if l.startswith("CONFIG ")]
    if not cfgl:
        void.append("no CONFIG line")
    else:
        cfg = json.loads(cfgl[-1])
        ref = dict(REFERENCE[env])
        if lr is not None:
            ref["learning_rate"] = lr
        for k in sorted(set(ref) | set(cfg)):
            if k not in cfg or k not in ref or cfg[k] != ref[k]:
                void.append("config %s: ran %r, 0.2.0 file %r" % (k, cfg.get(k, "<absent>"), ref.get(k, "<absent>")))
    return void


_JOB = r'''
import subprocess as _s, sys as _y, json, os, time
out = os.environ["JACK_OUT"]
res = {"row": "W-1", "env": __ENV__, "seed": __SEED__, "lr": __LR__, "prereg": "w1_walkerwalk.md"}
def sh(cmd, tmo):
    t0 = time.time()
    try:
        p = _s.run(cmd, capture_output=True, text=True, timeout=tmo)
        return {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "out": p.stdout[-20000:], "err": p.stderr[-6000:]}
    except _s.TimeoutExpired:
        return {"rc": "TIMEOUT", "wall_s": round(time.time() - t0, 1)}
def save(): json.dump(res, open(os.path.join(out, __FETCH__), "w"), indent=1)
res["gpu"] = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], 60); save()
res["install"] = sh([_y.executable, "-m", "pip", "install", "-q"] + __PINS__, 1800); save()
PROBE = r"""
import functools, json, time, jax
from importlib import metadata as _md
from mujoco_playground import registry, wrapper
from mujoco_playground.config import dm_control_suite_params
from brax.training.agents.ppo import train as ppo, networks as ppo_networks
ENV, SEED, LR = __ENV__, __SEED__, __LR__
print("VERSIONS " + json.dumps({k: _md.version(k) for k in ("playground", "jax", "brax", "mujoco", "mujoco-mjx")}), flush=True)
print("DEVICES", jax.devices(), flush=True)
env = registry.load(ENV, config_overrides={"impl": "jax"})
print("IMPL", env.mjx_model.impl, flush=True)
p = dm_control_suite_params.brax_ppo_config(ENV)
if LR is not None:
    p.learning_rate = LR
kw = dict(p)
net = ppo_networks.make_ppo_networks
if "network_factory" in kw:   # the Playground notebook's own unpacking
    del kw["network_factory"]
    net = functools.partial(ppo_networks.make_ppo_networks, **p.network_factory)
print("CONFIG " + json.dumps(kw, sort_keys=True), flush=True)
REF = __REF__
diff = sorted(k for k in set(REF) | set(kw) if kw.get(k, "<absent>") != REF.get(k, "<absent>"))
print("CONFIG_DIFF " + json.dumps(diff), flush=True)
c = kw; per = c["batch_size"] * c["unroll_length"] * c["num_minibatches"] * c["action_repeat"]
ev = max(c["num_evals"] - 1, 1); rs = max(c["num_resets_per_eval"], 1)
print("TRUE_STEPS_EXPECTED", ev * (-(-c["num_timesteps"] // (ev * per * rs))) * per * rs, flush=True)
last = {}
def prog(step, metrics):
    r = {"step": int(step), "wall_s": round(time.time() - t0, 1)}
    for k in ("eval/episode_reward", "eval/episode_reward_std"):
        if k in metrics:
            r[k] = float(metrics[k])
    last.update(r); print("EVAL " + json.dumps(r), flush=True)
t0 = time.time()
ppo.train(environment=env, network_factory=net, progress_fn=prog, seed=SEED,
          wrap_env_fn=wrapper.wrap_for_brax_training, **kw)
print("FINAL " + json.dumps({"step": last.get("step"), "reward": last.get("eval/episode_reward")}), flush=True)
"""
r = sh([_y.executable, "-c", PROBE], 3 * 3600)
res["probe"] = r
lines = r.get("out", "").splitlines()
fin = [l for l in lines if l.startswith("FINAL ")]
res["final"] = json.loads(fin[-1][6:]) if fin and r["rc"] == 0 else None
res["lines"] = [l for l in lines if l.split(" ", 1)[0] in ("VERSIONS", "IMPL", "CONFIG", "CONFIG_DIFF", "TRUE_STEPS_EXPECTED", "EVAL", "FINAL")]
print("RESULT " + json.dumps({"env": res["env"], "seed": res["seed"], "lr": res["lr"], "final": res["final"]}), flush=True)
print("DONE", flush=True); save()
'''


def job_body(env: str = "WalkerWalk", seed: int = 0, lr=None) -> str:
    if env not in ENVS:
        raise ValueError(env)
    return (_JOB.replace("__FETCH__", repr(fetch_name(env, seed, lr))).replace("__ENV__", repr(env))
            .replace("__SEED__", str(int(seed))).replace("__LR__", repr(lr))
            .replace("__REF__", repr(REFERENCE[env])).replace("__PINS__", repr(PINS)))


def prereg_frozen(text: str) -> bool:
    status = [l for l in text.splitlines() if l.startswith("**STATUS:")]
    return bool(status) and status[0].startswith("**STATUS: FROZEN")


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="w1_walker")
    ap.add_argument("cmd", choices=["kernel", "check"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--env", default="WalkerWalk", choices=ENVS)
    ap.add_argument("--venue", default="any", choices=("any", "kaggle"),
                    help="kaggle: never fail over to Colab (ruling 162: W-1's frozen venue is Kaggle)")
    a = ap.parse_args(argv[1:])
    fetch = fetch_name(a.env, a.seed, a.lr)
    local = local_name(a.env, a.seed, a.lr, a.venue)
    if a.cmd == "check":     # re-check a harvested file offline
        d = json.loads((OUT / local).read_text())
        void = check_lines(d.get("lines", []), a.env, a.lr)
        print(json.dumps({"file": local, "final": d.get("final"), "void": void}, indent=1))
        return 0
    if not prereg_frozen(PREREG.read_text()):
        print("REFUSED: %s is not FROZEN (ruling 133: a sitting freezes W-1). Nothing submitted." % PREREG.name)
        return 3
    from experiments.gpu import build_job, result_json, submit
    if a.venue == "kaggle":
        # gpu.submit has no T4 "kaggle only" order; its Colab branch is skipped when the job's
        # timeout exceeds JACK_ITER_DEADLINE (a Colab result cannot outlive its watcher). A
        # deadline of NOW makes that skip certain, so a Kaggle refusal stays a refusal.
        os.environ["JACK_ITER_DEADLINE"] = str(time.time())
    sub = submit(build_job(job_body(a.env, a.seed, a.lr)), prefer="kaggle", est_hours=EST_HOURS,
                 timeout_s=int(4 * 3600), fetch=[fetch], fetch_only=True)
    print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
    if not sub.ok:
        return 1
    if a.venue == "kaggle" and sub.backend != "kaggle":     # belt and braces: never seat it
        print("REFUSED: --venue kaggle came back from %s; not written." % sub.backend, flush=True)
        return 4
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / local).write_text(json.dumps(result_json(sub, fetch)))
    print("WROTE", OUT / local, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
