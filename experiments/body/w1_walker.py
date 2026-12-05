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

J41 pilot (ruling 165, `docs/research/prereg/t201_pilot.md`): `--steps-mult 2` doubles the run for
PILOT seeds only (10, 11, 12) — num_timesteps 60M -> 120M nominal and num_evals 10 -> 19, so every
eval epoch stays 9,830,400 true steps, 88,473,600 is still an eval point and the run ends at
176,947,200. Those two keys are the pilot's DECLARED differences (check_lines reads them against
`reference(env, mult)`); everything else is 0.2.0's file. HumanoidWalk enters for the pilot (0.2.0
has no per-env override for it; episode_length 1000 from humanoid.default_config, read from the
wheel 12-04). Pilot seeds are governed by `t201_pilot.md`, which must be FROZEN; seeds 0-4 never
take a multiplier, and HumanoidWalk never runs on them until `t201_mjx.md` freezes. With
`--steps-mult 1` on seeds 0-4 the job body is byte-for-byte the W-1 body (planted test).

T2.01's row (J41's read branch "some E has z >= 7.5", `docs/research/prereg/t201_mjx.md`):
`--t201-epochs K` runs HumanoidWalk on the row seeds (0, 1, 2; `--lr 0` twin) for 88,473,600 +
K * 9,830,400 true steps, so the row ENDS at the pilot's chosen E (FINAL = the reading at E).
K = 0 is 0.2.0's own step count; K > 0 sets num_evals 10 + K and num_timesteps 60M * (9 + K) // 9
(eval epoch stays 9,830,400; K = 9 equals the pilot's x2 reference). The random baseline the rule
needs runs after training, as on the pilot. REFUSED while t201_mjx.md is not FROZEN. Built
12-05 ahead of the read so the read's slot launches on one stamp; nothing runs on it today.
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
ENVS = ("WalkerWalk", "HumanoidStand", "HumanoidWalk")
PILOT_PREREG = REPO / "docs/research/prereg/t201_pilot.md"
PILOT_SEEDS = (10, 11, 12)     # J41: seeds T2.01's row never judges (its row seeds are 0, 1, 2)
MULTS = (1, 2)
T201_PREREG = REPO / "docs/research/prereg/t201_mjx.md"
ROW_SEEDS = (0, 1, 2)          # T2.01's judged seeds (registry; t201_mjx.md "Seeds: 3 (0, 1, 2)")
ROW_EPOCHS = tuple(range(10))  # E = 88.47M + K * 9.83M, K <= 9 = the pilot's last eval (176.9M)
PILOT_EST_HOURS = {1: 1.5, 2: 3.0}   # HumanoidStand s0 x1: probe 3,901 s + install 84 s (12-03)

# playground 0.2.0 wheel, mujoco_playground/config/dm_control_suite_params.py `brax_ppo_config`:
# the base dict, no per-env override for either env; episode_length from walker.py / humanoid.py
# default_config (both 1000). Read 12-03 from playground-0.2.0-py3-none-any.whl.
_BASE = dict(num_timesteps=60_000_000, num_evals=10, reward_scaling=10.0, episode_length=1000,
             normalize_observations=True, action_repeat=1, unroll_length=30, num_minibatches=32,
             num_updates_per_batch=16, discounting=0.995, learning_rate=1e-3, entropy_cost=1e-2,
             num_envs=2048, batch_size=1024, num_resets_per_eval=10)
REFERENCE = {"WalkerWalk": dict(_BASE), "HumanoidStand": dict(_BASE), "HumanoidWalk": dict(_BASE)}


def reference(env: str, mult: int = 1, epochs=None) -> dict:
    """0.2.0's config, with the pilot's two declared differences when mult > 1: the nominal steps
    scale by mult and the eval count keeps the same 9 eval epochs per 60M nominal (9*mult + 1)."""
    if mult not in MULTS:
        raise ValueError("steps-mult %r not in %r" % (mult, MULTS))
    ref = dict(REFERENCE[env])
    if mult != 1:
        ref["num_timesteps"] = _BASE["num_timesteps"] * mult
        ref["num_evals"] = (_BASE["num_evals"] - 1) * mult + 1
    if epochs:       # T2.01 row: K eval epochs past 88.47M (K = 0 is the file's own config)
        if mult != 1 or epochs not in ROW_EPOCHS:
            raise ValueError("t201 epochs %r (mult %r)" % (epochs, mult))
        ref["num_timesteps"] = _BASE["num_timesteps"] * (_BASE["num_evals"] - 1 + epochs) // (_BASE["num_evals"] - 1)
        ref["num_evals"] = _BASE["num_evals"] + epochs
    return ref


def refusal(env: str, seed: int, mult: int, epochs=None):
    """Why this (env, seed, mult) may not be submitted, or None. Pure, so it is tested directly.
    `epochs` not None = the T2.01 row (its freeze is checked in `main`, like the pilot's)."""
    if epochs is not None:
        if env != "HumanoidWalk" or seed not in ROW_SEEDS or mult != 1 or epochs not in ROW_EPOCHS:
            return "t201 row is HumanoidWalk, seeds %r, x1, epochs in %r (got %s s%d x%r K%r)" % (
                ROW_SEEDS, ROW_EPOCHS, env, seed, mult, epochs)
        return None
    if mult not in MULTS:
        return "steps-mult %r not in %r" % (mult, MULTS)
    if mult != 1 and seed not in PILOT_SEEDS:
        return "steps-mult %d is for pilot seeds %r only (seed %d)" % (mult, PILOT_SEEDS, seed)
    if env == "HumanoidWalk" and seed not in PILOT_SEEDS:
        return "HumanoidWalk runs only on pilot seeds %r until t201_mjx.md freezes" % (PILOT_SEEDS,)
    return None


def expected_true_steps(cfg) -> int:
    """brax 0.14.2 ppo/train.py: steps an eval epoch rounded up to whole training steps."""
    per_step = cfg["batch_size"] * cfg["unroll_length"] * cfg["num_minibatches"] * cfg["action_repeat"]
    evals_after_init = max(cfg["num_evals"] - 1, 1)
    resets = max(cfg["num_resets_per_eval"], 1)
    per_epoch = math.ceil(cfg["num_timesteps"] / (evals_after_init * per_step * resets))
    return evals_after_init * per_epoch * per_step * resets


def fetch_name(env: str, seed: int, lr, mult: int = 1, epochs=None) -> str:
    if epochs is not None:
        return "t201_%s_s%d%s_e%d.json" % (env, seed, "_lr0" if lr == 0 else "", epochs)
    return "w1_%s_s%d%s%s.json" % (env, seed, "_lr0" if lr == 0 else "", "_x%d" % mult if mult != 1 else "")


def local_name(env: str, seed: int, lr, venue: str = "any", mult: int = 1, epochs=None) -> str:
    """Where the harvested record lands on this box. `--venue kaggle` (ruling 162) gets its own
    file, because the off-venue Colab s2 (launched 07:09 by the old code) writes the plain name —
    the judged Kaggle seed must never be overwritten by, or mistaken for, the beside run."""
    f = fetch_name(env, seed, lr, mult, epochs)
    return f[:-len(".json")] + ".kaggle.json" if venue == "kaggle" else f


def check_lines(lines, env: str, lr=None, mult: int = 1, epochs=None) -> list:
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
        ref = reference(env, mult, epochs)
        if lr is not None:
            ref["learning_rate"] = lr
        for k in sorted(set(ref) | set(cfg)):
            if k not in cfg or k not in ref or cfg[k] != ref[k]:
                void.append("config %s: ran %r, 0.2.0 file %r" % (k, cfg.get(k, "<absent>"), ref.get(k, "<absent>")))
    return void


_JOB = r'''
import subprocess as _s, sys as _y, json, os, time
out = os.environ["JACK_OUT"]
res = {"row": "W-1", "env": __ENV__, "seed": __SEED__, "lr": __LR__, "prereg": __PREREG__}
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
p = dm_control_suite_params.brax_ppo_config(ENV)__MULT__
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
__RANDOM__"""
r = sh([_y.executable, "-c", PROBE], __PROBE_TMO__)
res["probe"] = r
lines = r.get("out", "").splitlines()
fin = [l for l in lines if l.startswith("FINAL ")]
res["final"] = json.loads(fin[-1][6:]) if fin and r["rc"] == 0 else None
res["lines"] = [l for l in lines if l.split(" ", 1)[0] in __TAGS__]
print("RESULT " + json.dumps({"env": res["env"], "seed": res["seed"], "lr": res["lr"], "final": res["final"]}), flush=True)
print("DONE", flush=True); save()
'''


_TAGS = '("VERSIONS", "IMPL", "CONFIG", "CONFIG_DIFF", "TRUE_STEPS_EXPECTED", "EVAL", "FINAL")'
# Pilot seeds only (J41's read needs T2.01's random baseline on the same env): uniform random
# actions in [-1, 1], RANDOM_N episodes of episode_length steps, reward summed until done. Runs
# AFTER training and is guarded, so a fault here prints RANDOM_ERR and cannot cost the curve.
RANDOM_N = 128
_RANDOM = r"""try:
    import jax.numpy as jnp
    renv = registry.load(ENV, config_overrides={"impl": "jax"})
    rk = jax.random.PRNGKey(10_000 + SEED)
    rk, k0 = jax.random.split(rk)
    st = jax.jit(jax.vmap(renv.reset))(jax.random.split(k0, __N__))
    rstep = jax.jit(jax.vmap(renv.step))
    tot = jnp.zeros(__N__); alive = jnp.ones(__N__)
    for _t in range(kw["episode_length"]):
        rk, k = jax.random.split(rk)
        st = rstep(st, jax.random.uniform(k, (__N__, renv.action_size), minval=-1.0, maxval=1.0))
        tot = tot + alive * st.reward
        alive = alive * (1.0 - st.done)
    import numpy as _np
    tot = _np.asarray(tot, dtype=float)
    print("RANDOM " + json.dumps({"n": int(tot.size), "mean": float(tot.mean()), "std": float(tot.std(ddof=1)),
                                  "steps": int(kw["episode_length"]), "wall_s": round(time.time() - t0, 1)}), flush=True)
except Exception as _e:
    print("RANDOM_ERR " + repr(_e)[:500], flush=True)
"""


def job_body(env: str = "WalkerWalk", seed: int = 0, lr=None, mult: int = 1, epochs=None) -> str:
    if env not in ENVS:
        raise ValueError(env)
    why = refusal(env, seed, mult, epochs)
    if why:
        raise ValueError(why)
    if epochs is not None:
        return _row_body(env, seed, lr, epochs)
    ref = reference(env, mult)
    # mult 1 substitutes exactly the W-1 text (byte-equal body, planted test); mult 2 sets the two
    # declared keys on 0.2.0's own ConfigDict, then the in-kernel CONFIG_DIFF reads against `ref`.
    mult_src = "" if mult == 1 else ("\np.num_timesteps = %d\np.num_evals = %d" % (ref["num_timesteps"], ref["num_evals"]))
    prereg = "w1_walkerwalk.md" if seed not in PILOT_SEEDS else PILOT_PREREG.name
    return (_JOB.replace("__FETCH__", repr(fetch_name(env, seed, lr, mult))).replace("__ENV__", repr(env))
            .replace("__SEED__", str(int(seed))).replace("__LR__", repr(lr))
            .replace("__PREREG__", json.dumps(prereg)).replace("__MULT__", mult_src)
            .replace("__PROBE_TMO__", "3 * 3600" if mult == 1 else "%d * 3600" % (3 * mult))
            .replace("__RANDOM__", _RANDOM.replace("__N__", str(RANDOM_N)) if seed in PILOT_SEEDS else "")
            .replace("__TAGS__", _TAGS if seed not in PILOT_SEEDS else _TAGS[:-1] + ', "RANDOM", "RANDOM_ERR")')
            .replace("__REF__", repr(ref)).replace("__PINS__", repr(PINS)))


def _row_body(env: str, seed: int, lr, epochs: int) -> str:
    """T2.01's row body: the W-1 kernel at E's step count, with the random baseline the rule reads."""
    ref = reference(env, 1, epochs)
    keys = "" if not epochs else "\np.num_timesteps = %d\np.num_evals = %d" % (ref["num_timesteps"], ref["num_evals"])
    hours = 3 * (9 + epochs) // 9 + 1
    return (_JOB.replace("__FETCH__", repr(fetch_name(env, seed, lr, 1, epochs))).replace("__ENV__", repr(env))
            .replace("__SEED__", str(int(seed))).replace("__LR__", repr(lr))
            .replace("__PREREG__", json.dumps(T201_PREREG.name)).replace("__MULT__", keys)
            .replace("__PROBE_TMO__", "%d * 3600" % hours)
            .replace("__RANDOM__", _RANDOM.replace("__N__", str(RANDOM_N)))
            .replace("__TAGS__", _TAGS[:-1] + ', "RANDOM", "RANDOM_ERR")')
            .replace("__REF__", repr(ref)).replace("__PINS__", repr(PINS))
            .replace('"row": "W-1"', '"row": "T2.01"'))


def prereg_frozen(text: str) -> bool:
    status = [l for l in text.splitlines() if l.startswith("**STATUS:")]
    return bool(status) and status[0].startswith("**STATUS: FROZEN")


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="w1_walker")
    ap.add_argument("cmd", choices=["kernel", "check"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--env", default="WalkerWalk", choices=ENVS)
    ap.add_argument("--steps-mult", type=int, default=1, choices=MULTS,
                    help="J41 pilot only: x2 steps on pilot seeds %r (t201_pilot.md)" % (PILOT_SEEDS,))
    ap.add_argument("--t201-epochs", type=int, default=None, choices=ROW_EPOCHS,
                    help="T2.01 row: HumanoidWalk seeds %r for 88.47M + K x 9.83M steps; t201_mjx.md must be FROZEN" % (ROW_SEEDS,))
    ap.add_argument("--venue", default="any", choices=("any", "kaggle"),
                    help="kaggle: never fail over to Colab (ruling 162: W-1's frozen venue is Kaggle)")
    a = ap.parse_args(argv[1:])
    mult, ep = a.steps_mult, a.t201_epochs
    fetch = fetch_name(a.env, a.seed, a.lr, mult, ep)
    local = local_name(a.env, a.seed, a.lr, a.venue, mult, ep)
    if a.cmd == "check":     # re-check a harvested file offline
        d = json.loads((OUT / local).read_text())
        void = check_lines(d.get("lines", []), a.env, a.lr, mult, ep)
        print(json.dumps({"file": local, "final": d.get("final"), "void": void}, indent=1))
        return 0
    why = refusal(a.env, a.seed, mult, ep)
    if why:
        print("REFUSED: %s. Nothing submitted." % why)
        return 5
    if ep is not None:
        if not (T201_PREREG.exists() and prereg_frozen(T201_PREREG.read_text())):
            print("REFUSED: %s is not FROZEN (T2.01 row). Nothing submitted." % T201_PREREG.name)
            return 3
    elif a.seed in PILOT_SEEDS:
        if not (PILOT_PREREG.exists() and prereg_frozen(PILOT_PREREG.read_text())):
            print("REFUSED: %s is not FROZEN (J41 pilot seeds). Nothing submitted." % PILOT_PREREG.name)
            return 3
    elif not prereg_frozen(PREREG.read_text()):
        print("REFUSED: %s is not FROZEN (ruling 133: a sitting freezes W-1). Nothing submitted." % PREREG.name)
        return 3
    from experiments.gpu import build_job, result_json, submit
    if a.venue == "kaggle":
        # gpu.submit has no T4 "kaggle only" order; its Colab branch is skipped when the job's
        # timeout exceeds JACK_ITER_DEADLINE (a Colab result cannot outlive its watcher). A
        # deadline of NOW makes that skip certain, so a Kaggle refusal stays a refusal.
        os.environ["JACK_ITER_DEADLINE"] = str(time.time())
    est = PILOT_EST_HOURS[mult] if a.seed in PILOT_SEEDS else EST_HOURS
    tmo = int(4 * 3600 * mult)
    if ep is not None:       # pilot measured 2.08 T4-h for 18 epochs; scale 3.0 h per 18 epochs, an upper bound
        est, tmo = round(PILOT_EST_HOURS[2] * (9 + ep) / 18, 2), int(4 * 3600 * (9 + ep) / 9) + 3600
    sub = submit(build_job(job_body(a.env, a.seed, a.lr, mult, ep)), prefer="kaggle", est_hours=est,
                 timeout_s=tmo, fetch=[fetch], fetch_only=True)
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
