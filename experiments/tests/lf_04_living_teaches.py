"""LF.04 — does living teach him?  (ORDERS J1; PILOT STAGE — not yet registered)

LF.03 PASSed the integration question: the seated learner (`wm-latent`)
lives, dies, resumes and its weights move. It says nothing about whether he
gets BETTER. This module asks that on the whole creature, in lethal W0:

    the learner vs HIS OWN FROZEN TWIN — same torch init, same world seed,
    same exploration-noise stream, same exploration schedule — whose weights
    are never updated. N lives each. Claim (to be registered after the pilot):
    late-life survival (mean sim-s over the last third of lives) exceeds the
    twin's late-life survival by a margin, paired, on EVERY seed, and exceeds
    his own first third.

Why the twin and not "late vs early" alone: the exploration std decays over
HORIZON decisions for every arm, so a frozen policy's lives can lengthen (or
shorten) with no learning at all. The twin carries exactly that schedule;
only the optimiser differs.

THE LOOP is LF.03's `_Life` (itself run_survival's core path) imported, not
re-derived. Two hooks are added here, both declared:
  explore_salt   offsets the exploration-noise RNG (twin-vs-twin control: two
                 frozen twins that differ ONLY in noise draws measure how far
                 two learning-free lives drift apart by chance);
  shuffle_rew    permutes the rewards across steps inside each GAE segment
                 before targets are computed (the shuffled-reward learner: the
                 same optimiser steps on credit that carries no information
                 about which action preceded which outcome).

A life that reaches LIFE_CAP decisions STOPS THE ARM: that life is recorded
CENSORED at its length (a lower bound) and no fake death is written into the
world, the diary or the learner's returns. Reported, never hidden.

PILOT (this file's `pilot` role): ONE seed (90 — not a claim seed), arms
learner / twin-A / twin-B, N_PILOT lives each, one per-life JSON line streamed
to OUT as each life ends. Its job is to pick N and the margin from the twins'
own life-to-life and twin-to-twin spread, declared before claim seeds are read.

DECLARED 2026-11-12 08:12 UTC (commit 1e1dc3e), BEFORE ANY LEARNER LIFE PAST
LIFE 0 EXISTED (pilot launched ~08:09; at declaration the file held learner
life 0 = 421.2 s and twin lives 0-2 only):
  N_LIVES = 15 per arm per seed; thirds = lives 0-4 (early), 10-14 (late).
  MARGIN_S = max(MARGIN_FLOOR_S, 2 * sd_twin * sqrt(2 / 5)), where sd_twin is
    the pooled sample sd of single-life sim-s over ALL 30 pilot twin lives
    (twinA + twinB, seed 90) — i.e. two standard errors of a difference of two
    5-life means. Computed by `margin_from_pilot()` from twin rows ONLY; the
    learner's pilot rows play no part. MARGIN_FLOOR_S = 20 sim-s.
  Claim seeds 100, 101, 102 (SEED_OFFSET 100 + the runner's 0..2).
  Gate per seed, the SAME function for experiment and both controls:
    fires  <=>  late(X) - late(twinA) >= MARGIN_S  AND  late(X) - early(X) >= MARGIN_S
  PASS = fires for the learner on EVERY seed, AND for twinB (twin-vs-twin)
    on NO seed, AND for the shuffled-reward learner on NO seed.
  VOID = a twin life censored (a learning-free arm outliving the cap makes the
    venue unable to show gain), or calibration refused. A censored LEARNER
    life counts at its censored length for every remaining life (a lower
    bound: he had not died) — conservative against the claim.
  REFERENCE (reported, never gated): the statue's mean life, so a reader can
    tell foraging from keeping still.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .lf_03_learner_lives import _Life

IMPL_DEPS = ["EpisodicMemory.py", "WorkingMemory.py", "experiments/cores.py", "experiments/gpu.py",
             "experiments/protocol.py", "experiments/registry.py",
             "experiments/tests/lc_02_throughput_floor.py",
             "experiments/tests/lf_01_life_to_natural_end.py",
             "experiments/tests/lf_02_life_saved_and_resumed.py",
             "experiments/tests/lf_03_learner_lives.py", "experiments/w0.py", "playground.py"]

N_PILOT = 15
N_LIVES = 15
THIRD = 5
MARGIN_FLOOR_S = 20.0
SEED_OFFSET = 100
PILOT_FILE = "/data/tmp/lf04/pilot_s90.jsonl"
LIFE_CAP = 12_000          # decisions; ~5.5x LF.03's mean life (~2,180)
EXPLORE_SALT_B = 1_000_003


class _Life4(_Life):
    def __init__(self, seed, j0, alpha, *, train=True, explore_salt=0,
                 shuffle_rew=False):
        super().__init__(seed, j0, alpha, train=train)
        if explore_salt:
            self.rng = np.random.RandomState(seed * 6553 + 11 + explore_salt)
        self.shuffle_rew = shuffle_rew
        self.shuf_rng = np.random.RandomState(seed * 104_729 + 5)

    def _close_segment(self, boot, terminal):
        if self.shuffle_rew and len(self.seg["rew"]) > 1:
            rew = self.seg["rew"]
            perm = self.shuf_rng.permutation(len(rew))
            self.seg["rew"] = [rew[i] for i in perm]
        super()._close_segment(boot, terminal)


def live_lives(L: _Life4, n_lives: int, out=None, tag: str = "") -> list:
    """Live n_lives lives; return [(sim_s, decisions, censored, ate)]."""
    w = L.w
    lives = []
    k_life = 0
    ate0 = 0
    t0 = time.perf_counter()
    while len(lives) < n_lives:
        L.step()
        k_life += 1
        died = w.died_this_decision
        if died or k_life >= LIFE_CAP:
            span = float(w.life_lengths[-1]) if died else float(
                w.sim_seconds - w._life_started_at)
            ate = int(sum(w.drives.ate_total.values()))
            row = {"tag": tag, "life": len(lives), "sim_s": round(span, 2),
                   "decisions": k_life, "censored": int(not died),
                   "ate": ate - ate0, "k": L.k, "opt_steps": L.opt_steps,
                   "cause": w.last_death_cause if died else "",
                   "wall_s": round(time.perf_counter() - t0, 1)}
            lives.append(row)
            if out is not None:
                out.write(json.dumps(row) + "\n")
                out.flush()
            if not died:
                break      # he outlived the apparatus: the arm stops here,
                           # its last life CENSORED (no fake death is written)
            ate0 = int(sum(w.drives.ate_total.values()))
            k_life = 0
    return lives


ARMS = {
    "learner": dict(train=True),
    "twinA": dict(train=False),
    "twinB": dict(train=False, explore_salt=EXPLORE_SALT_B),
    "shuffled": dict(train=True, shuffle_rew=True),
}


def _statue_lives(seed, j0, alpha, n_lives, out, tag):
    """REFERENCE, not an arm: zero action every decision (survival.py's
    'statue' policy) in the same world. Tells a reader whether a longer life
    is foraging or merely spending less energy by keeping still."""
    import mujoco

    from ..cores import ACTION_DIM
    from ..w0 import W0
    w = W0(seed=seed, j0=j0, alpha=alpha, lethal=True)
    a = np.zeros(ACTION_DIM)
    k_life, n = 0, 0
    while n < n_lives:
        w.decide(a)
        mujoco.mj_forward(w.model, w.data)
        mujoco.mj_rnePostConstraint(w.model, w.data)
        k_life += 1
        if w.died_this_decision or k_life >= LIFE_CAP:
            died = w.died_this_decision
            span = (float(w.life_lengths[-1]) if died
                    else float(w.sim_seconds - w._life_started_at))
            out.write(json.dumps({"tag": tag, "life": n, "sim_s": round(span, 2),
                                  "decisions": k_life,
                                  "censored": int(not died)}) + "\n")
            out.flush()
            if not died:
                return
            n, k_life = n + 1, 0


def _pilot(arm: str, seed: int, n_lives: int, out_path: str) -> None:
    from .lf_03_learner_lives import _calibration
    j0, alpha, prov = _calibration()
    if j0 is None:
        raise SystemExit(f"PS.01 calibration refused: {prov}")
    if arm == "statue":
        with open(out_path, "a") as out:
            _statue_lives(seed, j0, alpha, n_lives, out, f"statue:s{seed}")
        return
    L = _Life4(seed, j0, alpha, **ARMS[arm])
    with open(out_path, "a") as out:
        live_lives(L, n_lives, out, tag=f"{arm}:s{seed}")


def _thirds(spans: list) -> tuple:
    return (float(np.mean(spans[:THIRD])), float(np.mean(spans[-THIRD:])))


def gate_fires(x_spans: list, twin_spans: list, margin: float) -> bool:
    """THE gate — experiment and both controls read this one function."""
    ex, lx = _thirds(x_spans)
    _, lt = _thirds(twin_spans)
    return (lx - lt) >= margin and (lx - ex) >= margin


def margin_from_pilot(path: str = PILOT_FILE) -> dict:
    """The declared margin rule, from the TWIN rows only."""
    rows = [json.loads(x) for x in open(path)]
    tw = [r for r in rows if r["tag"].split(":")[0] in ("twinA", "twinB")]
    spans = [r["sim_s"] for r in tw]
    if (len(spans) < 2 * N_PILOT or any(r["censored"] for r in tw)):
        return {"ready": False, "n_twin_lives": len(spans)}
    sd = float(np.std(spans, ddof=1))
    m = max(MARGIN_FLOOR_S, 2.0 * sd * (2.0 / THIRD) ** 0.5)
    return {"ready": True, "n_twin_lives": len(spans), "sd_twin": sd,
            "margin_s": m}


# ── the claim (runs only once MARGIN_S is declared from the pilot) ──────────
REPO = Path(__file__).resolve().parents[2]
PY = "/data/venvs/jackthelearner/bin/python"
_MOD = "experiments.tests.lf_04_living_teaches"
# From margin_from_pilot() on the 30 seed-90 twin lives, 2026-11-12 08:33:
# sd_twin 215.677 -> 2*sd*sqrt(2/5) = 272.812. The pooled sd carries the
# exploration-decay trend (twin lives 338 -> ~580 s, approaching the statue's
# 600 s) and one lucky 1591 s twin life, so this bar is conservative; it is
# the DECLARED rule's value and is not revisited. Pilot twin-vs-twin late
# difference: 204.2 s (A over B) — under the bar, as the control requires.
MARGIN_S = 272.812
CHILD_TIMEOUT_S = 4 * 3600


# S1 / J1(2): LF.04 is refused on this box (D20); its only route is a Kaggle
# CPU kernel. With LF04_BACKEND=kaggle-cpu the ARM LIVES (the child processes
# below, all of the compute) run in one CPU kernel per call -- the SAME
# `pilot` role, seeds, N_LIVES and <= 2 workers -- and come back as their
# per-life rows. Gate, controls, MARGIN_S and the ledger stay here,
# byte-unchanged. Empty (default) = local children, as before.
# The registered budget routes it: KAGGLE_CPU -> kernels. LF04_BACKEND=local
# forces local children (pilots, debugging); any other value overrides.
_ENV_BACKEND = os.environ.get("LF04_BACKEND", "")


def _backend() -> str:
    if _ENV_BACKEND:
        return "" if _ENV_BACKEND == "local" else _ENV_BACKEND
    from ..registry import BY_ID
    return ("kaggle-cpu" if BY_ID["LF.04"].budget.value == "kcpu<12h"
            else "")
_JOB = r'''
import subprocess as _s, sys as _y
_s.run([_y.executable, "-m", "pip", "install", "-q", "mujoco"], check=True)
import json, os
from experiments.tests.lf_04_living_teaches import _arms_parallel
r = _arms_parallel(__ARMS__, __SEED__, os.environ["JACK_OUT"], local=False)
json.dump(r, open(os.path.join(os.environ["JACK_OUT"], "lf04_arms.json"), "w"))
print("DONE", flush=True)
'''
REMOTE_TIMEOUT_S = 6 * 3600   # 2 arms x 15 lives; ~80 min/seed here at 2 workers


def _arms(arms, seed, tmp):
    """The arm lives, wherever BACKEND says. Same rows either way."""
    if _backend() != "kaggle-cpu":
        return _arms_parallel(arms, seed, tmp)
    from ..gpu import build_job, result_json, submit
    body = _JOB.replace("__ARMS__", repr(list(arms))).replace(
        "__SEED__", str(int(seed)))
    r = submit(build_job(body), prefer="kaggle-cpu", est_hours=2.0,
               timeout_s=REMOTE_TIMEOUT_S, fetch=["lf04_arms.json"])
    if not r.ok:
        raise RuntimeError(f"LF.04 kaggle-cpu arms {arms} s{seed}: {r.message}")
    return result_json(r, "lf04_arms.json")


def _arms_parallel(arms, seed, tmp, local=True):
    """Run up to two arms side by side as child processes (<= 2 workers).
    local=False is the kernel's call: its own interpreter, no `nice`."""
    procs = {}
    for arm in arms:
        out = f"{tmp}/{arm}.jsonl"
        open(out, "w").close()
        cmd = [PY if local else sys.executable, "-m", _MOD, "pilot", arm,
               str(seed), str(N_LIVES), out]
        procs[arm] = (subprocess.Popen(
            (["nice", "-n", "19"] if local else []) + cmd, cwd=REPO,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), out)
    res = {}
    for arm, (p, out) in procs.items():
        _, err = p.communicate(timeout=CHILD_TIMEOUT_S)
        if p.returncode != 0:
            raise RuntimeError(f"{arm} child rc={p.returncode}: "
                               f"{err.decode()[-800:]}")
        res[arm] = [json.loads(x) for x in open(out)]
    return res


def _spans(rows):
    """Per-life sim-s, N_LIVES long; a censored final life fills the rest."""
    sp = [r["sim_s"] for r in rows]
    if rows and rows[-1]["censored"]:
        sp += [sp[-1]] * (N_LIVES - len(sp))
    return sp


def _twin_cache(seed):
    return f"/data/tmp/lf04/claim_twinA_s{seed}.jsonl"


def _experiment(seed: int) -> dict:
    from .lf_03_learner_lives import _calibration
    s = seed + SEED_OFFSET
    j0, _, prov = _calibration()
    m = {"calibrated": float(j0 is not None), **prov}
    if j0 is None:
        return m
    tmp = tempfile.mkdtemp(prefix=f"lf04_s{s}_", dir="/data/tmp")
    r = _arms(["learner", "twinA"], s, tmp)
    with open(_twin_cache(s), "w") as f:      # from rows: remote lives
        f.writelines(json.dumps(x) + "\n" for x in r["twinA"])  # have no tmp file
    L, T = _spans(r["learner"]), _spans(r["twinA"])
    eL, lL = _thirds(L)
    eT, lT = _thirds(T)
    m.update({
        "twin_censored": float(any(x["censored"] for x in r["twinA"])),
        "learner_censored": float(any(x["censored"] for x in r["learner"])),
        "early_learner_s": eL, "late_learner_s": lL,
        "early_twin_s": eT, "late_twin_s": lT,
        "gain_vs_twin_s": lL - lT, "gain_vs_self_s": lL - eL,
        "earns": float(gate_fires(L, T, MARGIN_S)),
        "meals_late_learner": float(sum(x["ate"] for x in r["learner"][-THIRD:])),
        "meals_late_twin": float(sum(x["ate"] for x in r["twinA"][-THIRD:])),
        "spans_learner": json.dumps(L), "spans_twin": json.dumps(T),
        "margin_s": MARGIN_S,
    })
    shutil.rmtree(tmp, ignore_errors=True)
    return m


def _control(seed: int) -> dict:
    from .lf_03_learner_lives import _calibration
    s = seed + SEED_OFFSET
    j0, alpha, _ = _calibration()
    if j0 is None:
        return {"calibrated": 0.0}
    tmp = tempfile.mkdtemp(prefix=f"lf04c_s{s}_", dir="/data/tmp")
    r = _arms(["twinB", "shuffled"], s, tmp)
    if os.path.exists(_twin_cache(s)):
        twA = [json.loads(x) for x in open(_twin_cache(s))]
    else:                      # experiment did not leave it: re-live it
        twA = _arms(["twinA"], s, tmp)["twinA"]
    shutil.rmtree(tmp, ignore_errors=True)
    T, B, S = _spans(twA), _spans(r["twinB"]), _spans(r["shuffled"])
    with open(PILOT_FILE.replace("pilot_s90", f"statue_s{s}"), "w") as out:
        _statue_lives(s, j0, alpha, 3, out, f"statue:s{s}")
    st = [json.loads(x)["sim_s"] for x in
          open(PILOT_FILE.replace("pilot_s90", f"statue_s{s}"))]
    return {
        "twinB_censored": float(any(x["censored"] for x in r["twinB"])),
        "twin_vs_twin_fired": float(gate_fires(B, T, MARGIN_S)),
        "shuffled_fired": float(gate_fires(S, T, MARGIN_S)),
        "late_twinB_s": _thirds(B)[1], "late_shuffled_s": _thirds(S)[1],
        "statue_mean_life_s": float(np.mean(st)),
    }


def _check(m: dict, c: dict):
    from ..protocol import Status
    if m.get("calibrated") != 1.0 or c.get("calibrated", 1.0) != 1.0:
        return Status.VOID
    if m.get("twin_censored", 1.0) != 0.0 or c.get("twinB_censored", 1.0) != 0.0:
        return Status.VOID     # a learning-free life outlived the cap
    # per-seed 0/1 flags are aggregated as means: 1.0 = every seed, 0.0 = none
    return bool(m.get("earns") == 1.0
                and c.get("twin_vs_twin_fired") == 0.0
                and c.get("shuffled_fired") == 0.0)


def run(ledger=None):
    if MARGIN_S is None:
        raise SystemExit("LF.04: MARGIN_S not declared from the pilot yet")
    from ..protocol import run_spec
    from ..registry import BY_ID
    return run_spec(BY_ID["LF.04"], _experiment, _check,
                    control_fn=_control, ledger=ledger)


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "pilot":
        _pilot(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        raise SystemExit(f"unknown role {role!r}")
