"""E4 part (a) (J61 step 2, second half): the Kaggle timing kernel for the ANF row.

One kernel runs the two arms (anf, dense) of the SMOKE seed side by side, each a
child `python -m experiments.e4_anf_run ARM 911 T OUT --learning-starts LS`, and
returns their JSONs. Two venues, one kernel each:

    kaggle-cpu  no GPU quota; each child single-threaded (pilot_b's hygiene), so the
                rate is what a CPU seat running 2 lives at once buys per life.
    kaggle-gpu  ONE T4 probe (order J61: <= 0.5 T4-h, JACK_NO_FAILOVER=1), j24's
                ruling-217 splice (jax[cuda12] trio, torch re-pinned as a CPU wheel);
                a child whose jax backend is not the GPU refuses itself; a child still
                running at CAP_S is killed and recorded as a bound, never a rate.

It measures speed, not the score: the seed is fixed here (9xx), never a reproduce
seed of the prereg (3101-3105), so no frozen prereg is needed to run it.

    python -m experiments.e4_anf_timing body --venue kaggle-gpu --pin <40-hex>   # dry-print
    JACK_NO_FAILOVER=1 python -m experiments.e4_anf_timing submit --venue kaggle-gpu --pin <sha>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED = 911
ARMS = ("anf", "dense")
T = 30_000                # 25k warm-up + 5k trained steps a cell
LEARNING_STARTS = 25_000
EVAL_EVERY = 5_000        # = e4_anf_run.EVAL_EVERY (the test asserts it)
VENUES = ("kaggle-cpu", "kaggle-gpu")
CAP_S = {"kaggle-cpu": 100 * 60, "kaggle-gpu": 20 * 60}
TIMEOUT_S = {"kaggle-cpu": 3 * 3600, "kaggle-gpu": 45 * 60}
EST_H = {"kaggle-cpu": 0.0, "kaggle-gpu": 0.5}
SUMMARY = "e4_anf_timing.json"
OUT = Path("/data/jack-logs/e4")
REPRODUCE_SEEDS = range(3101, 3106)
# A Kaggle session is cut at 12 h (experiments/gpu.py) and part (a)'s chain has no
# resume: a life longer than a session is cut and scores NOTHING, however cheap the
# kernel-h total looks. The box's own rate (26.6 trained steps a CPU-s, anf) puts a
# whole life at ~10.5 h, inside the cap by only ~12 %, so the read must say whether a
# life FITS before the 10 runs are seated. 0.9: one-tenth slack for session-to-session
# rate spread (written before the CPU number is home).
SESSION_CAP_H = 12.0
SESSION_SLACK = 0.9

_BODY = r"""
import subprocess as _s, sys as _y, time as _t
_T0 = _t.time()
_PIN = __PIN__
if _s.run(["git", "-C", "/tmp/jack", "checkout", "-q", _PIN]).returncode != 0:
    _s.run(["git", "-C", "/tmp/jack", "fetch", "-q", "--depth", "1", "origin", _PIN], check=True)
    _s.run(["git", "-C", "/tmp/jack", "checkout", "-q", _PIN], check=True)
_got = _s.run(["git", "-C", "/tmp/jack", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert _got == _PIN, ("e4 pin not checked out", _got, _PIN)
print("E4_PIN", _got, flush=True)
_s.run([_y.executable, "-m", "pip", "install", "-q"] + __PINS__, check=True)
__TRIO__import json, os
os.chdir("/tmp/jack")
_VENUE, _CAP = __VENUE__, __CAP__
_env = dict(os.environ)
if _VENUE == "kaggle-cpu":
    _env.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
                XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
_T1 = _t.time()
_procs = {}
for _arm in __ARMS__:
    _out = os.path.join(os.environ["JACK_OUT"], "cell_%s.json" % _arm)
    _lg = open(os.path.join(os.environ["JACK_OUT"], "cell_%s.log" % _arm), "w")
    _procs[_arm] = (_s.Popen([_y.executable, "-m", "experiments.e4_anf_run", _arm, str(__SEED__),
                              str(__T__), _out, "--learning-starts", str(__LS__)],
                             stdout=_lg, stderr=_s.STDOUT, env=_env), _out, _lg)
cells = {}
while _procs:
    _t.sleep(5)
    for _arm, (_p, _out, _lg) in list(_procs.items()):
        _el = _t.time() - _T1
        if _p.poll() is None and _el < _CAP:
            continue
        if _p.poll() is None:
            _p.kill(); _p.wait()
            cells[_arm] = {"capped_at_s": _el}
        elif _p.returncode == 0 and os.path.exists(_out):
            cells[_arm] = json.load(open(_out))
            if not __KEEP__:
                cells[_arm].pop("evals", None)
        else:
            _lg.flush()
            cells[_arm] = {"rc": _p.returncode,
                           "error": open(_lg.name).read()[-1500:]}
        cells[_arm]["cell_wall_s"] = _el
        _lg.close()
        del _procs[_arm]
        print("CELL", _arm, json.dumps(cells[_arm])[:400], flush=True)
try:
    import jax
    _jd = [str(d) for d in jax.devices()]
except Exception as _e:  # noqa: BLE001
    _jd = ["err %s" % _e]
json.dump({"cells": cells, "venue": _VENUE, "pin": _PIN, "seed": __SEED__, "T": __T__,
           "learning_starts": __LS__, "setup_s": _T1 - _T0, "run_wall_s": _t.time() - _T1,
           "nproc": os.cpu_count(), "jax_devices_parent": _jd},
          open(os.path.join(os.environ["JACK_OUT"], __SUMMARY__), "w"))
print("DONE", flush=True)
"""


class Refused(ValueError):
    pass


def body(pin: str, venue: str) -> str:
    """The kernel's script (after gpu.repo_preamble). Refuses a short pin, an
    unknown venue, and a seed of the prereg's reproduce row."""
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("e4_anf_timing: --pin must be a full 40-hex commit sha")
    if venue not in VENUES:
        raise Refused(f"e4_anf_timing: venue {venue!r}; have {VENUES}")
    if SEED in REPRODUCE_SEEDS:
        raise Refused("e4_anf_timing: the timing seed is a reproduce seed")
    return render(pin, venue, SEED, T, LEARNING_STARTS, CAP_S[venue], SUMMARY, keep_evals=False)


def render(pin: str, venue: str, seed: int, t_steps: int, learning_starts: int,
           cap_s: float, summary: str, keep_evals: bool) -> str:
    """The kernel body for one seed's two arms at once. Shared by the timing cell
    (above) and part (a)'s reproduce chain (`e4_anf_chain`), so the chain runs the
    exact harness the T4 price was measured on; only seed, T, cap and evals differ."""
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("e4_anf: --pin must be a full 40-hex commit sha")
    if venue not in VENUES:
        raise Refused(f"e4_anf: venue {venue!r}; have {VENUES}")
    from experiments.pilot_b import KERNEL_PINS
    b = _BODY
    trio = ""
    if venue == "kaggle-gpu":
        from experiments.j24_launch import _GPU_ENV, _GPU_TRIO
        b = _GPU_ENV + b
        trio = _GPU_TRIO
    return (b.replace("__TRIO__", trio)
            .replace("__PIN__", repr(pin)).replace("__PINS__", repr(list(KERNEL_PINS)))
            .replace("__VENUE__", repr(venue)).replace("__CAP__", repr(float(cap_s)))
            .replace("__ARMS__", repr(list(ARMS))).replace("__SEED__", repr(int(seed)))
            .replace("__T__", repr(int(t_steps))).replace("__LS__", repr(int(learning_starts)))
            .replace("__KEEP__", repr(bool(keep_evals)))
            .replace("__SUMMARY__", repr(summary)))


def read(r: dict, venue: str) -> dict:
    """Price the 10 runs (2 arms x 5 seeds, 1M each, 975k trained) from a kernel
    summary. A GPU cell whose jax backend is not 'gpu' is NOT a GPU price; a
    capped cell is a bound (rate < trained / cap), never a number."""
    cells = r.get("cells") or {}
    trained = T - LEARNING_STARTS
    out = {"venue": venue, "pin": r.get("pin"), "setup_s": r.get("setup_s"),
           "nproc": r.get("nproc"), "rate": {}, "rate_below": {}, "backend": {},
           "errors": {}}
    for arm, c in cells.items():
        out["backend"][arm] = c.get("jax_backend")
        if c.get("capped_at_s"):
            out["rate_below"][arm] = trained / c["capped_at_s"]
        elif c.get("steps_per_wall_s"):
            out["rate"][arm] = c["steps_per_wall_s"]
        else:
            out["errors"][arm] = str(c.get("error", ""))[-300:]
    want = "gpu" if venue == "kaggle-gpu" else "cpu"
    out["not_this_venue"] = sorted(a for a, b in out["backend"].items() if b != want)
    # a price needs EVERY arm whole and on this venue: the slowest arm sets the bill
    if set(out["rate"]) == set(ARMS) and not out["not_this_venue"]:
        slow = min(out["rate"].values())
        h_run = (1_000_000 - LEARNING_STARTS) / slow / 3600
        out["slowest_rate"] = slow
        out["hours_a_run_trained"] = h_run
        # both arms ran at once in one session: a session carries len(ARMS) lives
        out["session_h_for_10_runs"] = h_run * 10 / len(ARMS)
        # The trained-only price above omits what a 1M life also pays: its 200
        # evaluations (every EVAL_EVERY, EVAL_EPS deterministic episodes) and its
        # warm-up. On the T4 probe the 6 evals cost 37 s of a 5k-step cell's 76 s.
        # The WHOLE price bills each arm its own warm-up + trained + evals, and a
        # session (both arms at once) lasts as long as its slower whole life.
        whole = {}
        for arm in ARMS:
            c = cells[arm]
            if not (c.get("wall_s") and c.get("trained_wall_s") is not None
                    and c.get("eval_wall_s") is not None):
                break
            n_ev_cell = T // EVAL_EVERY
            warm_s = c["wall_s"] - c["trained_wall_s"] - c["eval_wall_s"]
            # the cell's warm-up IS a 1M life's warm-up (same LEARNING_STARTS)
            whole[arm] = (warm_s
                          + (1_000_000 - LEARNING_STARTS) / out["rate"][arm]
                          + (1_000_000 // EVAL_EVERY) * c["eval_wall_s"] / n_ev_cell)
        else:
            h_whole = {a: s / 3600 for a, s in whole.items()}
            out["hours_a_run_whole"] = h_whole
            out["session_h_for_10_runs_whole"] = max(h_whole.values()) * 10 / len(ARMS)
            # a session holds both lives at once: it lasts setup + the slower whole life
            sess = max(h_whole.values()) + (r.get("setup_s") or 0.0) / 3600
            out["session_h_one_kernel"] = sess
            out["life_fits_session"] = sess <= SESSION_CAP_H * SESSION_SLACK
    return out


def submit(pin: str, venue: str) -> dict:
    from experiments.gpu import build_job, no_failover, result_json
    from experiments.gpu import submit as gsubmit
    dest = OUT / f"timing_{venue}.json"
    if dest.exists():
        raise Refused(f"e4_anf_timing: {dest} is already home")
    gpu = venue == "kaggle-gpu"
    if gpu and not no_failover():
        raise Refused("e4_anf_timing: the T4 probe is Kaggle-only: set JACK_NO_FAILOVER=1")
    kw = (dict(prefer="kaggle", gpu="T4") if gpu else dict(prefer="kaggle-cpu"))
    sub = gsubmit(build_job(body(pin, venue)), est_hours=EST_H[venue] or 0.1,
                  timeout_s=TIMEOUT_S[venue], fetch=[SUMMARY], fetch_only=True, **kw)
    if not (sub.ok and SUMMARY in sub.artifacts):
        raise RuntimeError(f"e4 timing kernel ({venue}): {sub.message}")
    r = result_json(sub, SUMMARY)
    out = {"what": f"J61 step 2: e4 ANF/dense timing, {venue}, seed {SEED}, T {T} "
                   f"(warm-up {LEARNING_STARTS}), both arms at once",
           "kernel": {"job_id": sub.job_id, "duration_s": sub.duration_s},
           "read": read(r, venue), "raw": r}
    OUT.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["read"]), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("body", "submit"))
    ap.add_argument("--venue", required=True, choices=VENUES)
    ap.add_argument("--pin", required=True)
    a = ap.parse_args()
    if a.cmd == "body":
        print(body(a.pin, a.venue))
    else:
        submit(a.pin, a.venue)
