"""Forge round 7 (DRAFT, no seed flown): with turned memories, can his nets be left alone? (page: docs/research/prereg/r7_nowipe.md)

  N  B + turned memories, his nets NEVER redrawn                 V  plain variation: the base with C5's settings (round 2's draw)
  D  neither turned nor redrawn, the old collapse: says whether the turning is what holds him; no gate
The base T (B + K1 + turned memories) is round 5's own twenty cells, 1481-1500, already read: N and V fly on those seeds, D on the first four.
Three kernels first (four seeds of each arm). N that eats half of T or less there has collapsed, and the other eight do not fly.
    python -m experiments.forge.r7_nowipe cell ARM SEED [DECISIONS] | first | read | odds | timing | may
    python -m experiments.lab_turned_learn submit pl-nowipe-UNIT PIN      UNIT = 1..11 | timing; scripts/plate_wait.sh nowipe flies them
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiments.forge import r5_turned as R5
from experiments.stay_alive import RATIO, flip_p

T_DEC, SEEDS, FIRST = R5.T_DEC, R5.SEEDS, R5.TWIN
ARMS = {"N": (1481, 1501), "V": (1481, 1501), "D": (1481, 1485)}
TURNED = {"N": True, "V": True, "D": False}
REDRAWS = {"N": 0, "V": 9, "D": 0}
UNITS, FIRST_UNITS = tuple(range(1, 12)), (1, 2, 3)
PREREG = "docs/research/prereg/r7_nowipe.md"
OUT = Path("/data/jack-logs/j71/nowipe")                       # beside plate_job's pages: the same waiter flies it
P_EACH, KEEP, HALF = R5.P_EACH, 0.9, 0.5
Refused = R5.Refused
T_TIMING, TIMING = 60_000, (("N", 1898), ("V", 1898), ("N", 1899), ("V", 1899))   # ruling 316: past the redraw at 50,000, seeds no page judges; twice, so the machine is as full as a page's unit
TIMED_REDRAWS = {"N": 0, "V": 1}
CAP_H, MOST = 11.5, 125.                                          # hours a kernel may take; kernel-hours the page may cost


def cells(unit) -> list:
    """Units 1-3: the first four seeds, N V D. Units 4-11: two seeds each, N beside V."""
    if int(unit) not in UNITS:
        raise Refused(f"no unit {unit}")
    first = [(a, s) for s in FIRST for a in "NVD"]
    rest = [(a, s) for s in SEEDS if s not in FIRST for a in "NV"]
    flat, k = (first, int(unit) - 1) if int(unit) in FIRST_UNITS else (rest, int(unit) - 4)
    return flat[4 * k:4 * k + 4]


def config(arm) -> dict:
    """Round 4's B+K1 with only this arm's change."""
    from experiments import pilot_b2 as b2
    c = dict(b2.PILOT_R4_ARMS["R4-C5" if arm == "V" else "R4-BK1"])
    if arm != "V":
        del c["param_resets"]
    return c


def cell(arm, seed, T=T_DEC, keep=None) -> dict:
    from experiments import pilot_b as b, pilot_b2 as b2
    from experiments.lab_turned_learn import TurnedReplay
    R, made, own_make, own_replay, own_cfg = b2.PILOT_RULE, [], b.make_b, b._replay_kw, b2.arm_cfg

    def catch(*a, **k):
        made.append(own_make(*a, **k))
        return made[-1]
    name = f"R7-{arm}"
    b.make_b, b2.arm_cfg = catch, lambda a: config(arm) if a == name else own_cfg(a)
    if TURNED[arm]:
        b._replay_kw = lambda n, size, s: {"replay_buffer_class": TurnedReplay, "replay_buffer_kwargs": {"turn_seed": int(s), "push": True}}
    try:
        r = b2.run_pilot_cell(name, seed, R["food_floor_only"], T=T, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b.make_b, b._replay_kw, b2.arm_cfg = own_make, own_replay, own_cfg
    r.pop("trace", None)
    m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]          # read off the learner that lived, not off the arm's name
    r.update(r7=arm, rc=0, turned=isinstance(m.replay_buffer, TurnedReplay), redraws=int(getattr(m, "reset_idx", 0)))
    if keep:
        from experiments.forge.plate_job import keep_brain
        r["kept"] = keep_brain(keep, f"{arm}_{seed}", m)
    return r


def why_not_whole(r, arm, seed, T=T_DEC, redraws=REDRAWS):
    r = r or {}
    got = tuple(r.get(k) for k in ("r7", "seed", "decisions", "rc", "turned", "redraws"))
    want = (arm, seed, T, 0, TURNED[arm], redraws[arm])
    return r.get("error") or (None if got == want else f"{got}, not {want}")


def plan(unit) -> tuple:
    """(cells, decisions) of one kernel"""
    return (list(TIMING), T_TIMING) if unit == "timing" else (cells(unit), T_DEC)


def in_kernel(unit, outdir):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    (todo, T), out, t0 = plan(unit), {}, time.time()

    def go(c):
        q = subprocess.run([sys.executable, "-m", "experiments.forge.r7_nowipe", "cell", c[0], str(c[1]), str(T)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return dict(json.loads(q.stdout.strip().splitlines()[-1]), rc=q.returncode)
        except (ValueError, IndexError):
            return {"error": q.stdout[-800:], "rc": q.returncode or 1}
    with ThreadPoolExecutor(4) as ex:
        jobs = {ex.submit(go, c): c for c in todo}
        for j in as_completed(jobs):
            k = "%s|%d" % jobs[j]
            out[k] = j.result()
            print(f"TIMING {k} wall {time.time() - t0:.0f} s", "ERROR " + out[k]["error"][-300:] if out[k].get("error") else "", flush=True)
            Path(outdir, "plate.json").write_text(json.dumps({"cells": out}))


def body(unit, pin) -> str:
    """The kernel's program: plate_job's, with this page and this module."""
    from experiments.forge import plate_job as J
    from experiments.j24_launch import REPO, _JOB
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("the pin must be a full 40-hex commit sha")
    plan(unit)
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{PREREG}"], capture_output=True, text=True).stdout
    if not J.allowed(text, unit):
        raise Refused(f"{PREREG} at {pin[:10]} is not FROZEN" + (" and grants no timing cell" if unit == "timing" else ""))
    head = _JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    return head.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin)) + (
        "from experiments.forge.r7_nowipe import in_kernel\n"
        f"in_kernel({str(unit)!r}, os.environ['JACK_OUT'])\n"
        "print('DONE', flush=True)\n")


def home(unit) -> Path:
    return OUT / f"plate_{unit}.json"


def submit(unit, pin) -> int:
    from experiments.gpu import build_job, result_json, submit as send
    b = body(unit, pin)
    if home(unit).exists():
        raise Refused("already home")
    if unit != "timing":
        may()
        if int(unit) not in FIRST_UNITS and not first()["says"].startswith("FLY"):
            raise Refused("the first three kernels closed this round")
    sub = send(build_job(b), prefer="kaggle-cpu", est_hours=1.5 if unit == "timing" else 9.5, timeout_s=int(CAP_H * 3600), fetch=["plate.json"], fetch_only=True)
    if "plate.json" not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    home(unit).write_text(json.dumps(dict(result_json(sub, "plate.json"), pin=pin, job_id=sub.job_id)))
    print("HOME", sub.job_id, flush=True)
    return 0


def timing() -> dict:
    """What the round is priced by: whole or not, and hours. No meal, no life. Scaled by the decisions he learned on, a little dear."""
    from experiments.pilot_b import WARMUP
    c = json.loads(home("timing").read_text())["cells"]
    bad = {f"{a}|{s}": why_not_whole(c.get(f"{a}|{s}"), a, s, T_TIMING, TIMED_REDRAWS) for a, s in TIMING}
    if any(bad.values()):
        raise Refused(f"not whole: {bad}")
    lost = {k: r.get("kept") for k, r in c.items() if r.get("kept") is not True}
    if lost:
        raise Refused(f"his nets are not kept with the scales of his senses: {lost}")
    h = {k: round(r["wall_s"] / 3600 * T_DEC / (T_TIMING - WARMUP), 2) for k, r in c.items()}
    return dict(hours_a_cell=h, hours_a_kernel=max(h.values()), kernel_hours_the_page=round(max(h.values()) * len(UNITS), 1))


def may() -> dict:
    if not home("timing").exists():
        raise Refused("round 7 is not priced yet")
    t = timing()
    if not (t["hours_a_kernel"] <= CAP_H and t["kernel_hours_the_page"] <= MOST):
        raise Refused(f"too dear, limits {CAP_H} h a kernel and {MOST} the page: {t}")
    return t


def numbers(units, out=None) -> dict:
    out, n = Path(out or OUT), {}
    for u in units:
        f = out / f"plate_{u}.json"
        if not f.exists():
            raise Refused(f"unit {u} is not home")
        got = json.loads(f.read_text())["cells"]
        for a, s in cells(u):
            bad = why_not_whole(got.get(f"{a}|{s}"), a, s)
            if bad:
                raise Refused(f"{a}|{s} is not whole: {bad}")
            n.setdefault(a, {})[s] = R5.number(got[f"{a}|{s}"]["lives"])
    return n


def base(out=None) -> dict:
    """Round 5's T cells: {seed: (meals, starvations)}"""
    got, out = {}, Path(out or R5.OUT)
    for u in R5.UNITS:
        for k, c in json.loads((out / f"r5_turned_{u}.json").read_text())["cells"].items():
            if k[0] == "T":
                got[int(k[2:])] = R5.number(c["lives"])
    if sorted(got) != list(SEEDS):
        raise Refused("round 5's T is not on its twenty seeds")
    return got


def go_on(n, t) -> dict:
    """After the first three kernels. It can only stop the round; it never says yes."""
    a, b = (sum(x[s][0] for s in FIRST) for x in (n, t))
    return dict(says="COLLAPSED: the other eight kernels do not fly" if a <= HALF * b else "FLY THE REST", meals=[round(a / 4, 3), round(b / 4, 3)])


def judge(n, t, v, d) -> dict:
    """{seed: (meals per 1k, starvations per 100k)}, late half; n against t on twenty paired seeds."""
    col = lambda x, i, seeds=SEEDS: np.array([x[s][i] for s in seeds], float)
    nm, tm, nh, th = col(n, 0), col(t, 0), col(n, 1), col(t, 1)
    p = dict(eats=flip_p(nm - tm), lives=flip_p(th - nh), holds=flip_p(nm - KEEP * tm), eats_less=flip_p(tm - nm), starves=flip_p(nh - th))
    eats = p["eats"] <= P_EACH and nh.sum() <= th.sum()
    lives = p["lives"] <= P_EACH and nh.sum() <= RATIO * th.sum() and nm.sum() >= tm.sum()
    holds = p["holds"] <= P_EACH and nh.sum() <= th.sum()
    worse = p["eats_less"] <= P_EACH or p["starves"] <= P_EACH
    says = ("EATS MORE AND LIVES LONGER" if eats and lives else "EATS MORE" if eats else "LIVES LONGER" if lives
            else "WORSE" if worse else "AS GOOD, UNTOUCHED" if holds else "NOT SHOWN")
    vm, vh = col(v, 0), col(v, 1)
    return dict(says=says, p={k: round(x, 4) for k, x in p.items()}, meals={k: round(float(x.mean()), 3) for k, x in (("N", nm), ("T", tm), ("V", vm))},
                starvations={k: round(float(x.mean()), 2) for k, x in (("N", nh), ("T", th), ("V", vh))},
                beats_plain_variation=bool(nm.sum() > vm.sum() and nh.sum() <= vh.sum()),
                the_turning_holds_him=bool(all(d[s][0] <= HALF * n[s][0] for s in FIRST)), D=round(float(col(d, 0, FIRST).mean()), 3))


def _frozen():
    from experiments import stage2_venue as Q
    if not Q.frozen((Q.ROOT / PREREG).read_text()):
        raise Refused("not FROZEN")


def first() -> dict:
    _frozen()
    return go_on(numbers(FIRST_UNITS)["N"], base())


def read() -> dict:
    _frozen()
    n, t = numbers(UNITS), base()
    g = go_on(n["N"], t)
    if not g["says"].startswith("FLY"):
        raise Refused("the first three kernels closed this round")
    return dict(judge(n["N"], t, n["V"], n["D"]), N=n["N"], T=t, V=n["V"], D_seeds=n["D"])


def odds(sims=250) -> dict:
    """N redrawn from T's twenty seeds on file (a seed's two numbers kept together), times its factors; the real T stays. Not paired, so slightly careful."""
    t, rng, out = base(), np.random.default_rng(0), {}
    pool = np.array([t[s] for s in SEEDS])
    for fm, fh in ((.5, 4), (.8, 1.5), (.9, 1.25), (1, 1), (1, .69), (1.05, .69), (1.1, .5)):
        hit = {}
        for _ in range(sims):
            n = dict(zip(SEEDS, map(tuple, pool[rng.integers(0, 20, 20)] * (fm, fh))))
            w = "stopped" if go_on(n, t)["says"][0] == "C" else judge(n, t, t, t)["says"]
            hit[w] = hit.get(w, 0) + 1
        out[fm, fh] = {k: v / sims for k, v in sorted(hit.items())}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[:1] == ["cell"]:
            print(json.dumps(cell(a[1], int(a[2]), int(a[3]) if len(a) > 3 else T_DEC, os.environ.get("JACK_OUT"))), flush=True)
        elif a[:1] in (["first"], ["read"]):
            print(json.dumps({"first": first, "read": read}[a[0]](), indent=1))
        elif a[:1] in (["timing"], ["may"]):
            print(json.dumps({"timing": timing, "may": may}[a[0]]()))
        elif a[:1] == ["odds"]:
            for k, v in odds().items():
                print("meals %s x, starvations %s x:" % k, v)
        else:
            sys.exit(__doc__)
    except Refused as e:
        sys.exit(f"REFUSED: {e}")
