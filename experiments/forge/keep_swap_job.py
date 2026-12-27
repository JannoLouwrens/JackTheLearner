"""J64, prereg/keep_swap.md: the Kaggle side of the swap test, its timing cell and its read-once door.

One replay a kernel: the round-3 kernel that cut that B+K1 life is mounted, and four stores x two fresh nets live one 50k cycle each, four at a time.
HALF is not flown: W50 (r4w_forget_or_mix.md) answered MIX on 12-26. 10 kernels, 80 cells.
RULE (ruling 285, written 12-27 before any judged cell): both gates of keep_swap.judge stay; then two questions, Holm at 5 % over the two:
  CURE    EVEN eats more than K1R: exact two-sided sign-flip over the ten replays, the mean above zero
  ENOUGH  EVEN's loss against ALL is under 15 %: the same test on EVEN - 0.85 x ALL, which is the upper end of the loss's 95 % interval lying under 15 %
Starvations can only take an answer away (ruling 273): CURE if EVEN starves more than K1R in sum; ENOUGH if EVEN starves more than ALL / 0.85 in sum, a loss
of that same size by the other count. ROWS and CHAINS are printed and decide nothing. Every cell leaves its brain in the kernel's output (kept/), not fetched.
The timing cell runs the four stores at full size for 10,000 decisions on a life that NEVER learned (R3-BK1-lr0): it measures speed and memory, nothing else.
    python -m experiments.forge.keep_swap_job submit timing PIN | submit SEED PIN | read | odds
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from experiments.forge import keep_swap as K

PREREG = "docs/research/prereg/keep_swap.md"
OUT = Path("/data/jack-logs/forge/r4/swap")
SEGS = "/data/jack-logs/forge/r3/chains/segments/*.json"
STORES, NETS, LIFE = ("ALL", "EVEN", "RUNS", "K1R"), (0, 1), "R3-BK1"
TIMING = {"life": "R3-BK1-lr0", "seed": 1466, "cycle": 10_000}
WORKERS = 4
LIMIT = 0.15             # the largest loss that still counts as enough: ruling 285, fixed before any cell
TRAIN_FREQ = 32          # he learns every 32 decisions, so a cycle ends on the next multiple: 50,000 -> 50,016 (seen on the timing cell)


class Refused(RuntimeError):
    pass


def source(life: str, seed: int) -> dict:
    """The one kernel whose cut left this life's replay with at least 450,000 decisions, the earliest if two."""
    hits = []
    for f in glob.glob(SEGS):
        d = json.load(open(f))
        c = d["cells"].get(f"{life}_s{seed}")
        if c and c.get("resumable") and c.get("rc") == 0 and c["decisions"] >= K.LIVED:
            hits.append((c["decisions"], d["kernel"]["job_id"]))
    if not hits:
        raise Refused(f"no kernel on file holds {life} s{seed} at {K.LIVED} or later")
    n, job = min(hits)
    return {"life": life, "seed": int(seed), "decisions": int(n), "kernel": job}


def plan(unit) -> dict:
    """{source, cycle, cells [(store, net)]} of a unit: 'timing' or a judged seed."""
    if unit == "timing":
        return dict(source(TIMING["life"], TIMING["seed"]), cycle=TIMING["cycle"], cells=[(a, 0) for a in STORES])
    if int(unit) not in K.SEEDS:
        raise Refused(f"{unit} is not one of the page's ten replays")
    return dict(source(LIFE, int(unit)), cycle=K.CYCLE, cells=[(a, n) for n in NETS for a in STORES])


def lived(cycle: int) -> int:
    return -(-int(cycle) // TRAIN_FREQ) * TRAIN_FREQ


def key(p: dict, store: str, net: int) -> str:
    return f"{store}|{p['seed']}|{net}"


def keep(m, d) -> dict:
    """His brain and input scales at the end of the cycle, left in the kernel's output. A failure here is written down and costs the cell nothing."""
    try:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        m.save(str(d / "model.zip"))
        rms = m.get_vec_normalize_env().obs_rms
        np.savez(d / "scales.npz", mean=rms.mean, var=rms.var, count=rms.count)
        return {"kept": d.name, "kept_mb": round((d / "model.zip").stat().st_size / 1e6, 1)}
    except Exception as e:             # noqa: BLE001
        return {"kept": None, "kept_error": repr(e)[-300:]}


def cell(store, net, life, seed, cycle, carry, outdir) -> dict:
    import resource
    t0 = time.time()
    r = K.run_cell(store, int(seed), int(net), carry, life_arm=life, cycle=int(cycle))
    r.update(keep(r.pop("_model"), Path(outdir, "kept", f"{store}_{seed}_{net}")))
    return dict(r, life=life, rc=0, total_s=round(time.time() - t0, 1), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))


def in_kernel(p: dict, outdir, root="/kaggle/input", workers: int = WORKERS) -> dict:
    """The mounted life is checked against its receipt before any cell runs; every finished cell is written at once."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from experiments.brain_b import versions
    from experiments.j24_launch import check_receipt, find_carry, host_chip
    carry = find_carry(root, p["life"], p["seed"])
    check_receipt(carry, p["life"], p["seed"], p["decisions"])
    f, out, t0 = Path(outdir, "swap.json"), {}, time.time()

    def go(c):
        q = subprocess.run([sys.executable, "-m", "experiments.forge.keep_swap_job", "cell", c[0], str(c[1]), p["life"], str(p["seed"]), str(p["cycle"]), str(carry), str(outdir)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            return dict(json.loads(q.stdout.strip().splitlines()[-1]), rc=q.returncode)
        except (ValueError, IndexError):
            return {"error": (q.stderr or q.stdout)[-1500:], "rc": q.returncode or 1}
    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(go, tuple(c)): tuple(c) for c in p["cells"]}
        for j in as_completed(jobs):
            k, r = key(p, *jobs[j]), j.result()
            out[k] = r
            print(f"SWAP {k} rc {r['rc']} at {time.time() - t0:.0f} s", str(r.get("error", ""))[-300:], flush=True)
            f.write_text(json.dumps({"plan": p, "cells": out, "host": host_chip(), "versions": versions(), "wall_s": round(time.time() - t0, 1)}))
    return out


def body(unit, pin: str) -> str:
    """A judged replay needs the page FROZEN at the pin; the timing cell does not, because its life never learned and no judged replay can be named."""
    import subprocess

    from experiments.j24_launch import REPO, _JOB, frozen
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("the pin must be a full 40-hex commit sha")
    p = plan(unit)
    if unit != "timing" and not frozen(subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{PREREG}"], capture_output=True).stdout):
        raise Refused(f"{PREREG} at {pin[:10]} is not FROZEN")
    head = _JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    return head.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin)) + (
        "from experiments.forge.keep_swap_job import in_kernel\n"
        f"in_kernel({p!r}, os.environ['JACK_OUT'])\n"
        "print('DONE', flush=True)\n")


def home(unit) -> Path:
    return OUT / f"swap_{unit}.json"


def submit(unit, pin: str) -> int:
    from experiments.gpu import build_job, result_json, submit as send
    if home(unit).exists():
        raise Refused(f"{home(unit)} is already home")
    b, p = body(unit, pin), plan(unit)
    sub = send(build_job(b), prefer="kaggle-cpu", est_hours=1.0 if unit == "timing" else 3.0, timeout_s=10 * 3600, fetch=["swap.json"],
               kernel_sources=[p["kernel"]], fetch_only=True)
    if "swap.json" not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    home(unit).write_text(json.dumps(dict(result_json(sub, "swap.json"), pin=pin, job_id=sub.job_id)))
    print("HOME", sub.job_id, flush=True)
    return 0


def not_whole(d: dict, p: dict) -> list:
    """What is wrong with a unit's file: a missing, broken, short or foreign cell, or two cells of one replay in different worlds."""
    bad, worlds = [], set()
    for a, n in p["cells"]:
        r = d["cells"].get(key(p, a, n)) or {}
        want = dict(store=a, seed=p["seed"], net=n, life=p["life"], decisions=lived(p["cycle"]), life_cut_at=p["decisions"], rc=0)
        if r.get("error") or any(r.get(k) != v for k, v in want.items()) or sum(x["decisions"] for x in r["lives"]) != lived(p["cycle"]):
            bad.append(key(p, a, n))
        worlds.add(json.dumps(r.get("world"), sort_keys=True))
    return bad + (["two worlds in one replay"] if len(worlds) > 1 and not bad else [])


def gather(units: dict) -> tuple:
    """{seed: file} -> meals per 1k and starvations per 100k, {store: [ten, a replay's nets averaged]}."""
    from experiments.stay_alive import starved
    meals, hunger = ({a: [] for a in STORES} for _ in range(2))
    for s in K.SEEDS:
        for a in STORES:
            rs = [units[s]["cells"][f"{a}|{s}|{n}"] for n in NETS]
            meals[a].append(float(np.mean([K.rate(r["lives"], 0, K.CYCLE) for r in rs])))
            hunger[a].append(float(np.mean([starved(r["lives"], 0, K.CYCLE) for r in rs])))
    return meals, hunger


def read() -> dict:
    from experiments.j24_launch import REPO, frozen
    if not frozen((REPO / PREREG).read_bytes()):
        raise Refused("the page is not FROZEN")
    once = OUT / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    units, bad = {}, []
    for s in K.SEEDS:
        if not home(s).exists():
            raise Refused(f"replay {s} is not home")
        units[s] = json.loads(home(s).read_text())
        bad += not_whole(units[s], plan(s))
    if bad:
        raise Refused(f"not whole: {bad}")
    meals, hunger = gather(units)
    res = judge(meals, K.own_rates(), hunger)
    out = {"judge": res, "meals": meals, "starvations": hunger, "own": K.own_rates(), "headline": headline(res, meals, hunger)}
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as fh:
        fh.write(json.dumps(out, indent=1) + "\n")
    return out


def loss_interval(even, full) -> tuple:
    """The losses L (share of ALL) that the exact two-sided test at 5 % does not refuse: does EVEN eat (1 - L) x ALL?"""
    e, a = np.asarray(even, float), np.asarray(full, float)
    ok = [x for x in np.arange(-1, 1, .002) if K.flip_p(e - (1 - x) * a) > .05]
    return round(float(min(ok)), 3), round(float(max(ok)), 3)


def judge(meals: dict, own, hunger: dict | None) -> dict:
    """The two gates, then CURE and ENOUGH. `own`, `hunger` None only in tests and odds of a part."""
    g = K.judge(meals, own)
    out = {k: g[k] for k in ("own", "gate", "gate_gap")}
    m = {a: np.asarray(v, float) for a, v in meals.items()}
    out["beside"] = {q: {"gap": float((m[x] - m[y]).mean()), "p": K.flip_p(m[x] - m[y])} for q, (x, y) in K.QUESTIONS.items() if {x, y} <= set(m)}
    if not (out["own"] and out["gate"]):
        return out
    gap = {"CURE": m["EVEN"] - m["K1R"], "ENOUGH": m["EVEN"] - (1 - LIMIT) * m["ALL"]}
    ps, alive = {q: K.flip_p(x) for q, x in gap.items()}, True
    for i, q in enumerate(sorted(ps, key=ps.get)):                     # Holm over the two: the first that misses stops the other
        alive = alive and ps[q] <= 0.05 / (2 - i)
        out[q] = {"p": ps[q], "yes": bool(alive and gap[q].mean() > 0)}
    if hunger is not None:
        h = {a: float(np.mean(v)) for a, v in hunger.items()}
        for q, most in (("CURE", h["K1R"]), ("ENOUGH", h["ALL"] / (1 - LIMIT))):
            out[q].update(starves=h["EVEN"], at_most=most)
            if out[q]["yes"] and h["EVEN"] > most + 1e-9:
                out[q].update(yes=False, why="taken away by starvations")
    return out


SAYS = {(True, True): "CURE and ENOUGH: 300k rows drawn evenly are what he can carry to a person's machine",
        (True, False): "CURE only: even drawing helps, but a loss under 15 % is not shown",
        (False, True): "ENOUGH only: close to his whole life, yet not shown better than K1-R's store: INBOX, the sitting's",
        (False, False): "NEITHER is shown: nothing here says less than his whole life will do"}


def headline(res: dict, meals: dict, hunger: dict) -> str:
    lines = [f"{a}: {np.mean(meals[a]):.2f} meals per 1k, {np.mean(hunger[a]):.1f} starvations per 100k" for a in STORES]
    if not (res["own"] and res["gate"]):
        lines.append("NOT READ: " + ("the harness does not give back what is on file" if not res["own"] else "K1-R's loss did not come back in one cycle"))
    else:
        lo, hi = loss_interval(meals["EVEN"], meals["ALL"])
        lines += [SAYS[res["CURE"]["yes"], res["ENOUGH"]["yes"]]]
        lines += [f"{q}: {'yes' if r['yes'] else 'not shown'} (p {r['p']:.3f}; EVEN starves {r['starves']:.1f}, at most {r['at_most']:.1f} allowed{'; ' + r['why'] if 'why' in r else ''})"
                  for q, r in ((q, res[q]) for q in ("CURE", "ENOUGH"))]
        lines.append(f"EVEN's loss against ALL: {1 - np.sum(meals['EVEN']) / np.sum(meals['ALL']):.1%}, 95 % interval {lo:.1%} to {hi:.1%}")
    return "\n".join(lines + [f"beside, deciding nothing: {q} ({x} minus {y}) {res['beside'][q]['gap']:+.2f} meals per 1k, p {res['beside'][q]['p']:.3f}"
                              for q, (x, y) in K.QUESTIONS.items() if q in res["beside"]])


def odds(sims: int = 2000) -> None:
    """Noise from the file, before any cell: meals 0.45 on a paired gap with two nets (keep_swap.odds); starvations 4.4 per 100k on one store's cycle, 3.1 with
    two nets, tied to the meals at -0.75 (rounds 3 and 4, 350-500k). Level 5 per 100k where he eats 3.5; a store that eats r x starves r^-1.8 x (K1-R: 0.65 x, 2.3 x)."""
    rng = np.random.default_rng(0)
    for name, t in {"even = K1-R, both 0.73": (.73, 1, .73), "even = K1-R, both 0.85": (.85, 1, .85), "even loses 15 %": (.85, 1, .73),
                    "even loses 10 %": (.9, 1, .73), "as W50 measured, 8 %": (.92, 1, .73), "even loses 5 %": (.95, 1, .73), "even loses nothing": (1, 1, .73)}.items():
        hit = {"gate": 0, "CURE": 0, "ENOUGH": 0, "both": 0, "ENOUGH by meals alone": 0}
        for _ in range(sims):
            r, h = {}, {}
            for a, m in zip(STORES, (1, *t)):
                e = rng.normal(size=(2, 10))
                r[a] = 3.5 * m + .45 / 2 ** .5 * e[0]
                h[a] = np.maximum(0, 5 * m ** -1.8 + 3.1 * (-.75 * e[0] + (1 - .75 ** 2) ** .5 * e[1]))
            j, k = judge(r, None, h), judge(r, None, None)
            hit["gate"] += j["gate"]
            if j["gate"]:
                c, n = j["CURE"]["yes"], j["ENOUGH"]["yes"]
                for q, v in (("CURE", c), ("ENOUGH", n), ("both", c and n), ("ENOUGH by meals alone", k["ENOUGH"]["yes"])):
                    hit[q] += v
        print(name, {k: round(v / sims, 3) for k, v in hit.items()}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[:1] == ["cell"]:
            print(json.dumps(cell(*a[1:8]), default=float), flush=True)
        elif a[:1] == ["submit"]:
            sys.exit(submit(a[1], a[2]))
        elif a[:1] == ["read"]:
            print(read()["headline"])
        elif a[:1] == ["odds"]:
            odds()
        else:
            sys.exit(__doc__)
    except Refused as e:
        sys.exit(f"REFUSED: {e}")
