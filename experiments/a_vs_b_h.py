"""Brain A beside the seat's brain B in A's own room, at 300,000 decisions (page: docs/research/prereg/a_vs_b_h.md, a DRAFT; nothing flies from here yet).

A's half is J69's eight seeing lives (eye H, 300k, four rooms at once: seed s lives in rooms s..s+3). B's half is new: B + K1 + turned memories, the learning-rule
seat of 01-01, on the same eye in the same four rooms, one life-run a room, their mean set against A's one number.
    python -m experiments.a_vs_b_h look              the lives already read, A against plain B on eye H: a look, no verdict
    python -m experiments.a_vs_b_h odds              what the page's rule can show
    python -m experiments.a_vs_b_h cell ARM SEED [DECISIONS]      B turned memories | X its twin that must fail, the push not turned
    python -m experiments.a_vs_b_h may | fly timing PIN | fly PIN        one Kaggle T4 kernel after the other; stops at the first that is not whole; then reads, if J69 is read
    python -m experiments.a_vs_b_h read                                  once
"""
from __future__ import annotations

import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiments.stay_alive import P_MAX, flip_p, meals, starved

RAYS, EYE, MOVES, P = 128, 256, slice(290, 292), slice(6, 8)      # eye H: 128 bearings x (closeness, lift), side by side; then ear 16, touch 8, body 12 (its last two: his own motion), needs 6
LATE, T = 150_000, 300_000
A_SEEDS = (4111, 4115, 4119, 4123, 4127, 4131, 4135, 4139)
ROOMS = 4
P_EACH, MORE, FEWER, MIN_PAIRS = P_MAX / 2, 1.25, .67, 6
ARMS = {"B": True, "X": False}
SAME_MARKS = True                                                 # the test alone moves the redraws, to have one inside a short life
PLAIN = ("/data/jack-logs/e2c/**/*.json", "/data/jack-logs/e4/r/chains/*.json", "/data/jack-logs/h1m/chains/*.json", "/data/jack-logs/e4/1m/chains/*.json")
A_READ = {4103: (1.552, 16.0), 4104: (2.021, 10.0), 4105: (2.231, 9.3), 4106: (1.881, 18.7)}      # a_pilot_h, a_pilot_h2, counted by decisions lived


def spin(xy, k):
    a = 2 * np.pi * np.asarray(k) / RAYS
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], -1)


def turn(o, k):
    """(n, 298) looks through eye H, each turned by its own k (n,) bearings of 128."""
    o, k = np.array(o, np.float32), np.asarray(k)
    at = (np.arange(RAYS)[None] - k[:, None]) % RAYS
    o[:, :EYE] = np.take_along_axis(o[:, :EYE].reshape(len(o), RAYS, 2), at[:, :, None], 1).reshape(len(o), EYE)
    o[:, MOVES] = spin(o[:, MOVES], k)
    return o


def replay_class():
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.type_aliases import ReplayBufferSamples

    class TurnedH(ReplayBuffer):
        """lab_turned_learn.TurnedReplay for eye H: what he lived stays as lived, only what a draw hands over is turned; SB3's own dice are left alone."""

        def __init__(self, *a, turn_seed=0, push=True, still=False, **k):
            super().__init__(*a, **k)
            assert self.n_envs == 1 and not self.optimize_memory_usage and self.obs_shape == (298,), "this body, eye H"
            self.turns, self.push, self.still = np.random.default_rng([turn_seed, 1226]), push, still

        def _get_samples(self, batch_inds, env=None):
            np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
            k = self.turns.integers(0, RAYS, len(batch_inds)) * (not self.still)
            act = np.array(self.actions[batch_inds, 0, :])
            if self.push:
                act[:, P] = np.clip(spin(act[:, P], k), -1, 1)
            done = self.dones[batch_inds, 0] * (1 - self.timeouts[batch_inds, 0])
            data = (self._normalize_obs(turn(self.observations[batch_inds, 0], k), env), act,
                    self._normalize_obs(turn(self.next_observations[batch_inds, 0], k), env), done.reshape(-1, 1),
                    self._normalize_reward(self.rewards[batch_inds, 0].reshape(-1, 1), env))
            return ReplayBufferSamples(*map(self.to_torch, data))
    return TurnedH


def cell(arm, seed, decisions=T, watch=None) -> dict:
    """E2CM-H is the seat's B + K1 but for the eye and the paint (asserted): J69's world, born as its lives are born."""
    from experiments import pilot_b as b, pilot_b2 as b2
    from experiments.forge.plate_job import redraws
    R, own_cfg, own_replay, own_make = b2.PILOT_RULE, b2.arm_cfg, b._replay_kw, b.make_b
    seat, here = own_cfg("R4-BK1"), own_cfg("E2CM-H")
    differs = {k for k in {*seat, *here} if seat.get(k) != here.get(k)} - {"eye", "paint", "mouth_eye", "param_resets"}
    assert not differs and (not SAME_MARKS or here["param_resets"][:9] == seat["param_resets"][:9]), f"not the seat's learner: {differs}"
    made, Turned = [], replay_class()

    def catch(*a, **k):
        made.append(own_make(*a, **k))
        return made[-1]
    b._replay_kw = lambda name, size, s: {"replay_buffer_class": Turned, "replay_buffer_kwargs": {"turn_seed": int(s), "push": ARMS[arm]}}
    b2.arm_cfg = lambda a: dict(own_cfg(a), param_resets=redraws(own_cfg(a)["param_resets"], decisions))
    b.make_b = catch
    try:
        r = b2.run_pilot_cell("E2CM-H", seed, R["food_floor_only"], T=decisions, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b._replay_kw, b2.arm_cfg, b.make_b = own_replay, own_cfg, own_make
    r.pop("trace", None)
    m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
    if watch is not None:
        watch.append(m)
    return dict(r, learner=arm, turned=type(m.replay_buffer).__name__ == "TurnedH" and m.replay_buffer.push)


def rule(am, ad, bm, bd) -> dict:
    """Meals per 1k and starvations per 100k of A and of B, by A's seed. Ruling 273: one number sure, the other's sum not against it; each of two numbers gets half of .05 a side."""
    am, ad, bm, bd = (np.asarray(x, float) for x in (am, ad, bm, bd))
    out = {}
    for who, m, d, om, od in (("A", am, ad, bm, bd), ("B", bm, bd, am, ad)):
        food = flip_p(m - om) <= P_EACH and m.sum() >= MORE * om.sum() and d.sum() <= od.sum()
        life = flip_p(od - d) <= P_EACH and d.sum() <= FEWER * od.sum() and m.sum() >= om.sum()
        out[who] = [w for w, ok in (("eats more", food), ("lives longer", life)) if ok]
    assert not (out["A"] and out["B"])
    says = next((f"{who} {' and '.join(w)}" for who, w in out.items() if w), "NOT SHOWN")
    return dict(says=says, meals_A_over_B=round(am.sum() / bm.sum(), 3) if bm.sum() else None, starved_A_over_B=round(ad.sum() / bd.sum(), 3) if bd.sum() else None)


def plain() -> dict:
    """{seed: (meals, starvations)} of plain B + K1 on eye H at 150k-300k, from pages already read; a seed flown twice counts once (its first file)."""
    out = {}
    for f in (x for p in PLAIN for x in sorted(glob.glob(p, recursive=True)) if "segments" not in x):
        try:
            cells = json.load(open(f)).get("cells") or {}
        except (ValueError, AttributeError, UnicodeDecodeError):
            continue
        for name, c in cells.items() if isinstance(cells, dict) else ():
            arm, _, seed = name.rpartition("_s")
            if arm in ("E2CM-H", "H1M-H") and isinstance(c, dict) and sum(int(x["decisions"]) for x in c.get("lives", ())) >= T - 1000:
                out.setdefault(int(seed), (meals(c["lives"], LATE, T), starved(c["lives"], LATE, T)))
    return out


def shuffle_p(a, b, draws=200_000, seed=0) -> float:
    """One-sided: how often a random split of all the lives puts the first group's mean at least as far above the second's."""
    x, rng, n = np.r_[a, b], np.random.default_rng(seed), len(a)
    pick = np.argsort(rng.random((draws, len(x))), 1)[:, :n]
    top = x[pick].sum(1)
    return float((top >= np.sum(a) - 1e-9).mean())


def look() -> dict:
    B, A = np.array(list(plain().values())), np.array(list(A_READ.values()))
    return {"plain B on H, lives": len(B), "A seeing on H, lives": len(A),
            "meals per 1k (mean, sd)": {"A": [round(float(f(A[:, 0])), 2) for f in (np.mean, lambda v: v.std(ddof=1))], "B": [round(float(f(B[:, 0])), 2) for f in (np.mean, lambda v: v.std(ddof=1))]},
            "starvations per 100k (mean, sd)": {"A": [round(float(f(A[:, 1])), 1) for f in (np.mean, lambda v: v.std(ddof=1))], "B": [round(float(f(B[:, 1])), 1) for f in (np.mean, lambda v: v.std(ddof=1))]},
            "p, A eats more": round(shuffle_p(A[:, 0], B[:, 0]), 4), "p, A starves less": round(shuffle_p(-A[:, 1], -B[:, 1]), 4), "B's lives above A's mean": int((B[:, 0] > A[:, 0].mean()).sum())}


def odds(draws=3000, seed=1) -> list:
    """B drawn from plain B's own lives, scaled so that A's mean over B's is the truth in the row (a seed's two numbers stay together); A from his four read lives."""
    from experiments.brain_a.a_eye import SEEN, draw
    pool, rng, rows = np.array(list(plain().values())), np.random.default_rng(seed), []
    for food, death in ((1, 1), (1.25, .8), (1.5, .67), (2, .5), (1 / 1.25, 1 / .8), (1 / 1.5, 1 / .67), (.5, 2)):
        row = {"A over B, meals": round(food, 2), "A over B, starvations": round(death, 2)}
        for rooms in (1, ROOMS):
            hits = []
            for _ in range(draws):
                am, ad = draw(rng, len(A_SEEDS), SEEN["meals"], SEEN["cv"], SEEN["starved"])
                b = pool[rng.integers(0, len(pool), (len(A_SEEDS), rooms))].mean(1)
                hits.append(rule(am, ad, b[:, 0] * SEEN["meals"] / food / pool[:, 0].mean(), b[:, 1] * SEEN["starved"] / 1.5 / death / pool[:, 1].mean())["says"][0])
            row[f"{rooms} of his rooms"] = {"A": round(hits.count("A") / draws, 3), "B": round(hits.count("B") / draws, 3), "not shown": round(hits.count("N") / draws, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


# ---- the flight
ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/research/prereg/a_vs_b_h.md"
OUT = Path("/data/jack-logs/brain_a/a_vs_b_h")
UNITS, TWIN, T_TIMING = tuple(range(1, 10)), A_SEEDS[:4], 30_000
MAX_KERNEL_H, MAX_PAGE_H, SPARE_H, PER_KERNEL, WARMUP = 4., 26., .5, 4, 5_000


class Refused(RuntimeError):
    pass


def cells(unit) -> list:
    """Units 1-8: B in the four rooms of one A seed. Unit 9: the twin. Timing: rooms no page judges."""
    if unit == "timing":
        return [("B", 4090), ("B", 4091), ("B", 4092), ("X", 4093)]
    if int(unit) not in UNITS:
        raise Refused(f"no unit {unit!r}")
    return [("X", s) for s in TWIN] if int(unit) == 9 else [("B", A_SEEDS[int(unit) - 1] + i) for i in range(ROOMS)]


def fault(r, arm, seed, decisions, gpu=True):
    """Why this record is not one whole cell, or None."""
    from experiments.forge.plate_job import due
    if not r or r.get("error") or r.get("cut") or r.get("rc") != 0:
        return "broken"
    want = dict(learner=arm, seed=seed, decisions=due(decisions), turned=ARMS[arm], mouth_eye="H", param_resets_done=sum(m < decisions for m in range(50_000, decisions, 50_000)))
    want.update({"jax_backend": "gpu"} if gpu else {})
    bad = [f"{k} {r.get(k)!r}" for k, v in want.items() if r.get(k) != v]
    return ", ".join(bad) or (None if r.get("lives") else "no lives")


def in_kernel(unit, outdir):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    f, out, t0, n = Path(outdir, "avb.json"), {}, time.time(), T_TIMING if unit == "timing" else T

    def go(c):
        q = subprocess.run([sys.executable, "-m", "experiments.a_vs_b_h", "cell", c[0], str(c[1]), str(n)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return dict(json.loads(q.stdout.strip().splitlines()[-1]), rc=q.returncode)
        except (ValueError, IndexError):
            return {"error": q.stdout[-800:], "rc": q.returncode or 1}
    with ThreadPoolExecutor(PER_KERNEL) as ex:
        jobs = {ex.submit(go, c): c for c in cells(unit)}
        for j in as_completed(jobs):
            k = "%s|%d" % jobs[j]
            out[k] = j.result()
            print(f"TIMING {k} wall {time.time() - t0:.0f} s", "ERROR " + out[k]["error"][-300:] if out[k].get("error") else "", flush=True)
            f.write_text(json.dumps({"cells": out}))


def allowed(text, unit) -> bool:
    from experiments.stage2_venue import frozen
    return frozen(text) or unit == "timing" and any(x.startswith("**TIMING GRANTED") for x in text.splitlines())


def body(unit, pin, page=None) -> str:
    """The T4 job of j24_launch's flown GPU cells (ruling 217), with this page's cells in it."""
    from experiments import j24_launch as jl
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("the pin must be a full 40-hex commit sha")
    cells(unit)
    text = page if page is not None else subprocess.run(["git", "-C", str(ROOT), "show", f"{pin}:{PREREG}"], capture_output=True, text=True).stdout
    if not allowed(text, unit):
        raise Refused(f"{PREREG} at {pin[:10]} is not FROZEN" + (" and grants no timing cell" if unit == "timing" else ""))
    job = jl._JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    first = job.index("\n", job.index("+ __PINS__, check=True)")) + 1
    return (jl._GPU_ENV + job[:first] + jl._GPU_TRIO + job[first:]).replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin)) + (
        f"from experiments.a_vs_b_h import in_kernel\nin_kernel({unit!r}, os.environ['JACK_OUT'])\nprint('DONE', flush=True)\n")


def home(unit, out=OUT) -> Path:
    return Path(out, f"avb_{unit}.json")


def check(unit, out=OUT) -> dict:
    got, n = json.loads(home(unit, out).read_text())["cells"], T_TIMING if unit == "timing" else T
    bad = [f"{a}|{s}: {w}" for a, s in cells(unit) if (w := fault(got.get(f"{a}|{s}"), a, s, n))]
    if bad:
        raise Refused(f"unit {unit} not whole: {bad}")
    return got


def price(out=OUT) -> float:
    """Hours a kernel, from the slowest timed cell: its first 5,000 decisions learn nothing, so the rest carry the cost; .15 h to set up."""
    slow = max(float(r["wall_s"]) for r in check("timing", out).values())
    return slow / (T_TIMING - WARMUP) * T / 3600 + .15


def may(out=OUT) -> float:
    if not home("timing", out).exists():
        raise Refused("not timed yet")
    h = price(out)
    if h > MAX_KERNEL_H or h * len(UNITS) > MAX_PAGE_H:
        raise Refused(f"{h:.2f} h a kernel, {h * len(UNITS):.1f} T4-h in all: over {MAX_KERNEL_H} or {MAX_PAGE_H}")
    return h


def submit(unit, pin, hours) -> dict:
    from experiments.gpu import build_job, result_json, submit as send
    sub = send(build_job(body(unit, pin)), prefer="kaggle", gpu="T4", est_hours=hours, timeout_s=int((MAX_KERNEL_H + .5) * 3600), fetch=["avb.json"], fetch_only=True)
    if "avb.json" not in sub.artifacts:
        raise Refused(f"unit {unit} did not come home: {sub.message}")
    return dict(result_json(sub, "avb.json"), pin=pin, job_id=sub.job_id)


def fly(units, pin, out=OUT, left=None, send=submit, sleep=time.sleep, now=time.time, days=9., reader=None, a_read=None) -> int:
    """One kernel at a time; the first that is not whole stops the rest. A unit is launched once: its .tried file stays."""
    from experiments.brain_a import a_eye, a_v7
    left, a_read = left or a_v7.quota_left, Path(a_read or a_eye.OUT / "read.json")
    say, end = lambda *a: print(time.strftime("%FT%TZ", time.gmtime()), *a, flush=True), now() + days * 86400
    Path(out).mkdir(parents=True, exist_ok=True)
    try:
        for u in units:
            hours = 1. if u == "timing" else may(out)
            if not home(u, out).exists():
                body(u, pin) if send is submit else None
                tried = Path(out, f"avb_{u}.tried")
                if tried.exists():
                    raise Refused(f"unit {u} was launched before and is not home; ask Kaggle, never fly it twice")
                while (h := left()) is None or h < hours + SPARE_H:
                    if now() > end:
                        raise Refused("the week never had the hours")
                    sleep(900)
                tried.write_text(time.strftime("%FT%TZ", time.gmtime()))
                say(f"unit {u}: {h} h left, launching at {hours:.2f} h")
                home(u, out).write_text(json.dumps(send(u, pin, hours)))
            check(u, out)
            say(f"HOME: {u}")
    except Refused as e:
        say("STOP:", e)
        return 1
    if units == ["timing"]:
        say(f"{price(out):.2f} h a kernel, {price(out) * len(UNITS):.1f} T4-h in all")
    elif a_read.exists():
        say("READ ONCE", json.dumps((reader or read)(), indent=1))
    else:
        say("ALL HOME; not read: J69 is not read yet")
    return 0


def judge(a_rows, b_cells, x_cells) -> dict:
    """a_rows {seed: (meals, starvations)}; b_cells, x_cells {room: (meals, starvations)}. The twin is asked first."""
    if not all(x_cells[s][0] < b_cells[s][0] for s in TWIN):
        res = {"says": "NOT READ: the twin did not fail"}
    elif len(a_rows) < MIN_PAIRS:
        res = {"says": f"NOT ANSWERED: {len(a_rows)} whole pairs, {MIN_PAIRS} needed"}
    else:
        b = {s: np.mean([b_cells[s + i] for i in range(ROOMS)], 0) for s in a_rows}
        res = rule(*([v[s][k] for s in a_rows] for v, k in ((a_rows, 0), (a_rows, 1), (b, 0), (b, 1))))
        res["by seed, A then B"] = {s: [round(float(x), 2) for x in (*a_rows[s], *b[s])] for s in a_rows}
    return dict(res, twin={s: [round(x_cells[s][0], 2), round(b_cells[s][0], 2)] for s in TWIN})


def read(out=OUT) -> dict:
    from experiments.brain_a import a_eye, a_v7
    from experiments.brain_a.a_pilot_rate_probe import probe
    once = Path(out, "read.json")
    if not allowed((ROOT / PREREG).read_text(), 1):
        raise Refused("the page is not FROZEN")
    if once.exists():
        raise Refused(f"already read: {once}")
    if not (a_eye.OUT / "read.json").exists():
        raise Refused("J69 is not read yet")
    if away := [u for u in UNITS if not home(u, out).exists()]:
        raise Refused(f"not home: {away}")
    n = {(a, s): (meals(r["lives"], LATE, T), starved(r["lives"], LATE, T)) for u in UNITS for got in [check(u, out)] for a, s in cells(u) for r in [got[f"{a}|{s}"]]}
    recs = {s: a_v7.record("eh", s) for s in A_SEEDS}
    lost = {s: w for s, r in recs.items() if (w := a_v7.fault(r, "eh", s))}
    A = {s: (probe(r)["late_rate_per_1k"], a_v7.late_starved(r["lives"])) for s, r in recs.items() if s not in lost}
    res = dict(judge(A, {s: v for (a, s), v in n.items() if a == "B"}, {s: v for (a, s), v in n.items() if a == "X"}), lost=lost, read_at=time.strftime("%FT%TZ", time.gmtime()))
    with open(once, "x") as h:
        h.write(json.dumps(res, indent=1) + "\n")
    return res


def main(a) -> int:
    if a[:1] == ["look"]:
        print(json.dumps(look(), indent=1))
    elif a[:1] == ["odds"]:
        odds()
    elif a[:1] == ["cell"]:
        from experiments.j24_launch import device_check
        dev = device_check()                                      # in the T4 job: refuses a cell that is not on the GPU
        print(json.dumps(dict(cell(a[1], int(a[2]), *map(int, a[3:4])), **{k: v for k, v in dev.items() if k == "jax_backend"})), flush=True)
    elif a[:1] == ["may"]:
        print(f"it may fly: {may():.2f} h a kernel")
    elif a[:2] == ["fly", "timing"] and len(a) == 3:
        return fly(["timing"], a[2])
    elif a[:1] == ["fly"] and len(a) == 2:
        return fly(list(UNITS), a[1])
    elif a[:1] == ["read"]:
        print(json.dumps(read(), indent=1))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refused as e:
        sys.exit(f"REFUSED: {e}")
