"""J63 (prereg/stage2_venue.md): the venue gate. Which world needs a brain? No learner runs here.

Four worlds x five hand foragers x five paired seeds x 40,000 decisions. Adults of his world:
scored-and-ineligible rulers, never a part of him.

Worlds   V0 the race's own (S2-B's world, dark spells included)     CONTROL: must FAIL the gate
         V1 V0 + sight_range 2.5 m     V2 V1 at difficulty 0.85
         V3 V1 + relocate_after_meal (every meal: foods re-laid, body moved; search, not memory)
Foragers P   told planner (`e1b_unstuck_ceiling.UnstuckPlanner`)
         R   `j24_bins_forager.BinsForager`: goes to food in sight, else wanders. No memory.
         M   R + a table of places where he saw food or ate it, and when
         M-x M with every place in the table replaced by a random one (same entries, same times)
         W   R that never looks (wanders)
Ruler    floor meals (obj0 + obj1, as every row since J20) per 1,000 decisions, dead or alive.

    python -m experiments.stage2_venue submit --pin SHA | job --pin SHA | cell W F SEED N | read
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from experiments.j24_bins_forager import N_BINS, STALL_EPS, STALL_N, BinsForager

ROOT = Path(__file__).resolve().parents[1]
PREREG = "docs/research/prereg/stage2_venue.md"
OUT = Path("/data/jack-logs/j63_venue")
SUMMARY = "stage2_venue.json"
SEEDS = (4401, 4402, 4403, 4404, 4405)
N_DEC = 40_000
SIGHT = 2.5
WORLDS = {"V0": {}, "V1": {"sight_range": SIGHT},
          "V2": {"sight_range": SIGHT, "difficulty": 0.85},
          "V3": {"sight_range": SIGHT, "relocate_after_meal": True}}
FORAGERS = ("P", "R", "M", "M-x", "W")
MERGE = 1.0        # m: two looks this close are one place
ARRIVE = 0.6       # m: he is there
DECISION_S = 0.2
FULL_REGROW_S = 66.9
HEADROOM, MEMORY, CONTROL, ALIVE, NEED = 3.0, 1.5, 1.2, 2.0, 4


def make_env(world: str, seed: int):
    """`pilot_world("S2-B", ...)`'s JackEnv, key for key, plus the venue's keys."""
    from experiments import pilot_b2 as P
    from experiments.jack_env import NEEDS_S_TRP, SPAWN_CLEAR_R, JackEnv
    c = P.arm_cfg("S2-B")
    kw = dict(difficulty=P.DIFFICULTY, reward=c["reward"], random_needs=NEEDS_S_TRP,
              random_layout=True, lazy_contact_audio=True, spawn_clear=SPAWN_CLEAR_R,
              move_cost_dial=c["move_cost_dial"],
              food_floor_only=P.PILOT_RULE["food_floor_only"],
              eye_frame=P.PILOT_RULE["eye_frame"], motor_frame=P.PILOT_RULE["motor_frame"],
              native_substep=P.PILOT_RULE["native_substep"], eye=c["eye"], paint=c["paint"],
              terminal_obs=c["terminal_obs"],
              eye_blackout=(c["eye_blackout"][0], tuple(c["eye_blackout"][1])))
    kw.update(WORLDS[world])
    return JackEnv(seed=seed, **kw)


class MemoryForager(BinsForager):
    """R with a table. He is told where HE is (an adult's odometry), never where food is: a
    place enters only by a look (bin bearing + closeness) or a meal under him. Foods are loose
    things and he shoves them about (smoke seed 4498: 3 foods left a trail of 61 places in 5,000
    decisions), so a place follows the last look at its food, and a place he reaches and finds
    bare is forgotten. A place eaten at, or that he got stuck on the way to, is left alone for one
    regrowth. Food in sight that his table says is eaten is walked past; with nothing worth
    walking to in sight he goes to the nearest remembered place, and with none, wanders as R."""

    def __init__(self, env, seed, scramble: bool = False):
        self.env = env
        self.scramble = np.random.RandomState(seed * 6553 + 37) if scramble else None
        self.regrow = int(math.ceil((env.difficulty or 1.0) * FULL_REGROW_S / DECISION_S))
        super().__init__(seed)

    def new_life(self):
        super().new_life()
        self.table = []            # {"xy": true place, "use": place acted on, "tried": decision}
        self.t = 0
        self.meals = None
        self.goal, self.goal_best, self.goal_stall = None, math.inf, 0
        self.recalls = 0

    def _entry(self, xy):
        """The table's place within MERGE of xy, or a new one (bookkeeping: true places)."""
        near = [(math.dist(e["xy"], xy), i) for i, e in enumerate(self.table)]
        if near and min(near)[0] < MERGE:
            e = self.table[min(near)[1]]
            e["xy"] = tuple(xy)                         # the food was shoved: the place follows
            if self.scramble is None:
                e["use"] = e["xy"]
            return e
        use = tuple(xy)
        if self.scramble is not None:
            legal = self.env.w.legal_spawns()
            use = tuple(float(v) for v in legal[self.scramble.randint(len(legal))])
        e = {"xy": tuple(xy), "use": use, "tried": -10 ** 9}
        self.table.append(e)
        return e

    def _unripe(self, e) -> bool:
        return self.t - e["tried"] < self.regrow

    def act(self, o):
        from experiments import eye_forager as EF
        from experiments import world_card as WC
        from experiments.fast_sim import body_yaw
        self.t += 1
        w = self.env.w
        me = tuple(float(v) for v in w.data.xpos[w.rover_bid][:2])
        yaw = body_yaw(w)
        n = self.env._meals()
        if self.meals is not None and n > self.meals:
            self._entry(me)["tried"] = self.t
        self.meals = n
        o = np.array(o, dtype=float)
        looks = []                                      # (bin, place, table entry)
        for j in np.flatnonzero(o[:N_BINS] > 0.0):
            r, az = (1.0 - o[j]) * 8.0, 2 * math.pi * j / N_BINS + yaw
            p = (me[0] + r * math.cos(az), me[1] + r * math.sin(az))
            looks.append((j, p, self._entry(p)))
        for j, p, _ in looks:                           # his table says it is eaten: walk past
            if any(self._unripe(e) and math.dist(e["use"], p) < MERGE for e in self.table):
                o[j] = 0.0
        if o[:N_BINS].max() > 0.0 or self.ignore_food:
            self.goal = None
            was = self.ignore_food
            j = int(np.argmax(o[:N_BINS]))
            a = super().act(o)                          # R, on the food worth walking to
            if self.ignore_food and not was:            # R just gave up on it: not worth it now
                for k, _, e in looks:
                    if k == j:
                        e["tried"] = self.t
            return a
        return self._recall(o, me, yaw, EF, WC)

    def _recall(self, o, me, yaw, EF, WC):
        if self.goal is not None and self._unripe(self.goal):
            self.goal = None
        if self.goal is None:
            ripe = [e for e in self.table if not self._unripe(e)]
            if not ripe:
                return super().act(o)                   # nothing remembered: R's wander
            self.goal = min(ripe, key=lambda e: math.dist(e["use"], me))
            self.goal_best, self.goal_stall = math.inf, 0
            self.recalls += 1
        d = math.dist(self.goal["use"], me)
        if d < self.goal_best - 8.0 * STALL_EPS:
            self.goal_best, self.goal_stall = d, 0
        else:
            self.goal_stall += 1
        if d < ARRIVE:                                  # food keeps its look, eaten or not:
            self.table = [e for e in self.table if e is not self.goal]   # none seen: not here
            self.goal = None
            return super().act(o)
        if self.goal_stall >= STALL_N:                  # stuck on the way: try later
            self.goal["tried"] = self.t
            self.goal = None
            return super().act(o)
        self.wander_left = 0
        g = self.goal["use"]
        return EF.a_set(WC.NEUTRAL.copy(), math.atan2(g[1] - me[1], g[0] - me[0]) - yaw)


class BlindForager(BinsForager):
    def act(self, o):
        return super().act(np.zeros(N_BINS))


def make_forager(name: str, env, seed: int):
    if name == "P":
        from experiments.e1b_unstuck_ceiling import UnstuckPlanner
        return UnstuckPlanner(env, seed)
    if name in ("M", "M-x"):
        return MemoryForager(env, seed, scramble=name == "M-x")
    return {"R": BinsForager, "W": BlindForager}[name](seed)


def run_cell(world: str, forager: str, seed: int, n_dec: int = N_DEC) -> dict:
    """e1b's life loop: lives as they come until n_dec decisions are lived in all."""
    t0 = time.process_time()
    env = make_env(world, seed)
    o, info = env.reset(seed=seed)
    pol = make_forager(forager, env, seed)
    lives, total = [], 0
    while total < n_dec:
        pol.new_life()
        ate0, n, cause, term = dict(info["ate_total"]), 0, "unfinished", False
        while total + n < n_dec:
            o, _, term, _, info = env.step(pol.act(o))
            n += 1
            if term:
                cause = info["death_cause"]
                break
        ate = {k: v - ate0.get(k, 0) for k, v in info["ate_total"].items()}
        lives.append({"decisions": n, "cause": cause, "all_meals": int(sum(ate.values())),
                      "floor_meals": int(ate.get("obj0", 0) + ate.get("obj1", 0)),
                      "recalls": int(getattr(pol, "recalls", 0))})
        total += n
        if term:
            o, info = env.reset()
    return {"world": world, "forager": forager, "seed": seed, "decisions": total, "lives": lives,
            "per_1k": 1000 * sum(x["floor_meals"] for x in lives) / total,
            "all_per_1k": 1000 * sum(x["all_meals"] for x in lives) / total,
            "deaths": sum(x["cause"] != "unfinished" for x in lives),
            "recalls": sum(x["recalls"] for x in lives),
            "cpu_s": round(time.process_time() - t0, 1)}


def all_cells() -> list:
    return [(w, f, s) for s in SEEDS for w in WORLDS for f in FORAGERS]


def in_kernel(outdir: str, workers: int) -> dict:
    """Runs on Kaggle: every cell its own process, results streamed; an error is a record."""
    import subprocess
    todo, live, out, t0 = all_cells(), [], {}, time.time()
    while todo or live:
        while todo and len(live) < workers:
            c = todo.pop(0)
            live.append((c, subprocess.Popen(
                [sys.executable, "-m", "experiments.stage2_venue", "cell", *map(str, c),
                 str(N_DEC)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        time.sleep(2)
        for item in list(live):
            c, p = item
            if p.poll() is None:
                continue
            live.remove(item)
            txt, key = p.stdout.read(), "|".join(map(str, c))
            try:
                out[key] = json.loads(txt.strip().splitlines()[-1])
            except (ValueError, IndexError):
                out[key] = {"error": txt[-800:], "rc": p.returncode}
            print(f"TIMING {len(out)}/100 {key} cpu {out[key].get('cpu_s')} s, wall "
                  f"{time.time() - t0:.0f} s", flush=True)
            Path(outdir, SUMMARY).write_text(json.dumps({"cells": out}))
    return out


# ---- the gate -----------------------------------------------------------------------------------
class Refused(RuntimeError):
    pass


def judge(cells: dict) -> dict:
    """cells {(world, forager, seed): per_1k}. A clause holds on a world iff on >= 4 of 5 seeds."""
    out = {}
    for w in WORLDS:
        v = lambda f, s: cells[(w, f, s)]
        n = {"a": sum(v("P", s) > 0 and v("P", s) >= HEADROOM * v("R", s) for s in SEEDS),
             "b": sum(v("M", s) > 0 and v("M", s) >= MEMORY * v("R", s) for s in SEEDS),
             "b_control": sum(v("M-x", s) < CONTROL * v("R", s) for s in SEEDS),
             "c": sum(v("R", s) > 0 and v("R", s) >= ALIVE * v("W", s) for s in SEEDS)}
        ok = {k: x >= NEED for k, x in n.items()}
        out[w] = {"seeds": n, "a": ok["a"], "b": ok["b"] and ok["b_control"], "c": ok["c"],
                  "mean": {f: round(float(np.mean([v(f, s) for s in SEEDS])), 3) for f in FORAGERS}}
        # V3 is read for (a) and (c) only and cannot be the venue alone
        out[w]["passes"] = None if w == "V3" else bool(out[w]["a"] and out[w]["b"] and out[w]["c"])
    broken = out["V0"]["passes"]
    venue = [] if broken else [w for w in ("V1", "V2") if out[w]["passes"]]
    beats = any(out[w]["mean"]["M"] > out[w]["mean"]["R"] for w in WORLDS)
    return {"worlds": out, "gate_broken": broken, "venues": venue, "memory_beats_R_anywhere": beats}


def load(f: Path) -> dict:
    raw = json.loads(Path(f).read_text())["cells"]
    out, bad = {}, []
    for w, fo, s in all_cells():
        r = raw.get(f"{w}|{fo}|{s}")
        if not r or r.get("error") or r.get("decisions") != N_DEC \
                or (r["world"], r["forager"], r["seed"]) != (w, fo, s):
            bad.append(f"{w}|{fo}|{s}")
            continue
        out[(w, fo, s)] = r["per_1k"]
    if bad:
        raise Refused(f"{len(bad)} of 100 cells not whole: {bad[:6]}")
    # P and W never look, so shorter sight must change nothing for them: V1 == V0 exactly
    moved = [(fo, s) for fo in ("P", "W") for s in SEEDS if out[("V0", fo, s)] != out[("V1", fo, s)]]
    if moved:
        raise Refused(f"sight_range moved a forager that does not look: {moved}")
    return out


def frozen(text: str) -> bool:
    for line in text.splitlines():
        if line.startswith("**STATUS:"):
            return line.startswith("**STATUS: FROZEN")
    return False


def read(out: Path = OUT, prereg: Path = ROOT / PREREG, summary: str = SUMMARY, loader=None,
         judger=None) -> dict:
    """`summary`, `loader`, `judger`: the V6 gate reads by the same once-only door."""
    import os
    if not frozen(Path(prereg).read_text()):
        raise Refused("prereg is not FROZEN")
    once = Path(out) / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    if not (Path(out) / summary).exists():
        raise Refused("not home")
    res = (judger or judge)((loader or load)(Path(out) / summary))
    res["read_at"] = time.strftime("%FT%TZ", time.gmtime())
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    return res


def show(r: dict) -> None:
    for w, x in r["worlds"].items():
        print(f"{w}: floor meals per 1k {x['mean']}  seeds {x['seeds']}  "
              f"(a) {x['a']} (b) {x['b']} (c) {x['c']} -> passes {x['passes']}")
    print(f"gate broken (V0 passes): {r['gate_broken']}; venues: {r['venues'] or 'NONE'}; "
          f"M beats R somewhere: {r['memory_beats_R_anywhere']}", flush=True)


def body(pin: str, prereg: str = PREREG, module: str = "experiments.stage2_venue") -> str:
    import subprocess
    from experiments.j24_launch import _JOB
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40:
        raise Refused("--pin must be a full sha")
    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{pin}:{prereg}"],
                          capture_output=True, text=True).stdout
    if not frozen(text):
        raise Refused(f"{prereg} at {pin[:10]} is not FROZEN")
    head = _JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    return head.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin)) + (
        f"from {module} import in_kernel\n"
        "in_kernel(os.environ['JACK_OUT'], os.cpu_count())\n"
        "print('DONE', flush=True)\n")


def main(argv) -> int:
    import argparse
    if argv[:1] == ["cell"]:
        w, f, s, n = argv[1:5]
        print(json.dumps(run_cell(w, f, int(s), int(n))), flush=True)
        return 0
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["job", "submit", "read"])
    p.add_argument("--pin")
    a = p.parse_args(argv)
    if a.cmd == "job":
        print(body(a.pin))
        return 0
    try:
        if a.cmd == "submit":
            from experiments.gpu import build_job, result_json, submit
            if (OUT / SUMMARY).exists():
                raise Refused("already home")
            sub = submit(build_job(body(a.pin)), prefer="kaggle-cpu", est_hours=3.0,
                         timeout_s=int(9.5 * 3600), fetch=[SUMMARY], fetch_only=True)
            if SUMMARY not in sub.artifacts:
                print("VENUE KERNEL FAILED:", sub.message, flush=True)
                return 1
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / SUMMARY).write_text(json.dumps(result_json(sub, SUMMARY)))
            print("HOME", sub.job_id, flush=True)
        show(read())
    except Refused as e:
        print("REFUSED:", e, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
