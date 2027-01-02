"""J71, the eaten plate: arms, Kaggle job, timing cell and read-once door for BOTH drafts (prereg/ripe_look.md, prereg/own_mark.md). Nothing is decided here:
a page flies only when it reads FROZEN at the pin, its timing cell only when the page carries a line that starts "**TIMING GRANTED" (ruling 296 granted neither).
Page hold (J73) flies from the same runner.

  page three = ripe_look.md   D today | S the world's true sign | X the false sign
  page four  = own_mark.md    Z today | S the world's true sign | O his own mark | F the false mark; all four carry 16 added numbers (zeros in Z and S), so one size of net
Every arm: forge round 4's B + K1 in its room, born_free=True, 300,000 decisions, seeds 1721-1740; one seed's arms share one kernel, so 20 kernels for either page.
  page hold  = hold.md        H one choice lasts HOLD["H"] decisions | B today | X HOLD["X"], which must not help (ruling 306); seeds 1741-1760, the look and the senses are today's (experiments/hold.py)
  page predicts = r6_predicts.md  P own encoder taught to predict | E the same encoder untaught | B today | C round 4's plain variation; seeds 1781-1800 (J74, experiments/predicts.py)
  page predicts2 = r6_predicts2.md  the same four arms, all on turned memories (J77, ruling 319); seeds 1901-1917, so 17 units
  page ways  = two_ways.md    S today | O a coin gives his self-taught mover a quarter of the turns | F the same, its choice taught wrongly | A that mover alone, no brain B; seeds 1761-1780 (J75)
  page ways2 = two_ways_seat.md  T the seat (B + K1 + turned) | G + a quarter of the turns to his self-taught mover | W its choice taught wrongly | N its way of getting there taught wrongly; seeds 1961-1977
  page again = own_mark_again.md  page four's arms and rule on the seat's new learner, B + K1 + turned memories (ruling 303); the marks turn with his eye; seeds 1821-1837, so 17 units (ruling 317)
  page few   = few_senses.md  G all his senses (today) | N no ear, touch or motion from birth | W those three false | M motion, no ear or touch; the same learner; seeds 1841-1857, 17 units (again's price)
Four: O is judged (over Z and F). S against Z, and O against S, are printed beside and decide nothing: S has no false twin on that page.
  page eyes  = own_eye.md     D the eye he learns wholly by himself, memories turned | B the labelled eye, the seat | U D's eye, memories not turned, which must not keep up; seeds 1941-1952, 12 units (experiments/own_eye.py)
  page sign  = sign_shown.md  page three's arms and rule on the seat's new learner (J76, ruling 318); seeds 1881-1892, so 12 units
    python -m experiments.lab_turned_learn submit pl-PAGE-UNIT PIN      UNIT = 1..20 (again, few, predicts2: 1..17; sign, eyes: 1..12) | timing (that name, because every seat counter already counts it)
    python -m experiments.forge.plate_job cell PAGE ARM SEED [DECISIONS] | timing PAGE | may PAGE | read PAGE | odds hold | odds predicts | odds ways | odds again | odds few | odds sign | odds predicts2
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiments import ripe_page as P

PAGES = {"three": dict(prereg="docs/research/prereg/ripe_look.md", arms=("D", "S", "X"), judged=("S", "D", "X")),
         "four": dict(prereg="docs/research/prereg/own_mark.md", arms=("Z", "S", "O", "F"), judged=("O", "Z", "F")),
         "hold": dict(prereg="docs/research/prereg/hold.md", arms=("H", "B", "X"), judged=("H", "B", "X"), seeds=tuple(range(1741, 1761)), timing_seed=1740),
         "predicts": dict(prereg="docs/research/prereg/r6_predicts.md", arms=("P", "E", "B", "C"), judged=("P", "B", "E"), seeds=tuple(range(1781, 1801)), timing_seed=1801, timing_T=20_000),
         "predicts2": dict(prereg="docs/research/prereg/r6_predicts2.md", arms=("P", "E", "B", "C"), judged=("P", "B", "E"), seeds=tuple(range(1901, 1918)), timing_seed=1918, timing_T=20_000),
         "ways": dict(prereg="docs/research/prereg/two_ways.md", arms=("S", "O", "F", "A"), judged=("O", "S", "F"), seeds=tuple(range(1761, 1781)), timing_seed=1810, timing_T=20_000),
         "ways2": dict(prereg="docs/research/prereg/two_ways_seat.md", arms=("T", "G", "W", "N"), judged=("G", "T", "N"), seeds=tuple(range(1961, 1978)), timing_seed=1978, timing_T=20_000),
         "again": dict(prereg="docs/research/prereg/own_mark_again.md", arms=("Z", "S", "O", "F"), judged=("O", "Z", "F"), seeds=tuple(range(1821, 1838)), timing_seed=1820, timing_T=20_000),
         "few": dict(prereg="docs/research/prereg/few_senses.md", arms=("G", "N", "W", "M"), judged=("G", "N", "W"), seeds=tuple(range(1841, 1858)), timing_seed=1861, timing_T=20_000),
         "sign": dict(prereg="docs/research/prereg/sign_shown.md", arms=("D", "S", "X"), judged=("S", "D", "X"), seeds=tuple(range(1881, 1893)), timing_seed=1893, timing_T=20_000),
         "eyes": dict(prereg="docs/research/prereg/own_eye.md", arms=("D", "B", "U"), judged=("D", "B", "U"), seeds=tuple(range(1941, 1953)), timing_seed=1953, timing_T=20_000)}
GIVEN = {"G": "all", "N": "none", "W": "false", "M": "motion"}  # page few: ear, touch and motion as they are, blank, false, or motion alone
PREDICTS = ("predicts", "predicts2")
TURNED = ("again", "few", "sign", "predicts2", "eyes", "ways2")                              # pages on the learning-rule seat of 01-01: B + K1 + turned memories
OWN_EYE, UNTURNED = {"eyes": ("D", "U")}, {"eyes": ("U",)}      # page eyes: who sees by the eye he learns himself, whose memories stay as lived
WAYS, WAYS_TURN, WAYS_SHARE = {"O": "choice", "F": "shuffled", "A": "alone"}, 128, .25      # page ways (J75, ruling 312)
WAYS2 = {"G": "choice", "W": "shuffled", "N": "lame"}         # page ways2: the same coin and turn
LEARNER = {"C": "R4-C5"}                                       # page predicts: the charter's plain variation; every other arm is BRAIN
HOLD = {"H": 4, "X": 64}                                       # page hold (J73): decisions one choice lasts; B chooses every decision. X = 64: ruling 306
X_TIMED = 16                                                   # the timing cell flew X at 16 (pin 55188ef8), with the same updates a decision: its price stands (306)
SIGN = {"S": "true", "X": "false"}                             # the world's look; every other arm lives in today's
SIGNED = ("three", "four", "again", "sign")                    # the pages whose S and X mean that. Until 01-02 page hold's X (a push held 64) took the false sign by its letter: hold.md says so
SHOWN = ()                                                     # pages whose EVERY arm lives in the room that shows the empty plate. J76 says yes -> the sitting names them here, before the page's timing
MARK = {"Z": "zero", "S": "zero", "O": "own", "F": "false"}    # pages four and again
MARKED = ("four", "again")
BRAIN, T, SEEDS = "R4-BK1", P.T, P.SEEDS
LIMITS = {"ways": (9., 150.), "again": (9., 120.), "few": (9., 120.), "sign": (9., 90.), "predicts2": (9., 140.), "eyes": (9., 108.), "ways2": (9., 120.)}                                  # hours a kernel, kernel-hours the page: stamped before its price was known, so no unit flies unpriced or dearer
T_TIMING, SEED_TIMING = 30_000, 1720                           # a seed no page judges
OUT = Path("/data/jack-logs/j71")
CHUNK = 32                                                     # he learns every 32 decisions: a life ends on the next multiple


class Refused(RuntimeError):
    pass


def seeds(page) -> tuple:
    return PAGES[page].get("seeds", SEEDS)


def units(page) -> tuple:
    return tuple(range(1, len(seeds(page)) + 1))


def look_of(page, arm):
    return "true" if page in SHOWN else SIGN.get(arm) if page in SIGNED else None


def own_eye(page, arm) -> bool:
    return arm in OWN_EYE.get(page, ())


def mover(page, arm):
    """What his self-taught mover is in this arm (two_ways.py's mode), or None."""
    return {"ways": WAYS, "ways2": WAYS2}.get(page, {}).get(arm)


def turns(page, arm) -> bool:
    return page in TURNED and arm not in UNTURNED.get(page, ())


def plan(page, unit) -> dict:
    if page not in PAGES:
        raise Refused(f"no page {page!r}")
    if unit == "timing":
        return dict(page=page, T=PAGES[page].get("timing_T", T_TIMING), cells=[(a, PAGES[page].get("timing_seed", SEED_TIMING)) for a in PAGES[page]["arms"]])
    if not str(unit).isdigit() or int(unit) not in units(page):
        raise Refused(f"no unit {unit!r}")
    return dict(page=page, T=T, cells=[(a, seeds(page)[int(unit) - 1]) for a in PAGES[page]["arms"]])


def due(decisions) -> int:
    return -(-int(decisions) // CHUNK) * CHUNK


def redraws(marks, decisions) -> list:
    """K1's marks below the run's own end. A mark AT the end (300,000 here) would redraw the nets after the last decision and save a newborn (scout, 12-28).
    No decision is lived after it, so meals and starvations cannot differ. A run shorter than the first mark keeps that one, which never comes."""
    return [m for m in marks if m < decisions] or list(marks[:1])


def _outer():
    from experiments.pilot_b import _Wrapper

    class Plates(_Wrapper):
        """Counts, by half of the run, whether the nearest floor food that LOOKS like food to him feeds him, and on how many looks a mark is shown. Reads only; draws nothing, changes nothing."""

        def __init__(self, env, half):
            super().__init__(env)
            self.half, self.n, self.looks, self.ready, self.shown = half, 0, [0, 0], [0, 0], [0, 0]
            self.sign = np.zeros((2, 2, 2), int)               # by half: food-decisions [marked as eaten?][regrowing in truth?]

        FORWARD_SET = ("_pending_obs", "_truncated", "_died")

        def __getattr__(self, name):
            if name == "env" or name.startswith("__"):
                raise AttributeError(name)
            return getattr(self.env, name)

        def __setattr__(self, name, value):
            if name in Plates.FORWARD_SET:
                setattr(self.env, name, value)
            else:
                super().__setattr__(name, value)

        def reset(self, **kw):
            return self.env.reset(**kw)

        def step(self, action):
            out = self.env.step(action)
            je = self.env.unwrapped
            w, d = je.w, je.w.drives
            gid = {int(d._food[f][0]): f for f in je.floor_foods}
            look = w.__dict__.get("_ripe_look")
            eaten = look.marked() if look is not None and look.mode == "true" else {}     # "false" draws when asked, so it is never asked here
            if look is not None and look.mode == "false":
                eaten = {f: d.t < look.until[f] for f in look.foods}
            hit = [(x, gid[int(g)]) for x, g in zip(w._row_dist, w._row_gid) if int(g) in gid and 0 <= x <= 8.0 and not eaten.get(gid[int(g)])]
            h = int(self.n >= self.half)
            for f in je.floor_foods:
                self.sign[h, int(bool(eaten.get(f))), int(d.t < d._respawn_at[f])] += 1
            self.shown[h] += bool(len(out[0]) > 122 and out[0][122:].any())
            if hit:
                self.looks[h] += 1
                self.ready[h] += bool(d.t >= d._respawn_at[min(hit)[1]])
            self.n += 1
            return out
    return Plates


def dress(own_make, page, arm, decisions, holder):
    """pilot_b2.make_world -> the arm's world. born_free everywhere; the sign is the world's, the mark is worn outside it."""
    if arm not in PAGES[page]["arms"]:
        raise Refused(f"no arm {arm!r} on page {page}")

    def make(seed, *a, room=None, **k):
        more = dict(room or {}, born_free=True, **({"ripe_look": look_of(page, arm)} if look_of(page, arm) else {}))
        env = own_make(seed, *a, room=more, **k)
        je = env.unwrapped
        if not je.born_free or je.ripe_look != look_of(page, arm):
            raise Refused("the world did not take the arm")
        if page in MARKED:
            from experiments.own_mark import OwnMark
            env = OwnMark(env, MARK[arm], seed)
        if mover(page, arm):
            from experiments.two_ways import TwoWays
            env = holder["two"] = TwoWays(env, mover(page, arm), seed, share=WAYS_SHARE, turn=WAYS_TURN, half=decisions // 2)
        if page == "few":
            from experiments.few_senses import GivenSenses
            env = holder["given"] = GivenSenses(env, GIVEN[arm], seed)
        env = holder["w"] = _outer()(env, decisions // 2)
        return env
    return make


def beside(measure, m) -> dict:
    """A number printed beside never costs a lived life: if it cannot be taken, the record says why and the seed drops out of `critics`, which prints how many it used."""
    try:
        return measure(m)
    except Exception as e:                                     # 12-30: twenty lives of 300,000 decisions were lost to one ValueError here
        return dict(looks=None, share=None, agree=None, not_taken=repr(e)[:200])


def keep_brain(keep, name, m):
    """His nets with the scales of his senses, or neither (S53). True, or why not: a save that fails never costs the lived life, and timing() refuses a page that cannot.
    actor_NAME.npz holds the scales, and a plain actor's layers too; an actor of another shape (page predicts2, P and E) is in brain_NAME.zip only."""
    from experiments import watch_b as W
    try:
        venv = m.get_vec_normalize_env()
        s = W.scales(venv)
        try:
            s = W.snapshot(m, venv)
        except ValueError:                                     # not the plain actor
            pass
        np.savez(Path(keep, f"actor_{name}.npz"), **s)
        m.save(str(Path(keep, f"brain_{name}.zip")))
        return True
    except Exception as e:
        return repr(e)[:200]


def cell(page, arm, seed, decisions=T, keep=None) -> dict:
    from experiments import pilot_b as b, pilot_b2 as b2
    R, h, made, own_make, own_b, own_cfg, own_lives = b2.PILOT_RULE, {}, [], b2.make_world, b.make_b, b2.arm_cfg, b.PilotLives
    own_run, own_replay = b.run_b, b._replay_kw
    make_b = own_b
    if page == "hold":
        from experiments import hold as held
        if arm in HOLD:
            make_b, b.PilotLives = held.held_make_b(own_b, HOLD[arm]), held.held_lives(HOLD[arm])
    if page in PREDICTS and arm in "PE":
        from experiments import predicts as X
        make_b = X.make(own_b, X.WEIGHT if arm == "P" else 0)

    if page == "ways" and arm in WAYS:
        from experiments import two_ways as TW
        if arm == "A":
            b.run_b = TW.run_alone
        else:
            make_b = TW.remembering(own_b)
    if turns(page, arm):
        from experiments.lab_turned_learn import TurnedReplay as Memory
        if own_eye(page, arm):
            from experiments.own_eye import TurnedRays as Memory
        if mover(page, arm):
            from experiments.two_ways import PushedTurned as Memory
        b._replay_kw = lambda name, size, s: {"replay_buffer_class": Memory, "replay_buffer_kwargs": {"turn_seed": int(s), "marks": page in MARKED}}

    def catch(*a, **k):
        made.append(make_b(*a, **k))
        return made[-1]
    b2.make_world, b.make_b = dress(own_make, page, arm, decisions, h), catch
    eye = {}
    if own_eye(page, arm):
        from experiments.own_eye import EYE as eye
    b2.arm_cfg = lambda a: {**own_cfg(a), "param_resets": redraws(own_cfg(a)["param_resets"], decisions), **eye}
    try:
        r = b2.run_pilot_cell(LEARNER.get(arm, BRAIN) if page in PREDICTS else BRAIN, seed, R["food_floor_only"], T=decisions, eye_frame=R["eye_frame"], motor_frame=R["motor_frame"], native_substep=R["native_substep"])
    finally:
        b2.make_world, b.make_b, b2.arm_cfg, b.PilotLives, b.run_b, b._replay_kw = own_make, own_b, own_cfg, own_lives, own_run, own_replay
    r.pop("trace", None)
    w = h["w"]
    r.update(page=page, plate=arm, born_free=True, senses=int(w.observation_space.shape[0]), looks_with_food=w.looks, nearest_feeds=w.ready, looks_with_a_mark=w.shown)
    if page == "hold":
        m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
        r.update(hold=HOLD.get(arm, 1), updates=int(m._n_updates), gap=beside(held.gap, m))
    if page in PREDICTS:
        m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
        r.update(weight=getattr(m, "weight", None), updates=int(m._n_updates), latent=dict(X.probe(m), pulls=X.pulls(m)) if arm in "PE" else None)
    if mover(page, arm):
        two = h["two"]
        r.update(two_ways=two.mode, turn=two.turn, turns=two.turns, late_turns=two.late, fed=two.fed, trips=two.me.trips, effort=two.me.effort.tolist())
    if page == "few":
        r["given"] = h["given"].record()
    if page == "sign" or page in SHOWN:
        r["sign"] = dict(look=w.unwrapped.ripe_look, food_decisions=w.sign.tolist())
    if page in TURNED:                                         # read off the learner that lived, not off the page's name
        m = made[-1][0] if isinstance(made[-1], tuple) else made[-1]
        q = getattr(m, "replay_buffer", None)
        r.update(turned=bool(getattr(q, "push", False) and not getattr(q, "still", True)), marks_turned=bool(getattr(q, "marks", False)))
        if page in OWN_EYE:
            r["ray_decoder"] = "front" in m.policy.actor_state.params["params"] and "front" in m.policy.qf_state.params["params"]
    if keep:
        r["kept"] = keep_brain(keep, f"{page}_{arm}_{seed}", made[-1][0] if isinstance(made[-1], tuple) else made[-1]) if made else True
        if mover(page, arm):
            from experiments.lab_own_choice import keep as keep_mover
            keep_mover(h["two"].me, str(Path(keep, f"mover_{page}_{arm}_{seed}.pt")))
    return r


def toys(page, unit) -> list:
    """The known answer flies in page hold's timing kernel, after the cells that are timed."""
    from experiments.hold import TOY_HOLDS, TOY_SEEDS
    return [("toy", k, s) for k in TOY_HOLDS for s in TOY_SEEDS] if page == "hold" and unit == "timing" else []


def in_kernel(page, unit, outdir):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    p, out, t0 = plan(page, unit), {}, time.time()
    f = Path(outdir, "plate.json")

    def go(c):
        q = subprocess.run([sys.executable, "-m", "experiments.hold", "toy", *map(str, c[1:])] if c[0] == "toy" else
                           [sys.executable, "-m", "experiments.forge.plate_job", "cell", page, c[0], str(c[1]), str(p["T"])],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            return dict(json.loads(q.stdout.strip().splitlines()[-1]), rc=q.returncode)
        except (ValueError, IndexError):
            return {"error": q.stdout[-800:], "rc": q.returncode or 1}
    with ThreadPoolExecutor(4) as ex:
        for batch in (p["cells"], toys(page, unit)):          # the timed cells fly alone, as a unit of the page does; the toys used to share the machine with them
            jobs = {ex.submit(go, c): c for c in batch}
            for j in as_completed(jobs):
                k = "|".join(map(str, jobs[j]))
                out[k] = j.result()
                print(f"TIMING {k} wall {time.time() - t0:.0f} s", "ERROR " + out[k]["error"][-300:] if out[k].get("error") else "", flush=True)
                f.write_text(json.dumps({"cells": out}))


def allowed(text: str, unit) -> bool:
    from experiments.stage2_venue import frozen
    return frozen(text) or (unit == "timing" and any(x.startswith("**TIMING GRANTED") for x in text.splitlines()))


def body(page, unit, pin) -> str:
    from experiments.j24_launch import REPO, _JOB
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40 or any(c not in "0123456789abcdef" for c in pin):
        raise Refused("the pin must be a full 40-hex commit sha")
    plan(page, unit)
    prereg = PAGES[page]["prereg"]
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{prereg}"], capture_output=True, text=True).stdout
    if not allowed(text, unit):
        raise Refused(f"{prereg} at {pin[:10]} is not FROZEN" + (" and grants no timing cell" if unit == "timing" else ""))
    head = _JOB.split("assert hashlib.sha256(open(__PREREG__")[0]
    return head.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__PIN__", repr(pin)) + (
        "from experiments.forge.plate_job import in_kernel\n"
        f"in_kernel({page!r}, {str(unit)!r}, os.environ['JACK_OUT'])\n"
        "print('DONE', flush=True)\n")


def home(page, unit) -> Path:
    return OUT / page / f"plate_{unit}.json"


def submit(page, unit, pin) -> int:
    from experiments.gpu import build_job, result_json, submit as send
    b = body(page, unit, pin)
    if home(page, unit).exists():
        raise Refused("already home")
    if unit != "timing":
        may(page)
    sub = send(build_job(b), prefer="kaggle-cpu", est_hours=1.0 if unit == "timing" else 6.0, timeout_s=11 * 3600, fetch=["plate.json"], fetch_only=True)
    if "plate.json" not in sub.artifacts:
        print("KERNEL FAILED:", sub.message, flush=True)
        return 1
    home(page, unit).parent.mkdir(parents=True, exist_ok=True)
    home(page, unit).write_text(json.dumps(dict(result_json(sub, "plate.json"), pin=pin, job_id=sub.job_id)))
    print("HOME", sub.job_id, flush=True)
    return 0


def fault(r, page, arm, seed, decisions, hold=None):
    """Why this record is not one whole cell of its arm, or None. A hold cut by death moves the clock off the 32s, so a held run ends anywhere from the decisions asked
    to one block later: only an unheld one must end on the 32."""
    hold = hold or HOLD.get(arm, 1)
    if not r or r.get("error") or r.get("cut") or r.get("rc") != 0:
        return "broken"
    if (r.get("page"), r.get("plate"), r.get("seed"), r.get("born_free")) != (page, arm, seed, True):
        return "another cell"
    whole = decisions <= (r.get("decisions") or 0) < decisions + max(CHUNK, hold) if page == "hold" and arm in HOLD else r.get("decisions") == due(decisions)
    if not whole or not r.get("lives"):
        return f"{r.get('decisions')} decisions of {due(decisions)}"
    if r.get("senses") != (138 if page in MARKED else 1194 if own_eye(page, arm) else 122):
        return f"{r.get('senses')} senses"
    if page in SHOWN and not_shown(r.get("sign"), "true"):
        return not_shown(r.get("sign"), "true")
    if page not in SHOWN and page not in SIGNED and (r.get("sign") or {}).get("look"):
        return "he lived in the room that shows the empty plate; this page is not in SHOWN"
    if page == "hold" and (r.get("hold") != hold or sum(x["decisions"] for x in r["lives"]) != r["decisions"] or "gap" not in r
                           or r.get("param_resets_done") != sum(m < decisions for m in range(50_000, decisions, 50_000))):
        return f"hold {r.get('hold')}, {r.get('param_resets_done')} redraws, or a clock that is not decisions lived"
    if page in PREDICTS and (r.get("pilot_arm") != LEARNER.get(arm, BRAIN) or r.get("weight") != {"P": 10.0, "E": 0.0}.get(arm)
                               or r.get("param_resets_done") != sum(m < decisions for m in range(50_000, decisions, 50_000)) or (arm in "PE") != bool(r.get("latent"))):
        return f"learner {r.get('pilot_arm')}, weight {r.get('weight')}, {r.get('param_resets_done')} redraws"
    if page == "predicts2" and (r.get("turned") is not True or r.get("marks_turned") is not False):
        return f"turned {r.get('turned')}, marks turned {r.get('marks_turned')}"
    if page == "ways2" and (r.get("turned") is not True or r.get("marks_turned") is not False):
        return f"turned {r.get('turned')}, marks turned {r.get('marks_turned')}"
    if page in ("ways", "ways2"):
        return ways_fault(r, page, arm, decisions)
    if page == "again" and (r.get("turned") is not True or r.get("marks_turned") is not True
                            or r.get("param_resets_done") != sum(m < decisions for m in range(50_000, decisions, 50_000))):
        return f"turned {r.get('turned')}, marks turned {r.get('marks_turned')}, {r.get('param_resets_done')} redraws"
    if page == "few":
        from experiments.few_senses import fault as not_given
        if r.get("turned") is not True or r.get("marks_turned") is not False or r.get("param_resets_done") != sum(m < decisions for m in range(50_000, decisions, 50_000)):
            return f"turned {r.get('turned')}, marks turned {r.get('marks_turned')}, {r.get('param_resets_done')} redraws"
        return not_given(r.get("given"), GIVEN[arm])
    if page == "sign":
        return sign_fault(r, arm, decisions)
    if page in OWN_EYE:
        got = tuple(r.get(k) for k in ("turned", "marks_turned", "ray_decoder", "eye", "paint", "param_resets_done"))
        want = (turns(page, arm), False, own_eye(page, arm), *(("row128", "namebits") if own_eye(page, arm) else ("bins16", "kind")), sum(m < decisions for m in range(50_000, decisions, 50_000)))
        return None if got == want else f"turned, marks, ray decoder, eye, paint, redraws: {got}, not {want}"
    return None


def sign_fault(r, arm, decisions):
    if r.get("turned") is not True or r.get("marks_turned") is not False or r.get("param_resets_done") != sum(m < decisions for m in range(50_000, decisions, 50_000)):
        return f"turned {r.get('turned')}, marks turned {r.get('marks_turned')}, {r.get('param_resets_done')} redraws"
    why = not_shown(r.get("sign"), SIGN.get(arm))
    return why and why.replace("the sign shown is not the room's", f"the sign shown is not arm {arm}'s")


def not_shown(s, look):
    """Why this life did not see the plates as `look` shows them (None, "true", "false"), or None."""
    s = s or {}
    n = np.array(s.get("food_decisions") or np.zeros((2, 2, 2), int)).sum(0)
    if s.get("look") != look or not n.sum():
        return f"look {s.get('look')}"
    if {None: n[1].any(), "true": n[0, 1] or n[1, 0], "false": False}[look]:
        return f"the sign shown is not the room's: {n.tolist()}"
    return None


def signs(rows) -> dict:
    """How much was marked and how true the marks were, over the late half: share of food-time marked, regrowing in truth, and regrowing among the marked and the unmarked."""
    n = np.sum([r["sign"]["food_decisions"][1] for r in rows], 0).astype(float)
    of = lambda a, b: round(float(a / b), 3) if b else None
    return dict(marked=of(n[1].sum(), n.sum()), regrowing=of(n[:, 1].sum(), n.sum()), regrowing_if_marked=of(n[1, 1], n[1].sum()), regrowing_if_not=of(n[0, 1], n[0].sum()))


def ways_fault(r, page, arm, decisions):
    how, n, t = mover(page, arm), r["decisions"], r.get("turns") or [0, 0]
    if r.get("two_ways") != how or (how and (sum(t) != n or r.get("turn") != WAYS_TURN)):
        return f"mover {r.get('two_ways')}, turns {t}"
    want, sd = WAYS_SHARE * (1 - 2_000 / n), (WAYS_SHARE * (1 - WAYS_SHARE) * WAYS_TURN / n) ** .5      # his first lesson comes at 2,000; five spreads of a fair coin
    if how == "alone" and t[0] or how not in (None, "alone") and (not t[1] or abs(t[1] / n - want) > 5 * sd):
        return f"the mover drove {t[1]} of {n}"
    if r.get("param_resets_done") != (None if how == "alone" else sum(m < decisions for m in range(50_000, decisions, 50_000))):
        return f"{r.get('param_resets_done')} redraws"
    return None


def load(page) -> dict:
    out, bad = {}, []
    for u in units(page):
        if not home(page, u).exists():
            raise Refused(f"unit {u} is not home")
        got, p = json.loads(home(page, u).read_text())["cells"], plan(page, u)
        for a, s in p["cells"]:
            r = got.get(f"{a}|{s}")
            why = fault(r, page, a, s, p["T"])
            if why:
                bad.append(f"{a}|{s}: {why}")
            out[a, s] = r
    if bad:
        raise Refused(f"not whole: {bad}")
    return out


def number(lives) -> tuple:
    from experiments.stay_alive import meals, starved
    return meals(lives, P.LATE, T), starved(lives, P.LATE, T)


def judge(page, runs) -> dict:
    arms = PAGES[page]["arms"]
    n = {a: np.array([number(runs[a, s]["lives"]) for s in seeds(page)]) for a in arms}
    g, today, twin = PAGES[page]["judged"]
    v = P.judge(n[g], n[today], n[twin], len(seeds(page)))
    if page == "hold":
        v = hold_says(v, P.over(n[today], n[twin]))
    if page in PREDICTS:
        v = predicts_says(v, n["P"], n["C"], P.over(n["E"], n["B"]))
    if page == "ways":
        v = ways_says(v)
    if page == "ways2":
        v = ways2_says(v, P.over(n["G"], n["W"]))
    if page == "few":
        v = few_says(v)
    if page == "eyes":                                         # a rule of its own: as good as, not better than
        from experiments.own_eye import says
        v = says(n["D"], n["B"], n["U"])
    share = lambda a: (lambda k, m: round(k / m, 3) if m else None)(*(sum(runs[a, s][q][1] for s in seeds(page)) for q in ("nearest_feeds", "looks_with_food")))
    out = dict(judged=g, today=today, twin=twin, **v, mean={a: n[a].mean(0).round(3).tolist() for a in arms}, by_seed={a: n[a].round(3).tolist() for a in arms},
               nearest_that_looks_like_food_feeds={a: share(a) for a in arms})
    if page in MARKED:
        out["looks_with_a_mark"] = {a: sum(runs[a, s]["looks_with_a_mark"][1] for s in seeds(page)) for a in arms}
        out["beside"] = dict(sign_over_today=P.over(n["S"], n["Z"]), own_mark_over_sign=P.over(n["O"], n["S"]))
    if page == "hold":
        out["gap"] = critics({a: [runs[a, s]["gap"] for s in seeds(page)] for a in arms})
        out["updates"] = {a: int(np.median([runs[a, s]["updates"] for s in seeds(page)])) for a in arms}
    if page in PREDICTS:
        out["latent"] = {a: {k: round(float(np.median([runs[a, s]["latent"][k] for s in seeds(page)])), 3) for k in ("directions", "miss_ratio")} for a in "PE"}
    if page == "sign":
        out["signs"] = {a: signs([runs[a, s] for s in seeds(page)]) for a in arms}
    if page == "few":
        out["beside"] = {f"{a}_over_{b}": P.over(n[a], n[b]) for a, b in (("N", "G"), ("M", "N"), ("G", "M"), ("M", "G"), ("N", "W"))}
    if page == "ways":
        out["alone"] = dict(over_today=P.over(n["A"], n["S"]), today_over_alone=P.over(n["S"], n["A"]))
    if page == "ways2":
        out["beside"] = {f"{a}_over_{b}": P.over(n[a], n[b]) for a, b in (("W", "T"), ("W", "N"))}
    if page in ("ways", "ways2"):
        rate = lambda a, who: 1e3 * sum(w == who and at > T // 2 for s in seeds(page) for at, w in runs[a, s]["fed"]) / max(1, sum(runs[a, s]["late_turns"][who] for s in seeds(page)))
        out["late_meals_per_1k_by_who_drove"] = {a: dict(brain_b=round(rate(a, 0), 3), mover=round(rate(a, 1), 3)) for a in arms if mover(page, a) not in (None, "alone")}
    return out


def few_says(v) -> dict:
    """ripe_page.judge's verdict in this page's words: today (G) is the judged arm, over a life without the three senses (N) and over one with false ones (W)."""
    return dict(v, says={"THE SIGN COSTS HIM": "THE THREE SENSES COST HIM", "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN": "ABOVE NONE, BUT NOT SHOWN ABOVE FALSE ONES"}.get(v["says"], v["says"]))


def ways_says(v) -> dict:
    """ripe_page.judge's verdict in this page's words; F shown above S on either number = the control did not fail, so no yes, whatever O did."""
    bad = v["twin_over_today"]["eats"] or v["twin_over_today"]["lives"]
    says = {"THE SIGN COSTS HIM": "THE SECOND WAY COSTS HIM", "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN": "ABOVE TODAY, BUT NOT SHOWN ABOVE THE TWIN"}.get(v["says"], v["says"])
    return dict(v, says="THE CONTROL DID NOT FAIL: NO YES" if bad else says)


def ways2_says(v, over_wrong_choice) -> dict:
    """two_ways_seat.md's rule on ripe_page.judge's verdict. 1: a second way to walk helps (G over T and over N on one number), unless N is shown over T. 2, asked only after a yes: his choice adds (G over W)."""
    bad = v["twin_over_today"]["eats"] or v["twin_over_today"]["lives"]
    yes = not bad and v["says"].startswith(("EATS", "LIVES"))
    says = {"THE SIGN COSTS HIM": "THE SECOND WAY COSTS HIM", "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN": "ABOVE TODAY, BUT NOT SHOWN ABOVE THE LAME ONE"}.get(v["says"], v["says"])
    adds = (over_wrong_choice["eats"] or over_wrong_choice["lives"]) if yes else None
    return dict(v, says="THE CONTROL DID NOT FAIL: NO YES" if bad else says, over_wrong_choice=over_wrong_choice, his_choice={None: "NOT ASKED", True: "ADDS"}.get(adds, "NOT SHOWN TO ADD"))


def ways_odds(sims=2000, sizes=(20, 16, 13)) -> list:
    """Odds of page ways: the seat's twenty runs on file; O's and F's factors on (meals, starvations); not paired. F starving half as often as S is ruling 312's case."""
    pool, g, out = P.pool(), np.random.default_rng(0), []
    for n in sizes:
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda k: pool[g.integers(0, len(pool), n)] * k
        for f in ((1, 1), (1, .5), (.9, .5)):
            for o in ((1, 1), (1.14, .67), (1.3, .67), (1.3, .5), (1.3, .25), (1.5, .5)):
                hit = {}
                for _ in range(sims):
                    says = ways_says(P.judge(draw(o), draw((1, 1)), draw(f), n, quick))["says"]
                    k = "yes" if says.startswith(("EATS", "LIVES")) else says
                    hit[k] = hit.get(k, 0) + 1
                out.append(dict(seeds=n, O=o, F=f, **{k: round(c / sims, 3) for k, c in sorted(hit.items())}))
                print(json.dumps(out[-1]), flush=True)
    return out


AGAIN_TRUTHS = (((1, 1), (1, 1)), ((1.1, .9), (1, 1)), ((1.2, .8), (1, 1)), ((1.35, .66), (1, 1)), ((1.5, .5), (1, 1)), ((1.35, .66), (1.35, .66)))
# page few: G's factors over N, then W's over N (false numbers can only cost, or do nothing)
FEW_TRUTHS = (((1, 1), (1, 1)), ((1, 1), (.9, 1.1)), ((1.1, .9), (1, 1)), ((1.2, .8), (1, 1)), ((1.35, .66), (1, 1)), ((1.35, .66), (.9, 1.1)), ((.9, 1.1), (.9, 1.1)), ((.83, 1.25), (.83, 1.25)))

# page sign: S's factors over D, then X's over D
SIGN_TRUTHS = (((1, 1), (1, 1)), ((1.1, .9), (1, 1)), ((1.2, .8), (1, 1)), ((1.35, .66), (1, 1)), ((1.5, .5), (1, 1)), ((1.5, .5), (1.1, .9)), ((2, .3), (1, 1)), ((2, .3), (1.35, .66)), ((1.5, .5), (1.5, .5)), ((.8, 1.25), (1, 1)))


def seat() -> np.ndarray:
    """(meals per 1k, starvations per 100k) of the new seat's twenty runs on file: r5_turned's T, 1481-1500, scored over 150-300k."""
    from experiments.forge.r5_turned import OUT as AT, UNITS as SIX
    from experiments.stay_alive import meals, starved
    got = {k: c for u in SIX for k, c in json.loads((AT / f"r5_turned_{u}.json").read_text())["cells"].items() if k.startswith("T|")}
    pool = np.array([(meals(c["lives"], P.LATE, T), starved(c["lives"], P.LATE, T)) for _, c in sorted(got.items())])
    if len(pool) != 20:
        raise Refused(f"{len(pool)} runs of the seat, 20 expected")
    print("the seat at 150-300k: meals %.2f per 1k (sd %.2f), starvations %.2f per 100k (sd %.2f)" % (pool[:, 0].mean(), pool[:, 0].std(ddof=1), pool[:, 1].mean(), pool[:, 1].std(ddof=1)))
    return pool


def again_odds(sims=2000, n=len(SEEDS), truths=AGAIN_TRUTHS) -> list:
    """Odds of page again on seat()'s runs; O's and F's factors on (meals, starvations); not paired."""
    pool, g, out = seat(), np.random.default_rng(0), []
    flips = g.choice([-1., 1.], (4000, n))
    quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
    draw = lambda k: pool[g.integers(0, len(pool), n)] * k
    for o, f in truths:
        hit = {}
        for _ in range(sims):
            says = P.judge(draw(o), draw((1, 1)), draw(f), n, quick)["says"]
            for k in ("yes", *(w for w in ("EATS MORE", "LIVES LONGER") if w in says)) if says.startswith(("EATS", "LIVES")) else (says,):
                hit[k] = hit.get(k, 0) + 1
        out.append(dict(O=o, F=f, **{k: round(c / sims, 3) for k, c in sorted(hit.items())}))
        print(json.dumps(out[-1]), flush=True)
    return out


def predicts_says(v, taught, plain, layers) -> dict:
    """ripe_page.judge's verdict in this page's words. The charter's clause: a yes on a number stands only if P's sum is also better there than plain variation's (C)."""
    A, C = np.asarray(taught, float).sum(0), np.asarray(plain, float).sum(0)
    keep = [w for w, ok in (("EATS MORE", A[0] > C[0]), ("LIVES LONGER", A[1] < C[1])) if w in v["says"] and ok]
    says = {"THE SIGN COSTS HIM": "PREDICTING COSTS HIM", "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN": "ABOVE TODAY, BUT NOT SHOWN TO BE THE LOSS"}.get(v["says"], v["says"])
    if v["says"].startswith(("EATS", "LIVES")):
        says = " AND ".join(keep) or "ABOVE BOTH, BUT NOT ABOVE PLAIN VARIATION"
    return dict(v, says=says, over_plain_variation=dict(meals=round(float(A[0] / C[0]), 3), starved=round(float(A[1] / C[1]), 3) if C[1] else None), encoder_alone_over_today=layers)


def predicts_odds(sims=2000, sizes=(20, 14, 10), pool=None) -> list:
    """Odds of page predicts (predicts2: pool = seat()): the seat's twenty runs on file; P's and E's factors on (meals, starvations); B and C like the seat; not paired."""
    pool, g, out = P.pool() if pool is None else pool, np.random.default_rng(0), []
    for n in sizes:
        flips = g.choice([-1., 1.], (4000, n))
        quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
        draw = lambda k: pool[g.integers(0, len(pool), n)] * k
        for p, e in (((1, 1), (1, 1)), ((1.1, .9), (1, 1)), ((1.25, .8), (1, 1)), ((1.25, .8), (.9, 1.1)), ((1.4, .67), (1, 1)), ((1.5, .5), (1, 1)), ((1.4, .67), (1.4, .67)), ((.7, 1.4), (1, 1))):
            hit = {}
            for _ in range(sims):
                A, E, B, C = draw(p), draw(e), draw((1, 1)), draw((1, 1))
                says = predicts_says(P.judge(A, B, E, n, quick), A, C, {})["says"]
                k = "yes" if says.startswith(("EATS", "LIVES")) else says
                hit[k] = hit.get(k, 0) + 1
            out.append(dict(seeds=n, P=p, E=e, **{k: round(c / sims, 3) for k, c in sorted(hit.items())}))
            print(json.dumps(out[-1]), flush=True)
    return out


def hold_says(v, today_over_twin) -> dict:
    """ripe_page.judge's verdict in this page's words, and ruling 306 (3): X shown above B on either number = the control did not fail, so no yes, whatever H did."""
    bad = v["twin_over_today"]["eats"] or v["twin_over_today"]["lives"]
    says = {"THE SIGN COSTS HIM": "HOLDING COSTS HIM", "HELPS, BUT NOT SHOWN TO BE THE TRUTH OF THE SIGN": "ABOVE TODAY, BUT NOT SHOWN ABOVE THE CONTROL"}.get(v["says"], v["says"])
    return dict(v, says="THE CONTROL DID NOT FAIL: NO YES" if bad else says, control_costs=bool(today_over_twin["eats"] or today_over_twin["lives"]), today_over_twin=today_over_twin)


HOLD_TRUTHS = tuple((h, x) for x in ((.46, 2), (.8, 1.25), (1, 1)) for h in ((1, 1), (1.1, .9), (1.2, .8), (1.3, .67), (1.4, .67), (1.5, .5))) + (((1.3, .67), (1.3, .67)),)


def hold_odds(sims=2000, n=len(SEEDS)) -> list:
    """Odds of page hold with a poor control (306): the seat's twenty runs on file, H's and X's factors on (meals, starvations); 20 seeds, not paired."""
    pool, g, out = P.pool(), np.random.default_rng(0), []
    flips = g.choice([-1., 1.], (4000, n))
    quick = lambda d: float((flips @ np.asarray(d) >= np.sum(d) - 1e-9).mean())
    draw = lambda k: pool[g.integers(0, len(pool), n)] * k
    for h, x in HOLD_TRUTHS:
        hit = {}
        for _ in range(sims):
            H, B, X = draw(h), draw((1, 1)), draw(x)
            v = hold_says(P.judge(H, B, X, n, quick), P.over(B, X, quick))
            for k in ("yes" if v["says"].startswith(("EATS", "LIVES")) else v["says"], *(["control seen to cost"] if v["control_costs"] else [])):
                hit[k] = hit.get(k, 0) + 1
        out.append(dict(H=h, X=x, **{k: round(c / sims, 3) for k, c in sorted(hit.items())}))
        print(json.dumps(out[-1]), flush=True)
    return out


def critics(g) -> dict:
    """Did holding sharpen his choice? share = best less worst of 16 headings over the spread of his Q, food in sight. ROSE iff H's is above B's, p <= .05, log ratio paired by seed."""
    from experiments.stay_alive import flip_p
    both = [(h, b) for h, b in zip(g["H"], g["B"]) if h["share"] and b["share"]]
    p = lambda f: float(flip_p(np.array([f(h) - f(b) for h, b in both]))) if both else 1.0
    out = dict(seeds=len(both), p_share=round(p(lambda x: np.log(x["share"])), 4), p_agree=round(p(lambda x: x["agree"]), 4))
    med = lambda a, k: (lambda v: round(float(np.median(v)), 4) if v else None)([x[k] for x in g[a] if x[k] is not None])
    return dict(out, rose=out["p_share"] <= .05, median={a: {k: med(a, k) for k in ("share", "agree")} for a in g})


def read(page) -> dict:
    from experiments.stage2_venue import ROOT, frozen
    if page not in PAGES:
        raise Refused(f"no page {page!r}")
    if not frozen((ROOT / PAGES[page]["prereg"]).read_text()):
        raise Refused("not FROZEN")
    once = OUT / page / "read.json"
    if once.exists():
        raise Refused(f"already read once: {once}")
    r = judge(page, load(page))
    with os.fdopen(os.open(once, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "w") as f:
        f.write(json.dumps(r, indent=1) + "\n")
    return r


def timing(page) -> dict:
    """What the page is priced by. Only whole or not, and hours: no meal, no life."""
    c, p = json.loads(home(page, "timing").read_text())["cells"], plan(page, "timing")
    as_flown = lambda a: X_TIMED if page == "hold" and a == "X" and (c.get(f"X|{p['cells'][0][1]}") or {}).get("hold") == X_TIMED else None
    bad = {a: fault(c.get(f"{a}|{s}"), page, a, s, p["T"], as_flown(a)) for a, s in p["cells"]}
    if any(bad.values()):
        raise Refused(f"not whole: {bad}")
    lost = {a: c[f"{a}|{s}"].get("kept") for a, s in p["cells"] if c[f"{a}|{s}"].get("kept") is not True}
    if lost:
        raise Refused(f"his nets are not kept with the scales of his senses: {lost}")
    h = {a: c[f"{a}|{s}"]["wall_s"] / 3600 * T / p["T"] for a, s in p["cells"]}
    more = {}
    if page in PREDICTS:                                     # 20,000 decisions hold 5,000 of warm-up, which cost next to nothing: scale by the decisions he learned on, a little dear
        from experiments.pilot_b import WARMUP
        h = {a: x * p["T"] / (p["T"] - WARMUP) for a, x in h.items()}
        more = dict(latent={a: c[f"{a}|{s}"]["latent"] for a, s in p["cells"] if a in "PE"})
    if page in TURNED and page not in PREDICTS:                # as predicts
        from experiments.pilot_b import WARMUP
        h = {a: x * p["T"] / (p["T"] - WARMUP) for a, x in h.items()}
    if page == "ways":                                         # as predicts; A has no warm-up, its price is a straight line
        from experiments.pilot_b import WARMUP
        h = {a: x * (1 if a == "A" else p["T"] / (p["T"] - WARMUP)) for a, x in h.items()}
    if page == "hold":
        from experiments.hold import known
        toy = {k: v for k, v in c.items() if k.startswith("toy|")}
        if any(v.get("error") or v.get("rc") for v in toy.values()):
            raise Refused(f"the known answer is not whole: { {k: v.get('error', '')[-200:] for k, v in toy.items()} }")
        more = known(list(toy.values()))
    return dict(more, hours_a_cell={a: round(x, 2) for a, x in h.items()}, hours_a_kernel=round(max(h.values()), 2), kernel_hours_the_page=round(max(h.values()) * len(units(page)), 1))


def may(page) -> dict:
    """The price, or Refused: a page with LIMITS needs its timing cells home, whole and inside them."""
    if page not in LIMITS:
        return {}
    if not home(page, "timing").exists():
        raise Refused(f"page {page} is not priced yet")
    t, (a_kernel, whole) = timing(page), LIMITS[page]
    if not (t["hours_a_kernel"] <= a_kernel and t["kernel_hours_the_page"] <= whole):
        raise Refused(f"too dear, limits {a_kernel} h a kernel and {whole} the page: {t}")
    return t


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if a[:1] == ["cell"]:
            print(json.dumps(cell(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else T, os.environ.get("JACK_OUT"))), flush=True)
        elif a[:1] == ["timing"]:
            print(json.dumps(timing(a[1])))
        elif a[:1] == ["may"]:
            print("MAY FLY", json.dumps(may(a[1])))
        elif a == ["odds", "hold"]:
            hold_odds()
        elif a == ["odds", "predicts"]:
            predicts_odds()
        elif a == ["odds", "predicts2"]:
            predicts_odds(sizes=(17, 14), pool=seat())
        elif a == ["odds", "ways"]:
            ways_odds()
        elif a == ["odds", "again"]:
            again_odds(n=len(seeds("again")))
        elif a == ["odds", "few"]:                             # printed O = G over N, F = W over N
            again_odds(n=len(seeds("few")), truths=FEW_TRUTHS)
        elif a == ["odds", "sign"]:                            # printed O = S over D, F = X over D
            again_odds(n=len(seeds("sign")), truths=SIGN_TRUTHS)
        elif a[:1] == ["read"]:
            print(json.dumps(read(a[1]), indent=1))
        else:
            sys.exit(__doc__)
    except Refused as e:
        sys.exit(f"REFUSED: {e}")
