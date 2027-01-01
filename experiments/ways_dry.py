"""After page `ways` (J75, prereg/two_ways.md, "Beside"): did brain B LEARN from the turns his second mover drove? Each saved B alone through the 24 dry lives.
No learner, no mover at the wheel. A look: it seats nothing and moves no verdict of the page.

    python -m experiments.ways_dry fetch              his 60 actors (S, O, F of seeds 1761-1780), only once the page is read
    python -m experiments.ways_dry play U OUT.jsonl   unit U's three actors, 24 lives each (72 lives); unit 0 = the newborn
    python -m experiments.ways_dry read               once
    python -m experiments.ways_dry odds

Why: in the page B's own turns may look good only because he was handed over near food. Here nobody hands him anything. The lives are hand_over.py's: 24 lives on file
(15 births) in which one of four older B brains fell under .25 energy at decision 450 without a meal. Each is lived again, push for push, to that decision, in today's weak
body; then the judged actor has the wheel till he eats or dies. Every actor meets the same bodies, places and noise. On file: B himself 3 of 24 (picked for failing),
the hand rule 18, the second mover 15.

RULE, committed 2027-01-01 before page `ways` was read and before any of its actors was fetched or played. Unit = the training seed, paired; its number = lives fed of 24.
Exact sign-flip (stay_alive.flip_p's number), one-sided, .025 each:
  B LEARNED FROM IT      iff O feeds more than S
     FROM THE CHOICE     iff O feeds more than F as well; else "the choice is not shown to add"
  B IS POORER FOR IT     iff S feeds more than O
  CANNOT TELL            neither, and S does not feed more than the newborn: then these lives do not show what a B has learned
  NOT SHOWN              neither, otherwise. Never "he learned nothing"
Beside, decides nothing: F against S, each way; the sums.
VOID iff an actor or a life is missing or doubled, or a life on file does not repeat (its own B keeps the wheel: same end, same length, all 24, asked in every unit's run
of the newborn, unit 0). A missing actor is fetched again, never replaced. No extension, no second look.
The newborn is the filed copy 1469, saved at a wipe: ONE net, so a weak floor. What a yes cannot say: that he eats more in a whole life, or how he does it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments import hand_over as t
from experiments import hungry_strong as h

WAYS, OUT = Path("/data/jack-logs/j71/ways"), Path("/data/jack-logs/j71/ways_dry")
ARMS, UNITS, P, LIVES, NEWBORN = "SOF", tuple(range(1, 21)), .025, 24, 1469
SEED = lambda u: 1760 + u


def actor(path) -> dict:
    z = dict(np.load(path, allow_pickle=False))
    if z["mean"].shape != (122,):
        raise ValueError(f"{path}: not a brain of this room")
    return z


def noise(seed, of):
    return np.random.default_rng([seed, int(of == "W2"), 2])


def to_dry(old: dict):
    """The life on file up to the decision it went dry: (env, look)."""
    from experiments import drives
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    z, seed, of = actor(f"{t.FILED}/brains/{old['brain']}.npz"), old["seed"], old["of"]
    env = pilot_world("R3-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)
    env.reset(seed=seed)
    w = env.unwrapped.w
    i = w.drives.state.i
    w.drives.state, w._prev_drive = drives.DriveState(e=h.E0, i=i), drives.DriveState(e=h.E0, i=i)
    o, a = env.unwrapped._obs(w.observe()), h.Actor(z, np.random.default_rng([seed, int(of == "W2")]))
    for k in range(h.CAP):
        if w.drives.state.e < h.DRY:
            if k != old["dry"]:
                raise ValueError("not the life on file")
            return env, np.array(o, float)
        o, _, term, trunc, info = env.step(a.act(np.asarray(o, float)))
        if term or info["meals_this_life"] > 0:
            break
    raise ValueError("not the life on file")


def go_on(start, z, old) -> dict:
    """z has the wheel from the dry moment. Lived in a forked child, so `start` is left as it was."""
    r, w = os.pipe()
    pid = os.fork()
    if not pid:
        try:
            os.close(r)
            with os.fdopen(w, "w") as f:
                f.write(json.dumps(_go_on(*start, z, old)))
            os._exit(0)
        except BaseException as e:                             # the child must never run its parent's code
            print(repr(e), file=sys.stderr, flush=True)
            os._exit(1)
    os.close(w)
    with os.fdopen(r) as f:
        s = f.read()
    if os.waitpid(pid, 0)[1]:
        raise RuntimeError("a life died in its child")
    return json.loads(s)


def _go_on(env, o, z, old) -> dict:
    a, end, n = h.Actor(z, noise(old["seed"], old["of"])), "cap", h.CAP
    for k in range(old["dry"], h.CAP):
        o, _, term, trunc, info = env.step(a.act(np.asarray(o, float)))
        if info["meals_this_life"] > 0 or term:
            end, n = ("ate" if info["meals_this_life"] > 0 else str(info.get("death_cause"))), k + 1
            break
    return dict(brain=old["brain"], seed=old["seed"], of=old["of"], dry=old["dry"], end=end, n=n)


def nets(u) -> dict:
    if u == 0:
        return {"N": actor(f"{t.FILED}/brains/{NEWBORN}.npz"), "WB": None}
    return {a: actor(OUT / "actors" / f"actor_ways_{a}_{SEED(u)}.npz") for a in ARMS}


def play(u, out, lives=None):
    Z = nets(u)
    with open(out, "x") as f:
        for _, old in sorted(t.filed().items())[:lives]:
            start = to_dry(old)
            for arm, z in Z.items():
                z = actor(f"{t.FILED}/brains/{old['brain']}.npz") if z is None else z
                f.write(json.dumps(dict(go_on(start, z, old), unit=u, arm=arm)) + "\n")
                f.flush()


def flip(d) -> float:
    """stay_alive.flip_p for whole numbers, by counting sums instead of listing all 2^20 flips."""
    d = np.asarray(d, int)
    c = np.ones(1)
    for x in np.abs(d):
        c = np.convolve(c, np.r_[.5, np.zeros(2 * x - 1), .5] if x else [1.0])
    return float(c[(len(c) - 1) // 2 + d.sum():].sum())


def judge(fed: dict, newborn: int) -> dict:
    """fed: {arm: lives fed of 24, by unit}."""
    d = {a: np.array(fed[a], int) for a in ARMS}
    p = lambda a, b: round(flip(d[a] - d[b]), 5)
    ps = dict(O_over_S=p("O", "S"), S_over_O=p("S", "O"), O_over_F=p("O", "F"), F_over_S=p("F", "S"), S_over_F=p("S", "F"),
              S_over_newborn=round(flip(d["S"] - newborn), 5))
    if ps["O_over_S"] <= P:
        says = "B LEARNED FROM IT, " + ("FROM THE CHOICE" if ps["O_over_F"] <= P else "the choice is not shown to add")
    else:
        says = "B IS POORER FOR IT" if ps["S_over_O"] <= P else "CANNOT TELL" if ps["S_over_newborn"] > P else "NOT SHOWN"
    return dict(says=says, p=ps, sums={a: int(d[a].sum()) for a in ARMS}, newborn=newborn, by_unit={a: [int(x) for x in fed[a]] for a in ARMS})


def read_rows(rows) -> dict:
    old = t.filed()
    got = {(r["unit"], r["arm"], r["brain"], r["seed"], r["of"]): r for r in rows}
    want = {(u, a, *k) for k in old for u, a in [(u, a) for u in UNITS for a in ARMS] + [(0, "N"), (0, "WB")]}
    if len(got) != len(rows) or set(got) != want or len(old) != LIVES:
        return dict(says="VOID: lives missing, doubled or not asked for")
    if any(got[(0, "WB", *k)][f] != old[k][f] for k in old for f in ("end", "n", "dry")):
        return dict(says="VOID: the lives on file did not repeat")
    n = lambda u, a: sum(got[(u, a, *k)]["end"] == "ate" for k in old)
    return judge({a: [n(u, a) for u in UNITS] for a in ARMS}, n(0, "N"))


def page_read():
    if not (WAYS / "read.txt").is_file() or not (WAYS / "read.txt").stat().st_size:
        raise SystemExit("REFUSED: page ways is not read yet")


def fetch():
    page_read()
    (OUT / "actors").mkdir(parents=True, exist_ok=True)
    for u in UNITS:
        want = [OUT / "actors" / f"actor_ways_{a}_{SEED(u)}.npz" for a in ARMS]
        if all(p.is_file() for p in want):
            continue
        k = re.findall(r"^HOME (\S+)$", (WAYS / f"submit_{u}.try.log").read_text(), re.M)[-1]
        subprocess.run(["/data/venvs/kaggle/bin/kaggle", "kernels", "output", k, "-p", str(OUT / "actors"), "--file-pattern", "actor_ways_[SOF]_.*"], check=True)
        for p in want:
            actor(p)
        print(u, k, "home", flush=True)


def read() -> dict:
    page_read()
    if (OUT / "read.json").exists():
        raise SystemExit("REFUSED: read once already")
    r = read_rows([json.loads(x) for u in (0, *UNITS) for x in open(OUT / f"lives_{u}.jsonl")])
    (OUT / "read.json").write_text(json.dumps(r, indent=1))
    return r


def odds(draws=1000):
    """S's brains feed a share s of the 24 on average, each brain its own (sd .10: a guess); a brain's lives are drawn one by one."""
    rng = np.random.default_rng(1)

    def arm(m):
        c = m * (1 - m) / .1 ** 2 - 1
        return rng.binomial(LIVES, rng.beta(m * c, (1 - m) * c, len(UNITS)))
    for s in (.15, .3):
        for o, f in ((0, 0), (.08, 0), (.12, 0), (.2, 0), (.2, .2)):
            J = [judge(dict(S=arm(s), O=arm(s + o), F=arm(s + f)), 0) for _ in range(draws)]
            print(f"S feeds {s}, O +{o}, F +{f}: learned {np.mean(['LEARNED' in j['says'] for j in J]):.3f}, from the choice {np.mean(['FROM THE CHOICE' in j['says'] for j in J]):.3f}"
                  f", poorer {np.mean(['POORER' in j['says'] for j in J]):.3f}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"]:
        fetch()
    elif a[:1] == ["play"]:
        play(int(a[1]), a[2])
    elif a[:1] == ["read"]:
        print(json.dumps(read(), indent=1))
    elif a[:1] == ["odds"]:
        odds()
    else:
        sys.exit(__doc__)
