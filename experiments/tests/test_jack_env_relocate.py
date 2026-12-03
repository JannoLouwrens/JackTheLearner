"""J38 owed item 1: jack_env's `relocate_after_meal` option (non-lethal).

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_relocate

World = J34's blackout cell (pilot world: random_layout, spawn_clear 1.55 m,
dial 0.75, native_substep; paint="kind", eye="bins16", terminal_obs="dying")
- the eye race's world. A meal is forced as test_jack_env_toxic does:
`w.respawn(at=<the food's xy>)` after reset, needs set to e .6 / i .8 on both
sides, zero actions, so he eats on decision 0.

(a) DEFAULT = TODAY: nothing passed and relocate_after_meal=False hash to the
    blackout test's GOLDEN (HEAD ec668081, before taste, toxic or this).
(b) RELOCATION beside a twin with the option off (same seed, placement,
    actions), for each food obj0/obj1 and seeds 2101/2102: on the meal
    decision info["relocated"] == 1; drives (e, i, w) EQUAL to the twin's
    (the move never touches the needs); no terminated, same life, same
    meals_this_life; the body now lies > SPAWN_CLEAR_R from every floor food
    and moved >= SPAWN_CLEAR_R; the look handed out differs from the twin's
    (it sees the new place). Then N more zero-action decisions: no death the
    twin does not also have, and relocated == 1 exactly on decisions that ate.
(c) needs spawn_clear: building without it raises.
(d) MUTANTS caught: relocation by starvation (the lab's e = 1e-4), by W0's
    respawn (a new body: drives refilled), and a move that stays near food.

RESULT (2026-12-03, box, jack-std, nice 19, ~4 wall-min): PASS. (a) 2/2 ==
golden. (b) 4/4: drives equal to the twin's, no death, body 1.80 / 3.15 m
from food after moving 2.6-8.4 m; random actions: 0 and 1 meals, relocated
exactly on them. (c) refused. (d) Starve caught (e .0001 vs .91), Respawn
caught (needs refilled to 1.0), StayNear caught (0.30 m from food). First
run's Respawn mutant was MISSED with needs full at the meal - fixed by
starting the forced meal at e .6 / i .8.
"""
import numpy as np

from experiments.jack_env import JackEnv, SPAWN_CLEAR_R
from experiments.tests.test_jack_env_blackout import GOLDEN, GOLDEN_N, cell_kw
from experiments.tests.test_jack_env_paint_cases import stream_sha

N = 120


def placed(env, seed, food):
    env.reset(seed=seed)
    xy = env.w.data.xpos[env.w.model.body(food).id][:2]
    env.w.respawn(at=(float(xy[0]), float(xy[1])))
    # needs below full on both sides, so a mutant that refills them (W0's
    # respawn: drives.new_body) is visible
    from experiments import drives
    env.w.drives.state = drives.DriveState(e=0.6, i=0.8)
    env.w._prev_drive = drives.DriveState(e=0.6, i=0.8)
    return env


def body_xy(env):
    w = env.w
    return np.array(w.data.xpos[w.rover_bid][:2], dtype=float)


def food_dmin(env):
    xy = env._food_xy()
    return float(np.min(np.linalg.norm(xy - body_xy(env)[None, :], axis=1)))


def drive3(env):
    s = env.w.drives.state
    return (s.e, s.i, s.w)


def check(seed, food, env_cls=JackEnv):
    a = placed(env_cls(seed=seed, **cell_kw(), relocate_after_meal=True), seed, food)
    b = placed(JackEnv(seed=seed, **cell_kw()), seed, food)
    z = np.zeros(a.action_space.shape)
    f, notes = [], {}
    xy0 = body_xy(a)
    oa, ra, ta, tra, ia = a.step(z)
    ob, rb, tb, trb, ib = b.step(z)
    if not ia["meals"] or ia.get("relocated") != 1:
        return [f"no relocated meal at 0 (meals {ia['meals']}, "
                f"relocated {ia.get('relocated')})"], notes
    if drive3(a) != drive3(b):
        f.append(f"drives moved: {drive3(a)} vs twin {drive3(b)}")
    if ta or tra or ia["life"] != ib["life"] or \
            ia["meals_this_life"] != ib["meals_this_life"]:
        f.append(f"life touched: term {ta} life {ia['life']}/{ib['life']} "
                 f"mtl {ia['meals_this_life']}/{ib['meals_this_life']}")
    dmin, moved = food_dmin(a), float(np.linalg.norm(body_xy(a) - xy0))
    notes.update(dmin=dmin, moved=moved)
    if not dmin > SPAWN_CLEAR_R:
        f.append(f"body {dmin:.3f} m from food, want > {SPAWN_CLEAR_R}")
    if not moved >= SPAWN_CLEAR_R:
        f.append(f"moved only {moved:.3f} m")
    if np.array_equal(oa, ob):
        f.append("look after the move equals the twin's")
    rel = 1
    for k in range(1, N):
        oa, ra, ta, tra, ia = a.step(z)
        ob, rb, tb, trb, ib = b.step(z)
        if ta and not tb:
            f.append(f"died at {k} ({ia['death_cause']}), twin did not")
            break
        rel += ia["relocated"]
        if ia["relocated"] and (ta or ia["relocations"] != rel):
            f.append(f"bad relocation at {k}")
            break
        if ta or tb:
            break
    notes["relocations"] = a.relocations
    return f, notes


class Starve(JackEnv):
    def _relocate(self):
        self.w.drives.state.e = 1e-4
        self.relocations += 1


class Respawn(JackEnv):
    def _relocate(self):
        self.w.respawn()
        self.relocations += 1


class StayNear(JackEnv):
    def _relocate(self):
        x, y = body_xy(self)
        self.w._place(float(x) + 0.3, float(y))
        self.w.mujoco.mj_forward(self.w.model, self.w.data)
        self.relocations += 1


def relocated_only_on_meals(seed):
    """Random actions for GOLDEN_N decisions: relocated == 1 iff the
    decision ate and he lived; drives never jump on a relocation."""
    from experiments.w0 import random_action
    env = JackEnv(seed=seed, **cell_kw(), relocate_after_meal=True)
    rng = np.random.RandomState(seed + 1)
    env.reset(seed=seed)
    last, n_rel, f = 0, 0, []
    for k in range(GOLDEN_N):
        o, r, te, tr, info = env.step(random_action(rng))
        ate = info["meals"] > last
        last = info["meals"]
        if info["relocated"] != int(ate and not te):
            f.append(f"relocated {info['relocated']} at {k}, ate {ate} died {te}")
            break
        n_rel += info["relocated"]
        if info["relocated"] and not food_dmin(env) > SPAWN_CLEAR_R:
            f.append(f"relocation at {k} lands {food_dmin(env):.3f} m from food")
            break
        if te or tr:
            env.reset()
    return f, n_rel, last


if __name__ == "__main__":
    ok = True
    for seed in GOLDEN:
        s0 = stream_sha(JackEnv(seed=seed, **cell_kw()), seed, GOLDEN_N, seed + 1)
        s1 = stream_sha(JackEnv(seed=seed, **cell_kw(), relocate_after_meal=False),
                        seed, GOLDEN_N, seed + 1)
        good = s0 == s1 == GOLDEN[seed]
        print(f"(a) seed {seed}: default == off == golden: {good}")
        ok &= good
    for seed in GOLDEN:
        for food in ("obj0", "obj1"):
            f, notes = check(seed, food)
            print(f"(b) seed {seed} {food}: {notes} fails {f}")
            ok &= not f
        f, n_rel, meals = relocated_only_on_meals(seed)
        print(f"(b') seed {seed} random actions: {meals} meals, {n_rel} relocations, fails {f}")
        ok &= not f
    try:
        JackEnv(seed=2101, **dict(cell_kw(), spawn_clear=None), relocate_after_meal=True)
        print("(c) built without spawn_clear: NOT refused")
        ok = False
    except ValueError:
        print("(c) built without spawn_clear: refused")
    for cls in (Starve, Respawn, StayNear):
        f, _ = check(2101, "obj0", cls)
        print(f"(d) mutant {cls.__name__}: caught {bool(f)} {f[:1]}")
        ok &= bool(f)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
