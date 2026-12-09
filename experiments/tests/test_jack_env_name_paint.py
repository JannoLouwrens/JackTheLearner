"""J49 (E2, ruling 199) proof: jack_env's paint="name" — the geom paint's one
texture number per ray, keyed on the geom's NAME instead of its id.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_name_paint [N=60]

The world is the pilot's (`pilot_b2.make_world`, PILOT_RULE frame/needs,
eye="row128"), j24_class_probe's seeds (941-943 + 281-285: geom counts differ).

(a) WORLD-STABLE: under paint="name" each floor food (obj0, obj1) carries the
    SAME texture in every world, and the worlds' geom counts are NOT all
    equal (else the check proves nothing). Control that must FAIL the same
    check: under paint="geom" a floor food's texture moves across worlds.
(b) ONLY THE LOOK MOVED: same seed, same random actions, paint="name" beside
    paint="geom": every sense but vision equal byte for byte; every ray's
    distance equal; every hit ray's texture equals name_texture[gid] (judge:
    `w._row_gid`), the noise panel excepted (its noise, draw for draw, equal).
    Rewards and ends equal.
(c) NOT A KIND CODE: vision width is the geom paint's (256), one number per
    ray; the two foods carry DIFFERENT values (no shared "food" value).
(d) DEFAULT UNTOUCHED: paint="geom" passed == nothing passed, byte for byte.
Printed, not asserted: each food's value and the nearest non-food value a ray
can hit (the prereg's pre-check).
"""
from __future__ import annotations

import sys

import numpy as np

SEEDS = (941, 942, 943, 281, 282, 283, 284, 285)


def _env(seed, paint):
    from experiments.pilot_b2 import PILOT_RULE, make_world
    kw = dict(food_floor_only=PILOT_RULE["food_floor_only"],
              eye_frame=PILOT_RULE["eye_frame"],
              motor_frame=PILOT_RULE["motor_frame"],
              native_substep=PILOT_RULE["native_substep"], eye="row128")
    if paint is not None:
        kw["paint"] = paint
    return make_world(seed, **kw)


def _food_tex(seed, paint):
    e = _env(seed, paint)
    e.reset(seed=seed)
    w = e.w
    foods = {n: float(w._tex[int(g)]) for n, (g, _) in w.drives._food.items()
             if n in e.floor_foods}
    return int(w.model.ngeom), foods, e


def _rollout(seed, paint, n):
    e = _env(seed, paint)
    o, _ = e.reset(seed=seed)
    rng = np.random.default_rng(seed + 7)
    obs, rews, ends, gids, dists = [np.array(o)], [], [], [], []
    for _ in range(n):
        a = rng.uniform(-1, 1, size=e.action_space.shape).astype(np.float32)
        o, r, term, trunc, _ = e.step(a)
        obs.append(np.array(o)); rews.append(float(r)); ends.append((term, trunc))
        gids.append(np.array(e.w._row_gid)); dists.append(np.array(e.w._row_dist))
        if term or trunc:
            o, _ = e.reset()
            obs.append(np.array(o))
    return e, obs, rews, ends, gids


def main(n: int = 60) -> int:
    from experiments.fast_sim import name_texture
    fails = []

    # (a) world-stable, with the geom paint as the control that must fail
    name_tab, geom_tab, ngeoms = {}, {}, set()
    for s in SEEDS:
        ng, fn, e = _food_tex(s, "name")
        _, fg, _ = _food_tex(s, "geom")
        ngeoms.add(ng)
        name_tab[s], geom_tab[s] = fn, fg
        m = e.w.model
        food_g = {int(g) for nm, (g, _) in e.w.drives._food.items() if nm in e.floor_foods}
        others = [float(e.w._tex[g]) for g in range(m.ngeom)
                  if m.geom_group[g] != 3 and g not in food_g and g != e.w.panel_gid]
        near = {nm: min(abs(v - x) for x in others) for nm, v in fn.items()}
        print(f"s{s} ngeom {ng} name-paint foods "
              + " ".join(f"{k}={v:.4f} (nearest non-food Δ {near[k]:.4f})" for k, v in sorted(fn.items()))
              + f" | geom-paint foods " + " ".join(f"{k}={v:.4f}" for k, v in sorted(fg.items())))
    if len(ngeoms) < 2:
        fails.append(f"(a) all worlds have the same geom count {ngeoms}: proves nothing")
    for food in ("obj0", "obj1"):
        nv = {round(name_tab[s][food], 9) for s in SEEDS}
        gv = {round(geom_tab[s][food], 9) for s in SEEDS}
        if len(nv) != 1:
            fails.append(f"(a) {food} moves under paint=name: {sorted(nv)}")
        if len(gv) < 2:
            fails.append(f"(a) CONTROL did not fail: {food} stable under paint=geom {sorted(gv)}")
    # (c) not a kind code: the two foods differ
    if abs(name_tab[SEEDS[0]]["obj0"] - name_tab[SEEDS[0]]["obj1"]) < 1e-9:
        fails.append("(c) obj0 and obj1 share one value: that is a food code")

    # (b) only the look moved; (c) width; (d) default untouched
    for s in SEEDS[:3]:
        eg, og, rg, ng_, gg = _rollout(s, "geom", n)
        en, on, rn, nn, gn = _rollout(s, "name", n)
        e0, o0, r0, n0, _ = _rollout(s, None, n)
        if not (len(o0) == len(og) and all(np.array_equal(a, b) for a, b in zip(o0, og))
                and r0 == rg and n0 == ng_):
            fails.append(f"(d) s{s}: paint=geom != nothing passed")
        if rn != rg or nn != ng_ or len(on) != len(og):
            fails.append(f"(b) s{s}: rewards/ends moved with the paint")
            continue
        dim = og[0].shape[0]
        if on[0].shape[0] != dim:
            fails.append(f"(c) s{s}: obs width {on[0].shape[0]} != geom {dim}")
            continue
        tex = name_texture(en.w)
        panel = en.w.panel_gid
        # locate the vision block: the indices that differ must be texture
        # entries of the 256-wide row only
        diff_idx = set()
        for a, b in zip(on, og):
            diff_idx |= set(np.flatnonzero(a != b).tolist())
        if not diff_idx:
            fails.append(f"(b) s{s}: name paint changed nothing on {len(on)} looks")
            continue
        # find the row start: the row is 256 wide, texture at odd offsets.
        cand = [st for st in range(0, dim - 255) if all(0 <= i - st < 256 and (i - st) % 2 == 1
                                                         for i in diff_idx)]
        if not cand:
            fails.append(f"(b) s{s}: a non-texture entry moved: {sorted(diff_idx)[:8]}")
            continue
        st = cand[0]
        # judge: every hit ray's texture under name paint == tex[gid] (panel excepted)
        bad = 0
        # judge on the stepping looks only (obs after each step, aligned with gids)
        e_chk = _env(s, "name"); o, _ = e_chk.reset(seed=s)
        rng = np.random.default_rng(s + 7)
        for _ in range(min(n, 40)):
            a = rng.uniform(-1, 1, size=e_chk.action_space.shape).astype(np.float32)
            o, r, term, trunc, _ = e_chk.step(a)
            gid, dist = np.array(e_chk.w._row_gid), np.array(e_chk.w._row_dist)
            from experiments import w0 as W
            miss = (dist < 0) | (dist > W.RAY_MAX_RANGE) | (gid < 0)
            row_t = np.asarray(o)[st + 1: st + 256: 2]
            for kk in np.flatnonzero(~miss):
                if gid[kk] == panel:
                    continue
                if abs(row_t[kk] - np.float32(tex[gid[kk]])) > 1e-6:
                    bad += 1
            if term or trunc:
                break
        if bad:
            fails.append(f"(b) s{s}: {bad} hit rays' texture != name_texture[gid]")
        print(f"s{s}: {len(on)} looks; moved entries all texture slots of the row at {st}; judge bad={bad}")

    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 60))
