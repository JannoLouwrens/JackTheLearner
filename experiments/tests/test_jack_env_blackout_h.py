"""J60 open line (i), 12-21: `eye_blackout` on H's eye (row128 + namebits, re-read by MouthEye).

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_blackout_h [N=400]

World = E2CM-H's own world through the REAL path (pilot_b2.pilot_world -> make_world -> JackEnv ->
MouthEye), PILOT_RULE frames, with ONLY eye_blackout added (a test-only arm injected into
PILOT_E2CM_ARMS in this process; the file's dicts are not edited). Seeds 2101/2102, random actions.

The law is S2's, unchanged: dark = the eye reads what it reads when it hits nothing. On row128 a
miss is distance 1.0 and 0 on every paint channel (fast_sim._row_vision), so dark = every ray
[1.0, 0 x 8]. NOT zeros: a row ray at distance 0 is a hit on every ray.

(a) RAW EYE (MouthEye's inner env), beside a no-blackout twin, same seed and actions: every
    non-vision number, reward and end flag equal on every look (incl. reborn obs); on looks with
    info["eye_dark"] the vision is EXACTLY the all-miss row; otherwise equal to the twin's; every
    onset is followed by exactly D dark steps; the twin saw something on some dark look.
(b) THROUGH H: on every dark look MouthEye's 256 outputs are 0 and its base counts do not move
    (nothing seen, nothing counted); on every lit look before the twins' tables first diverge
    the 256 equal the twin's.
(c) FROZEN ONSETS: the onset list is the same under two action streams.
(d) MUTANTS caught: (1) zeros-not-miss (the draft's first wording, "zero the 1152") — every
    dark look then reads a hit at distance 0; (2) never-dark.
"""
import sys

import numpy as np

import experiments.pilot_b2 as pb
from experiments.jack_env import JackEnv
from experiments.mouth_eye import MouthEye
from experiments.w0 import random_action

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
NV, NH = 1152, 256
BO = (0.05, (3, 5, 9))
ARM = "_TEST-E2CM-H-BO"
MISS = np.zeros(NV, np.float32)
MISS[0::9] = 1.0


def world(arm, seed):
    from experiments.pilot_b2 import PILOT_RULE
    return pb.pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                          PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)


def run_pair(seed, n, act_seed, mutant=None):
    a, b = world(ARM, seed), world("E2CM-H", seed)
    assert isinstance(a, MouthEye) and isinstance(b, MouthEye)
    if mutant:
        a.env._blackout_step = mutant.__get__(a.env, JackEnv)
    rng = np.random.RandomState(act_seed)
    fails, onsets, lit, dark_n = [], [], 0, 0
    raw = {}

    def grab(env, key):                      # the raw look MouthEye was handed
        see = env._see

        def wrapped(o):
            raw[key] = np.asarray(o, np.float32).copy()
            return see(o)
        env._see = wrapped
    grab(a, "a"), grab(b, "b")
    oa, _ = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    same_tables = True
    open_win = None
    for t in range(n):
        act = random_action(rng)
        base_before = a.base.copy()
        oa, ra, ta, ua, ia = a.step(act)
        ob, rb, tb, ub, ib = b.step(act)
        looks = [(raw["a"], raw["b"], oa, ob, base_before)]
        if (ra, ta, ua) != (rb, tb, ub):
            fails.append(f"t{t} reward/end differ")
        if ta or ua:
            base2 = a.base.copy()
            oa2, ob2 = a.reset()[0], b.reset()[0]
            looks.append((raw["a"], raw["b"], oa2, ob2, base2))
        dark = ia.get("eye_dark", 0)
        if ia.get("eye_dark_onset", 0):
            if open_win is not None:
                fails.append(f"t{t} onset inside a window")
            open_win = [t, ia["eye_dark_onset"], 0]
            onsets.append((t, ia["eye_dark_onset"]))
        for xa, xb, ha, hb, bb in looks:
            if not np.array_equal(xa[NV:], xb[NV:]):
                fails.append(f"t{t} non-vision differs")
            if dark:
                dark_n += 1
                if not np.array_equal(xa[:NV], MISS):
                    fails.append(f"t{t} dark look is not the all-miss row")
                if np.any(ha[:NH] != 0):
                    fails.append(f"t{t} H's 256 not dark")
                if not np.array_equal(a.base, bb):
                    fails.append(f"t{t} H counted a look in the dark")
                lit += int(np.any(xb[:NV] != MISS))
            else:
                if not np.array_equal(xa[:NV], xb[:NV]):
                    fails.append(f"t{t} lit look differs")
                if same_tables and not np.array_equal(ha, hb):
                    fails.append(f"t{t} H's lit look differs from twin's")
        same_tables = same_tables and np.array_equal(a.meal, b.meal) and np.array_equal(a.base, b.base)
        if dark:
            if open_win is None:
                fails.append(f"t{t} dark without onset")
            else:
                open_win[2] += 1
                if open_win[2] == open_win[1]:
                    open_win = None
        elif open_win is not None:
            fails.append(f"window t{open_win[0]} D={open_win[1]} lit after {open_win[2]}")
            open_win = None
    return fails, onsets, lit, dark_n


def zeros_not_miss(self, o, info):
    o = JackEnv._blackout_step(self, o, info)
    if info.get("eye_dark"):
        o = o.copy()
        o[:NV] = 0.0                          # the draft's "zero the 1152": a hit at d = 0
    return o


def never_dark(self, o, info):
    JackEnv._blackout_step(self, o.copy(), info)
    return o


def main():
    pb.PILOT_E2CM_ARMS[ARM] = {**pb.arm_cfg("E2CM-H"), "eye_blackout": [BO[0], list(BO[1])]}
    ok = True
    for seed in (2101, 2102):
        f1, on1, lit1, dn = run_pair(seed, N, seed + 1)
        f2, on2, _, _ = run_pair(seed, N, seed + 7)
        good = not f1 and not f2 and on1 == on2 and len(on1) >= 3 and lit1 > 0
        print(f"(a)(b) {seed}: fails {len(f1)}/{len(f2)} {f1[:3]} onsets {len(on1)} "
              f"Ds {sorted(set(d for _, d in on1))} dark looks {dn} twin-saw-something {lit1}")
        print(f"(c) {seed}: onsets equal across actions {on1 == on2}")
        ok &= good
    for name, m in (("zeros-not-miss", zeros_not_miss), ("never-dark", never_dark)):
        fm, _, _, _ = run_pair(2101, N, 2102, mutant=m)
        print(f"(d) mutant {name} caught: {bool(fm)} ({len(fm)} fails, e.g. {fm[:1]})")
        ok &= bool(fm)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
