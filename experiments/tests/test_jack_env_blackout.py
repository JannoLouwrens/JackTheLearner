"""J34 (1), ruling 144: jack_env's `eye_blackout` option.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_blackout [N=400]

World = J30's sighted cell's world: the pilot world (pilot_kw: d 0.75,
random layout + needs, spawn clear, food_floor_only, body eye + motor, lazy
audio, native substep) + paint="kind", eye="bins16", terminal_obs="dying";
seeds 2101/2102, random actions, life ends crossed.

(a) DEFAULT = TODAY: the obs/reward/end stream with nothing passed ==
    with eye_blackout=None == GOLDEN (sha taken from HEAD ec668081's code,
    before the option existed). Control that must differ: other actions.
(b) DARK EXACTLY AS RULED, beside a default twin (same seed, same actions):
    every non-vision number, reward and end flag byte-equal on every look
    (incl. the reborn obs reset() hands out); vision == 0 on exactly the
    looks with info["eye_dark"] == 1 and equal to the twin's otherwise;
    every onset is followed by exactly D dark steps; the twin's vision was
    non-zero on some dark look (else darkening proves nothing).
(c) FROZEN ONSETS: the onset list (step, D) is the same under two
    different action streams (keep-heading replays on the same onsets).
(d) MUTANT that never darkens is caught by (b).
(a') 12-21: the bins16 blackout stream == HEAD 5994b401's code (pre-row128).
(e) refusals: eye="rays16" (was "row128" until 12-21, J60 (i): row128 is
    built and proven in test_jack_env_blackout_h); rho 0; an empty D set.

RESULT (2026-12-02, box, jack-std, nice 19, N = 400, 54 CPU-s): PASS.
(a) 2/2 == default == HEAD ec668081 golden; control differs. (b) 0 fails;
10 / 14 onsets, D 3/5/9 all seen; twin's eye lit on 57 / 72 dark looks.
(c) onsets equal across action streams 2/2. (d) never-dark mutant caught
(57 fails). (e) 3/3. test_jack_env_paint still PASS beside it.
"""
import sys

import numpy as np

from experiments.jack_env import JackEnv
from experiments.tests.test_jack_env_paint_cases import pilot_kw, stream_sha
from experiments.w0 import random_action

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
NV = 80
GOLDEN_N = 400
GOLDEN = {  # HEAD ec668081 (pre-option), box aarch64, jack-std, N = 400
    2101: "088a0d3c0bc54411a98539bc10cc94d6854217c8e0c8e06e9403068494bd94c5",
    2102: "48586f80535405eb020c48806b8e42f7bd7bcb38022283dfec1225a52331884f"}
BO = (0.05, (3, 5, 9))              # dense, so N looks hold several windows
# (a') 12-21, J60 (i): the bins16 BLACKOUT stream itself, taken from HEAD 5994b401's
# code before row128 was admitted (box aarch64, jack-std, mujoco 3.17.0, N = 400), so widening the option is proven not to move bins16.
BO_GOLDEN = {
    2101: "27ee99594611d40ecc7e9433f17866f8b77e881967828b95ab42906dc77f3f41",
    2102: "8fc2b783efbae98fa5b56cc2c7352928d3670ce1c405677c6f16178ddf46a461"}


def cell_kw():
    return dict(pilot_kw(), eye="bins16", paint="kind", terminal_obs="dying")


def run_pair(seed, n, act_seed, env_cls=JackEnv):
    """Blackout env beside a default twin. Returns (failures, onsets, lit)."""
    a, b = env_cls(seed=seed, **cell_kw(), eye_blackout=BO), JackEnv(seed=seed, **cell_kw())
    rng = np.random.RandomState(act_seed)
    fails, onsets, lit, dark_run = [], [], 0, []
    oa, _ = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    if not np.array_equal(oa, ob):
        fails.append("first obs differs")
    open_win = None                   # [onset step, D, dark count]
    for t in range(n):
        act = random_action(rng)
        oa, ra, ta, ua, ia = a.step(act)
        ob, rb, tb, ub, ib = b.step(act)
        looks = [(oa, ob)]
        if (ra, ta, ua) != (rb, tb, ub):
            fails.append(f"t{t} reward/end differ")
        if ta or ua:
            looks.append((a.reset()[0], b.reset()[0]))
        dark = ia.get("eye_dark", 0)
        if ia.get("eye_dark_onset", 0):
            if open_win is not None:
                fails.append(f"t{t} onset inside a window")
            open_win = [t, ia["eye_dark_onset"], 0]
            onsets.append((t, ia["eye_dark_onset"]))
        for x, y in looks:
            if not np.array_equal(x[NV:], y[NV:]):
                fails.append(f"t{t} non-vision differs")
            if dark:
                if np.any(x[:NV] != 0):
                    fails.append(f"t{t} dark look not dark")
                lit += int(np.any(y[:NV] != 0))
            elif not np.array_equal(x[:NV], y[:NV]):
                fails.append(f"t{t} lit look differs")
        if dark:
            if open_win is None:
                fails.append(f"t{t} dark without onset")
            else:
                open_win[2] += 1
                if open_win[2] == open_win[1]:
                    open_win = None       # exactly D dark steps: closed
        elif open_win is not None:
            fails.append(f"window t{open_win[0]} D={open_win[1]} lit after {open_win[2]}")
            open_win = None
    return fails, onsets, lit


class NeverDark(JackEnv):
    def _blackout_step(self, o, info):
        super()._blackout_step(o.copy(), info)
        return o                      # draws and info as built; eye untouched


def main():
    ok = True
    # (a)
    for seed in (2101, 2102):
        s0 = stream_sha(JackEnv(seed=seed, **cell_kw()), seed, N, seed + 1)
        s1 = stream_sha(JackEnv(seed=seed, **cell_kw(), eye_blackout=None), seed, N, seed + 1)
        sc = stream_sha(JackEnv(seed=seed, **cell_kw()), seed, N, seed + 2)
        g = GOLDEN.get(seed) if N == GOLDEN_N else None
        good = s0 == s1 and sc != s0 and (g is None or g == s0)
        print(f"(a) {seed}: none==default {s0 == s1} golden {g == s0 if g else 'n/a'} "
              f"control differs {sc != s0}  sha {s0[:16]}")
        ok &= good
    # (a') the bins16 blackout stream == HEAD 5994b401's (pre-row128) code
    if N == GOLDEN_N:
        for seed in (2101, 2102):
            sb = stream_sha(JackEnv(seed=seed, **cell_kw(), eye_blackout=BO), seed, N, seed + 1)
            print(f"(a') {seed}: bins16 blackout == HEAD 5994b401 {sb == BO_GOLDEN[seed]}")
            ok &= sb == BO_GOLDEN[seed]
    # (b) + (c)
    for seed in (2101, 2102):
        f1, on1, lit1 = run_pair(seed, N, seed + 1)
        f2, on2, _ = run_pair(seed, N, seed + 7)
        good = not f1 and not f2 and on1 == on2 and len(on1) >= 3 and lit1 > 0
        print(f"(b) {seed}: fails {len(f1)}/{len(f2)} {f1[:3]} onsets {len(on1)} "
              f"Ds {sorted(set(d for _, d in on1))} lit-under-dark {lit1}")
        print(f"(c) {seed}: onsets equal across actions {on1 == on2}")
        ok &= good
    # (d)
    fm, _, _ = run_pair(2101, N, 2102, env_cls=NeverDark)
    print(f"(d) mutant never-dark caught: {bool(fm)} ({len(fm)} fails, e.g. {fm[:1]})")
    ok &= bool(fm)
    # (e)
    refused = 0
    for kw in (dict(pilot_kw(), eye="rays16", eye_blackout=BO),   # row128 admitted 12-21 (J60 (i))
               dict(cell_kw(), eye_blackout=(0.0, (8,))),
               dict(cell_kw(), eye_blackout=(0.1, ()))):
        try:
            JackEnv(seed=1, **kw)
        except ValueError:
            refused += 1
    print(f"(e) refusals {refused}/3")
    ok &= refused == 3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
