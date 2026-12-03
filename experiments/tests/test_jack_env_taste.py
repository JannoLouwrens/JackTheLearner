"""J40 (1 of 2): jack_env's `taste` option — the channel only.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_taste [N=3000]

World = J34's blackout cell (pilot world + paint="kind", eye="bins16",
terminal_obs="dying"), seeds 2101/2102, random actions, lives end crossed.

(a) DEFAULT = TODAY: taste=False and nothing passed both hash to the blackout
    test's GOLDEN (HEAD ec668081, before either option existed).
(b) TASTE ONLY ON INGESTION, beside a default twin (same seed, same actions):
    obs[:-5] byte-equal to the twin's on every look (incl. reborn obs from
    reset()), rewards and end flags equal; taste != 0 on exactly the steps
    whose info["meals"] rose, and 0 everywhere else; at least two eats seen
    (else (b) proves nothing; random actions eat rarely, hence N 3000).
(c) MUTANT with taste always on is caught by (b).

RESULT (2026-12-03, box, jack-std, nice 19, N = 3000, ~2 wall-min): PASS.
(a) 2/2 == golden. (b) 0 fails, 2 eats (2101: 0, 2102: 2) — taste lit on
exactly those 2 steps. (c) always-on mutant caught (3003 fails).
"""
import sys

import numpy as np

from experiments.jack_env import JackEnv
from experiments.tests.test_jack_env_blackout import GOLDEN, GOLDEN_N, cell_kw
from experiments.tests.test_jack_env_paint_cases import stream_sha
from experiments.w0 import random_action

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
TD = 5


def run_pair(seed, n, act_seed, env_cls=JackEnv):
    a, b = env_cls(seed=seed, **cell_kw(), taste=True), JackEnv(seed=seed, **cell_kw())
    rng = np.random.RandomState(act_seed)
    fails, eats = [], 0
    oa, ia = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    if not np.array_equal(oa[:-TD], ob) or np.any(oa[-TD:]):
        fails.append("first obs")
    meals = ia["meals"]
    for k in range(n):
        act = random_action(rng)
        oa, ra, ta, tra, ia = a.step(act)
        ob, rb, tb, trb, _ = b.step(act)
        if not np.array_equal(oa[:-TD], ob) or ra != rb or (ta, tra) != (tb, trb):
            fails.append(f"step {k}: non-taste stream differs")
        ate = ia["meals"] > meals
        meals = ia["meals"]
        eats += int(ate)
        if bool(np.any(oa[-TD:])) != ate or ia["tasted"] != int(ate):
            fails.append(f"step {k}: taste {oa[-TD:].round(2)} ate={ate}")
        if ta or tra:
            oa, _ = a.reset()
            ob, _ = b.reset()
            if not np.array_equal(oa[:-TD], ob) or np.any(oa[-TD:]):
                fails.append(f"step {k}: reborn obs")
    return fails, eats


class AlwaysOn(JackEnv):
    def _taste_obs(self, o, eats, *rest):     # J40 (2) added toxic_eats
        return super()._taste_obs(o, 1, *rest)


if __name__ == "__main__":
    ok = True
    for seed in GOLDEN:
        s0 = stream_sha(JackEnv(seed=seed, **cell_kw()), seed, GOLDEN_N, seed + 1)
        s1 = stream_sha(JackEnv(seed=seed, **cell_kw(), taste=False), seed, GOLDEN_N, seed + 1)
        good = s0 == s1 == GOLDEN[seed]
        print(f"(a) seed {seed}: default == taste=False == golden: {good}")
        ok &= good
    tot = 0
    for seed in GOLDEN:
        f, e = run_pair(seed, N, seed + 1)
        tot += e
        print(f"(b) seed {seed}: fails {len(f)} eats {e} {f[:3]}")
        ok &= not f
    print(f"(b) eats seen {tot} (need >= 2)")
    ok &= tot >= 2
    f, _ = run_pair(2101, N, 2102, env_cls=AlwaysOn)
    print(f"(c) always-on mutant caught: {bool(f)} ({len(f)} fails)")
    ok &= bool(f)
    print("PASS" if ok else "FAIL")
