"""J38 owed item 2: jack_env's `hindsight` option (the lab's outcome table as
17 extra senses; prereg/eye_race.md arms C-hind / T-noext / T-randlit).

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_hindsight

World = the eye race's (test_jack_env_blackout's cell_kw); a meal is forced as
test_jack_env_relocate does (`placed`).
(a) DEFAULT = TODAY: hindsight=None hashes to the blackout GOLDEN.
(b) width 80+..+17; all 17 channels ZERO before the first meal.
(c) LIVE imprint: after a forced meal on food F the table names the closest
    lit kind of the look he acted on; the bit is 1; the 16 channels equal
    that kind's bins16 row of the look handed out.
(d) UNLEARNING: with a tabled kind held near and no meal, it leaves after
    PATIENCE+1 decisions in "live", never in "noext".
(e) RANDLIT never reads the meal: its imprint equals the private stream's
    draw whatever the meal's kind (two foods, same draw sequence).
(f) MUTANTS caught: channels from the wrong kind; imprint that ignores the
    meal (always kind 0); unlearning that never fires.

RESULT (2026-12-03, box, jack-std, nice 19, ~3 wall-min): PASS. (a) 2/2 ==
golden. (b) 139 = 122+17, all zero. (c) 4/4 - but the closest kind at a meal
forced ON the food is wall (3) or obstacle (2), never food: the food under
him is outside the rays. The rule is the lab's; whether a learner's own
meals see food at the mouth is owed to item 4. (d) live {} / noext {2: 1}.
(e) {1: 1} both foods = the private draw. (f) 3/3 caught. First run hung:
the loop counted to the mutant's PATIENCE (1e9); now counts to the pin.
"""
import numpy as np

from experiments.jack_env import JackEnv
from experiments.fast_sim import BINS, N_KINDS
from experiments.tests.test_jack_env_blackout import GOLDEN, GOLDEN_N, cell_kw
from experiments.tests.test_jack_env_paint_cases import stream_sha
from experiments.tests.test_jack_env_relocate import placed

NV = BINS * N_KINDS


def forced_meal(seed, food, mode, cls=JackEnv):
    env = cls(seed=seed, **cell_kw(), hindsight=mode)
    placed(env, seed, food)
    o0 = env._hind_obs(env._obs(env.w.observe()))   # the look he acts on
    close0 = env._hind_vision(o0)
    o, r, term, trunc, info = env.step(np.zeros(env.action_space.shape))
    return env, o0, close0, o, info


def main():
    ok = True
    for seed in GOLDEN:                                          # (a)
        s = stream_sha(JackEnv(seed=seed, **cell_kw(), hindsight=None), seed,
                       GOLDEN_N, seed + 1)
        print(f"(a) seed {seed} default == golden: {s == GOLDEN[seed]}")
        ok &= s == GOLDEN[seed]
    base = JackEnv(seed=2101, **cell_kw()).observation_space.shape[0]
    env = JackEnv(seed=2101, **cell_kw(), hindsight="live")      # (b)
    o, _ = env.reset(seed=2101)
    b = o.shape[0] == base + 17 and not o[-17:].any()
    print(f"(b) width {o.shape[0]} = {base}+17, zero before a meal: {b}")
    ok &= b

    def live_case(cls=JackEnv):
        good = True
        for seed in (2101, 2102):
            for food in ("obj0", "obj1"):
                e, o0, c0, o, info = forced_meal(seed, food, "live", cls)
                want = int(np.unravel_index(int(c0.argmax()), c0.shape)[0])
                t = info["hind_table"]
                ch = o[-17:]
                row = e._hind_vision(o)[want]
                g = (info["meals"] >= 1 and t == {want: 1} and ch[-1] == 1.0
                     and np.array_equal(ch[:BINS], row))
                print(f"(c) {seed} {food}: meals {info['meals']} table {t} "
                      f"closest {want} chan==row {np.array_equal(ch[:BINS], row)}: {g}")
                good &= bool(g)
        return good
    ok &= live_case()

    def unlearn_case(mode, cls=JackEnv):
        e = cls(seed=2101, **cell_kw(), hindsight=mode)
        e.reset(seed=2101)
        near = np.zeros((N_KINDS, BINS), np.float32)
        near[2, 3] = 0.95                     # kind 2 at distance .05 < NEAR
        e._hind_table, e._hind_unfed = {2: 1}, {}
        for _ in range(JackEnv.HIND_PATIENCE + 1):   # the pin, not the mutant's
            e._hind_vis = near
            e._hind_update(0)
        return e._hind_table
    tl, tn = unlearn_case("live"), unlearn_case("noext")
    d = tl == {} and tn == {2: 1}
    print(f"(d) after {JackEnv.HIND_PATIENCE + 1} unfed near: live {tl}, noext {tn}: {d}")
    ok &= d

    def randlit_case():
        got = []
        for food in ("obj0", "obj1"):
            e, o0, c0, o, info = forced_meal(2101, food, "randlit")
            got.append(info["hind_table"])
        want = int(np.random.RandomState([2101, 0x41D5]).randint(N_KINDS))
        return got, all(g == {want: 1} for g in got)
    got, e_ok = randlit_case()
    print(f"(e) randlit tables {got} == private draw: {e_ok}")
    ok &= e_ok

    class WrongKind(JackEnv):
        def _hind_obs(self, o):
            o2 = super()._hind_obs(o)
            if self._hind_table:
                k = (max(self._hind_table, key=self._hind_table.get) + 1) % N_KINDS
                o2[-17:-1] = self._hind_vision(o)[k]
            return o2

    class IgnoreMeal(JackEnv):
        def _hind_update(self, eats):
            if eats > 0:
                self._hind_table[0] = self._hind_table.get(0, 0) + 1
            else:
                super()._hind_update(eats)

    class NeverUnlearn(JackEnv):
        HIND_PATIENCE = 10 ** 9

    m1 = not live_case(WrongKind)
    m2 = not live_case(IgnoreMeal)
    m3 = unlearn_case("live", NeverUnlearn) != {}
    print(f"(f) mutants caught: wrong-kind {m1}, ignore-meal {m2}, never-unlearn {m3}")
    ok &= m1 and m2 and m3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
