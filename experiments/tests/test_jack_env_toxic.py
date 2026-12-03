"""J40 (2 of 2): jack_env's `toxic` option — the toxic twin of food.

    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_jack_env_toxic

World = J34's blackout cell (pilot world + paint="kind", eye="bins16",
terminal_obs="dying"), seed 2101, taste=True on both sides. A meal is forced
by `w.respawn(at=<the food's xy>)` (the body lands on it and eats on decision
0, and again at 250 when the pilot world regrows it - that meal's illness
lands after N = 300, so N holds one illness), zero actions.

(a) DEFAULT = TODAY: toxic=None and nothing passed hash to the blackout
    test's GOLDEN (HEAD ec668081, before taste or toxic existed).
(b) TOXIC MEAL, Q_FIRST dose (.15), beside a twin with toxic=None (same
    seed, same placement, same actions): the meal at 0 is obj1's;
    its taste is TOXIC's (bitter > .35), the twin's SAFE's (bitter < .30);
    every look, reward and end flag equal to the twin's (taste excepted on the
    meal look) for every decision BEFORE the first loss; the first loss lands
    at decision 150 or 151 (30 s / 0.2 s, float boundary); on that decision
    i == twin's i - loss exactly; the losses end by decision 251 and sum to
    plants.illness_total(.15, 1) = .2017 (1e-9); the twin never loses any.
(c) SAFE FOOD (obj0) with obj1 toxic: the whole stream equals the twin's
    for N decisions; no loss, nothing owed, SAFE's taste.
(d) LETHAL DOSE (1.0, cost 1.16): he dies of "integrity" between decisions
    150 and 251, the twin does not; owed is 0 after the death (new body).
(e) MUTANTS caught: illness with no delay (by b), every food toxic (by c),
    a toxic meal that tastes safe (by b).

RESULT (2026-12-03, box, jack-std, nice 19, ~3 wall-min): PASS. (a) 2/2 ==
golden. (b) bitter .54 vs twin .09; first loss at decision 151, total
.2017, i min .8203 (twin 1.0); stream equal to the twin before it. (c) equal
for 300 decisions. (d) integrity death at decision 239. (e) no-delay caught
(first loss at 1), every-food-toxic caught (differs at 1), tastes-safe
caught (bitter .09). test_jack_env_taste still PASS (mutant signature only).
"""
import numpy as np

from experiments.jack_env import JackEnv
from experiments.plants import Q_FIRST, illness_total
from experiments.tests.test_jack_env_blackout import GOLDEN, GOLDEN_N, cell_kw
from experiments.tests.test_jack_env_paint_cases import stream_sha

SEED, N, TD, BITTER = 2101, 300, 5, -4      # taste is the LAST 5; bitter is [1]


def placed(env, food):
    env.reset(seed=SEED)
    xy = env.w.data.xpos[env.w.model.body(food).id][:2]
    env.w.respawn(at=(float(xy[0]), float(xy[1])))
    return env


def run(food, dose, env_cls=JackEnv, n=N):
    a = placed(env_cls(seed=SEED, **cell_kw(), taste=True, toxic=("obj1", dose)), food)
    b = placed(JackEnv(seed=SEED, **cell_kw(), taste=True), food)
    z = np.zeros(a.action_space.shape)
    rows = []
    for k in range(n):
        oa, ra, ta, tra, ia = a.step(z)
        ob, rb, tb, trb, ib = b.step(z)
        rows.append(dict(k=k, oa=oa, ob=ob, ra=ra, rb=rb, ta=ta or tra, tb=tb or trb,
                         ia=ia, ib=ib, i_a=a.w.drives.state.i, i_b=b.w.drives.state.i))
        if ta or tra or tb or trb:
            break
    return rows


def check_toxic(rows):
    f = []
    meal = [r["k"] for r in rows if r["ia"]["toxic_meals"]]
    if not meal or meal[0] != 0 or any(k < N - 150 for k in meal[1:]):
        return [f"toxic meals at {meal}, want 0 then none whose illness lands by N"]
    r0 = rows[0]
    if not r0["oa"][BITTER] > 0.35 or not r0["ob"][BITTER] < 0.30:
        f.append(f"meal taste bitter {r0['oa'][BITTER]:.2f} vs twin {r0['ob'][BITTER]:.2f}")
    loss = [r["k"] for r in rows if r["ia"]["toxin_loss"] > 0]
    if not loss:
        return f + ["no loss ever"]
    k1 = loss[0]
    if k1 not in (150, 151):
        f.append(f"first loss at decision {k1}, want 150/151")
    for r in rows[:k1]:
        same = (np.array_equal(r["oa"][:-TD], r["ob"][:-TD]) and r["ra"] == r["rb"]
                and r["ta"] == r["tb"])
        if r["k"] > 0:
            same &= np.array_equal(r["oa"], r["ob"])
        if not same:
            f.append(f"stream differs before the illness at {r['k']}")
            break
    r1 = rows[k1]
    want = max(0.0, r1["i_b"] - r1["ia"]["toxin_loss"])
    if abs(r1["i_a"] - want) > 1e-12:
        f.append(f"onset i {r1['i_a']:.6f} != twin {r1['i_b']:.6f} - loss")
    if loss[-1] > 251:
        f.append(f"loss still landing at {loss[-1]}")
    tot = sum(r["ia"]["toxin_loss"] for r in rows)
    if abs(tot - illness_total(Q_FIRST, 1.0)) > 1e-9:
        f.append(f"total loss {tot:.6f} != {illness_total(Q_FIRST, 1.0):.6f}")
    if any(r["ta"] for r in rows):
        f.append("Q_FIRST dose killed him")
    return f


def check_safe(rows):
    f = []
    for r in rows:
        if (not np.array_equal(r["oa"], r["ob"]) or r["ra"] != r["rb"]
                or r["ia"]["toxin_loss"] or r["ia"]["toxin_owed"] or r["ia"]["toxic_meals"]):
            f.append(f"safe meal: stream/toxin differs at {r['k']}")
            break
    if not rows[0]["ia"]["meals"] or rows[0]["oa"][BITTER] > 0.30:
        f.append(f"safe meal not eaten / tastes bitter ({rows[0]['oa'][BITTER]:.2f})")
    return f


def check_lethal(rows):
    last = rows[-1]
    f = []
    if not last["ta"] or last["ia"]["death_cause"] != "integrity":
        f.append(f"no integrity death (ended {last['k']}, {last['ia'].get('death_cause')})")
    elif not 150 <= last["k"] <= 251:
        f.append(f"died at {last['k']}, outside 150..251")
    if last["tb"]:
        f.append("twin died")
    if last["ta"] and last["ia"]["toxin_owed"] != 0.0:
        f.append(f"owed after death {last['ia']['toxin_owed']}")
    return f


class NoDelay(JackEnv):
    def _install_toxin(self):
        super()._install_toxin()
        orig = self._tox.ingest
        self._tox.ingest = lambda t, p, d: orig(t - 30.0, p, d)


class AllToxic(JackEnv):
    def step(self, action):
        before = sum(self.w.drives.ate_total.values())
        out = super().step(action)
        from experiments.plants import TOXIC
        ate_other = (sum(self.w.drives.ate_total.values()) - before
                     - out[4]["toxic_meals"])
        for _ in range(ate_other):
            self._tox.ingest(self.w.drives.t, TOXIC, self.toxic[1])
        return out


class TastesSafe(JackEnv):
    def _taste_obs(self, o, eats, toxic_eats=0):
        return super()._taste_obs(o, eats, 0)


if __name__ == "__main__":
    ok = True
    for seed in GOLDEN:
        s0 = stream_sha(JackEnv(seed=seed, **cell_kw()), seed, GOLDEN_N, seed + 1)
        s1 = stream_sha(JackEnv(seed=seed, **cell_kw(), toxic=None), seed, GOLDEN_N, seed + 1)
        good = s0 == s1 == GOLDEN[seed]
        print(f"(a) seed {seed}: default == toxic=None == golden: {good}")
        ok &= good
    rows = run("obj1", Q_FIRST)
    f = check_toxic(rows)
    k1 = next((r["k"] for r in rows if r["ia"]["toxin_loss"] > 0), None)
    tot = sum(r["ia"]["toxin_loss"] for r in rows)
    print(f"(b) toxic meal: bitter {rows[0]['oa'][BITTER]:.2f} (twin {rows[0]['ob'][BITTER]:.2f}),"
          f" first loss @{k1}, total {tot:.4f}, i min {min(r['i_a'] for r in rows):.4f}"
          f" (twin {min(r['i_b'] for r in rows):.4f}) fails {f}")
    ok &= not f
    f = check_safe(run("obj0", Q_FIRST))
    print(f"(c) safe meal beside a toxic world: fails {f}")
    ok &= not f
    rows = run("obj1", 1.0)
    f = check_lethal(rows)
    print(f"(d) lethal dose: ended @{rows[-1]['k']} cause {rows[-1]['ia']['death_cause']!r}"
          f" fails {f}")
    ok &= not f
    for name, cls, chk, food in (("no delay", NoDelay, check_toxic, "obj1"),
                                 ("every food toxic", AllToxic, check_safe, "obj0"),
                                 ("toxic tastes safe", TastesSafe, check_toxic, "obj1")):
        f = chk(run(food, Q_FIRST, env_cls=cls))
        print(f"(e) mutant '{name}' caught: {bool(f)} {f[:2]}")
        ok &= bool(f)
    print("PASS" if ok else "FAIL")
