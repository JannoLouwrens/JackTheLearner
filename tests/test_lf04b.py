"""J66: LF.04b's arms, its deal of outcomes and its reader (prereg/lf04b_living_teaches_b.md).

  toy     (seconds) on a toy world, through the real `pilot_b.make_b`: the noise twin keeps A's net and does other things;
          a real reward signal does not survive the deal; dealing only inside 32-decision stretches of the life leaves it
          readable (the mutant, caught); a learner whose reward follows his action learns, dealt he does not.
  reader  (seconds) planted rounds: PASS; each clause and each control alone turns it; a capped twin counted once is caught;
          each wrong net is VOID; unfinished, short or missing cells and drafts are refused; it reads once.
  chain   (~8 CPU-min, `chain` argument) LF4-L cut twice IS forge r3's R3-BK1 unbroken; B carried has the learner's nets at
          each reset; A never moves; S carried = S unbroken and is not L; a carry loaded as plain SAC is not S.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_lf04b.py [chain]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import gymnasium as gym   # noqa: E402
import numpy as np        # noqa: E402

import experiments.lf04b as M        # noqa: E402
import experiments.lf04b_read as R   # noqa: E402


class Slow(gym.Env):
    """A slow light swings; he is paid when it is bright (a signal in the look), and for matching it with his act."""
    observation_space = gym.spaces.Box(-2, 2, (3,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, act_pays=False):
        self.t, self.act_pays, self.acts = 0, act_pays, []

    def _o(self):
        return np.array([np.sin(self.t / 60), np.cos(self.t / 60), 0], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._o(), {}

    def step(self, a):
        x = self._o()[0]
        self.acts.append(float(a[0]))
        r = -abs(float(a[0]) - 0.8 * np.sign(x)) if self.act_pays else float(x > 0)
        self.t += 1
        return self._o(), r, self.t % 200 == 0, False, {}


def learner(T, lr=3e-4, act_pays=False, **kw):
    from stable_baselines3.common.vec_env import DummyVecEnv
    import experiments.pilot_b as pb
    env = Slow(act_pays)
    m = M.adopt(pb.make_b(DummyVecEnv([lambda: env]), seed=5, T=T, lr=lr, ent_coef="auto", gamma=0.5,
                          learning_starts=256), **kw)
    m.learn(T)
    return m, np.array(env.acts), env


def test_noise_twin():
    a, xa, _ = learner(640, lr=0.0)
    n, xn, _ = learner(640, lr=0.0, noise_moved=True)
    a2, xa2, _ = learner(640, lr=0.0)
    assert M.net_mark(a) == M.net_mark(n), "the noise twin has another net"
    assert np.array_equal(xa, xa2) and np.array_equal(xa[:256], xn[:256]), "A is not repeatable, or the warm-up moved"
    assert np.abs(xa[256:] - xn[256:]).mean() > 0.05, "the noise twin acts as A"
    assert len(a.net_marks) == 1 and M.same_net(a.net_marks[0], M.net_mark(a)), "A moved"


def test_the_deal():
    m, _, _ = learner(6400, lr=0.0)
    rb, n = m.replay_buffer, 8192
    corr = lambda d: abs(np.corrcoef(d.observations.numpy()[:, 0] > 0, d.rewards.numpy()[:, 0])[0, 1])

    def draw(f):
        np.random.seed(3)
        return f(rb)
    plain = draw(lambda b: b.sample(n))
    dealt = draw(lambda b: M._Dealt(b, 5, 32).sample(n))
    assert corr(plain) > 0.95 and corr(dealt) < 0.05, (corr(plain), corr(dealt))
    assert np.array_equal(plain.observations.numpy(), dealt.observations.numpy()) and \
        np.array_equal(plain.actions.numpy(), dealt.actions.numpy()), "the deal moved the rows"
    pair = lambda d: sorted(zip(d.rewards.numpy()[:, 0].tolist(), d.dones.numpy()[:, 0].tolist()))
    assert pair(plain) == pair(dealt), "reward and death were not dealt together, or some were lost"
    nxt = lambda d: abs(np.corrcoef(d.next_observations.numpy()[:, 0], d.dones.numpy()[:, 0])[0, 1])
    assert dealt.dones.numpy().sum() > 10 and nxt(dealt) < 0.05
    again, other = draw(lambda b: M._Dealt(b, 5, 32).sample(n)), draw(lambda b: M._Dealt(b, 5, 64).sample(n))
    assert np.array_equal(dealt.rewards, again.rewards) and not np.array_equal(dealt.rewards, other.rewards)

    # MUTANT: LF.04's own form, outcomes permuted inside stretches of 32 decisions of his life. The light is still readable.
    r0, k = rb.rewards.copy(), 6400 // 32
    idx = np.concatenate([32 * i + np.random.default_rng(i).permutation(32) for i in range(k)])
    rb.rewards[:6400] = r0[idx]
    seg = draw(lambda b: b.sample(n))
    rb.rewards[:] = r0
    assert corr(seg) > 0.5, f"the 32-decision mutant is not caught by this test: {corr(seg)}"
    print(f"signal in the draw: plain {corr(plain):.2f}, dealt {corr(dealt):.3f}, dealt inside 32 decisions {corr(seg):.2f}")


def test_dealt_does_not_learn():
    def score(**kw):
        m, _, env = learner(4096, act_pays=True, **kw)
        s = [np.array([np.sin(t / 60), np.cos(t / 60), 0], np.float32) for t in range(0, 380, 5)]
        a = m.predict(np.stack(s), deterministic=True)[0][:, 0]
        return float(np.mean(np.abs(a - 0.8 * np.sign([x[0] for x in s]))))
    L, S = score(), score(outcomes="draw")
    print(f"error of the act: learner {L:.2f}, dealt {S:.2f} (a constant 0 scores 0.80)")
    assert L < 0.45 and S > 0.6, (L, S)


# ---- the reader ----
def rec(arm, seed, early, late, capped=0, n=60, **over):
    """n finished lives, a straight step from `early` to `late` seconds at the middle; the last `capped` are cut at the cap."""
    sec = [early] * (n // 2) + [late] * (n - n // 2)
    d = 1_000_000 // (n + 1)
    lives = [{"seconds": float(x), "decisions": d, "cause": "starved", "meals": {}} for x in sec]
    for l in lives[n - capped:]:
        l["cause"] = "capped"
    lives.append({"seconds": 1.0, "decisions": 1_000_000 - n * d, "cause": "unfinished", "meals": {}})
    net = lambda k: {x: [str(k), [100.0 * np.cos(9 * k + i + seed) for i in range(4)], 100.0] for x in ("actor", "qf")}
    marks = [{"t": 0, "resets": k, **net(k)} for k in range(20 if arm in "LBS" else 1)]
    end = net(777) if arm in "LS" else net(marks[-1]["resets"])
    return dict({"pilot_arm": f"LF4-{arm}", "seed": seed, "T": 1_000_000, "decisions": 1_000_000, "rc": 0, "lives": lives,
                 "net_marks": marks, "net_end": end}, **over)


def cells(**edit):
    c = {(a, s): rec(a, s, 400, 1300 if a == "L" else 400) for a in R.ARMS for s in R.SEEDS}
    c.update({(a, 4602): rec(a, 4602, *v) if isinstance(v, tuple) else dict(c[(a, 4602)], **v) for a, v in edit.items()})
    return c


def verdict(**edit):
    return R.judge(cells(**edit), 336.0)["verdict"]


def test_reader():
    from unittest import mock
    from experiments import pilot_b_report
    with mock.patch.object(pilot_b_report, "_meals", lambda l: 0):
        assert verdict() == "PASS"
        assert verdict(L=(400, 700)) == "FAIL"               # over the twins by 300 < M
        assert verdict(L=(1000, 1300)) == "FAIL"             # over the twins, not over his own youth
        assert verdict(A=(400, 1000)) == verdict(B=(1000, 1000)) == "FAIL"      # one twin alone too good
        for a in "BNS":                                      # each control alone; B and N only 340 up, under the learner
            assert verdict(**{a: (400, 740)}) == "FAIL", a
            assert verdict(**{a: (400, 730)}) == "PASS", a
        assert verdict(A=(400, 500, 20)) == "FAIL"           # his twin's last third capped: 2 x 500 = 1000, gap 300
        with mock.patch.object(R, "fires", lambda X, t, m, wx, wt, f=R.fires: f(X, t, m, 1, 1)):
            assert verdict(A=(400, 500, 20)) == "PASS", "the mutant that counts a capped twin once is not caught"
        assert verdict(N=(400, 390, 20)) == "FAIL"           # a capped control: 2 x 390 fires
        away = rec("L", 4602, 400, 1300)["net_marks"]
        for a, e, w in (("B", {"net_marks": rec("B", 4601, 1, 1)["net_marks"]}, "not the learner's"),
                        ("S", {"net_marks": away[:-1]}, "19 marks"), ("A", {"net_end": away[3]}, "moved at lr 0"),
                        ("L", {"net_end": away[-1]}, "never learned")):
            o = R.judge(cells(**{a: e}), 336.0)
            assert o["verdict"] == "VOID" and w in o["void"][0], (a, o["void"])

        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "chains").mkdir()
            page = t / "p.md"
            from experiments import j24_launch as jl
            try:
                jl.set_variant("lf4")
                units = {u: jl.cells(u) for u in jl.SEEDS}
                assert jl.RUN_T == 1_000_000 and jl.MAX_SEGS == 4 and jl.STAMP == "**STATUS-CLAIM:"
                assert sorted(x for u in units.values() for x in u) == sorted((f"LF4-{a}", s) for a in R.ARMS for s in R.SEEDS)
                assert all(jl.raw_file(u) == R.BASE / f"chains/lf4_s{u}.json" for u in units)
                jl.set_variant("lf4p")
                assert jl.cells(1) == [(f"LF4-{a}", 4600) for a in "ABN"] and jl.raw_file(1) == R.BASE / "chains/lf4p_s1.json"
                assert jl._whole(rec("A", 4600, 400, 400)) and not jl._whole(rec("A", 4600, 400, 400, cut=True))
            finally:
                jl.set_variant("j24")

            def write(c, skip=None):
                for u, cl in units.items():
                    f = t / f"chains/lf4_s{u}.json"
                    f.unlink(missing_ok=True)
                    if u != skip:
                        f.write_text(json.dumps({"pin": "p", "cells": {f"{a}_s{s}": c[(a[4:], s)] for a, s in cl}}))

            def no(f, word):
                try:
                    f()
                except R.Refused as e:
                    return word in str(e)
                return False
            page.write_text("**STATUS: DRAFT\n**STATUS-CLAIM: DRAFT\n")
            assert no(lambda: R.read_margin(t, page), "not FROZEN") and no(lambda: R.read(t, page), "not stamped")
            page.write_text("**STATUS: FROZEN x\n**STATUS-CLAIM: SHUT\n")
            pil = {f"LF4-{a}_s4600": rec(a, 4600, 200, 200 + d) for a, d in (("A", 400), ("B", 600), ("N", 9000))}
            (t / "chains/lf4p_s1.json").write_text(json.dumps({"pin": "p", "cells": dict(pil, **{
                "LF4-B_s4600": rec("B", 4600, 1, 2, cut=True)})}))
            assert no(lambda: R.read_margin(t, page), "B s4600")
            (t / "chains/lf4p_s1.json").write_text(json.dumps({"pin": "p", "cells": pil}))
            m = R.read_margin(t, page)["M"]                  # B's sd, not A's and not the noise twin's
            assert abs(m - 2 * np.std([0] * 30 + [600] * 30, ddof=1) * 0.4 ** 0.5) < 1e-6
            assert no(lambda: R.read_margin(t, page), "already read once")
            write(cells())
            assert no(lambda: R.read(t, page), "not stamped"), "the claim was read on the pilot's stamp"
            page.write_text("**STATUS: FROZEN x\n**STATUS-CLAIM: FROZEN y\n")
            write(cells(), skip=4)
            assert no(lambda: R.read(t, page), "not home")
            write(cells(S={"cut": True}))
            assert no(lambda: R.read(t, page), "S s4602") and not (t / "reads.jsonl").exists()
            write(cells())
            assert R.read(t, page)["verdict"] == "PASS" and no(lambda: R.read(t, page), "already read once")


# ---- the real world, cut and carried ----
def _child(argv):
    import test_j24_chain as tj
    from experiments import pilot_b2 as P
    for a in ("LF4-L", "LF4-B", "LF4-S"):
        P.PILOT_LF4_ARMS[a]["param_resets"] = list(tj.K1_SHORT)
    P.PILOT_R3_ARMS["R3-BK1"]["param_resets"] = list(tj.K1_SHORT)
    tj._child(argv)


def test_chain():
    import test_j24_chain as tj

    def seg(*a):
        p = subprocess.run([sys.executable, __file__, "child", *map(str, a)], cwd=REPO, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        return json.loads(Path(a[5]).read_text())

    with tj._scratch("lf04b_") as w:
        def carried(arm, *plant, cuts=2):
            d = w / f"c_{arm}{len(plant)}"
            for i in range(cuts):
                assert seg("carried", arm, tj.SEED, d, 1, w / "x.json", *plant)["cut"]
            return seg("carried", arm, tj.SEED, d, "-", w / "x.json", *plant)
        same = lambda x, y: x["_actor"] == y["_actor"] and tj._strip(x)["lives"] == tj._strip(y)["lives"]
        r3 = seg("unbroken", "R3-BK1", tj.SEED, "-", "-", w / "r3.json")
        L = carried("LF4-L")
        assert same(L, r3) and L["terminal_obs"] == r3["terminal_obs"] == "dying", "LF4-L is not forge r3's learner"
        B, A, S, S1 = carried("LF4-B"), carried("LF4-A"), carried("LF4-S"), carried("LF4-S", cuts=0)
        res = lambda r: [m["resets"] for m in r["net_marks"]]
        assert res(L) == res(B) == res(S) == [0, 1, 2, 3] and res(A) == [0], (res(L), res(B), res(S), res(A))
        for x in (B, S):
            assert all(M.same_net(p, q) for p, q in zip(L["net_marks"], x["net_marks"])), "not handed the learner's nets"
        assert not M.same_net(L["net_marks"][0], L["net_marks"][1])
        assert M.same_net(A["net_marks"][0], L["net_marks"][0]) and M.same_net(A["net_marks"][0], A["net_end"])
        assert M.same_net(B["net_marks"][-1], B["net_end"]) and not M.same_net(L["net_marks"][-1], L["net_end"])
        assert same(S, S1) and S["net_end"] == S1["net_end"] and not same(S, L), "S's deal did not cross the cut, or did nothing"
        d = w / "c_plain"
        seg("carried", "LF4-S", tj.SEED, d, 1, w / "x.json")
        p = seg("carried", "LF4-S", tj.SEED, d, "-", w / "x.json", "plain_sac")
        assert not same(p, S), "a carry that forgot the deal is not caught"


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        _child(sys.argv[2:])
        sys.exit()
    for f in ([test_chain] if sys.argv[1:] == ["chain"] else
              [test_noise_twin, test_the_deal, test_dealt_does_not_learn, test_reader]):
        f()
        print("ok", f.__name__, flush=True)
    print("ALL PASS")
