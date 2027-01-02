"""experiments/predicts.py and page "predicts" of forge/plate_job.py. Run: PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_predicts.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import pilot_b as B
B._single_thread()
import gymnasium as gym                                                     # noqa: E402
import jax                                                                  # noqa: E402
from sbx import SAC                                                         # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize      # noqa: E402
from experiments import predicts as X                                       # noqa: E402
from experiments.forge import plate_job as J                                # noqa: E402

leaves = jax.tree.leaves
same = lambda x, y: all(np.array_equal(p, q) for p, q in zip(leaves(x), leaves(y)))
part = lambda m, k: m.policy.qf_state.params["params"][k]


class Slide(gym.Env):
    """Four numbers he moves by his push, and 118 that are noise. No pay: only the loss can teach anything about what comes next."""
    observation_space = gym.spaces.Box(-9, 9, (122,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (8,), np.float32)

    def look(self):
        return np.concatenate([self.x, self.g.normal(size=118)]).astype(np.float32)

    def reset(self, **k):
        self.g, self.x, self.t = np.random.default_rng(0), np.zeros(4), 0
        return self.look(), {}

    def step(self, a):
        self.x, self.t = np.clip(self.x + a[:4], -3, 3), self.t + 1
        return self.look(), 0.0, False, self.t % 200 == 0, {}


def learner(build, n=640, **k):
    v = VecNormalize(DummyVecEnv([Slide]), norm_reward=False)
    m = build(v, 0, 50_000, ent_coef="auto", learning_starts=128, **k)
    m.learn(n)
    return m


def test_without_the_loss_it_is_the_control(**k):
    """The whole update of arm P with weight 0 (the loss computed, times nothing) is arm E number for number; with the loss it is not."""
    e = learner(X.make(B.make_b, 0), **k)

    def zero(venv, *a, **k):
        m = X.make(B.make_b, 0)(venv, *a, **k)
        m.__class__ = X.predicting(0.0)
        return m
    z, p = learner(zero, **k), learner(X.make(B.make_b), **k)
    assert type(e.replay_buffer) is k.get("replay_buffer_class", type(e.replay_buffer))
    assert type(e) is X.EncoderSAC and type(z) is not X.EncoderSAC and e._n_updates == z._n_updates == p._n_updates > 400
    for f in ("actor_state", "qf_state"):
        for q, r in zip(leaves(getattr(e.policy, f).params), leaves(getattr(z.policy, f).params)):
            assert np.allclose(q, r, atol=1e-5), f
    assert not same(part(e, "encoder"), part(p, "encoder"))


def test_without_the_loss_it_is_the_control_on_turned_memories():
    from experiments.lab_turned_learn import TurnedReplay
    test_without_the_loss_it_is_the_control(replay_buffer_class=TurnedReplay, replay_buffer_kwargs={"turn_seed": 0})


def test_the_loss_reaches_the_encoder_only():
    """Its gradient: the encoder and its own next-latent net, never the critics' heads; nothing flows into the slow copy; the actor cannot move the encoder."""
    m = learner(X.make(B.make_b), 200)
    st, d = m.policy.qf_state, m.replay_buffer.sample(64)
    o, u, n = (np.asarray(x.numpy(), np.float32) for x in (d.observations, d.actions, d.next_observations))
    g = jax.grad(lambda p: X.ahead(st, p, o, u, n)[1])(st.params)["params"]
    size = {k: max(float(np.abs(x).max()) for x in leaves(g[k])) for k in g}
    assert size["encoder"] > 0 and size["latent"] > 0 and size["heads"] == 0, size
    slow = jax.grad(lambda t: X.ahead(st.replace(target_params=t), st.params, o, u, n)[1])(st.target_params)
    assert max(float(np.abs(x).max()) for x in leaves(slow)) == 0
    a = m.policy.actor_state
    ga = jax.grad(lambda p: a.apply_fn(p, o).mode().sum())(a.params)["params"]
    assert max(float(np.abs(x).max()) for x in leaves(ga["encoder"])) == 0 < max(float(np.abs(x).max()) for x in leaves(ga["head"]))


def test_one_encoder():
    """He acts through the critic's encoder, in both arms, also right after a redraw; the redraw takes the encoder and the next-latent net too."""
    for w in (0, X.WEIGHT):
        m = learner(X.make(B.make_b, w), 512, param_resets=[384])
        assert m.reset_idx == 1 and same(m.policy.actor_state.params["params"]["encoder"], part(m, "encoder"))
    m = learner(X.make(B.make_b), 256)
    old = {k: leaves(part(m, k))[1].copy() for k in ("encoder", "latent", "heads")}
    m.param_resets, m.reset_idx = [1], 0
    m._maybe_reset_params()
    assert all(not np.allclose(old[k], leaves(part(m, k))[1]) for k in old)


def test_it_learns_to_foresee():
    """On a slide moved by his push the taught net foresees better than "nothing changes", and the untaught one does not. A target cut loose from the look is caught."""
    p, e = learner(X.make(B.make_b), 2_000), learner(X.make(B.make_b, 0), 2_000)
    a, b = X.probe(p), X.probe(e)
    print("   taught", a, X.pulls(p), "| untaught", b, flush=True)
    assert a["miss_ratio"] < .8 < b["miss_ratio"] and a["directions"] > 1.5
    was = p.replay_buffer.next_observations.copy()
    p.replay_buffer.next_observations[:] = np.random.default_rng(1).permutation(was)
    assert X.probe(p)["miss_ratio"] > a["miss_ratio"]


def test_a_saved_brain_opens():
    m = learner(X.make(B.make_b), 256)
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        m.save(d + "/b.zip")
        assert same(SAC.load(d + "/b.zip").policy.qf_state.params, m.policy.qf_state.params)


def test_true_lives(page="predicts"):
    """Each arm lives in his world through cell(): the right learner, whole, and refused when it is another. His memory is exactly full at the end, as at 300,000
    decisions (J73 lost 20 kernels to a side number that had never met that)."""
    was, n, seen, seed = B.make_b, 5_600, [], J.PAGES[page]["timing_seed"]

    def sized(*a, **k):
        assert k.get("buffer_size") is None, "the page's memory holds the whole life"
        seen.append(was(*a, **{**k, "buffer_size": n}))
        return seen[-1]
    B.make_b = sized
    try:
        with tempfile.TemporaryDirectory(dir="/data/tmp") as d:      # with its nets kept, as in the kernel: P and E crashed there until 01-02, after every decision was lived
            R = {a: dict(J.cell(page, a, seed, n, keep=d), rc=0) for a in "PEBC"}
            assert all(r["kept"] is True and np.load(f"{d}/actor_{page}_{a}_{seed}.npz")["mean"].shape == (122,) for a, r in R.items()), {a: r["kept"] for a, r in R.items()}
        assert B.make_b is sized
    finally:
        B.make_b = was
    assert len(seen) == 4 and all(m.replay_buffer.full and m.replay_buffer.pos == 0 for m in (x[0] if isinstance(x, tuple) else x for x in seen))
    for a, r in R.items():
        assert J.fault(r, page, a, seed, n) is None, (a, J.fault(r, page, a, seed, n))
        print("   ", a, r["pilot_arm"], r["updates"], "updates", r["latent"], flush=True)
        for bad in (dict(weight=3.0), dict(param_resets_done=1), dict(pilot_arm="R4-P6"), dict(latent=None if a in "PE" else {"x": 1})):
            assert J.fault(dict(r, **bad), page, a, seed, n), (a, bad)
    assert R["P"]["updates"] == R["E"]["updates"] == R["B"]["updates"] < R["C"]["updates"], "C studies from decision 2,500"
    # until he has learned anything, the four live the same life where their warm-up is the same
    assert R["P"]["lives"][0] == R["E"]["lives"][0] == R["B"]["lives"][0]


def test_true_lives_on_turned_memories():
    """The same on page predicts2; a cell that learned on memories as they were is refused."""
    test_true_lives("predicts2")


def test_one_turn_for_look_push_and_next_look():
    """What the encoder is given: look, push and next look of one row are all turned by the same k bins, and nothing but the turn is changed."""
    from experiments.lab_turned import N, P as PUSH
    from experiments.lab_turned_learn import TurnedReplay, spin, turn
    got = []
    box, act = Slide.observation_space, Slide.action_space
    q = TurnedReplay(64, box, act, turn_seed=3)
    g = np.random.default_rng(1)
    for _ in range(64):
        q.add(g.normal(size=(1, 122)).astype(np.float32), g.normal(size=(1, 122)).astype(np.float32), g.uniform(-.6, .6, (1, 8)).astype(np.float32), np.zeros(1), np.zeros(1), [{}])
    d = q._get_samples(np.arange(64))
    o, u, x = (np.asarray(t) for t in (d.observations, d.actions, d.next_observations))
    for i in range(64):
        fits = [k for k in range(N) if np.allclose(o[i], turn(q.observations[i], np.array([k]))[0], atol=1e-5)]
        want = q.actions[i, 0].copy()
        want[PUSH] = np.clip(spin(want[None, PUSH], np.array(fits))[0], -1, 1)
        assert len(fits) == 1 and np.allclose(x[i], turn(q.next_observations[i], np.array(fits))[0], atol=1e-5) and np.allclose(u[i], want, atol=1e-5)
        got += fits
    assert len(set(got)) > N // 2, "they are turned, and not all alike"


def rec(a, s, T=300_000, meals=10, die=0):
    lives = [dict(decisions=5000, floor_meals=meals, apples=0, cause="energy" if i % 10 < die else "capped") for i in range(T // 5000)]
    lives[-1]["decisions"] += J.due(T) - T
    return dict(page="predicts", plate=a, seed=s, born_free=True, kept=True, rc=0, decisions=J.due(T), senses=122, lives=lives, wall_s=1000., looks_with_food=[10, 10], nearest_feeds=[2, 5],
                looks_with_a_mark=[0, 0], param_resets_done=5 if T == 300_000 else 0, pilot_arm="R4-C5" if a == "C" else "R4-BK1", weight={"P": 10., "E": 0.}.get(a), updates=T,
                latent=dict(directions=9., miss_ratio=.5) if a in "PE" else None)


def test_the_read(page="predicts"):
    keep, more = J.OUT, dict(page=page, **(dict(turned=True, marks_turned=False) if page in J.TURNED else {}))
    try:
        with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
            J.OUT = Path(d)
            Path(d, page).mkdir()

            def says(better):
                for u in J.units(page):
                    J.home(page, u).write_text(json.dumps({"cells": {
                        f"{a}|{s}": dict(rec(a, s, meals=better.get(a, (10, 5))[0] + s % 3, die=better.get(a, (10, 5))[1]), **more) for a, s in J.plan(page, u)["cells"]}}))
                return J.judge(page, J.load(page))
            v = says({"P": (20, 2)})
            assert v["says"] == "EATS MORE AND LIVES LONGER" and v["judged"] == "P" and v["latent"]["P"]["directions"] == 9
            assert says({"P": (20, 2), "E": (20, 2)})["says"] == "ABOVE TODAY, BUT NOT SHOWN TO BE THE LOSS"
            assert says({"P": (20, 2), "C": (25, 1)})["says"] == "ABOVE BOTH, BUT NOT ABOVE PLAIN VARIATION"
            assert says({"P": (20, 2), "C": (25, 3)})["says"] == "LIVES LONGER"
            assert says({"P": (4, 8)})["says"] == "PREDICTING COSTS HIM" and says({})["says"] == "NOT SHOWN"
            c = J.plan(page, "timing")
            J.home(page, "timing").write_text(json.dumps({"cells": {f"{a}|{s}": dict(rec(a, s, c["T"]), **more) for a, s in c["cells"]}}))
            t = J.timing(page)
            assert c["T"] == 20_000 and t["hours_a_kernel"] == round(1000 / 3600 * 300_000 / 15_000, 2) and set(t["latent"]) == {"P", "E"}
            assert J.plan("hold", "timing")["T"] == J.plan("four", "timing")["T"] == 30_000
    finally:
        J.OUT = keep
    all_seeds = [s for p in J.PAGES for s in (J.seeds(p) if p != "three" else ())]
    assert len(set(all_seeds)) == len(all_seeds) and not set(J.seeds("predicts")) & set(range(1761, 1781)), "1761-1780 are the lab's draft"


def test_the_read_on_turned_memories():
    test_the_read("predicts2")
    r = dict(rec("P", 1901), page="predicts2", turned=True, marks_turned=False)
    assert J.fault(r, "predicts2", "P", 1901, 300_000) is None and "turned" in J.fault(dict(r, turned=False), "predicts2", "P", 1901, 300_000)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n, flush=True)
