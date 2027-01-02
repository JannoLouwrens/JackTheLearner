"""Pool line P3: the newborn nets study before they act. PYTHONPATH=. /data/venvs/jack-std/bin/python experiments/tests/test_r8_study.py"""
import numpy as np

from experiments.forge import r8_study as R


def learner(reset=(256,), **k):
    from sbx import SAC
    m = SAC("MlpPolicy", "Pendulum-v1", learning_starts=64, train_freq=32, gradient_steps=32, batch_size=8, param_resets=list(reset), seed=1, policy_kwargs=dict(net_arch=[8]))
    return R.studying(m, **k) if k else m


def weights(m):
    import jax
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(m.policy.actor_state.params)])


def test_study_is_done_at_the_redraw_before_he_acts_again():
    m, seen = learner(study=128), []
    own = m.train

    def spy(gradient_steps, batch_size):
        own(gradient_steps, batch_size)
        seen.append((m.num_timesteps, m.reset_idx, m.extra))
    m.train = spy
    m.learn(512)
    assert [e for t, r, e in seen if r == 0] and all(e == 0 for t, r, e in seen if r == 0)
    assert all(e == 128 for t, r, e in seen if r == 1)                 # all of it inside the very round that redrew him, none later
    plain = learner()
    plain.learn(512)
    assert m._n_updates == plain._n_updates + 128


def test_no_study_is_the_seat_number_for_number():
    a = learner()
    a.learn(512)
    b = learner(study=0)                                               # built after a has lived: both draw memories from numpy's one global stream, seeded when he is built
    b.learn(512)
    assert np.array_equal(weights(a), weights(b)) and b.extra == 0


def test_spread_gives_the_same_total_and_not_at_once():
    own, R.CYCLE = R.CYCLE, 256
    try:
        s, e = learner((256, 512), study=128), learner((256, 512), spread=128)
        e.learn(256 + 64)
        assert e.extra < 128
        s.learn(768)
        e = learner((256, 512), spread=128)
        e.learn(768)
    finally:
        R.CYCLE = own
    assert s.extra == 256 and 256 - 2 * R.GS <= e.extra <= 256


def test_one_or_the_other_in_whole_rounds():
    for k in (dict(study=100), dict(study=64, spread=64)):
        try:
            learner(**k)
        except ValueError:
            continue
        raise AssertionError(k)


def test_he_can_be_saved(tmp="/data/tmp/r8_study_test"):
    from sbx import SAC
    m = learner(study=64)
    m.learn(320)
    m.save(tmp)
    assert np.array_equal(weights(SAC.load(tmp)), weights(m))


def test_split_and_filled():
    life = lambda n, c, m=0: dict(decisions=n, cause=c, floor_meals=m, apples=0)
    lives = [life(252_000, "energy"), life(18_000, "energy", 18), life(230_000, "capped")]
    assert R.split(lives)[2:] == (1, 1) and abs(sum(R.split(lives)[:2]) - 18) < 1e-6
    f = R.filled([[1, 90, 5, 9], [20, 90, 0, 9]])
    assert f.tolist() == [[10, 90, 1, 9], [20, 90, 0, 9]]               # only ever better, and the other nine tenths untouched


def test_says_sees_a_hole_closed_and_not_a_hole_moved():
    t = np.array([[10., 90., 5., 5.]] * 12)
    closed, moved = t.copy(), t.copy()
    closed[:, 2], moved[:, 2], moved[:, 3] = 1, 1, 10
    assert R.says(closed, t)["hole"] and not R.says(moved, t)["hole"] and not R.says(t, t)["hole"]


def test_verdict_takes_the_smallest_that_feeds_him():
    rows = [dict(G=g, meals=m, decisions=4000) for g, m in ((1, 0), (1, 1), (5, 7), (5, 8), (20, 9), (20, 9))]
    assert R.verdict(rows, {1: 3.4, 2: 3.4})["says"].endswith("= 5")
    assert R.verdict([dict(r, meals=1) for r in rows], {1: 3.4, 2: 3.4})["says"] == "STUDY ALONE DOES NOT FEED HIM"


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k, flush=True)
