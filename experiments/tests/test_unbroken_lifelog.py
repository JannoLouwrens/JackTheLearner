"""J60 (c), ruling 240: the LIFE LOG half of an unbroken life. Under JACK_UNBROKEN=1 a run cut mid-life
and resumed must log exactly the lives an unbroken run logs (same starts, lengths, meals, causes), and
`read_lives` must count each meal once. Mutant that must fail: resume without restoring the logger's
state (the 12-22 code-read's bug) -> the cut life's pre-cut meals count twice and its start is wrong.
Fake world (dies every 100 steps, eats every 10) stands in for E2CM-H; the world half is tested in
test_unbroken_world_join.py, the vector-env routing of `jack_life_state` here on two real E2CM-H workers."""
import json
import os
import sys

import gymnasium as gym
import numpy as np

from experiments.brain_a import in_world as W


class _Fake(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self):
        self.k = 0

    def reset(self, *, seed=None, options=None):
        self.k = 0
        return np.zeros(2, np.float32), {}

    def step(self, a):
        self.k += 1
        te = self.k >= 100
        return np.zeros(2, np.float32), 0.0, te, False, {"meals_this_life": self.k // 10,
                                                         "death_cause": "energy" if te else ""}


def _steps(e, n):
    for _ in range(n):
        if e.step(np.zeros(2))[2]:
            e.reset()


def _recs(d):
    return [json.loads(x) for f in sorted(os.listdir(d)) if f.startswith("lives_")
            for x in open(os.path.join(d, f))]


def _as_workers(d):
    """These loggers ran in the main process (train=False); in a run they live in vector workers."""
    for f in os.listdir(d):
        if f.startswith("lives_"):
            p = os.path.join(d, f)
            rows = [dict(json.loads(x), train=True) for x in open(p)]
            open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    return str(d)


def _key(lives):
    return sorted((l["start"], l["decisions"], l["meals"], l["cause"]) for l in lives
                  if l["cause"] not in ("unfinished", "cut"))


def _cut_run(d, restore_logger):
    os.environ["JACK_UNBROKEN"] = "1"
    a = W.LifeLog(_Fake(), str(d)); a.reset(seed=4101)
    _steps(a, 250)                                   # cut at 250: life 3 is 50 steps in, 5 meals
    world_k, life = a.env.k, a.jack_life_state
    a.close()
    W.write_resume_offset(str(d), ckpt_step=250, segment=1, n_envs=1)
    b = W.LifeLog(_Fake(), str(d)); b.reset(seed=4101)
    b.env.k = world_k                                # the world half (WorldSnap in a real run)
    if restore_logger:
        b.jack_life_state = life
    _steps(b, 150)
    b.close()
    return _recs(d)


def _unbroken_run(d):
    os.environ["JACK_UNBROKEN"] = "1"
    e = W.LifeLog(_Fake(), str(d)); e.reset(seed=4101)
    _steps(e, 400)
    e.close()
    return _recs(d)


def test_cut_equals_unbroken(tmp_path):
    cut = _cut_run(tmp_path / "cut", True)
    one = _unbroken_run(tmp_path / "one")
    assert _key(cut) == _key(one) == [(0, 100, 10, "energy"), (100, 100, 10, "energy"),
                                      (200, 100, 10, "energy"), (300, 100, 10, "energy")]
    assert [l["cause"] for l in cut].count("cut") == 1
    r = W.read_lives(_as_workers(tmp_path / "cut"), n_envs=1, window=(200, 400))
    u = W.read_lives(_as_workers(tmp_path / "one"), n_envs=1, window=(200, 400))
    assert r["meals_total"] == u["meals_total"] == 40          # each meal once
    assert r["late_lives"] == u["late_lives"] == 2 and r["late_meals_a_life"] == u["late_meals_a_life"]
    assert r["cut_prefixes_dropped"] == 1


def test_mutant_no_logger_restore_double_counts(tmp_path):
    cut = _cut_run(tmp_path, False)
    assert _key(cut) != [(0, 100, 10, "energy"), (100, 100, 10, "energy"),
                         (200, 100, 10, "energy"), (300, 100, 10, "energy")]
    assert W.read_lives(_as_workers(tmp_path), n_envs=1)["meals_total"] == 45   # the 5 pre-cut meals twice


def test_snapshot_refused_without_matching_offset(tmp_path):
    os.environ["JACK_UNBROKEN"] = "1"
    b = W.LifeLog(_Fake(), str(tmp_path)); b.reset(seed=4101)   # no resume_offset.json -> clock 0
    try:
        b.jack_life_state = {"t": 250, "start": 200, "meals": 5, "seed": 4101}
    except RuntimeError:
        return
    raise AssertionError("a snapshot from another clock was accepted")


def test_flag_off_close_is_unfinished(tmp_path):
    os.environ.pop("JACK_UNBROKEN", None)
    e = W.LifeLog(_Fake(), str(tmp_path)); e.reset(seed=4101)
    _steps(e, 50); e.close()
    assert [l["cause"] for l in _recs(tmp_path)] == ["unfinished"]


def test_vector_routing_two_real_workers(tmp_path):
    from experiments.brain_a import unbroken_resume as U
    os.environ["JACK_UNBROKEN"] = "1"
    d = str(tmp_path)
    v = gym.vector.AsyncVectorEnv([lambda s=s: W.make(seed=s, world="e2h", life_log=d) for s in (4103, 4104)])
    try:
        v.reset(seed=[4103, 4104])
        v.single_action_space.seed(7)
        for _ in range(30):
            v.step(np.stack([v.single_action_space.sample() for _ in range(2)]))
        life = U._life(v)
        assert [l["t"] for l in life] == [30, 30] and [l["seed"] for l in life] == [4103, 4104]
        v.set_attr(U.LIFE_ATTR, life)                # same clock: accepted
        try:
            v.set_attr(U.LIFE_ATTR, [dict(l, t=31) for l in life])
        except Exception:                            # noqa: BLE001  (worker error re-raised)
            pass
        else:
            raise AssertionError("worker accepted a snapshot from another clock")
    finally:
        v.close()


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(Path(tempfile.mkdtemp())); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
