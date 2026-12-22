"""J60 (c), ruling 240: the world half reaches sheeprl's AsyncVectorEnv workers, one blob per env.
Two E2CM-H worlds (seeds 4103/4104) in a real AsyncVectorEnv under JACK_UNBROKEN=1: snapshot through
`get_attr`, step on, restore through `set_attr`, replay the same actions -> byte-identical stream.
Mutant that must fail: skip the restore (the world simply continues) -> the replayed stream differs."""
import os
import sys

import numpy as np


def _vec():
    import gymnasium as gym
    from experiments.brain_a.in_world import make
    os.environ["JACK_UNBROKEN"] = "1"                 # inherited by the workers
    fns = [lambda s=s: make(seed=s, world="e2h") for s in (4103, 4104)]
    v = gym.vector.AsyncVectorEnv(fns)
    v.reset(seed=[4103, 4104])
    return v


def _run(v, acts):
    out = []
    for a in acts:
        o, r, te, tr, _ = v.step(a)
        out.append((np.asarray(o).tobytes(), np.asarray(r).tobytes(), te.tobytes(), tr.tobytes()))
    return out


def _acts(v, n):
    v.single_action_space.seed(7)
    return [np.stack([v.single_action_space.sample() for _ in range(v.num_envs)]) for _ in range(n)]


def _join(do_restore):
    from experiments.brain_a import unbroken_resume as U
    v = _vec()
    try:
        acts = _acts(v, 80)
        _run(v, acts[:40])
        blobs = U._world(v)
        assert blobs is not None and len(blobs) == 2 and blobs[0] != blobs[1]
        first = _run(v, acts[40:])
        if do_restore:
            v.set_attr(U.WORLD_ATTR, blobs)
        again = _run(v, acts[40:])
        assert (again == first) is do_restore            # restore: identical; mutant: differs
    finally:
        v.close()


def test_world_join_restores_each_worker():
    _join(True)


def test_mutant_no_restore_differs():
    _join(False)


def test_world_join_absent_by_default():
    from experiments.brain_a.in_world import make
    os.environ.pop("JACK_UNBROKEN", None)
    assert not hasattr(make(seed=4103, world="e2h"), "jack_world_state")


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
