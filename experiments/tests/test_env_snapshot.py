"""J60 part (c): a world snapshot taken between decisions resumes the SAME life byte-for-byte.
Mutants that must fail: restore without rebuilding the C twins; a re-seeded fresh world (sheeprl today)."""
import pickle

import numpy as np
import pytest

from experiments.brain_a import env_snapshot_probe as P


def test_snapshot_resumes_the_same_life():
    r = P.probe(seed=4103, n1=150, n2=150)
    assert r["snapshotable"] and r["resumed_identical"]
    assert not r["control_reseeded_identical"]          # the control must fail


def test_plain_pickle_cannot_take_the_world():
    from experiments.brain_a.in_world import make
    env = make(seed=4103, world="e2h"); env.reset(seed=4103)
    with pytest.raises(TypeError):
        pickle.dumps(env)


def test_mutant_without_native_rebuild_does_not_resume(monkeypatch):
    import experiments.native_substep as N
    from experiments.brain_a.in_world import make
    env = make(seed=4103, world="e2h"); env.reset(seed=4103)   # built native BEFORE the patch
    assert set(env.env.w._native) == {"contacts", "drives", "water", "synth"}
    monkeypatch.setattr(N, "apply_native_substep", lambda w, fma_norm=True: None)
    env.action_space.seed(7)
    acts = [env.action_space.sample() for _ in range(60)]
    P._stream(env, acts[:30])
    resumed = P.restore(P.snapshot(env))
    live = P._stream(env, acts[30:])
    try:
        res = P._stream(resumed, acts[30:])
    except Exception:
        return                                           # broken restore crashes: mutant red
    assert res != live
