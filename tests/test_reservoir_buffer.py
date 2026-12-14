"""J55 owed item 2: FifoReservoirBuffer (experiments/reservoir_buffer.py). jack-std only.

Planted: (1) the FIFO half holds exactly the newest `buffer_size`; (2) the
reservoir is UNIFORM over the whole life — 40 buffers (seeds), cap 200, N 5,000
transitions: the pooled index histogram (10 bins) passes χ² (p > 0.01), and a
recent-biased MUTANT (reservoir = the newest 200, i.e. a second FIFO) fails it
(p < 1e-6); (3) a sampled batch interleaves FIFO, reservoir, FIFO, ... so every
even slice is exactly 50/50 (rows are tagged by their index; FIFO rows are all
≥ N - cap_fifo); (4) a pickle round-trip carries the insertion rng: the copy and
the original keep identical reservoirs over 2,000 more adds; (5) real sbx learns
2,000 Pendulum decisions through it via make_b, finite."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

try:
    import gymnasium as gym
    from scipy.stats import chisquare
    from experiments.reservoir_buffer import FifoReservoirBuffer
except ImportError:
    print("SKIP (not jack-std)")
    sys.exit(0)

OBS = gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)
ACT = gym.spaces.Box(-1, 1, (1,), np.float32)


def _fill(buf, n, start=0):
    for i in range(start, start + n):
        o = np.full((1, 3), float(i), dtype=np.float32)
        buf.add(o, o + 0.5, np.zeros((1, 1), np.float32), np.array([float(i)]),
                np.zeros(1), [{}])


def _res_ids(buf):
    return buf.reservoir.observations[:buf.res_filled, 0, 0].astype(int)


def test_fifo_holds_newest():
    b = FifoReservoirBuffer(100, OBS, ACT, device="cpu", reservoir_size=50, seed=1)
    _fill(b, 1_000)
    assert set(b.observations[:, 0, 0].astype(int)) == set(range(900, 1_000))
    assert b.res_filled == 50 and b.n_seen == 1_000


def _chi(ids, N):
    h, _ = np.histogram(ids, bins=10, range=(0, N))
    return chisquare(h).pvalue


def test_reservoir_uniform_and_mutant_caught():
    N, cap = 5_000, 200
    ids = []
    for s in range(40):
        b = FifoReservoirBuffer(100, OBS, ACT, device="cpu", reservoir_size=cap, seed=s)
        _fill(b, N)
        r = _res_ids(b)
        assert len(set(r)) == cap
        ids.extend(r.tolist())
    p = _chi(ids, N)
    assert p > 0.01, p
    # MUTANT through the real add(): an rng that always replaces (slot = the
    # newest index mod cap) turns the reservoir into a second FIFO
    class _Always:
        def integers(self, lo, hi):
            return (hi - 1) % cap
    mutant = []
    for s in range(40):
        b = FifoReservoirBuffer(100, OBS, ACT, device="cpu", reservoir_size=cap, seed=s)
        b.res_rng = _Always()
        _fill(b, N)
        mutant.extend(_res_ids(b).tolist())
    pm = _chi(mutant, N)
    assert pm < 1e-6, pm
    print(f"  reservoir chi2 p={p:.3f}  fifo-mutant p={pm:.1e}")


def test_batch_interleaves_half_half():
    np.random.seed(0)
    b = FifoReservoirBuffer(100, OBS, ACT, device="cpu", reservoir_size=500, seed=2)
    _fill(b, 5_000)
    s = b.sample(256)
    ids = s.observations[:, 0].numpy().astype(int)
    assert (ids[0::2] >= 4_900).all()               # FIFO rows: the newest 100
    assert (ids[1::2] < 4_900).mean() > 0.9          # reservoir rows: the whole life
    assert np.allclose(s.next_observations[:, 0].numpy(), ids + 0.5)
    assert np.allclose(s.rewards[:, 0].numpy(), ids)  # rows stay whole across fields


def test_pickle_carries_rng():
    b = FifoReservoirBuffer(100, OBS, ACT, device="cpu", reservoir_size=300, seed=3)
    _fill(b, 1_000)
    c = pickle.loads(pickle.dumps(b))
    _fill(b, 2_000, 1_000)
    _fill(c, 2_000, 1_000)
    assert (_res_ids(b) == _res_ids(c)).all() and c.n_seen == 3_000


def test_real_sbx_learns_through_it():
    try:
        import sbx  # noqa: F401
    except ImportError:
        print("  SKIP real-sbx check (not jack-std)")
        return
    from stable_baselines3.common.vec_env import DummyVecEnv
    from experiments import pilot_b as pb
    venv = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
    m = pb.make_b(venv, 7, 1_000_000, buffer_size=1_000,
                  replay_buffer_class=FifoReservoirBuffer,
                  replay_buffer_kwargs={"reservoir_size": 1_500, "seed": 7},
                  learning_starts=500)
    m.learn(2_000)
    rb = m.replay_buffer
    print("  sbx:", type(rb).__name__, rb.n_seen, rb.res_filled, m.num_timesteps)
    assert isinstance(rb, FifoReservoirBuffer) and rb.n_seen == m.num_timesteps >= 2_000 and rb.res_filled == 1_500
    import jax
    leaves = jax.tree_util.tree_leaves(m.policy.actor_state.params)
    assert all(np.isfinite(np.asarray(x)).all() for x in leaves)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
