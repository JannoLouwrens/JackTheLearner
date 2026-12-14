"""J55 arm K1-R (prereg/k1_bounded_buffer.md, owed item 2): FIFO + reservoir replay.

A recent FIFO (SB3's own circular ReplayBuffer, `buffer_size` slots) PLUS a
long-term reservoir of `reservoir_size` slots filled by Vitter's Algorithm R
over EVERY transition ever added (transition n, 1-based, is kept with
probability reservoir_size / n, replacing a uniformly chosen slot) — the
reservoir is a uniform sample of the whole life (Isele & Cosgun 2018; CLEAR,
Rolnick 2019, 1811.11682). `sample(n)` draws n/2 from each store (CLEAR's
50/50) and INTERLEAVES them (FIFO, reservoir, FIFO, ...), so every contiguous
even-sized slice — sbx cuts one draw of batch*gradient_steps into
`gradient_steps` batches — is exactly half and half.

Resets never touch either store (K1: replay kept). The insertion rng is the
buffer's own (seeded by `seed`), so a pickled carry resumes the same stream;
the sampling indices use numpy's global rng as SB3's base buffer does.
"""
from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3.common.buffers import ReplayBuffer


def _interleave(a, b):
    if a is None:
        return None
    out = th.empty((a.shape[0] + b.shape[0],) + tuple(a.shape[1:]), dtype=a.dtype, device=a.device)
    out[0::2], out[1::2] = a, b
    return out


class FifoReservoirBuffer(ReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto",
                 n_envs: int = 1, optimize_memory_usage: bool = False,
                 handle_timeout_termination: bool = True,
                 reservoir_size: int = 200_000, seed: int = 0):
        assert n_envs == 1 and not optimize_memory_usage, "one env, plain storage"
        super().__init__(buffer_size, observation_space, action_space, device, n_envs,
                         optimize_memory_usage, handle_timeout_termination)
        self.reservoir = ReplayBuffer(int(reservoir_size), observation_space, action_space,
                                      device, n_envs, False, handle_timeout_termination)
        self.reservoir_size = int(reservoir_size)
        self.n_seen = 0          # transitions ever offered to the reservoir
        self.res_filled = 0      # reservoir slots in use
        self.res_rng = np.random.default_rng(int(seed))

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        super().add(obs, next_obs, action, reward, done, infos)
        self.n_seen += 1
        if self.res_filled < self.reservoir_size:
            slot = self.res_filled
            self.res_filled += 1
        else:
            j = int(self.res_rng.integers(0, self.n_seen))
            if j >= self.reservoir_size:
                return
            slot = j
        r = self.reservoir
        r.pos = slot
        r.add(obs, next_obs, action, reward, done, infos)
        r.pos, r.full = self.res_filled % self.reservoir_size, self.res_filled >= self.reservoir_size

    def sample(self, batch_size: int, env=None):
        half = batch_size // 2
        assert half * 2 == batch_size, "an even batch: half FIFO, half reservoir"
        fifo = super().sample(half, env=env)
        inds = np.random.randint(0, self.res_filled, size=half)
        res = self.reservoir._get_samples(inds, env=env)
        return type(fifo)(*[_interleave(x, y) for x, y in zip(fifo, res)])
