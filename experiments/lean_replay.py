"""Brain B's whole-life memory in less room, and exactly the same memory (opt-in: JACK_LEAN_REPLAY=1, `pilot_b.make_b`).

SB3's ReplayBuffer writes every look twice (as `obs`, then as the step before's `next_obs`) and writes numbers
that are always zero (a blind twin's eye: 1,152 of 1,194). This one
  - keeps each look once; `next_obs` is kept apart only where it is not the next row's `obs` (a death, a cut);
  - keeps the look in blocks of 32 numbers, and gives a block room only once something in it is not zero.
`sample` returns the same bytes from the same random draws, wrapped ring included, so the learner cannot tell
(`tests/test_lean_replay.py`: samples, a pickled carry, and a learning life of B compared bit for bit).
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples

BLOCK = 32


class LeanReplay(ReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto", n_envs: int = 1,
                 optimize_memory_usage: bool = False, handle_timeout_termination: bool = True):
        assert n_envs == 1 and not optimize_memory_usage and len(observation_space.shape) == 1, "one env, flat looks"
        super().__init__(1, observation_space, action_space, device, n_envs, False, handle_timeout_termination)
        n = self.buffer_size = max(int(buffer_size), 1)
        self.observations = self.next_observations = None        # nobody may read the dense arrays by mistake
        self.actions = np.zeros((n, 1, self.action_dim), self.actions.dtype)
        self.rewards, self.dones, self.timeouts = (np.zeros((n, 1), np.float32) for _ in range(3))
        self.width, self.look_dtype = int(self.obs_shape[0]), np.dtype(observation_space.dtype)
        self.blocks = [None] * -(-self.width // BLOCK)
        self.odd_next = {}         # row -> its next look, where that is not the next row's look
        self.last_next = None      # the newest row's next look: no row follows it yet

    def _look(self, x):
        return np.array(x, dtype=self.look_dtype).reshape(self.width)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        o, p = self._look(obs), self.pos
        if self.last_next is not None and self.last_next.tobytes() != o.tobytes():
            self.odd_next[(p - 1) % self.buffer_size] = self.last_next
        if self.buffer_size > 1:
            self.odd_next.pop(p, None)
        for i, b in enumerate(self.blocks):
            part = o[i * BLOCK:(i + 1) * BLOCK]
            if b is None:
                if not any(part.tobytes()):
                    continue
                b = self.blocks[i] = np.zeros((self.buffer_size, len(part)), self.look_dtype)
            b[p] = part
        self.last_next = self._look(next_obs)
        self.actions[p] = np.array(action).reshape(1, self.action_dim)
        self.rewards[p], self.dones[p] = np.array(reward), np.array(done)
        if self.handle_timeout_termination:
            self.timeouts[p] = np.array([i.get("TimeLimit.truncated", False) for i in infos])
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full, self.pos = True, 0

    def looks(self, rows):
        out = np.zeros((len(rows), self.width), self.look_dtype)
        for i, b in enumerate(self.blocks):
            if b is not None:
                out[:, i * BLOCK:(i + 1) * BLOCK] = b[rows]
        return out

    def next_looks(self, rows):
        out = self.looks((rows + 1) % self.buffer_size)
        newest = (self.pos - 1) % self.buffer_size
        for k, r in enumerate(rows.tolist()):
            if r == newest:
                out[k] = self.last_next
            elif r in self.odd_next:
                out[k] = self.odd_next[r]
        return out

    def _get_samples(self, batch_inds, env=None):
        np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))     # SB3 draws the env here: same stream
        done = self.dones[batch_inds, 0] * (1 - self.timeouts[batch_inds, 0])
        data = (self._normalize_obs(self.looks(batch_inds), env), self.actions[batch_inds, 0, :],
                self._normalize_obs(self.next_looks(batch_inds), env), done.reshape(-1, 1),
                self._normalize_reward(self.rewards[batch_inds, 0].reshape(-1, 1), env))
        return ReplayBufferSamples(*map(self.to_torch, data))
