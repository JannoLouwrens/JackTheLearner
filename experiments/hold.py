"""J73 (2): one choice lasts K decisions (PUBLISHED_PRIORS section 19, candidate 2; TAAC's "SAC-Nrep", arXiv 2104.06521). Opt-in; only forge/plate_job's page "hold" uses it.

HeldLives    PilotLives whose step lives the push up to K decisions: pay = sum of g^i r_i, info["held"] = decisions really lived. Death or the life's cap ends the hold.
HeldReplay   SB3's own memory, same draws, that also keeps g^held for each row; sbx's SAC multiplies the next value by it, so a short hold is discounted by what was lived.
HeldSAC      sbx's SAC whose clock (num_timesteps) counts decisions LIVED: warm-up, redraws and the end of the run fall where they always did.
held_make_b  brain B with 32/K choices between trainings instead of 32, and the same 32 updates: as many updates a lived decision as today (a hold cut short adds < .1 %). A hold
             longer than 32 (only ever a must-fail arm) trains after each choice, with as many updates as it lasted.
K = 1 is today's learner number for number (tests/test_hold.py).
gap          PUBLISHED_PRIORS section 19's table on a trained brain: how far apart his critics rate the 16 headings, and whether the two critics agree.
toy          the known answer: Mountain Car, TAAC's settings (their Tables 5, 6 and I.1), hold 1 against 3.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import gymnasium as gym
from sbx import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import TrainFreq

from experiments.pilot_b import GAMMA, TRAIN_FREQ, PilotLives

WAYS = 2 * np.pi * np.arange(16) / 16


def live_on(step, action, k, gamma):
    """`step` up to k times with one push. A hold ends early at death or a cut."""
    pay = 0.0
    for i in range(k):
        o, r, term, trunc, info = step(action)
        pay += gamma ** i * r
        if term or trunc:
            break
    return o, pay, term, trunc, dict(info, held=i + 1)


def held_lives(k, gamma=GAMMA):
    if k < 1 or (TRAIN_FREQ % k and k % TRAIN_FREQ):
        raise ValueError(f"a hold of {k} does not fit {TRAIN_FREQ}")

    class HeldLives(PilotLives):
        def step(self, action):
            return live_on(super().step, action, k, gamma)
    return HeldLives


class HeldEnv(gym.Wrapper):
    """The same for any gym task (the toy, the tests)."""

    def __init__(self, env, k, gamma):
        super().__init__(env)
        self.k, self.gamma = k, gamma

    def step(self, action):
        return live_on(self.env.step, action, self.k, self.gamma)


class HeldReplay(ReplayBuffer):
    """clip: None = pay as it is; c = TAAC's reward normaliser (I.1: moving mean and second moment of the SAMPLED pay, speed 8, cut at +-c)."""

    def __init__(self, *a, gamma, clip=None, batch=256, **k):
        super().__init__(*a, **k)
        self.gamma, self.clip, self.batch = float(gamma), clip, batch
        self.powers = np.zeros((self.buffer_size, self.n_envs), np.float32)
        self.L, self.m1, self.m2 = 0, 0.0, 0.0

    def add(self, obs, next_obs, action, reward, done, infos):
        self.powers[self.pos] = [self.gamma ** i["held"] for i in infos]
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        assert self.n_envs == 1
        d = super()._get_samples(batch_inds, env)
        pay = d.rewards
        if self.clip is not None:
            r = pay.numpy().astype(float)
            for j in range(0, len(r), self.batch):
                x = r[j:j + self.batch]
                eta = 8 / (self.L + 8)
                self.m1, self.m2, self.L = (1 - eta) * self.m1 + eta * x.mean(), (1 - eta) * self.m2 + eta * (x ** 2).mean(), self.L + 1
                r[j:j + self.batch] = np.clip((x - self.m1) / np.sqrt(max(self.m2 - self.m1 ** 2, 1e-12)), -self.clip, self.clip)
            pay = self.to_torch(r.astype(np.float32))
        return d._replace(rewards=pay, discounts=self.to_torch(self.powers[batch_inds].reshape(-1, 1)))


class HeldSAC(SAC):
    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)
        self.num_timesteps += infos[0]["held"] - 1          # one was counted when the choice was made


def held_make_b(own, k):
    """pilot_b.make_b -> the same brain B, choosing every k-th decision."""
    def make(venv, *a, **kw):
        if kw.get("replay_buffer_class") is not None:
            raise ValueError("a hold needs its own memory")
        g = GAMMA if kw.get("gamma") is None else float(kw["gamma"])
        m = own(venv, *a, **{**kw, "replay_buffer_class": HeldReplay, "replay_buffer_kwargs": dict(gamma=g)})
        if type(m) is not SAC or type(m.replay_buffer) is not HeldReplay or m.train_freq.frequency != TRAIN_FREQ:
            raise ValueError("a hold is built on plain brain B only")
        m.__class__ = HeldSAC
        m.train_freq, m.gradient_steps = TrainFreq(max(1, TRAIN_FREQ // k), m.train_freq.unit), max(TRAIN_FREQ, k)
        return m
    return make


def headings(U):
    """(n, 8) pushes -> (n, 16, 8): each turned to the sixteen headings, size kept (critic_picks.sixteen)."""
    U = np.asarray(U, float)
    V = np.repeat(U[:, None], 16, 1)
    r = np.minimum(1.0, np.hypot(U[:, 6], U[:, 7]))[:, None]
    V[..., 6], V[..., 7] = r * np.cos(WAYS), r * np.sin(WAYS)
    return V


def both(model, o, U):
    """His two critics on normalised looks o (n, d) and pushes U (n, m, 8) -> (2, n, m)."""
    n, m = U.shape[:2]
    q = model.policy.qf.apply(model.policy.qf_state.params, np.repeat(np.asarray(o, np.float32), m, 0), U.reshape(n * m, -1).astype(np.float32))
    return np.asarray(q, float).reshape(2, n, m)


def table(turned, own) -> dict:
    """turned (2, n, 16): both critics on the headings; own (2, n): on the push he made. The rule reads `share` and `agree`."""
    low, o = turned.min(0), own.min(0)
    spread = float(np.percentile(o, 95) - np.percentile(o, 5))
    g = float(np.median(low.max(1) - low.min(1)))
    d = np.abs(turned[0].argmax(1) - turned[1].argmax(1))
    return dict(looks=int(turned.shape[1]), spread=round(spread, 4), best_less_worst=round(g, 4), share=round(g / spread, 5) if spread > 0 else None,
                agree=round(float((np.minimum(d, 16 - d) <= 2).mean()), 4))


def gap(model, late=20_000, most=1_000) -> dict:
    """On his own looks with food in sight, from the last `late` decisions lived (evenly thinned to `most`), at the pushes he made."""
    b, n, lived = model.replay_buffer, model.replay_buffer.size(), 0
    if b.full and int(model.num_timesteps) > b.buffer_size:    # exactly full has lost nothing: 300,000 rows of 300,000 decisions (this refused all twenty B cells of J73's first flight)
        raise ValueError("a memory that forgot")
    held = np.round(np.log(b.powers[:n, 0]) / np.log(b.gamma)) if hasattr(b, "powers") else np.ones(n)
    first = n - int(np.searchsorted(np.cumsum(held[::-1]), late))
    rows = np.arange(max(first, 0), n)
    rows = rows[b.observations[rows, 0, :16].max(1) > 0]
    if len(rows) < 50:
        return dict(looks=int(len(rows)), share=None, agree=None)
    rows = rows[np.unique(np.linspace(0, len(rows) - 1, most).astype(int))]
    o, U = model.get_vec_normalize_env().normalize_obs(b.observations[rows, 0]), b.actions[rows, 0]
    return table(both(model, o, headings(U)), both(model, o, U[:, None])[..., 0])


# ---- the known answer -------------------------------------------------------------------------------------------------------------------------
TOY_HOLDS, TOY_SEEDS, TOY_T = (1, 3), (1, 2, 3), 100_000
TOY_WARM = 20_000            # the one mend (12-28). At 1,000 (one life) every run scored 0: random pushes held 3 reach the goal in 19 of 100 lives, held 1 in 0 of 100, and a
#                              learner that never met the goal only learns to sit still. The paper gives no warm-up; 20,000 is its released TAAC config's (alf taac_bipedal_walker_conf.py).


def toy(k, seed, T=TOY_T, warm=TOY_WARM) -> dict:
    """TAAC: lr 1e-4, discount .99, memory 1e5, batch 256, tau .005, 2 x 256 ReLU, one update a frame, entropy target log(.1 * 2), pay normalised and cut at 5.
    Ours: an update for each frame LIVED (k after each choice), TOY_WARM random frames first. Score: 20 greedy lives, plain pay.
    found: times the goal was reached while he learned, and in the warm-up alone (so a 0 says whether there was anything to learn from)."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    g = .99
    v = DummyVecEnv([lambda: HeldEnv(gym.make("MountainCarContinuous-v0"), k, g)])
    m = HeldSAC("MlpPolicy", v, learning_rate=1e-4, gamma=g, buffer_size=100_000, batch_size=256, tau=.005, learning_starts=warm, train_freq=1, gradient_steps=k,
                ent_coef="auto", target_entropy=float(np.log(.2)), policy_kwargs=dict(net_arch=[256, 256]), replay_buffer_class=HeldReplay,
                replay_buffer_kwargs=dict(gamma=g, clip=5.0), seed=seed)
    m.learn(T)
    b = m.replay_buffer
    n = b.size()
    goal, lived = b.rewards[:n, 0] > 50, np.cumsum(np.round(np.log(b.powers[:n, 0]) / np.log(g)))
    e, got = gym.make("MountainCarContinuous-v0"), []
    for j in range(20):
        (o, _), total, end = e.reset(seed=10_000 + j), 0.0, False
        while not end:
            u = m.predict(o, deterministic=True)[0]
            for _ in range(k):
                o, r, term, trunc, _ = e.step(u)
                total, end = total + r, term or trunc
                if end:
                    break
        got.append(total)
    return dict(toy=k, seed=seed, decisions=int(m.num_timesteps), updates=int(m._n_updates), score=round(float(np.mean(got)), 2),
                found=int(goal.sum()), found_warm=int((goal & (lived <= warm)).sum()))


def known(rows) -> dict:
    """Theirs (Figure 9, read off): hold 1 at 0 for all 100k, hold 3 at 94 on all three seeds from 70k on.
    HOLDS iff hold 3 ends >= 80 on at least 2 of 3 seeds AND its mean is >= 30 above hold 1's."""
    R = {(r["toy"], r["seed"]): r for r in rows}
    if len(rows) != 6 or set(R) != {(k, s) for k in TOY_HOLDS for s in TOY_SEEDS} or any(not TOY_T <= r["decisions"] < TOY_T + 3 for r in rows):
        raise ValueError("toy runs missing or not whole")
    one, three = ([R[k, s]["score"] for s in TOY_SEEDS] for k in TOY_HOLDS)
    if sum(x >= 80 for x in three) >= 2 and np.mean(three) - np.mean(one) >= 30:
        return dict(hold_1=one, hold_3=three, KNOWN="HOLDS")
    return dict(hold_1=one, hold_3=three, KNOWN="FAILS", WHY=why_fails([R[3, s] for s in TOY_SEEDS]))


def why_fails(three) -> str:
    """Ruling 309, written before the second flight came home: how a FAILS is read, from held 3's three runs. No reading lets the page fly."""
    if any("found_warm" not in r for r in three):
        return "not recorded"
    if sum(r["score"] >= 80 for r in three) >= 2:
        return "held 3 learned it, but held 1 did too: the toy did not part them"
    return "the wrapper or its settings are at fault" if sum(r["found_warm"] > 0 for r in three) >= 2 else "the toy never put the question"


if __name__ == "__main__":
    if sys.argv[1:2] != ["toy"]:
        sys.exit(__doc__)
    from experiments.pilot_b import _single_thread
    _single_thread()
    print(json.dumps(toy(*map(int, sys.argv[2:]))), flush=True)
