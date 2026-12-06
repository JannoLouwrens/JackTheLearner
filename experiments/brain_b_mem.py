"""Brain B with a memory (ORDERS J29, PLAN part "His brain", stage 1, step 2 COMBINE).

Published design built from: Ni, Eysenbach & Salakhutdinov 2022, "Recurrent model-free RL can
be a strong baseline for many POMDPs" (arXiv 2110.05038), code `pomdp-baselines@e7c19c32`
(MIT, (c) 2021-22 Tianwei Ni; cloned at /data/vendor_src/pomdp-baselines). CODE ONLY, no
weights. This is a port, not a home-made learner: the network layout below is the authors'
`policies/models/recurrent_actor.py` + `recurrent_critic.py` + `policies/rl/sac.py`, rewritten
in torch 2.15 + gymnasium because their pins (torch 1.12, gym 0.21) live only in
/data/venvs/sb3-17 and their own main.py measured >= 2.3 CPU-s per update on this box
(experiments/brain_b_row7_shim.py, 11-18). Why not a library: under jack-std, sb3_contrib 2.9.2
has only RecurrentPPO and sbx 0.28 has no recurrent SAC (checked 11-27).

Task: Pendulum-V = gymnasium Pendulum-v1 observing only index 2 (angular velocity), 200 steps,
as `envs/pomdp/__init__.py` registers it (partially_obs_dims=[2]).

OURS BESIDE THEIRS (configs/pomdp/pendulum/v/rnn.yml + the model files):
  setting                      theirs                            ours
  seq model / separate         LSTM, separate actor & critic     same
  embeddings obs/act/rew       32 / 8 / 8, ReLU FeatureExtractor same (Linear+ReLU)
  rnn hidden / layers          128 / 1, orthogonal W, zero b     same
  shortcut embedder            critic: (o,a)->48; actor: o->32   same
  heads                        128-128 Q1,Q2 and policy          same
  lr / alpha lr / gamma / tau  3e-4 / 3e-4 / 0.9 / 0.005         same
  entropy                      auto, target -|A|                 same
  batch / seq len              32 whole 200-step episodes        same
  updates per env step         1 (per 200-step rollout: 200)     same
  init / iters                 5 random episodes + 250 x 200     same (51,000 steps)
  eval                         20 deterministic episodes         same
  framework / env lib          torch 1.12, gym 0.21 Pendulum     torch 2.15, gymnasium 1.4 Pendulum-v1  (DIFFERS)
  replay buffer                seq_replay_buffer_vanilla         whole-episode tensors in a list (Pendulum
                                                                 episodes are all exactly 200 -> no masks)
  init                         Mlp fanin/0.1, last +-3e-3, pi +-1e-3  same; embedders = torch default (theirs: plain nn.Linear too)
  CPU threads                  default                           1 (box is shared; declared)
Any other difference found later is a bug in the port, not a choice.

S17 OPTION (e) (stage2_a_vs_b S17; PRIORS §5 'Memory cost'; ruling 169): two opt-in settings,
absent = the recipe above, byte-equal. `c["core"] = "gru"` swaps nn.LSTM for nn.GRU (same
orthogonal weights / zero biases; state carried as a 1-tuple so stored-state replay is shared);
`c["ratio"]` = updates per env step (recipe 1.0; Ni et al. 2023, arXiv 2307.03864 App. C.4,
trains memory tasks at 0.25). Neither has re-earned B-7c's band: any cell using them is
UNREPRODUCED until a frozen re-earn row reads it.

CHUNKED STORED-STATE REPLAY (ORDERS J34 (4); stage2_a_vs_b row 12; PRIORS §6 R2D2 2019).
Option `c["chunk"] = (L, burn)`; absent / None = the whole-episode learner above, unchanged.
His lives run 10^3-10^4 decisions, so whole-life sequences cannot be replayed; the record's
form is R2D2's: store the recurrent state at every step while acting, replay a fixed-length
window starting from the STORED state, run the first `burn` steps without gradient to refresh
it, and take the loss only on the remaining L - burn steps; a window never crosses an episode
end. Settings beside R2D2's (Kapturowski et al. 2019, ICLR):
  setting              R2D2                                  ours
  sequence / burn-in   80 / 40, adjacent windows overlap 40  (L, burn) given; stage 2 row 12: 64 / 32
  window start         fixed grid, stride 40                 uniform in [0, T-L] per episode  (DIFFERS)
  stored state         acting network's, per step            actor: acting state; critic: its encoder
                                                             stepped beside the actor while acting (R2D2
                                                             has one net; SAC has two)  (DIFFERS)
  target net state     same stored state, own burn-in        same (critic's stored state, target burns in)
  priority             TD-error prioritised                  uniform  (DIFFERS; Ni's replay is uniform)
The misaligned SAC update is Ni's, applied to the window: L+1 observations, L actions.
"""
import argparse, json, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym

torch.set_num_threads(1)
CFG = dict(obs_emb=32, act_emb=8, rew_emb=8, rnn=128, layers=(128, 128), lr=3e-4, alpha_lr=3e-4,
           gamma=0.9, tau=0.005, batch=32, init_eps=5, iters=250, ep_len=200, eval_eps=20)
LOG_STD_MIN, LOG_STD_MAX = -20, 2


class PendulumV(gym.Wrapper):
    def __init__(self):
        super().__init__(gym.make("Pendulum-v1"))
        self.observation_space = gym.spaces.Box(-8.0, 8.0, (1,), np.float32)

    def reset(self, **k):
        o, i = self.env.reset(**k); return o[2:3].astype(np.float32), i

    def step(self, a):
        o, r, te, tr, i = self.env.step(2.0 * np.asarray(a))   # their NormalizedBoxEnv: [-1,1] -> [-2,2]
        return o[2:3].astype(np.float32), float(r), te, tr, i


def fe(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.ReLU())


def _their_init(lin, last_w=None):
    """torchkit/networks.py Mlp: hidden fanin_init (U +-1/sqrt(fan_in)), bias 0.1; last layer U +-init_w."""
    with torch.no_grad():
        if last_w is None:
            b = 1.0 / np.sqrt(lin.weight.shape[1]); lin.weight.uniform_(-b, b); lin.bias.fill_(0.1)
        else:
            lin.weight.uniform_(-last_w, last_w); lin.bias.uniform_(-last_w, last_w)
    return lin


def mlp(i, hs, o, init_w=3e-3):
    L, d = [], i
    for h in hs:
        L += [_their_init(nn.Linear(d, h)), nn.ReLU()]; d = h
    return nn.Sequential(*L, _their_init(nn.Linear(d, o), init_w) if o else nn.Identity())


class Encoder(nn.Module):
    """(prev action, reward, obs) embeddings -> LSTM, zero initial state (their get_hidden_states)."""
    def __init__(self, od, ad, c):
        super().__init__()
        self.ea, self.er, self.eo = fe(ad, c["act_emb"]), fe(1, c["rew_emb"]), fe(od, c["obs_emb"])
        self.inp = c["act_emb"] + c["rew_emb"] + c["obs_emb"]
        self.core = c.get("core", "lstm")
        if self.core not in ("lstm", "gru"):
            raise ValueError(f"core {self.core!r}: lstm or gru")
        self.rnn = (nn.LSTM if self.core == "lstm" else nn.GRU)(self.inp, c["rnn"])
        for n, p in self.rnn.named_parameters():
            nn.init.constant_(p, 0) if "bias" in n else nn.init.orthogonal_(p)

    def forward(self, pa, r, o, h=None):
        x = torch.cat([self.ea(pa), self.er(r), self.eo(o)], -1)
        if self.core == "lstm":
            return self.rnn(x, h)
        y, hn = self.rnn(x, None if h is None else h[0])   # GRU state carried as a 1-tuple, so every
        return y, (hn,)                                    # stored-state path handles both cores alike


class Critic(nn.Module):
    def __init__(self, od, ad, c):
        super().__init__()
        self.enc = Encoder(od, ad, c)
        self.sc = fe(od + ad, self.enc.inp)
        self.q1 = mlp(c["rnn"] + self.enc.inp, c["layers"], 1)
        self.q2 = mlp(c["rnn"] + self.enc.inp, c["layers"], 1)

    def forward(self, pa, r, o, a, h=None):
        h, _ = self.enc(pa, r, o, h)
        return self.heads(h, o, a)

    def heads(self, h, o, a):
        """Q-heads on an already-encoded sequence (the update's actor step reuses this)."""
        z = torch.cat([h, self.sc(torch.cat([o, a], -1))], -1)
        return self.q1(z), self.q2(z)


class Actor(nn.Module):
    def __init__(self, od, ad, c):
        super().__init__()
        self.enc = Encoder(od, ad, c)
        self.sc = fe(od, c["obs_emb"])
        self.body = mlp(c["rnn"] + c["obs_emb"], c["layers"], 0)          # hidden 128-128, ReLU
        self.mu = _their_init(nn.Linear(c["layers"][-1], ad), 1e-3)      # TanhGaussianPolicy init_w 1e-3
        self.ls = _their_init(nn.Linear(c["layers"][-1], ad), 1e-3)

    def forward(self, pa, r, o, h=None, deterministic=False):
        z, h = self.enc(pa, r, o, h)
        a, lp = self.head(z, o, deterministic)
        return a, lp, h

    def head(self, z, o, deterministic=False):
        """Policy head on an already-encoded sequence: (action, log-prob)."""
        x = self.body(torch.cat([z, self.sc(o)], -1))
        mu, ls = self.mu(x), self.ls(x).clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic:
            return torch.tanh(mu), None
        d = torch.distributions.Normal(mu, ls.exp())
        u = d.rsample(); a = torch.tanh(u)
        lp = (d.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1, keepdim=True)
        return a, lp


class BrainBMem:
    def __init__(self, seed=0, c=CFG, od=1, ad=1, device="cpu"):
        """od / ad default to PendulumV's 1 / 1 (B-7 and B-7c unchanged); his world passes
        its own (S2-B: od 122, ad 8) and steps through `Life`, one decision at a time.
        `device` (J31 / stage-2 OPEN S17, timing only so far): where the nets live and the update
        runs. Default "cpu" is every judged row's path, byte-equal (the moves below are no-ops on
        cpu). On "cuda" the replay stays in host RAM (a 1M life is ~GBs) and each update's batch is
        copied over; acting runs on the device too. A cuda run is NOT bit-equal to a cpu run
        (different kernels and RNG stream) — no row has been judged on it."""
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed); self.c = c
        self.dev = torch.device(device)
        self.od, self.ad = int(od), int(ad)
        self.nparts = 2 if c.get("core", "lstm") == "lstm" else 1     # (h, c) for LSTM, (h,) for GRU
        od, ad = self.od, self.ad
        self.actor, self.critic, self.critic_t = (m.to(self.dev) for m in
                                                  (Actor(od, ad, c), Critic(od, ad, c), Critic(od, ad, c)))
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.dev); self.target_ent = -float(ad)
        self.oa = torch.optim.Adam(self.actor.parameters(), c["lr"])
        self.oc = torch.optim.Adam(self.critic.parameters(), c["lr"])
        self.oal = torch.optim.Adam([self.log_alpha], c["alpha_lr"])
        self.eps = []   # each: dict of (T+1,1,dim) pa/r/o and (T,1,1) a, done

    _MODS = ("actor", "critic", "critic_t", "oa", "oc", "oal")

    def state(self):
        return dict({k: getattr(self, k).state_dict() for k in self._MODS},
                    log_alpha=self.log_alpha.detach().clone(), eps=self.eps,
                    np_rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state())

    def load_state(self, st):
        for k in ("actor", "critic", "critic_t"):
            getattr(self, k).load_state_dict(st[k])
        with torch.no_grad():
            self.log_alpha.copy_(st["log_alpha"])
        for k in ("oa", "oc", "oal"):           # after log_alpha: the optimiser holds the same tensor
            getattr(self, k).load_state_dict(st[k])
        self.eps = st["eps"]; self.rng.bit_generator.state = st["np_rng"]; torch.set_rng_state(st["torch_rng"])

    def update(self):
        """One SAC update on a batch of whole episodes (their policy_rnn.forward, misalignment kept),
        or, with c["chunk"], on stored-state windows with burn-in (see the module docstring).
        Returns the loss terms per sequence."""
        idx = self.rng.integers(len(self.eps), size=self.c["batch"])
        if self.c.get("chunk"):
            return self._update_core(*self._chunk_batch(idx))
        B = {k: torch.cat([self.eps[i][k] for i in idx], 1).to(self.dev) for k in ("pa", "r", "o", "a", "d")}
        return self._update_core(B, None, None, 0)

    def _chunk_batch(self, idx):
        """Windows of L actions (L+1 observations) inside each sampled episode, with the stored
        actor and critic states at the window's first observation."""
        L, burn = self.c["chunk"]
        if not 0 <= burn < L:
            raise ValueError(f"burn-in {burn} must be in [0, {L})")
        B = {k: [] for k in ("pa", "r", "o", "a", "d")}
        ha, hc = tuple([] for _ in range(self.nparts)), tuple([] for _ in range(self.nparts))
        for i in idx:
            e = self.eps[i]; T = e["a"].shape[0]
            if T < L:
                raise ValueError(f"episode of {T} steps is shorter than the window {L}")
            s0 = int(self.rng.integers(T - L + 1))
            for k in ("pa", "r", "o"):
                B[k].append(e[k][s0:s0 + L + 1])
            for k in ("a", "d"):
                B[k].append(e[k][s0:s0 + L])
            for j in range(self.nparts):
                ha[j].append(e["ha"][j][s0]); hc[j].append(e["hc"][j][s0])
        B = {k: torch.cat(v, 1).to(self.dev) for k, v in B.items()}
        st = lambda h: tuple(torch.stack(x, 0).unsqueeze(0).contiguous().to(self.dev) for x in h)   # (1, batch, rnn)
        return B, st(ha), st(hc), burn

    @staticmethod
    def _burn(enc, pa, r, o, h0, burn):
        """Refresh a stored state over the first `burn` steps, no gradient."""
        with torch.no_grad():
            return enc(pa[:burn], r[:burn], o[:burn], h0)[1]

    def _update_core(self, B, ha0, hc0, burn):
        pa, r, o, a, d = B["pa"], B["r"], B["o"], B["a"], B["d"]       # pa,r,o: T+1 ; a,d: T
        hct0 = hc0
        if burn:
            ha0 = self._burn(self.actor.enc, pa, r, o, ha0, burn)
            hct0 = self._burn(self.critic_t.enc, pa, r, o, hc0, burn)
            hc0 = self._burn(self.critic.enc, pa, r, o, hc0, burn)
            pa, r, o, a, d = pa[burn:], r[burn:], o[burn:], a[burn:], d[burn:]
        alpha = self.log_alpha.exp().detach()
        # The actor's encoder runs ONCE: its weights do not move until oa.step(), so the target's
        # pass and the actor loss's pass were the same numbers computed twice (bit-equal, planted).
        za, _ = self.actor.enc(pa, r, o, ha0)
        with torch.no_grad():
            na, nlp = self.actor.head(za.detach(), o)                    # actions at every o[t]
            q1t, q2t = self.critic_t(pa, r, o, na, h=hct0)
            v = torch.min(q1t, q2t) - alpha * nlp
            y = r[1:] + (1 - d) * self.c["gamma"] * v[1:]
        q1, q2 = self.critic(pa, r, o, torch.cat([a, a[-1:]], 0), h=hc0)  # pad last; dropped below
        lc = F.mse_loss(q1[:-1], y) + F.mse_loss(q2[:-1], y)
        self.oc.zero_grad(); lc.backward(); self.oc.step()
        na, nlp = self.actor.head(za, o)
        # The critic's encoder sees replayed (pa, r, o), never `na`, so no actor gradient flows
        # through it; its backward here only filled critic grads that oc.zero_grad() discards.
        with torch.no_grad():
            hcr, _ = self.critic.enc(pa, r, o, hc0)
        q1p, q2p = self.critic.heads(hcr, o, na)
        la = (alpha * nlp - torch.min(q1p, q2p))[:-1].mean()
        self.oa.zero_grad(); la.backward(); self.oa.step()
        lal = -(self.log_alpha * (nlp[:-1].detach() + self.target_ent)).mean()
        self.oal.zero_grad(); lal.backward(); self.oal.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.mul_(1 - self.c["tau"]).add_(self.c["tau"] * p)
        return int(y.shape[0])

    def rollout(self, env, random=False, deterministic=False, learn=True):
        if self.dev.type != "cpu":
            raise ValueError("rollout (the Pendulum rows B-7/B-7c) is cpu-only; his world steps through Life")
        o, _ = env.reset(seed=int(self.rng.integers(2**31)))
        pa, rr, oo, aa, dd = [np.zeros(1, np.float32)], [np.zeros(1, np.float32)], [o], [], []
        h, ret = None, 0.0
        store = learn and bool(self.c.get("chunk"))
        if store:                       # hs_*[t] = state BEFORE consuming input t, t = 0..T
            z = lambda: torch.zeros(1, 1, self.c["rnn"])
            hs_a, hs_c = [tuple(z() for _ in range(self.nparts))], [tuple(z() for _ in range(self.nparts))]
        for t in range(self.c["ep_len"]):
            if store:
                with torch.no_grad():
                    x = [torch.as_tensor(v).view(1, 1, -1) for v in (pa[-1], rr[-1], oo[-1])]
                    hs_c.append(self.critic.enc(*x, hs_c[-1])[1])
                    if random:
                        hs_a.append(self.actor.enc(*x, hs_a[-1])[1])
            if random:
                a = self.rng.uniform(-1, 1, 1).astype(np.float32)
            else:
                with torch.no_grad():
                    x = [torch.as_tensor(v).view(1, 1, -1) for v in (pa[-1], rr[-1], oo[-1])]
                    at, _, h = self.actor(*x, h=h, deterministic=deterministic)
                a = at.view(-1).numpy()
                if store:
                    hs_a.append(h)
            o, r, te, tr, _ = env.step(a); ret += r
            pa.append(a); rr.append(np.array([r], np.float32)); oo.append(o); aa.append(a)
            dd.append(np.array([float(te)], np.float32))
            if te or tr:
                break
        if learn:
            T = lambda L: torch.as_tensor(np.stack(L)).unsqueeze(1)
            ep = dict(pa=T(pa), r=T(rr), o=T(oo), a=T(aa), d=T(dd))
            if store:                   # (T+1, rnn) per part of the LSTM state
                ep["ha"] = tuple(torch.cat([x[j].view(1, -1) for x in hs_a], 0) for j in range(self.nparts))
                ep["hc"] = tuple(torch.cat([x[j].view(1, -1) for x in hs_c], 0) for j in range(self.nparts))
            self.eps.append(ep)
        return ret, len(aa)


class Life:
    """One life of his, stepped one decision at a time (J31 (2), stage 2's B-mem arm).
    `rollout` runs a whole Pendulum episode inside one call; his world is driven by its own
    loop (one decision a step, a life = an episode, lives carried across Kaggle sessions), so
    the same buffers `rollout` builds are filled here step by step:
        life = Life(brain, o0); a = life.act(); life.observe(a, r, o, terminated) ... life.end()
    The stored states follow `rollout`'s convention exactly (hs[t] = state BEFORE input t; the
    actor's stored state is its acting state). `end()` appends the life to the replay as one
    episode, unless it is shorter than the chunk window L — such a life is SKIPPED (counted in
    `brain.skipped_lives`), a setting stage 2's draft lists (a window never pads)."""

    def __init__(self, brain, o0, random=False, deterministic=False, learn=True):
        self.b, self.random, self.det, self.learn = brain, random, deterministic, learn
        z1 = lambda n: np.zeros(n, np.float32)
        self.pa, self.rr, self.oo = [z1(brain.ad)], [z1(1)], [np.asarray(o0, np.float32)]
        self.aa, self.dd, self.h, self.ret, self.closed = [], [], None, 0.0, False
        self._pending = None
        self.store = learn and bool(brain.c.get("chunk"))
        if self.store:
            z = lambda: torch.zeros(1, 1, brain.c["rnn"], device=brain.dev)
            self.hs_a, self.hs_c = ([tuple(z() for _ in range(brain.nparts))],
                                    [tuple(z() for _ in range(brain.nparts))])

    def _x(self):
        return [torch.as_tensor(v).view(1, 1, -1).to(self.b.dev) for v in (self.pa[-1], self.rr[-1], self.oo[-1])]

    def act(self):
        if self.closed or self._pending is not None:
            raise RuntimeError("Life.act: one act per observation, and none after end()")
        b = self.b
        if self.store:
            with torch.no_grad():
                self.hs_c.append(b.critic.enc(*self._x(), self.hs_c[-1])[1])
                if self.random:
                    self.hs_a.append(b.actor.enc(*self._x(), self.hs_a[-1])[1])
        if self.random:
            a = b.rng.uniform(-1, 1, b.ad).astype(np.float32)
        else:
            with torch.no_grad():
                at, _, self.h = b.actor(*self._x(), h=self.h, deterministic=self.det)
            a = at.view(-1).cpu().numpy()
            if self.store:
                self.hs_a.append(self.h)
        self._pending = a
        return a

    def observe(self, a, r, o, terminated):
        if self.closed or self._pending is None or a is not self._pending:
            raise RuntimeError("Life.observe: must follow act() with the action it returned")
        self._pending = None
        self.ret += float(r)
        self.pa.append(a); self.rr.append(np.array([r], np.float32))
        self.oo.append(np.asarray(o, np.float32)); self.aa.append(a)
        self.dd.append(np.array([float(terminated)], np.float32))

    def end(self):
        """Close the life; returns (return, decisions, stored?)."""
        if self._pending is not None:
            raise RuntimeError("Life.end: an act() has no observe()")
        self.closed = True
        b, n = self.b, len(self.aa)
        L = (b.c.get("chunk") or (0, 0))[0]
        keep = self.learn and n > 0 and n >= L
        if keep:
            T = lambda X: torch.as_tensor(np.stack(X)).unsqueeze(1)
            ep = dict(pa=T(self.pa), r=T(self.rr), o=T(self.oo), a=T(self.aa), d=T(self.dd))
            if self.store:              # stored states go to host RAM with the rest of the replay
                ep["ha"] = tuple(torch.cat([x[j].view(1, -1) for x in self.hs_a], 0).cpu() for j in range(b.nparts))
                ep["hc"] = tuple(torch.cat([x[j].view(1, -1) for x in self.hs_c], 0).cpu() for j in range(b.nparts))
            b.eps.append(ep)
        elif self.learn:
            b.skipped_lives = getattr(b, "skipped_lives", 0) + 1
        return self.ret, n, keep


def timing(seed, updates):
    """J29 (3): one cell's cost on the box. Not a reading."""
    env, b = PendulumV(), BrainBMem(seed)
    t0 = time.process_time(); w0 = time.time()
    for _ in range(b.c["init_eps"]):
        b.rollout(env, random=True)
    t_env = time.process_time() - t0
    t1 = time.process_time()
    for _ in range(updates):
        b.update()
    per_upd = (time.process_time() - t1) / updates
    t2 = time.process_time(); b.rollout(env); t_pol = time.process_time() - t2
    total = per_upd * 50000 + t_pol * 250 + t_env
    out = dict(seed=seed, updates_timed=updates, cpu_s_per_update=round(per_upd, 4),
               cpu_s_per_policy_episode=round(t_pol, 3), cpu_s_per_1k_steps=round(per_upd * 1000 + t_pol * 5, 1),
               est_cpu_h_51k_one_seed=round(total / 3600, 2), wall_s=round(time.time() - w0, 1),
               threads=torch.get_num_threads(), torch=torch.__version__)
    print(json.dumps(out)); return out


def evaluate(b, env, n):
    return float(np.mean([b.rollout(env, deterministic=True, learn=False)[0] for _ in range(n)]))


def run_seed(seed, out=None, c=CFG, log_interval=5, carry=None, stop_at=None, deadline=None):
    """One B-7 seed, their learner.train() loop order (policies/learner.py l.350-405):
    init_eps random episodes, then ONE update per env step taken so far (1,000 at their size),
    then per iteration: 1 rollout, 200 updates, and a 20-episode deterministic eval whenever
    steps // 200 is a new multiple of log_interval (= every 1,000 steps from 2,000 to 51,000).
    The eval curve is rewritten to `out` after every eval point (a cut run still reports).
    CARRY: if `carry` exists the run resumes from it; with `stop_at`, the run stops at the
    first iteration boundary with steps >= stop_at and saves everything (nets, target, alpha,
    optimisers, replay, numpy + torch RNG, counters, curve) to `carry`. A cut-and-resumed run
    equals the unbroken run bit for bit (tests.test_brain_b_mem). `deadline` (epoch seconds,
    wall clock) cuts the same way at the first iteration boundary past it — for a Kaggle
    segment, whose speed is not known in advance; where the cut falls does not move the run."""
    env, eval_env, b = PendulumV(), PendulumV(), BrainBMem(seed, c)
    import os
    if carry and os.path.exists(carry):
        st = torch.load(carry, weights_only=False)
        b.load_state(st); steps, last, evals = st["steps"], st["last"], st["evals"]
    else:
        steps, last, evals = 0, 0, []
        for _ in range(c["init_eps"]):
            steps += b.rollout(env, random=True)[1]
        ratio = c.get("ratio", 1.0)
        for _ in range(int(steps * ratio)):
            b.update()
    ratio = c.get("ratio", 1.0)
    t0 = time.process_time()
    total = c["ep_len"] * (c["init_eps"] + c["iters"])
    while steps < total:
        if (stop_at is not None and steps >= stop_at) or (deadline is not None and time.time() >= deadline):
            if not carry:
                raise ValueError("a cut run needs --carry")
            st = b.state(); st.update(steps=steps, last=last, evals=evals)
            torch.save(st, carry + ".tmp"); os.replace(carry + ".tmp", carry)
            _write(out, seed, c, False, evals)
            return evals
        n = b.rollout(env)[1]; steps += n
        for _ in range(int(np.ceil(ratio * n))):
            b.update()
        it = steps // c["ep_len"]
        if it != last and it % log_interval == 0:
            last = it
            evals.append(dict(step=steps, ret=evaluate(b, eval_env, c["eval_eps"]),
                              cpu_s=round(time.process_time() - t0, 1)))
            _write(out, seed, c, False, evals)
    _write(out, seed, c, True, evals)
    return evals


def _write(out, seed, c, complete, evals):
    if not out:
        return
    rec = dict(arm="B7mem", seed=seed, cfg={k: list(v) if isinstance(v, tuple) else v for k, v in c.items()},
               threads=torch.get_num_threads(), torch=torch.__version__, complete=complete, evals=evals)
    tmp = out + ".tmp"; json.dump(rec, open(tmp, "w"), indent=1)
    __import__("os").replace(tmp, out)


def b7_seed_score(evals, lo=40000, hi=50000):
    """Frozen rule (KNOWN_ANSWERS B-7, c848d888): mean eval return over eval points in [40k, 50k]."""
    pts = [e["ret"] for e in evals if lo <= e["step"] <= hi]
    if len(pts) != (hi - lo) // 1000 + 1:
        raise ValueError(f"B-7 window needs {(hi - lo) // 1000 + 1} eval points, got {len(pts)}")
    return float(np.mean(pts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["timing", "run"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--out", default=None); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--carry", default=None); ap.add_argument("--stop-at", type=int, default=None)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--chunk", default=None, help="L,burn: stored-state windows with burn-in (J34 (4))")
    ap.add_argument("--core", default=None, choices=["lstm", "gru"], help="S17 (e): recurrent core")
    ap.add_argument("--ratio", type=float, default=None, help="S17 (e): updates per env step (recipe 1.0)")
    a = ap.parse_args()
    c = dict(CFG, chunk=tuple(int(x) for x in a.chunk.split(","))) if a.chunk else CFG
    if a.core or a.ratio is not None:
        c = dict(c, **({"core": a.core} if a.core else {}), **({"ratio": a.ratio} if a.ratio is not None else {}))
    torch.set_num_threads(a.threads)
    if a.cmd == "timing":
        timing(a.seed, a.updates)
    else:
        run_seed(a.seed, a.out, c, carry=a.carry, stop_at=a.stop_at, deadline=a.deadline)
