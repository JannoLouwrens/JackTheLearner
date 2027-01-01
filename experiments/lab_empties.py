"""LAB 01-01: he learns by himself to remember which food he emptied. (Attention, VACANT; Working memory; follows J71's yes and ruling 299.) DEV: the rule is written below before any judged world.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from experiments import lab_own_choice as C
from experiments import lab_own_way as W
from experiments import ripe_look as RL
from experiments.stage2_venue_own import E_DOT, FWD, LEFT

HOME = "/data/jack-logs/lab/empties"
CH, EMB, T, BATCH = 8, 12, 400, 16


def record(world, n, out):
    """A life of lab_own_choice's C: he teaches himself what to go to and how. `ready` (is the nearest food he sees full?) is the world's truth: for scoring, never a lesson."""
    J, env = C.Jack("C", world), RL.room(world)
    o, _ = env.reset(seed=world)
    je = env.unwrapped
    w, d = je.w, je.w.drives
    gid = {int(d._food[f][0]): f for f in je.floor_foods}
    ready = np.full(n, -1)
    for t in range(n):
        o = np.asarray(o, float)
        hit = [(x, gid[int(g)]) for x, g in zip(w._row_dist, w._row_gid) if int(g) in gid and 0 <= x <= 8.0]
        if hit and o[:16].max() > 0:
            f = min(hit)[1]
            ready[t] = d.t >= d._respawn_at[f]
        o, _, a, b, _ = env.step(J.act(o))
        if a or b:
            o, _ = env.reset()
            J.new_life()
    way, yaw, life, _ = J.past.lessons()
    np.savez_compressed(out, look=np.array(J.past.look), v=np.array(J.past.v), fed=np.array(J.fed), life=life, way=way, yaw=yaw, ready=ready)
    print(world, n, "meals", int(np.sum(J.fed)), "lives", int(life[-1]) + 1, flush=True)


def stands(z, rng, dealt=False, close=C.CLOSE):
    """(moment, food bin, fed?) for each time he stood at a food and the moments up to LONG before when he already saw it: lab_own_choice's hindsight, food only."""
    look, way, yaw, life = z["look"].reshape(-1, 5, 16), z["way"], z["yaw"], z["life"]
    n, fed = len(look), np.flatnonzero(z["fed"])
    at_food = (look[:, 0].max(1) > 1 - close / W.RANGE) & (look[:, 0].max(1) >= look[:, 1:].reshape(n, -1).max(1))
    by = np.zeros(n, bool)
    for d in range(-5, 6):
        by[np.clip(fed + d, 0, n - 1)] = True
    plain = np.flatnonzero(at_food & ~by)
    at = np.array([max(range(max(0, m - 2), m + 1), key=lambda q: look[q, 0].max()) for m in fed], int)
    at = at[look[at, 0].max(1) > 0]
    if dealt:                                            # the twin: each meal is dealt to another food he stood at
        both = rng.permutation(np.concatenate([at, plain]))
        at, plain = both[:len(at)], both[len(at):]
    back = np.arange(0, C.LONG)
    h = np.concatenate([np.repeat(at, len(back)), np.repeat(plain, 4)])
    d = np.concatenate([np.tile(back, len(at)), rng.integers(0, C.LONG, 4 * len(plain))])
    y = np.concatenate([np.ones(len(at) * len(back)), np.zeros(4 * len(plain))])
    ok = h - d >= 0
    h, d, y = h[ok], d[ok], y[ok]
    t = h - d
    ok = life[t] == life[h]
    h, t, y = h[ok], t[ok], y[ok]
    j = look[h, 0].argmax(1)
    r = W.RANGE * (1 - look[h, 0, j])
    p = W.spin2(way[h] - way[t] + W.spin2(np.stack([r * np.cos(W.AZ[j]), r * np.sin(W.AZ[j])], 1), yaw[h]), -yaw[t])
    a, far = np.round(np.arctan2(p[:, 1], p[:, 0]) / (math.pi / 8)).astype(int), np.hypot(*p.T)
    best, which = np.full(len(h), np.inf), a % 16
    for q in (0, -1, 1):
        c = look[t, 0, (a + q) % 16]
        off = np.where(c > 0, np.abs(W.RANGE * (1 - c) - far), np.inf)
        which, best = np.where(off < best, (a + q) % 16, which), np.minimum(off, best)
    ok = best < C.CLOSE
    return t[ok], which[ok], y[ok]


def build(kind, seed):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    L, F = torch.nn, torch.nn.functional
    off = (torch.arange(16)[None] - torch.arange(16)[:, None]) % 16          # bin j now looks back at bin j' : how far round
    AZ = torch.arange(16) * math.pi / 8

    class Ring(L.Module):
        """Sixteen bearings, CH numbers each. At every look each bearing looks back at the sixteen it had (learned: what matches, how far round), takes over what was kept there,
        lets some of it go and writes something new. All bearings share one set of weights. Nothing tells it how he turned or moved but his own senses."""

        def __init__(s):
            super().__init__()
            f = 15 + 2
            s.q, s.k = (L.Sequential(L.Linear(f, 48), L.ReLU(), L.Linear(48, 2 * EMB)) for _ in "qk")
            s.b = L.Parameter(-2. * torch.minimum(torch.arange(16), 16 - torch.arange(16)).float())
            s.w = L.Sequential(L.Linear(f + 1, 48), L.ReLU(), L.Linear(48, 2 * CH))
            s.r = L.Sequential(L.Linear(f + CH, 48), L.ReLU(), L.Linear(48, 1))
            with torch.no_grad():
                s.w[2].bias[:CH] = 4.0

        def parts(s, look, v, ate):
            """look (...,5,16), v (...,2), ate (...): the local view of each bearing."""
            near = torch.cat([look, look.roll(1, -1), look.roll(-1, -1)], -2).transpose(-1, -2)
            vx, vy = v[..., :1], v[..., 1:]
            vv = torch.stack([vx * AZ.cos() + vy * AZ.sin(), vy * AZ.cos() - vx * AZ.sin()], -1)
            x = torch.cat([near, vv], -1)
            return x, torch.cat([x, ate[..., None, None].expand(*x.shape[:-1], 1)], -1)

        def back(s, x, x0):
            q, k = s.q(x), s.k(x0)
            m = q[..., :EMB] @ k[..., :EMB].transpose(-1, -2)
            g = q[..., EMB:] @ k[..., EMB:].transpose(-1, -2)
            each = torch.zeros(*g.shape[:-2], 16).scatter_add(-1, off.reshape(-1).expand(*g.shape[:-2], 256), g.flatten(-2)) / 16
            return F.softmax(m + (each + s.b)[..., off], -1)

        def forward(s, look, v, ate, fresh):
            """(B, T, ...) -> logits (B, T, 16); fresh: a new life starts here."""
            x, xa = s.parts(look, v, ate)
            A = s.back(x[:, 1:], x[:, :-1])
            kw = s.w(xa)
            keep, new = torch.sigmoid(kw[..., :CH]), torch.tanh(kw[..., CH:])
            m, out = new[:, 0], []
            out.append(m)
            for t in range(1, look.shape[1]):
                if kind == "N":
                    m = new[:, t]
                else:
                    m = (1 - fresh[:, t])[:, None, None] * keep[:, t] * (A[:, t - 1] @ m) + new[:, t]
                out.append(m)
            return s.r(torch.cat([x, torch.stack(out, 1)], -1))[..., 0]
    return Ring()


def batches(Z, rng, dealt):
    """Windows that hold lessons; the lessons of fed and unfed stands weigh the same."""
    S = [stands(z, rng, dealt) for z in Z]
    share = np.array([len(z["look"]) for z in Z], float)
    while True:
        rows = []
        for i in rng.choice(len(Z), BATCH, p=share / share.sum()):
            z, (t, j, y) = Z[i], S[i]
            a = int(rng.integers(0, len(z["look"]) - T))
            ok = (t >= a) & (t < a + T)
            tt, k = t[ok] - a, np.zeros((2, T, 16), np.float32)
            np.add.at(k, (y[ok].astype(int), tt, j[ok]), 1)
            life = z["life"][a:a + T]
            rows.append((z["look"][a:a + T].reshape(T, 5, 16), z["v"][a:a + T], z["fed"][a:a + T], np.r_[0, life[1:] != life[:-1]], k))
        yield [np.stack(c).astype(np.float32) for c in zip(*rows)]


def train(kind, seed, worlds, steps, out):
    import torch
    F = torch.nn.functional
    rng = np.random.default_rng([seed, 0xE3])
    Z = [dict(np.load(f"{HOME}/life_{w}.npz")) for w in worlds]
    S = [stands(z, rng, kind == "X") for z in Z]
    yes, no = sum(s[2].sum() for s in S), sum((1 - s[2]).sum() for s in S)
    net = build(kind, seed)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    t0, tot = time.process_time(), 0.0
    for i, b in enumerate(batches(Z, rng, kind == "X"), 1):
        look, v, ate, fresh, k = map(torch.from_numpy, b)
        z = net(look, v, ate, fresh)
        w1, w0 = k[:, 1], k[:, 0] * yes / no
        loss = (w1 * F.softplus(-z) + w0 * F.softplus(z)).sum() / (w1 + w0).sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach())
        if i % 100 == 0:
            print(kind, seed, i, round(tot / 100, 4), round(time.process_time() - t0), flush=True)
            tot = 0.0
        if i >= steps:
            break
    torch.save(net.state_dict(), out)


class Mark:
    """The learned memory, lived with: look(o) -> which food bins he believes will not feed him."""

    def __init__(self, kind, path, seed=0):
        import torch
        self.t, self.kind, self.net = torch, kind, build(kind, 0)
        self.net.load_state_dict(torch.load(path))
        self.new_life()

    def new_life(self):
        self.m = self.x = None

    def feeds(self, o):
        t = self.t
        with t.no_grad():
            o = np.asarray(o, np.float32)
            x, xa = self.net.parts(t.from_numpy(o[:80].reshape(5, 16).copy()), t.tensor([o[FWD], o[LEFT]]), t.tensor(float(self.x is not None and o[E_DOT] > 0)))
            kw = self.net.w(xa)
            new = t.tanh(kw[:, CH:])
            if self.m is None or self.kind == "N":
                self.m = new
            else:
                self.m = t.sigmoid(kw[:, :CH]) * (self.net.back(x, self.x) @ self.m) + new
            self.x = x
            return self.net.r(t.cat([x, self.m], -1))[:, 0].numpy()


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1.0
    a, b = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - a * (a + 1) / 2) / max(1, a * b))


def score(kind, path, worlds):
    """On lives he did not learn from: is the nearest food he sees full? The world's truth against what he believes; beside it the hand-written mark."""
    from experiments.lab_ate_here import Mark as Hand
    S, H, Y, far = [], [], [], []
    for w in worlds:
        z = dict(np.load(f"{HOME}/life_{w}.npz"))
        M, D = Mark(kind, path), Hand(w)
        for t in range(len(z["look"])):
            if t and z["life"][t] != z["life"][t - 1]:
                M.new_life(), D.new_life()
            o = np.zeros(max(FWD, LEFT, 80) + 40, np.float32) if t == 0 else o
            o[:80], o[FWD], o[LEFT], o[E_DOT] = z["look"][t], *z["v"][t], float(z["fed"][t])
            p, a = M.feeds(o), D.look(o)
            if z["ready"][t] >= 0:
                j = int(np.argmax(o[:16]))
                S.append(p[j]), H.append(min(a[j], 1e4)), Y.append(z["ready"][t]), far.append(o[j] < 1 - 1.5 / W.RANGE)
    S, H, Y, far = map(np.array, (S, H, Y, far))
    return dict(kind=kind, looks=len(Y), far=int(far.sum()), auc_far=round(auc(S[far], Y[far]), 3), hand_far=round(auc(H[far] + 1e-6 * np.random.default_rng(0).random(int(far.sum())), Y[far]), 3), full=round(float(Y.mean()), 3), auc=round(auc(S, Y), 3), auc_hand=round(auc(H + 1e-6 * np.random.default_rng(0).random(len(H)), Y), 3),
                says_empty_when_empty=round(float((S[Y == 0] < 0).mean()), 3), says_empty_when_full=round(float((S[Y == 1] < 0).mean()), 3),
                hand_empty=round(float((H[Y == 0] < 250).mean()), 3), hand_full=round(float((H[Y == 1] < 250).mean()), 3))


class Rule:
    """The hand rule (an adult's ruler, never a part of him) obeys a memory: food it says will not feed him is not seen."""

    def __init__(self, kind, path, seed):
        from experiments.j24_bins_forager import BinsForager
        self.f, self.mark, self.hid, self.lit = BinsForager(seed), Mark(kind, path), 0, 0

    def new_life(self):
        self.f.new_life(), self.mark.new_life()

    def act(self, o):
        o = np.array(o, float)
        no = (self.mark.feeds(o) < 0) & (o[:16] > 0)
        self.lit += o[:16].max() > 0
        self.hid += bool(no.any())
        o[:16][no] = 0
        return self.f.act(o)


def play(arm, world, n, net=None):
    """T today, M the hand-written mark (lab_ate_here.py); L, X, N a net of this file."""
    from experiments.lab_ate_here import Rule as Old
    F, t0 = Old(arm, world) if arm in "TM" else Rule(arm, net, world), time.process_time()
    r = RL.play(F.act, F.new_life, world, n)
    return dict(arm=arm, **{k: r[k] for k in ("world", "n", "meals", "starved", "deaths", "looks_with_food", "nearest_ready")}, hid=int(F.hid), cpu=round(time.process_time() - t0, 1))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "record":
        record(int(a[0]), int(a[1]), f"{HOME}/life_{a[0]}.npz")
    elif cmd == "train":                                 # train KIND SEED FIRST LAST STEPS OUT
        train(a[0], int(a[1]), range(int(a[2]), int(a[3]) + 1), int(a[4]), a[5])
    elif cmd == "play":                                  # play ARM WORLD N OUT.jsonl [NET]
        r = play(a[0], int(a[1]), int(a[2]), *a[4:])
        with open(a[3], "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
    elif cmd == "score":                                 # score KIND NET FIRST LAST
        print(json.dumps(score(a[0], a[1], range(int(a[2]), int(a[3]) + 1))), flush=True)
