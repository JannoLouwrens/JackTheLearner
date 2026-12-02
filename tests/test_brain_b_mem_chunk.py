"""J34 (4): B-mem's chunked stored-state replay with burn-in (R2D2 form) — apparatus checks, not
a reading. Run: python -m tests.test_brain_b_mem_chunk

Each check carries a case that must fail:
  identity   a window covering the whole episode, burn 0, zero stored state == the whole-episode
             update, bit for bit (so the option's core IS today's learner); planted: a window
             one step shorter must differ.
  stored     with no update since acting, a window started from its STORED state reproduces the
             whole-episode encoder at the same steps (actor and critic); planted: a zero start
             state (no stored state) is caught.
  burn-in    from a wrong (zero) start state, 32 burn-in steps bring the window's first trained
             step closer to the true state than no burn-in does; and the loss is taken on L - burn
             steps only.
  bounds     windows never leave their episode; an episode shorter than the window, and a burn-in
             >= the window, are refused.
  carry      a chunked seed cut and resumed equals the unbroken seed (stored states ride the carry).
"""
import os, tempfile
import numpy as np, torch
from experiments import brain_b_mem as m

TINY = dict(m.CFG, obs_emb=4, act_emb=2, rew_emb=2, rnn=8, layers=(8, 8), batch=3, init_eps=1,
            iters=10, eval_eps=1)


def _brain(seed=0, chunk=(64, 32), n_eps=3, random_first=1, **kw):
    b = m.BrainBMem(seed, dict(TINY, chunk=chunk, **kw)); env = m.PendulumV()
    for i in range(n_eps):
        b.rollout(env, random=i < random_first)
    return b


def _params(b):
    return [p.detach().clone() for k in ("actor", "critic", "critic_t") for p in getattr(b, k).parameters()]


def test_identity_whole_window_equals_whole_episode():
    b1, b2 = _brain(5), _brain(5)
    for e1, e2 in zip(b1.eps, b2.eps):
        assert all(torch.equal(e1[k], e2[k]) for k in ("pa", "r", "o", "a", "d"))
    idx = np.array([0, 2, 1])
    B = {k: torch.cat([b1.eps[i][k] for i in idx], 1) for k in ("pa", "r", "o", "a", "d")}
    torch.manual_seed(77); n1 = b1._update_core(B, None, None, 0)   # today's path (torch RNG: rsample)
    b2.c = dict(b2.c, chunk=(200, 0))
    b2.rng = np.random.default_rng(123)                           # starts forced to 0 (T - L = 0)
    Bc, ha, hc, burn = b2._chunk_batch(idx)
    assert all(torch.equal(B[k], Bc[k]) for k in B) and burn == 0
    assert float(ha[0].abs().max()) == 0 and float(hc[1].abs().max()) == 0
    torch.manual_seed(77); n2 = b2._update_core(Bc, ha, hc, burn)
    assert n1 == n2 == 200
    assert all(torch.equal(x, y) for x, y in zip(_params(b1), _params(b2))), "identity broken"
    # planted: a 199-step window is a different update
    b3 = _brain(5); b3.c = dict(b3.c, chunk=(199, 0)); b3.rng = np.random.default_rng(0)
    torch.manual_seed(77); b3._update_core(*b3._chunk_batch(idx))
    assert not all(torch.equal(x, y) for x, y in zip(_params(b1), _params(b3))), "planted not caught"


def _enc_outputs(enc, e, s0, L, h0):
    with torch.no_grad():
        return enc(e["pa"][s0:s0 + L + 1], e["r"][s0:s0 + L + 1], e["o"][s0:s0 + L + 1], h0)[0]


def test_stored_state_reproduces_the_whole_sequence():
    b = _brain(1, n_eps=2, random_first=1)                        # ep 0 random-acted, ep 1 policy-acted
    s0, L = 90, 64
    for ei, e in enumerate(b.eps):
        for name, enc, hk in (("actor", b.actor.enc, "ha"), ("critic", b.critic.enc, "hc")):
            full = _enc_outputs(enc, e, 0, 200, None)[s0:s0 + L + 1]
            h0 = tuple(e[hk][j][s0].view(1, 1, -1) for j in (0, 1))
            win = _enc_outputs(enc, e, s0, L, h0)
            zero = _enc_outputs(enc, e, s0, L, None)
            err, err0 = float((win - full).abs().max()), float((zero - full).abs().max())
            assert err < 1e-5, (ei, name, err)
            assert err0 > 1e-3, (ei, name, "planted zero state not caught", err0)


def test_burn_in_refreshes_a_wrong_state_and_is_not_trained_on():
    b = _brain(2, n_eps=2)
    e, s0, L, burn = b.eps[1], 80, 64, 32
    enc = b.critic.enc
    full = _enc_outputs(enc, e, 0, 200, None)
    true_at = full[s0 + burn]                                    # output at the first trained step
    no_burn = _enc_outputs(enc, e, s0 + burn, L - burn, None)[0]  # wrong (zero) state, no burn-in
    h = m.BrainBMem._burn(enc, e["pa"][s0:], e["r"][s0:], e["o"][s0:], None, burn)
    with torch.no_grad():
        burned = enc(e["pa"][s0 + burn:s0 + burn + 1], e["r"][s0 + burn:s0 + burn + 1],
                     e["o"][s0 + burn:s0 + burn + 1], h)[0][0]
    e_nb, e_b = float((no_burn - true_at).abs().max()), float((burned - true_at).abs().max())
    assert e_b < 0.5 * e_nb, (e_b, e_nb)
    b.rng = np.random.default_rng(0)
    assert b.update() == L - burn                                 # loss terms per sequence
    b.c = dict(b.c, chunk=(64, 0)); assert b.update() == 64


def test_windows_stay_inside_and_bad_settings_refused():
    b = _brain(3, n_eps=2)
    seen = set()
    class Spy:
        def __init__(self, g): self.g = g
        def integers(self, hi, *a, **k):
            r = self.g.integers(hi, *a, **k)
            if not a and not k:
                seen.add((int(hi), int(r)))
            return r
    b.rng = Spy(np.random.default_rng(0))
    for _ in range(50):
        b._chunk_batch(np.array([0, 1]))
    assert seen and all(hi == 200 - 64 + 1 and 0 <= s <= 136 for hi, s in seen), seen
    for bad in ((201, 0), (64, 64), (64, -1)):
        b.c = dict(b.c, chunk=bad)
        try:
            b._chunk_batch(np.array([0])); raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass


def test_chunked_carry_is_bit_equal():
    c = dict(TINY, chunk=(64, 32))
    def final(carry=None, cuts=()):
        for s in cuts:
            m.run_seed(0, None, c, carry=carry, stop_at=s)
        holder = {}; orig = m.BrainBMem.__init__
        def spy(self, *a, **k):
            orig(self, *a, **k); holder["b"] = self
        m.BrainBMem.__init__ = spy
        try:
            ev = m.run_seed(0, None, c, carry=carry)
        finally:
            m.BrainBMem.__init__ = orig
        return ev, _params(holder["b"])
    ev0, w0 = final()
    with tempfile.TemporaryDirectory() as d:
        ev1, w1 = final(os.path.join(d, "c.pt"), cuts=(600, 1400))
    assert [e["ret"] for e in ev0] == [e["ret"] for e in ev1] and len(ev0) == 2
    assert all(torch.equal(a, b) for a, b in zip(w0, w1))


if __name__ == "__main__":
    for f in [test_identity_whole_window_equals_whole_episode, test_stored_state_reproduces_the_whole_sequence,
              test_burn_in_refreshes_a_wrong_state_and_is_not_trained_on,
              test_windows_stay_inside_and_bad_settings_refused, test_chunked_carry_is_bit_equal]:
        f(); print("PASS", f.__name__)
