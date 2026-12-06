"""B-mem's lean update (12-06): the actor's encoder runs once an update, and the critic's encoder
in the actor step runs without gradient. Both are compute-only: the nets after N updates must be
bit-equal to the build before the change (`c02b7780`). Apparatus check, not a reading.
Run: python -m tests.test_brain_b_mem_lean

  equal     seated shape (GRU, chunk 128/32, his od 122 / ad 8), B-7c's LSTM 64/32 and the
            whole-episode Pendulum recipe: actor, critic, target and log-alpha equal bit for bit
            after 4 updates on the same replay.
  planted   the tempting wrong shortcut — reusing the critic encoder's output from BEFORE oc.step()
            in the actor step — is caught (nets differ).
"""
import importlib.util, os, subprocess, tempfile
import torch
from experiments import brain_b_mem as m

PRE = "c02b7780"


def _old():
    src = subprocess.run(["git", "show", f"{PRE}:experiments/brain_b_mem.py"], capture_output=True,
                         text=True, check=True).stdout
    d = tempfile.mkdtemp(); path = os.path.join(d, "bbm_pre_lean.py"); open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("bbm_pre_lean", path); old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    return old


def _brain(mod, c, od, ad, T=200, n=6):
    b = mod.BrainBMem(7, c, od=od, ad=ad); g = torch.Generator().manual_seed(0)
    R = lambda *s: torch.randn(*s, generator=g)
    for _ in range(n):
        b.eps.append(dict(pa=R(T + 1, 1, ad).tanh(), r=R(T + 1, 1, 1), o=R(T + 1, 1, od),
                          a=R(T, 1, ad).tanh(), d=(R(T, 1, 1) > 2).float(),
                          ha=tuple(R(T + 1, 128) * .1 for _ in range(b.nparts)),
                          hc=tuple(R(T + 1, 128) * .1 for _ in range(b.nparts))))
    return b


def _state(b):
    return [p.detach().clone() for mod in (b.actor, b.critic, b.critic_t) for p in mod.parameters()] + \
           [b.log_alpha.detach().clone()]


def _same(x, y):
    return len(x) == len(y) and all(torch.equal(a, c) for a, c in zip(x, y))


SHAPES = (("gru 128/32", dict(m.CFG, chunk=(128, 32), core="gru", ratio=0.25, batch=8), 122, 8),
          ("lstm 64/32", dict(m.CFG, chunk=(64, 32), batch=8), 122, 8),
          ("whole episode", dict(m.CFG, batch=4), 1, 1))


def _run(mod, c, od, ad, ups=4, patch=None):
    b = _brain(mod, c, od, ad)
    if patch:
        patch(b)
    for _ in range(ups):
        b.update()
    return _state(b)


def test_lean_update_is_bit_equal():
    old = _old()
    for name, c, od, ad in SHAPES:
        assert _same(_run(m, c, od, ad), _run(old, c, od, ad)), f"{name}: lean update moved the nets"


def _stale_critic_encoder(b):
    """Mutant: the critic encoder's output is cached by input, so the actor step reuses the value
    computed before oc.step() instead of the updated critic's."""
    enc, cache, upd = b.critic.enc, {}, b.update

    def fwd(pa, r, o, h=None):
        k = (pa.shape[0], id(h))
        if k not in cache:
            y, hn = type(enc).forward(enc, pa, r, o, h)
            cache[k] = (y.detach(), hn)
            return y, hn
        return cache[k]

    def update():
        cache.clear(); return upd()
    enc.forward = fwd; b.update = update


def test_planted_stale_critic_encoder_is_caught():
    name, c, od, ad = SHAPES[0]
    assert not _same(_run(m, c, od, ad, patch=_stale_critic_encoder), _run(m, c, od, ad)), \
        "a stale critic encoder was not caught"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k)
    print("ALL PASS")
