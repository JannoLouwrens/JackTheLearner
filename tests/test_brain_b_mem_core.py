"""Stage 2 OPEN S17 option (e): B-mem's opt-in GRU core and update ratio — apparatus checks, not
a reading. Run: python -m tests.test_brain_b_mem_core

  default   the recipe (no core/ratio keys) and the explicit lstm/1.0 config give the same
            nets after rollouts + chunked updates, bit for bit; planted: gru differs.
  pre-change the default build equals brain_b_mem at f3dfe203 (before the options), bit for bit.
  gru       stored-state replay works with a 1-tuple GRU state: a window started from its stored
            state reproduces the whole episode; planted: a zero start state is caught.
  ratio     run_seed's update count follows c["ratio"] (0.25 -> 250 after 1,000 random steps,
            +50 a 200-step rollout); planted: the recipe's 1.0 count (1,000) is not 250.
"""
import importlib.util, os, subprocess, tempfile
import numpy as np, torch
from experiments import brain_b_mem as m

CH = dict(m.CFG, chunk=(64, 32), batch=4)


def _params(b):
    return [p.detach().clone() for mod in (b.actor, b.critic, b.critic_t) for p in mod.parameters()]


def _drive(mod, c, seed=3, eps=3, ups=3):
    b = mod.BrainBMem(seed, c); env = mod.PendulumV()
    for i in range(eps):
        b.rollout(env, random=(i == 0))
    for _ in range(ups):
        b.update()
    return b


def test_default_unchanged_and_gru_differs():
    p0 = _params(_drive(m, CH))
    p1 = _params(_drive(m, dict(CH, core="lstm", ratio=1.0)))
    assert len(p0) == len(p1) and all(torch.equal(x, y) for x, y in zip(p0, p1))
    g = _drive(m, dict(CH, core="gru"))
    assert g.nparts == 1 and len(g.eps[0]["ha"]) == 1
    assert len(_params(g)) != len(p0) or not all(torch.equal(x, y) for x, y in zip(p0, _params(g)))


def test_default_equals_pre_change_build():
    src = subprocess.run(["git", "show", "f3dfe203:experiments/brain_b_mem.py"], capture_output=True,
                         text=True, check=True).stdout
    d = tempfile.mkdtemp(); path = os.path.join(d, "bbm_old.py"); open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("bbm_old", path); old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for c_new, c_old in ((CH, dict(old.CFG, chunk=(64, 32), batch=4)), (dict(m.CFG, batch=4), dict(old.CFG, batch=4))):
        pn, po = _params(_drive(m, c_new)), _params(_drive(old, c_old))
        assert all(torch.equal(x, y) for x, y in zip(pn, po)), "default build moved"


def test_gru_stored_state_replays():
    b = m.BrainBMem(1, dict(CH, core="gru")); env = m.PendulumV()
    b.rollout(env, random=True); b.rollout(env)
    s0, L = 90, 64
    for e in b.eps:
        for enc, hk in ((b.actor.enc, "ha"), (b.critic.enc, "hc")):
            with torch.no_grad():
                full = enc(e["pa"], e["r"], e["o"])[0][s0:s0 + L + 1]
                sl = slice(s0, s0 + L + 1)
                win = enc(e["pa"][sl], e["r"][sl], e["o"][sl], (e[hk][0][s0].view(1, 1, -1),))[0]
                zero = enc(e["pa"][sl], e["r"][sl], e["o"][sl])[0]
            assert float((win - full).abs().max()) < 1e-5
            assert float((zero - full).abs().max()) > 1e-3, "planted zero state not caught"


def _count_updates(ratio, stop_at):
    n = [0]; orig = m.BrainBMem.update
    m.BrainBMem.update = lambda self: n.__setitem__(0, n[0] + 1)
    try:
        d = tempfile.mkdtemp()
        c = dict(m.CFG) if ratio is None else dict(m.CFG, ratio=ratio)
        m.run_seed(0, None, c, carry=os.path.join(d, "c.pt"), stop_at=stop_at)
    finally:
        m.BrainBMem.update = orig
    return n[0]


def test_ratio_sets_the_update_count():
    assert _count_updates(0.25, 1000) == 250
    assert _count_updates(0.25, 1200) == 300
    assert _count_updates(None, 1000) == 1000          # planted: the recipe's count is not 0.25's


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k)
    print("ALL PASS")
