"""S17 timing cell (J31): the device option leaves the judged cpu path alone; the kernel body times
both devices and names its file. Synthetic only. Run: python -m tests.test_s2_mem_timing"""
import torch

from experiments import s2_mem_timing as T
from experiments.brain_b_mem import BrainBMem, Life, PendulumV
from experiments.s2_mem import mem_cfg


def _one(device_kw):
    import numpy as np
    b = BrainBMem(7, mem_cfg(), od=5, ad=2, **device_kw)
    g = np.random.default_rng(0)
    life = Life(b, g.normal(size=5).astype(np.float32), random=True)
    for t in range(140):            # >= chunk L 128 (ruling 188), so the life is stored
        a = life.act(); life.observe(a, 1.0, g.normal(size=5).astype(np.float32), t == 139)
    life.end(); b.update()
    return [p.detach().clone() for p in b.critic.parameters()], b.eps[0]["ha"][0]


def test_explicit_cpu_is_the_default_bit_for_bit():
    p0, h0 = _one({}); p1, h1 = _one({"device": "cpu"})
    assert all(torch.equal(a, b) for a, b in zip(p0, p1)) and torch.equal(h0, h1)


def test_replay_stays_on_host_and_rollout_refuses_a_device():
    b = BrainBMem(1, mem_cfg(), od=3, ad=1, device="meta")
    assert b.dev.type == "meta" and next(b.actor.parameters()).device.type == "meta"
    try:
        b.rollout(PendulumV()); raise AssertionError("rollout ran on a non-cpu brain")
    except ValueError:
        pass


def test_kernel_body_times_both_devices():
    body = T.job_body()
    assert repr(T.FETCH) in body and '("cuda", 2000), ("cpu", 150)' in body and "__" not in body.replace("__name__", "")
    assert T.SEED not in range(3001, 3022)


def test_local_measure_has_the_box_shape():
    r = T.measure("cpu", updates=2, warm=1, lives=2, life_len=140, acts=5)
    assert r["od"] == 122 and r["ad"] == 8 and r["chunk"] == [128, 32] and r["per_update_s"] > 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k)
    print("ALL PASS")
