"""python -m tests.test_born_free : jack_env's born_free. Off: births inside the stairs and the ramp happen (the fault, caught). On: none, on every path."""
import numpy as np

from experiments.jack_env import JackEnv

BASE = dict(eye="bins16", paint="kind", eye_frame="body", motor_frame="body", lazy_contact_audio=True, native_substep=True)
PATHS = dict(pilot=dict(difficulty=.75, random_layout=True, random_needs=.34, food_floor_only=True), dial=dict(difficulty=.75), plain={}, clear=dict(spawn_clear=1.55))


def deep(env):
    """Judged from the model by name, not by the option's own code."""
    m, d = env.w.model, env.w.data
    out = [0.]
    for c in d.contact[:d.ncon]:
        n = {m.geom(int(g)).name for g in (c.geom1, c.geom2)}
        if any(x.startswith("rover") for x in n) and any(x.startswith(("stair", "ramp")) for x in n):
            out.append(-float(c.dist))
    return max(out)


for name, kw in PATHS.items():
    got = {}
    for on in (False, True):
        env = JackEnv(seed=41, born_free=on, **BASE, **kw)
        D, at = [], []
        for s in range(150):
            env.reset(seed=41 if s == 0 else None)
            env.w.respawn()
            D.append(deep(env))
            at.append(env.w.data.xpos[env.w.rover_bid][:2].copy())
        got[on] = np.array(D)
        if on:
            assert len({tuple(np.round(p, 2)) for p in at}) > 40                     # still many places, not one safe corner
    print(name, "off:", int((got[False] > .02).sum()), "of 150 births inside; on:", int((got[True] > 1e-3).sum()), flush=True)
    assert (got[False] > .02).sum() >= 1 and (got[True] <= 1e-3).all()

a, b = (JackEnv(seed=9, **BASE, **PATHS["pilot"], **k) for k in ({}, dict(born_free=False)))
x, y = a.reset(seed=9)[0], b.reset(seed=9)[0]
g = np.random.default_rng(0)
for _ in range(200):
    assert np.array_equal(x, y)
    u = g.uniform(-1, 1, 8).astype(np.float32)
    x, y = a.step(u)[0], b.step(u)[0]
print("born_free: ok")
