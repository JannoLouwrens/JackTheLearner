"""Plays one saved brain live, on the CPU, away from training. JSON lines in (commands) and out (scene, frames).
Started by server.py only while somebody is looking. Never writes to a run folder."""
import json, os, queue, sys, threading, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch, mujoco
from omegaconf import OmegaConf
torch.set_num_threads(1)
OUT = os.fdopen(os.dup(1), "w", buffering=1)
if __name__ == "__main__": os.dup2(2, 1)                             # library prints must not enter the stream
def emit(**k): OUT.write(json.dumps(k, separators=(",", ":")) + "\n")
Q = queue.Queue()
def reader():
    for l in sys.stdin: Q.put(json.loads(l))
    os._exit(0)

def handles(env):
    u, seen = env, 0
    while seen < 20:
        for get in (lambda e: (e.env.physics.model.ptr, e.env.physics.data.ptr, e.env.control_timestep(), None),
                    lambda e: (e.w.model, e.w.data, 0.2, e)):
            try: return get(u)
            except Exception: pass
        n = getattr(u, "env", None)
        if n is None: break
        u, seen = n, seen + 1
    raise RuntimeError("no MuJoCo world found inside this environment")

def scene(m, d, follow, je=None):
    food = je.w.drives._food if je is not None else {}
    G = []
    for g in range(m.ngeom):
        c = m.geom_rgba[g].copy(); mat = m.geom_matid[g]
        if mat >= 0: c = m.mat_rgba[mat].copy()
        if c[3] == 0 or m.geom_group[g] > (3 if follow else 2): continue    # his own body is drawn in group 3
        t = int(m.geom_type[g]); s = m.geom_size[g].tolist()
        if t == mujoco.mjtGeom.mjGEOM_MESH: t, s = int(mujoco.mjtGeom.mjGEOM_BOX), m.geom_aabb[g][3:].tolist()
        G.append(dict(id=g, t=t, s=[round(x, 4) for x in s], c=[round(float(x), 3) for x in c], move=bool(m.body_weldid[m.geom_bodyid[g]] != 0),
                      name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""))
        G[-1]["food"] = G[-1]["name"] in food
    foods = list(food)
    f = -1
    if follow:                                  # the tree with the most joints that is not a loose object
        dof = np.bincount(m.body_rootid[m.dof_bodyid], minlength=m.nbody); r = int(dof.argmax())
        f = next((i for i, x in enumerate(G) if m.body_rootid[m.geom_bodyid[x["id"]]] == r), -1)
    if f >= 0:
        r = m.body_rootid[m.geom_bodyid[G[f]["id"]]]
        for x in G: x["me"] = bool(m.body_rootid[m.geom_bodyid[x["id"]]] == r)
    return G, f, foods

def pose(d, ids):
    q = np.zeros(4); out = []
    for g in ids:
        mujoco.mju_mat2Quat(q, d.geom_xmat[g]); p = d.geom_xpos[g]
        out += [round(float(x), 4) for x in (p[0], p[1], p[2], q[1], q[2], q[3], q[0])]
    return out

def find_eye(env):
    """Eye H inside this world: the wrapper that keeps name tables. None elsewhere."""
    for _ in range(20):
        if env is None or type(env).__name__ == "MouthEye": return env
        env = getattr(env, "env", None)

def load_eye(eye, ckpt):
    """What his mouth had named when this brain was saved. Always sets the tables: a brain never plays with another's."""
    if eye is None: return "none"
    f = os.path.join(os.path.dirname(ckpt), os.path.basename(ckpt).replace("ckpt_", "eye_").replace(".ckpt", ".json")) if ckpt else ""
    t = json.load(open(f)) if f and os.path.exists(f) else None
    eye.meal[:] = t["meal"] if t else 0; eye.base[:] = t["base"] if t else 0; eye.prev_code = -1
    return "loaded" if t else "missing" if ckpt else "newborn"

class BrainB:
    """Brain B's actor from a copy saved by experiments/watch_b.py, in numpy. As in training, one draw of noise is held for 32 decisions."""
    def __init__(self, path, n_obs=0, n_act=0):
        self.rng = np.random.default_rng(); self.n = 0
        if path:
            with open(path, "rb") as f: self.z = dict(np.load(f, allow_pickle=False))
            return
        w = (n_obs, 256, 256); self.z = dict(mean=np.zeros(n_obs), var=np.ones(n_obs), eps=1e-8, clip=10.0)     # newborn: the learner's own start
        for i, (a, b) in enumerate((w[:2], w[1:], (256, n_act), (256, n_act))): self.z[f"Dense_{i}_kernel"] = np.clip(self.rng.normal(0, 1, (a, b)), -2, 2) / .88 / a ** .5; self.z[f"Dense_{i}_bias"] = np.zeros(b)
    def init_states(self): pass
    def dist(self, obs):
        z = self.z; x = np.clip((np.ravel(obs) - z["mean"]) / np.sqrt(z["var"] + z["eps"]), -z["clip"], z["clip"]); d = lambda i: x @ z[f"Dense_{i}_kernel"] + z[f"Dense_{i}_bias"]
        x = np.maximum(d(0), 0); x = np.maximum(d(1), 0); return d(2), np.exp(np.clip(d(3), -20, 2))
    def act(self, obs):
        m, s = self.dist(obs)
        if self.n % 32 == 0: self.eps = self.rng.standard_normal(m.shape)
        self.n += 1; return np.tanh(m + s * self.eps).astype(np.float32)

def world_b(arm, seed):
    from experiments.pilot_b2 import PILOT_RULE as R, pilot_world
    return pilot_world(arm, R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)

def main(cfg_path):
    raw = OmegaConf.load(cfg_path); b = raw.get("brain") == "b"; jack = True
    if not b:
        from lightning import Fabric
        from sheeprl.utils.utils import dotdict
        from sheeprl.utils.env import make_env
        from sheeprl.algos.dreamer_v3_5.agent import build_agent
        from sheeprl.algos.dreamer_v3.utils import prepare_obs
        cfg = dotdict(OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True))
        jack = "jack" in str(cfg.env.id).lower()
        if jack: import experiments.brain_a.in_world                       # noqa: F401 registers his world
        for k in ("life_log", "eye_log"):
            if k in (cfg.env.wrapper or {}): cfg.env.wrapper[k] = None
        cfg.algo.compile.enabled = False; cfg.env.capture_video = False
        fabric = Fabric(accelerator="cpu", devices=1, precision="32-true")
    seed = int(time.time()) % 900                      # his world multiplies the seed: keep it small
    env = world_b(raw.arm, seed) if b else make_env(cfg, seed, 0, None, "watch")()
    obs = env.reset(seed=seed)[0]
    m, d, dt, je = handles(env); G, follow, foods = scene(m, d, jack, je); ids = [g["id"] for g in G if g["move"]]
    fixed = [g["id"] for g in G if not g["move"]]
    emit(k="scene", geoms=G, fixed=pose(d, fixed), dt=dt, follow=follow, jack=jack)
    cont = hasattr(env.action_space, "low"); dims = tuple(env.action_space.shape) if cont else (int(env.action_space.n),)
    player = None; speed = 1.0; run = True; ret = 0.0; n = ep = 0; info = {}; last = 0.0; due = time.perf_counter()
    def load(path):
        if b: return BrainB(path, env.observation_space.shape[0], env.action_space.shape[0])
        st = torch.load(path, map_location="cpu", weights_only=False, mmap=True) if path else {}
        torch.manual_seed(seed)
        *_, p = build_agent(fabric, dims, cont, cfg, env.observation_space, st.get("world_model"), st.get("actor"))
        p.num_envs = 1; p.init_states(); return p
    def fresh():
        nonlocal obs, ret, n, info
        obs, info = env.reset(seed=int(np.random.randint(1 << 30))) if not jack else env.reset(); ret = 0.0; n = 0; player.init_states()
        nonlocal m, d, je, foods
        m2, d2, _, je = handles(env)
        if m2 is not m:
            m, d = m2, d2; G2, f2, foods = scene(m, d, jack, je); ids[:] = [g["id"] for g in G2 if g["move"]]
            emit(k="scene", geoms=G2, fixed=pose(d, [g["id"] for g in G2 if not g["move"]]), dt=dt, follow=f2, jack=jack)
    while True:
        while not Q.empty() or player is None or not run:
            c = Q.get()
            if "speed" in c: speed = float(c["speed"])
            if "run" in c: run = bool(c["run"]); due = time.perf_counter()
            if "load" in c:
                try: player = load(c["load"]); eye = load_eye(find_eye(env), c["load"]); fresh(); emit(k="loaded", step=c.get("step", 0), eye=eye)
                except Exception as e: emit(k="error", msg=f"{type(e).__name__}: {e}"[:300])
            if c.get("restart") and player is not None: fresh()
        if b: a = player.act(obs)
        else:
            with torch.no_grad(): a = player.get_actions(prepare_obs(fabric, obs), False)
            a = torch.stack(a, -1).numpy() if cont else torch.stack([x.argmax(-1) for x in a], -1).numpy()
        obs, r, term, trunc, info = env.step(a.reshape(env.action_space.shape)); ret += float(r); n += 1
        now = time.perf_counter()
        if speed > 0:
            due += dt / speed
            if due > now: time.sleep(due - now)
            elif now - due > .5: due = now
        if time.perf_counter() - last > .03 or term or trunc:
            last = time.perf_counter(); x = dict(k="f", p=pose(d, ids), t=round(n * dt, 2), ret=round(ret, 1), ep=ep, a=[round(float(v), 2) for v in np.ravel(a)[:8]])
            for key in ("meals_this_life", "life", "death_cause"):
                if key in info: x[key] = info[key]
            if je is not None:                                          # what he needs, and which food is there to eat
                dr = je.w.drives; x["need"] = dict(e=round(float(dr.state.e), 3), i=round(float(dr.state.i), 3))
                x["fd"] = {n: int(dr.t >= dr._respawn_at.get(n, 0)) for n in foods}
            emit(**x)
        if term or trunc:
            emit(k="end", ret=round(ret, 1), ep=ep, died=bool(term), why=str(info.get("death_cause", ""))); ep += 1
            if speed > 0 and not jack: time.sleep(min(1.0, .7 / speed))
            fresh(); due = time.perf_counter()
if __name__ == "__main__":
    threading.Thread(target=reader, daemon=True).start(); main(sys.argv[1])
