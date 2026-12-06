"""Owner's walking video (ruling 195) — ONE display-only run, outside every ledger row.

HumanoidWalk, the T2.01 row's kernel unchanged (Playground 0.2.0 Brax PPO, E = 88.47M + 4 x 9.83M
= 127,795,200 steps), on a FRESH seed 20 (not 0-2, 10-12). After training the kernel saves the
final policy params FIRST, then renders ~5 s of random moves (before learning) and ~15 s of the
trained walker to one mp4 (MUJOCO_GL=egl). A failed render is re-rendered on the box from the
params (`render` below), never retrained.

Bounds (ruling 195): no score from this run enters the ledger, a prior or a doc as evidence;
outputs only under /data/jack-video/walk/; params deleted locally (and the venue's VM is gone)
once the mp4 plays; one mp4 kept.

    python -m experiments.body.walk_video kernel --venue colab   # one Colab try (launch detached)
    python -m experiments.body.walk_video smoke                  # box: untrained, ~20 frames
    python -m experiments.body.walk_video render [n_un n_tr]     # box: re-render from saved params
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from experiments.body import w1_walker as W

SEED = 20
EPOCHS = 4                       # E = 127,795,200, the row's E (t201_mjx.md)
EST_HOURS = 2.0                  # ruling 195: 1.58 measured x 1.25
OUT = Path("/data/jack-video/walk")
PARAMS = "walk_s20_params.pkl"
MP4 = "walk_s20.mp4"
RESULT = "walk_s20_result.json"

# Runs inside the PROBE subprocess after training: env, jax, json, time, make_inf/params in scope.
_VIDEO = r"""
import os as _os, pickle as _pk
_o = _os.environ["JACK_OUT"]
_pk.dump(jax.device_get(params), open(_os.path.join(_o, __PARAMS__), "wb"))
print("PARAMS_SAVED", flush=True)
try:
    _inf = jax.jit(make_inf(params, deterministic=True))
    _jr = jax.jit(env.reset); _js = jax.jit(env.step)
    def _roll(pol, n, key):
        st = _jr(key); tr = [st]
        for _i in range(n):
            key, k = jax.random.split(key)
            st = _js(st, pol(st.obs, k)); tr.append(st)
        return tr
    _k = jax.random.PRNGKey(20)
    _rand = lambda o, k: jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0)
    _un = _roll(_rand, int(5 / env.dt), _k)
    _tr = _roll(lambda o, k: _inf(o, k)[0], int(15 / env.dt), _k)
    _ret = float(sum(float(s.reward) for s in _tr[1:]))
    print("VIDEO_ROLLOUT " + json.dumps({"dt": float(env.dt), "frames": len(_un) + len(_tr), "trained_return": _ret}), flush=True)
    try:
        _fr = env.render(_un + _tr, height=480, width=640, camera="side")
    except Exception as _ce:
        print("VIDEO_CAMERA_FALLBACK " + repr(_ce)[:300], flush=True)
        _fr = env.render(_un + _tr, height=480, width=640)
    import mediapy as _mp
    _mp.write_video(_os.path.join(_o, __MP4__), _fr, fps=int(round(1 / env.dt)))
    print("VIDEO_SAVED", flush=True)
except Exception as _e:
    print("VIDEO_ERR " + repr(_e)[:800], flush=True)
"""


def job_body() -> str:
    """The T2.01 row kernel at K=4 on seed 20, plus params-then-render. Built from W._row_body so
    the recipe and E are byte-for-byte the row's; the asserts fail loudly if that text moves."""
    body = W._row_body("HumanoidWalk", SEED, None, EPOCHS)
    swaps = [
        ("ppo.train(environment=", "make_inf, params, _metrics = ppo.train(environment="),
        ('print("FINAL " + json.dumps({"step": last.get("step"), "reward": last.get("eval/episode_reward")}), flush=True)\n',
         'print("FINAL " + json.dumps({"step": last.get("step"), "reward": last.get("eval/episode_reward")}), flush=True)\n'
         + _VIDEO.replace("__PARAMS__", repr(PARAMS)).replace("__MP4__", repr(MP4))),
        ('"row": "T2.01"', '"row": "DISPLAY-ONLY (ruling 195), not a test result"'),
        (repr(W.fetch_name("HumanoidWalk", SEED, None, 1, EPOCHS)), repr(RESULT)),
        ('r = sh([_y.executable, "-c", PROBE]',
         'res["install_media"] = sh([_y.executable, "-m", "pip", "install", "-q", "mediapy"], 600); save()\n'
         'os.environ.setdefault("MUJOCO_GL", "egl")\nr = sh([_y.executable, "-c", PROBE]'),
        ('in ("VERSIONS"', 'in ("VIDEO_ROLLOUT", "VIDEO_ERR", "VIDEO_CAMERA_FALLBACK", "PARAMS_SAVED", "VIDEO_SAVED", "VERSIONS"'),
    ]
    for old, new in swaps:
        assert body.count(old) == 1, "row kernel text moved: %r" % old[:60]
        body = body.replace(old, new)
    return body


def smoke(n: int = 20) -> int:
    """Box render smoke (ruling 195): untrained (random) moves, n frames, CPU, nice 19.
    The box has no EGL: Xvfb + GLX through experiments.render.ensure_gl (as the life video)."""
    from experiments.render import ensure_gl
    ensure_gl()
    import jax
    import mediapy as mp
    from mujoco_playground import registry
    env = registry.load("HumanoidWalk", config_overrides={"impl": "jax"})
    jr, js = jax.jit(env.reset), jax.jit(env.step)
    key = jax.random.PRNGKey(0)
    st = jr(key); tr = [st]
    for _ in range(n):
        key, k = jax.random.split(key)
        st = js(st, jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0)); tr.append(st)
    fr = env.render(tr, height=240, width=320, camera="side")
    if not shutil.which("ffmpeg"):      # the box has none; Colab does
        import imageio_ffmpeg
        mp.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    out = Path(os.environ.get("JACK_OUT", "/data/tmp/walkvid")) / "smoke.mp4"
    mp.write_video(str(out), fr, fps=int(round(1 / env.dt)))
    print("SMOKE ok frames=%d shape=%s dt=%s -> %s (%d bytes)" % (len(fr), fr[0].shape, env.dt, out, out.stat().st_size))
    return 0


def render(frames_un: int | None = None, frames_tr: int | None = None) -> int:
    """Box re-render from the kernel's saved params (ruling 195: never retrain). CPU, Xvfb+GLX.
    Same rollout as the kernel's _VIDEO: PRNGKey(20), ~5 s random then ~15 s trained, side camera,
    deterministic policy. Writes /data/jack-video/walk/walk_s20.mp4."""
    import functools
    import pickle
    from experiments.render import ensure_gl
    ensure_gl()
    import jax
    import mediapy as mp
    from mujoco_playground import registry
    from mujoco_playground.config import dm_control_suite_params
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    env = registry.load("HumanoidWalk", config_overrides={"impl": "jax"})
    cfg = dm_control_suite_params.brax_ppo_config("HumanoidWalk")
    nf = dict(cfg.network_factory) if "network_factory" in cfg else {}
    params = pickle.load(open(OUT / PARAMS, "rb"))
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize, **nf)
    inf = jax.jit(ppo_networks.make_inference_fn(nets)(params[:2], deterministic=True))
    jr, js = jax.jit(env.reset), jax.jit(env.step)

    def roll(pol, n, key):
        st = jr(key); tr = [st]
        for _ in range(n):
            key, k = jax.random.split(key)
            st = js(st, pol(st.obs, k)); tr.append(st)
        return tr
    key = jax.random.PRNGKey(20)
    un = roll(lambda o, k: jax.random.uniform(k, (env.action_size,), minval=-1.0, maxval=1.0),
              frames_un or int(5 / env.dt), key)
    tr = roll(lambda o, k: inf(o, k)[0], frames_tr or int(15 / env.dt), key)
    ret = float(sum(float(s.reward) for s in tr[1:]))
    print("RENDER_ROLLOUT " + json.dumps({"dt": float(env.dt), "frames": len(un) + len(tr), "trained_return": ret}), flush=True)
    fr = env.render(un + tr, height=480, width=640, camera="side")
    if not shutil.which("ffmpeg"):
        import imageio_ffmpeg
        mp.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    out = Path(os.environ.get("JACK_OUT", str(OUT))) / MP4
    mp.write_video(str(out), fr, fps=int(round(1 / env.dt)))
    print("RENDER_SAVED %s (%d bytes, %d frames)" % (out, out.stat().st_size, len(fr)), flush=True)
    return 0


def kernel(venue: str) -> int:
    from experiments.gpu import build_job, submit
    os.environ["JACK_NO_FAILOVER"] = "1"     # ruling 195: Colab ONE try; Kaggle only after 4102 settles
    sub = submit(build_job(job_body()), prefer=venue, est_hours=EST_HOURS,
                 timeout_s=int(4 * 3600 * (9 + EPOCHS) / 9) + 3600, fetch=[RESULT, PARAMS, MP4], fetch_only=True)
    print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message[:500], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in (sub.artifacts or {}).items():
        dst = OUT / Path(name).name
        shutil.copy(path, dst)
        print("FETCHED", dst, dst.stat().st_size, flush=True)
    (OUT / "submit.json").write_text(json.dumps({"backend": sub.backend, "ok": sub.ok, "job_id": sub.job_id,
                                                 "message": sub.message[:2000], "duration_s": sub.duration_s}))
    return 0 if sub.ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "smoke":
        sys.exit(smoke())
    if cmd == "render":
        sys.exit(render(*(int(a) for a in sys.argv[2:4])))
    if cmd == "kernel":
        sys.exit(kernel(sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--venue" else "colab"))
    print(__doc__); sys.exit(2)
