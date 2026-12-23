"""The owner's window shows a brain WITH the eye it had learned (eye H's tables live outside the checkpoint).
Run: PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_watch_eye.py [--mutant]"""
import glob, importlib.util, json, multiprocessing as mp, os, sys, tempfile
import numpy as np
from experiments.brain_a import in_world as iw


def train(d, seed, steps, q):
    env = iw.make(seed=seed, world="e2h", eye_log=d, eye_every=200)
    bare = iw.make(seed=seed, world="e2h")
    a, b = env.reset(seed=seed)[0], bare.reset(seed=seed)[0]
    same, eye, rng, at = np.array_equal(a, b), iw.mouth_eye(env), np.random.default_rng(0), {}
    eye.meal[7] = iw.mouth_eye(bare).meal[7] = 3                    # a named food, planted
    for i in range(1, steps + 1):
        u = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
        (a, ra, ta, *_), (b, rb, tb, *_) = env.step(u), bare.step(u)
        same &= np.array_equal(a, b) and ra == rb and ta == tb
        if i * iw.NUM_ENVS % 200 == 0:
            at[i * iw.NUM_ENVS] = (eye.meal.tolist(), eye.base.tolist())
        if ta:
            env.reset(), bare.reset()
    q.put((bool(same), at))


def player():
    s = importlib.util.spec_from_file_location("watch_player", "dashboard/watch/player.py")
    for m in ("torch", "omegaconf"):
        if importlib.util.find_spec(m) is None:
            sys.modules[m] = type(sys)(m)
            sys.modules[m].set_num_threads, sys.modules[m].OmegaConf = (lambda n: None), None
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        q = mp.Queue(); p = mp.Process(target=train, args=(d, 976, 120, q)); p.start(); same, at = q.get(timeout=300); p.join()
        assert same, "the saver changed what he sees, earns or how he dies"
        got = {int(os.path.basename(f).split("_")[1]): json.load(open(f)) for f in glob.glob(d + "/eye_*_976.json")}
        assert sorted(got) == [200, 400] == sorted(at), (sorted(got), sorted(at))
        assert all((v["meal"], v["base"]) == tuple(at[k]) for k, v in got.items()) and sum(got[400]["base"]) > sum(got[200]["base"])
        P = player(); eye = P.find_eye(iw.make(seed=1, world="e2hz"))
        if "--mutant" in sys.argv: P.load_eye = lambda e, c: "loaded"
        os.rename(d + "/eye_400_976.json", d + "/eye_400.json")
        assert P.load_eye(eye, d + "/ckpt_400.ckpt") == "loaded" and eye.meal[7] == 3 and eye.lift()[7] > 0, "table not carried"
        assert P.load_eye(eye, d + "/ckpt_800.ckpt") == "missing" and eye.meal.sum() == 0, "played with another brain's eye"
        assert P.load_eye(eye, None) == "newborn" and P.load_eye(P.find_eye(iw.make(seed=1, world="s2")), None) == "none"
    try:
        iw.make(seed=1, world="s2", eye_log="/x", eye_every=9); raise AssertionError("a world without eye H was accepted")
    except ValueError: pass
    print("test_watch_eye: ALL PASS")
