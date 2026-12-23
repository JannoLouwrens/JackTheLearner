"""The owner's window shows brain B as he is, and watching him changes nothing.
Run: PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python tests/test_watch_b.py    (about two minutes)"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
from experiments import j24_chain as jc, pilot_b as pb, watch_b as W
from tests.test_watch_eye import player

ARM, SEED, T = "E2CM-H", 976, 2560
pb.WARMUP, pb.TRACE_EVERY = 320, 640                              # short lives that do learn; the chain's own path otherwise


def live(d, watch):
    os.environ.pop("JACK_WATCH", None)
    if watch: os.environ["JACK_WATCH"] = watch
    r = jc.run_cell_carried(ARM, SEED, T, carry_dir=d + "/carry", chunk=640)
    return {k: r[k] for k in ("lives", "trace", "decisions")}


if __name__ == "__main__":
    assert [n for n in range(1, 100_001) if W.due(n)] == [2_000, 20_000, 45_000, 95_000]
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        seen, real = [], W.snapshot
        def spy(model, venv):                                     # what the learner's own actor says at the moment it is copied
            s = real(model, venv); o = venv.get_original_obs() if model.num_timesteps else venv.reset()
            x = venv.normalize_obs(o); a = model.policy.actor_state.apply_fn(model.policy.actor_state.params, x)
            seen.append((o[0], np.asarray(a.mode())[0], np.asarray(a.distribution.stddev())[0])); return s
        plain = live(d + "/a", None)
        W.snapshot = lambda m, v: spy(m, v) if m.num_timesteps else real(m, v)
        run = Path(d) / "run"; watched = live(d + "/b", str(run))
        assert plain == watched and plain["decisions"] == T and any(plain["trace"]), "watching changed him"
        logs = run / f"logs_{ARM}_s{SEED}"; f = logs / "ckpt_2000.ckpt"
        assert [x.name for x in logs.glob("ckpt_*")] == [f.name] and f.stat().st_size < 60e6 and not list(logs.rglob("part_*"))
        P = player(); b = P.BrainB(str(f)); (o, mode, std), = seen
        m, s = b.dist(o)
        assert np.allclose(np.tanh(m), mode, atol=1e-4) and np.allclose(s, std, rtol=1e-3), "the window plays another brain"
        b.z["mean"] = b.z["mean"] + 1                             # must fail: his senses scaled wrongly
        assert not np.allclose(np.tanh(b.dist(o)[0]), mode, atol=1e-4), "the check cannot see a wrong brain"
        env = P.world_b(ARM, 1); o = env.reset(seed=1)[0]; eye = P.find_eye(env)
        os.rename(logs / "eyes" / f"eye_2000_{SEED}.json", logs / "eye_2000.json")
        assert P.load_eye(eye, str(f)) == "loaded" and eye.base.sum() > 0, "his eye was not saved"
        for q in (P.BrainB(str(f)), P.BrainB(None, o.size, env.action_space.shape[0])):
            a = q.act(o); assert env.action_space.contains(a); e0 = q.eps
            for _ in range(31): q.act(o)
            assert q.eps is e0 and q.act(o) is not None and q.eps is not e0, "noise is held 32 decisions"
            env.step(a)
        n = (run / f"{ARM}_s{SEED}.log")
        assert (len(n.read_text().splitlines()) if n.exists() else 0) == sum(x["cause"] != "unfinished" for x in plain["lives"])
        import fcntl
        with open(run / ".watched", "w") as k:                    # another life is on show: this one is not saved
            import gc; gc.collect(); fcntl.flock(k, fcntl.LOCK_EX | fcntl.LOCK_NB)
            class M: num_timesteps = 0
            W.snapshot = lambda m, v: {}
            assert W.saver(run, ARM, 977, T, M, None) is None
        def filtered(m, v): raise ValueError("not the plain actor")
        W.snapshot = filtered                                     # an actor the window cannot play: he lives on, unwatched
        assert W.saver(run, ARM, 977, T, M, None) is None and not (run / f"logs_{ARM}_s977").exists()
    print("test_watch_b: ALL PASS")
