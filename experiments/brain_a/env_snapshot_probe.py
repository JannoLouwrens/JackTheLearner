"""J60 part (c), RESEARCH 12-21 16:40 (1): can a segment cut be made a PAUSE on the world's side?

sheeprl 0.8.5's resume re-seeds the env (dreamer_v3.py:739) -> a re-birth per cut. The cheapest
alternative is to snapshot the world (pickle) at the checkpoint and restore it on resume. This probe
measures only the precondition, on A's race world (E2CM-H, `in_world.make(world="e2h")`):
  live   : env stepped N1 decisions, then N2 more with a fixed action stream
  resumed: the same env pickled after N1, unpickled (fresh process memory), stepped the same N2
PASS iff every obs / reward / terminated / truncated of the N2 steps is byte-identical.
Control that must FAIL: a re-seeded fresh env (what sheeprl does today) stepped the same N2.
Read-only: writes nothing but the JSON named by --out. Nothing about h (the brain's memory) here.
"""
import argparse, json, pickle, sys, time
import importlib, io, types
import numpy as np
import cloudpickle


class _Snap(cloudpickle.Pickler):
    """Modules go by name; the native C twins go as a marker and are rebuilt on load. Sound only
    BETWEEN decisions: `_native_decide` writes every C-held field back to the Python objects at the
    end of each decision (`native_substep.py` _drives_store/_water_store/_synth_store)."""
    def persistent_id(self, obj):
        if isinstance(obj, types.ModuleType):
            return ("module", obj.__name__)
        if isinstance(obj, dict) and set(obj) == {"contacts", "drives", "water", "synth"}:
            return ("native", bool(getattr(obj["drives"], "fma_norm", True)))
        return None


class _Load(pickle.Unpickler):
    def __init__(self, f):
        super().__init__(f)
        self.native = []

    def persistent_load(self, pid):
        if pid[0] == "module":
            return importlib.import_module(pid[1])
        self.native.append(pid[1])
        return {}                     # placeholder; rebuilt in restore()


def snapshot(env) -> bytes:
    buf = io.BytesIO()
    _Snap(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(env)
    return buf.getvalue()


def restore(blob: bytes):
    from experiments.native_substep import apply_native_substep
    ld = _Load(io.BytesIO(blob))
    env = ld.load()
    if ld.native:
        apply_native_substep(env.env.w, fma_norm=ld.native[0])
    return env


def _world_snap_cls():
    import gymnasium as gym

    class _WorldSnap(gym.Wrapper):
        """J60 (c), ruling 240: the WORLD half of an unbroken life, joined to sheeprl's vector env.
        `jack_world_state` is a property: reading it snapshots everything below this layer (between
        decisions only); assigning a blob swaps in the restored world. sheeprl's envs live in
        AsyncVectorEnv workers, so the brain half reaches it per env with `envs.get_attr` /
        `envs.set_attr(name, [blob_0, blob_1, ...])` (gymnasium routes both through
        `get_wrapper_attr` / `set_wrapper_attr` to the layer that defines it). Pass-through otherwise.
        Inserted by `in_world.make` only when JACK_UNBROKEN=1."""

        @property
        def jack_world_state(self) -> bytes:
            return snapshot(self.env)

        @jack_world_state.setter
        def jack_world_state(self, blob: bytes) -> None:
            self.env = restore(blob)

    return _WorldSnap


def WorldSnap(env):
    return _world_snap_cls()(env)


def _stream(env, actions):
    out = []
    for a in actions:
        o, r, te, tr, _ = env.step(a)
        out.append((np.asarray(o).tobytes(), float(r), bool(te), bool(tr)))
        if te or tr:
            o, _ = env.reset()
            out.append(("RESET", np.asarray(o).tobytes()))
    return out


def blockers(env):
    out, layer, name = {}, env, "wrapper"
    while layer is not None:
        bad = []
        for k, v in vars(layer).items():
            if k in ("env", "w"):
                continue
            try:
                pickle.dumps(v)
            except Exception as e:
                bad.append(f"{k}:{type(v).__name__}")
        out[f"{name}:{type(layer).__name__}"] = bad
        nxt = getattr(layer, "w", None) if name == "env" else getattr(layer, "env", None)
        name = "world" if name == "env" else "env"
        layer = nxt if name != "wrapper" else None
        if name == "world" and nxt is None:
            break
    return out


def probe(seed=4103, n1=3000, n2=3000, act_seed=7):
    from experiments.brain_a.in_world import make
    env = make(seed=seed, world="e2h")
    env.reset(seed=seed)
    env.action_space.seed(act_seed)
    a1 = [env.action_space.sample() for _ in range(n1)]
    a2 = [env.action_space.sample() for _ in range(n2)]
    _stream(env, a1)
    t = time.time()
    try:
        blob = snapshot(env)
    except Exception as e:   # name what holds the world back, layer by layer; nothing is patched
        return {"seed": seed, "snapshotable": False, "error": f"{type(e).__name__}: {e}",
                "blockers": blockers(env)}
    dump_s = time.time() - t
    resumed = restore(blob)
    live = _stream(env, a2)
    res = _stream(resumed, a2)
    fresh = make(seed=seed, world="e2h"); fresh.reset(seed=seed)
    ctrl = _stream(fresh, a2)
    first_diff = next((i for i, (x, y) in enumerate(zip(live, res)) if x != y), None)
    return {"seed": seed, "snapshotable": True, "n1": n1, "n2": n2, "snapshot_bytes": len(blob), "dump_s": round(dump_s, 4),
            "resumed_identical": live == res, "first_diff": first_diff,
            "resets_in_n2": sum(1 for x in live if x[0] == "RESET"),
            "control_reseeded_identical": ctrl == live}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[4103, 4104])
    p.add_argument("--n1", type=int, default=3000); p.add_argument("--n2", type=int, default=3000)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rows = [probe(s, a.n1, a.n2) for s in a.seeds]
    if not all(r["snapshotable"] for r in rows):
        rec = {"rows": rows, "verdict": "NOT SNAPSHOTABLE"}
        print(json.dumps(rec, indent=1))
        if a.out:
            json.dump(rec, open(a.out, "w"), indent=1)
        sys.exit(2)
    ok = all(r["resumed_identical"] and not r["control_reseeded_identical"] for r in rows)
    rec = {"rows": rows, "verdict": "PASS" if ok else "FAIL"}
    print(json.dumps(rec, indent=1))
    if a.out:
        json.dump(rec, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)
