"""J52 forge r3 side line: a P7 cell cut and carried on IS the unbroken cell,
and the carry KEEPS its one change (optax.adamw, weight_decay 1e-2).

  identity  R3S-P7: `pilot_b2.run_pilot_cell` unbroken == `j24_chain.
            run_cell_carried` cut after chunk 1 and 2, each segment a NEW
            process — lives, trace, record keys (optimizer, weight_decay),
            actor AND critic weights.
  decay     the LAST segment's learner (built by SB3's load from the carry) runs
            its own tx on all-zero gradients (fresh moments, the CARRIED injected
            hyperparameters): every
            actor and critic leaf x (1 - lr*wd)^1000 = 0.99700 at lr 3e-4.
  planted   (a) a carry whose optimizer state holds optax's token decay 1e-4
            (sbx injects weight_decay into opt_state; that is what an update
            uses) is REFUSED ("lost its optimizer"); (b) the same load with the guard switched
            off runs optax's token decay and FAILS the shrink check — so the
            check above can fail; (c) a non-R3S arm handed `optimizer` is still
            refused ("not carried").

Short runs (T 576, chunk 192, smoke seed 951 — never 1451-1455); they say
nothing about eating. Box budget (~3 CPU-min):

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_r3s_chain.py
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import test_j24_chain as tj   # noqa: E402

ARM, WD, N = "R3S-P7", 1e-2, 1000


def _shrink(model) -> dict:
    """j24_chain.decay_shrink over N updates (the carried injected hyperparameters,
    a fresh moment state: the carried moments are not decay)."""
    from experiments.j24_chain import decay_shrink
    return decay_shrink(model, N)


def _qf(model):
    import jax
    import numpy as np
    return [float(x) for x in np.concatenate(
        [np.asarray(l, dtype=np.float64).ravel()
         for l in jax.tree_util.tree_leaves(model.policy.qf_state.params)])]


def _child(argv):
    """child <unbroken|carried> <seed> <carry|-> <max_chunks|-> <out> [plant...]"""
    tj._short()
    mode, seed, carry, mc, out = argv[:5]
    plant = set(argv[5:])
    keep = {}
    import sbx
    orig_learn = sbx.SAC.learn

    def learn(self, *a, **k):
        keep["model"] = self
        return orig_learn(self, *a, **k)
    sbx.SAC.learn = learn
    from experiments import j24_chain as jc
    if plant & {"forget_decay", "no_guard"}:   # a carry whose state lost the decay:
        from experiments.forge import r1_run as rr   # optax's token 1e-4 in opt_state
        orig_load = rr._carry_load

        def load(*a, **k):
            model, tr, meta = orig_load(*a, **k)
            import jax.numpy as jnp
            for st_name in ("actor_state", "qf_state"):
                st = getattr(model.policy, st_name)
                hp = dict(st.opt_state.hyperparams, weight_decay=jnp.asarray(1e-4))
                setattr(model.policy, st_name,
                        st.replace(opt_state=st.opt_state._replace(hyperparams=hp)))
            return model, tr, meta
        rr._carry_load = load
    if "no_guard" in plant:
        jc._check_optimizer = lambda *a, **k: None
    if mode == "unbroken":
        from experiments.pilot_b2 import PILOT_RULE, run_pilot_cell
        rec = run_pilot_cell(ARM, int(seed), PILOT_RULE["food_floor_only"], T=tj.T,
                             eye_frame=PILOT_RULE["eye_frame"],
                             motor_frame=PILOT_RULE["motor_frame"],
                             native_substep=PILOT_RULE["native_substep"])
    elif mode == "foreign":                     # a non-R3S arm handed an optimizer
        from experiments import pilot_b2
        pilot_b2.PILOT_R3_ARMS["R3-BK1"]["optimizer"] = "adamw"
        rec = jc.run_cell_carried("R3-BK1", int(seed), tj.T, carry_dir=carry, chunk=tj.CHUNK,
                                  max_chunks=1)
    else:
        rec = jc.run_cell_carried(ARM, int(seed), tj.T, carry_dir=carry, chunk=tj.CHUNK,
                                  max_chunks=None if mc == "-" else int(mc))
    m = keep["model"]
    rec["_actor"], rec["_qf"] = tj._flat(m), _qf(m)
    rec["_shrink"] = _shrink(m)
    rec["_want"] = (1 - float(m.learning_rate) * WD) ** N
    Path(out).write_text(json.dumps(rec))


def _run(*args):
    return subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                          capture_output=True, text=True)


def _seg(*args):
    p = _run(*args)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[4]).read_text())


def shrink_ok(rec) -> bool:
    return all(abs(lo - rec["_want"]) < 1e-4 and abs(hi - rec["_want"]) < 1e-4
               for lo, hi in rec["_shrink"].values())


def test_r3s_identity_decay_and_planted():
    with tj._scratch("r3schain_") as work:
        u = _seg("unbroken", tj.SEED, "-", "-", work / "u.json")
        d = work / "carry"
        a = _seg("carried", tj.SEED, d, 1, work / "c0.json")
        b = _seg("carried", tj.SEED, d, 1, work / "c1.json")
        c = _seg("carried", tj.SEED, d, "-", work / "c2.json")
        assert a["cut"] and b["cut"] and b["decisions"] == 2 * tj.CHUNK
        assert u["decisions"] == c["decisions"] == tj.T
        su = {k: v for k, v in tj._strip(u).items() if not k.startswith("_")}
        sc = {k: v for k, v in tj._strip(c).items() if not k.startswith("_")}
        assert su == sc, {k for k in set(su) | set(sc) if su.get(k) != sc.get(k)}
        assert u["_actor"] == c["_actor"], "actor weights differ"
        assert u["_qf"] == c["_qf"], "critic weights differ"
        assert (c["optimizer"], c["weight_decay"]) == ("adamw", WD), c.get("optimizer")
        assert "param_resets" not in c and "life_reset_every" not in c
        assert c["pilot_arm"] == ARM and c["terminal_obs"] == "dying"
        assert abs(c["_want"] - 0.997004) < 1e-6, c["_want"]
        assert shrink_ok(u) and shrink_ok(c), (u["_shrink"], c["_shrink"])
        print(f"identity {ARM}: {len(u['lives'])} lives; carried shrink {c['_shrink']} "
              f"want {c['_want']:.6f}", flush=True)
        # planted: carries that forget the decay
        d2 = work / "carry_forget"
        _seg("carried", tj.SEED, d2, 2, work / "f0.json")
        p = _run("carried", tj.SEED, d2, "-", work / "f1.json", "forget_decay")
        assert p.returncode != 0 and "lost its optimizer" in p.stderr, p.stderr[-800:]
        print("planted (a): a carry rebuilt without its decay is refused", flush=True)
        m = _seg("carried", tj.SEED, d2, "-", work / "f2.json", "no_guard")
        assert not shrink_ok(m), ("mutant (b) passed the shrink check", m["_shrink"])
        print(f"planted (b): unguarded, the token decay fails the shrink {m['_shrink']}",
              flush=True)
        p = _run("foreign", tj.SEED, work / "carry_foreign", "-", work / "x.json")
        assert p.returncode != 0 and "not carried" in p.stderr, p.stderr[-800:]
        print("planted (c): a non-R3S arm with an optimizer is refused", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        test_r3s_identity_decay_and_planted()
        print("ALL PASS", flush=True)
