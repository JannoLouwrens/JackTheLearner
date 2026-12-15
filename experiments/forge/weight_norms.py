"""J52 (Director 12-15 06:41): do base B's weights GROW over a life? If they
do not, weight decay (pool entry P7) has nothing to fix.

A box probe (< 15 CPU-min), decides nothing. Runs r3's base arm R3-BK1
(= B20-bins16: bins16 eye, body frames, food floor, native substep,
terminal_obs dying) through the SAME run_pilot_cell path, with one change:
`param_resets` removed (so the life is base B; K1's first reset is at 50k,
beyond a box-sized life, so K1 == B over this window by construction).
Every EVERY decisions it logs the global L2 norm of the actor's and the
critics' parameters (all leaves, and dense kernels only) and SAC's alpha.
The norm hook wraps pilot_b.make_b in this process only; Jack's code is
untouched.

    nice -n 19 /data/venvs/jack-std/bin/python -m experiments.forge.weight_norms \
        --seed 1461 --T 15000 --out /data/jack-logs/forge/wnorm/s1461.json
"""
import argparse
import json
import time


def _norms(params) -> dict:
    import jax
    import numpy as np
    leaves = jax.tree_util.tree_leaves_with_path(params)
    tot = ker = 0.0
    for path, x in leaves:
        s = float(np.sum(np.square(np.asarray(x, dtype=np.float64))))
        tot += s
        if "kernel" in jax.tree_util.keystr(path):
            ker += s
    return {"all": round(tot ** 0.5, 4), "kernels": round(ker ** 0.5, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--T", type=int, default=15000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k1", action="store_true",
                    help="keep R3-BK1's own param_resets (50k, 100k, ...): the K1 arm")
    a = ap.parse_args(argv)

    import experiments.pilot_b as pb
    import experiments.pilot_b2 as pb2
    from stable_baselines3.common.callbacks import BaseCallback

    rows = []

    class NormCB(BaseCallback):
        def _on_step(self):
            n = self.model.num_timesteps
            if n % a.every == 0:
                p = self.model.policy
                import numpy as np
                alpha = None
                try:
                    alpha = float(np.exp(np.asarray(
                        self.model.ent_coef_state.params["log_ent_coef"])))
                except Exception:
                    pass
                rows.append({"t": int(n), "actor": _norms(p.actor_state.params),
                             "critic": _norms(p.qf_state.params),
                             "critic_target": _norms(p.qf_state.target_params),
                             "alpha": alpha, "wall": round(time.time() - t0, 1),
                             "cpu": round(time.process_time() - c0, 1)})
                with open(a.out + ".rows.jsonl", "a") as f:   # survives a cut run
                    f.write(json.dumps(rows[-1]) + "\n")
            return True

    real_make_b = pb.make_b

    def make_b(*args, **kw):
        m = real_make_b(*args, **kw)
        real_learn = m.learn

        def learn(*la, callback=None, **lk):
            cbs = [NormCB()] + ([] if callback is None else
                                (callback if isinstance(callback, list) else [callback]))
            return real_learn(*la, callback=cbs, **lk)
        m.learn = learn
        return m
    pb.make_b = make_b

    arm = "R3-BK1"
    pb2.PILOT_R3_ARMS["R3-BK1-noreset"] = {k: v for k, v in pb2.PILOT_R3_ARMS[arm].items()
                                           if k != "param_resets"}
    # arm_cfg searches a fixed tuple of dicts; register the probe arm in r3's.
    t0, c0 = time.time(), time.process_time()
    rec = pb2.run_pilot_cell(arm if a.k1 else "R3-BK1-noreset", a.seed, food_floor_only=True, T=a.T,
                             eye_frame="body", motor_frame="body", native_substep=True)
    out = {"probe": "J52 weight norms, " + ("K1 (R3-BK1 as is)" if a.k1 else
                                              "base B (R3-BK1 minus param_resets)"),
           "seed": a.seed, "T": a.T, "every": a.every,
           "decisions_per_s": rec.get("decisions_per_s"), "cpu_s": rec.get("cpu_s"),
           "lives": len(rec.get("lives", [])), "rows": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    first, last = rows[0], rows[-1]
    print(f"t {first['t']}->{last['t']}: actor {first['actor']['kernels']}->{last['actor']['kernels']}"
          f"  critic {first['critic']['kernels']}->{last['critic']['kernels']}"
          f"  dec/s {rec.get('decisions_per_s')}")


if __name__ == "__main__":
    main()
