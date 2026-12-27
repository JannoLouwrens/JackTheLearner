"""prereg/keep_swap.md, the cell: fresh nets on a store made from a real (tiny) life. Smoke sizes: it says nothing about eating.

A 384-decision life of round 4's seat (seed 951) is cut and carried; two stores are swapped in and lived on for 128 decisions.
Shown: same cell twice = same nets and lives; another store, or another net number, = other nets; training starts at once on the old rows;
temperature and input scales are the life's; the nets are not. Refused: a carry of another seed.

    nice -n 19 /data/venvs/jack-std/bin/python tests/test_keep_swap_cell.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_j24_chain as tj                       # noqa: E402
from experiments.forge import keep_swap as K      # noqa: E402

SIZES = dict(lived=300, keep=200, run=10, fifo=100)


def main():
    from experiments import j24_chain as jc
    from experiments.pilot_b2 import PILOT_R4_ARMS
    tj._short()
    PILOT_R4_ARMS["R4-BK1"]["param_resets"] = [160, 300]
    with tj._scratch("swap_") as d:
        rec = jc.run_cell_carried("R4-BK1", tj.SEED, tj.T, carry_dir=d / "carry", chunk=tj.CHUNK, max_chunks=2)
        assert rec["cut"] and rec["decisions"] == 384
        seen, first = [], []

        def cell(arm, net, seed=tj.SEED):
            real = K.store

            def spy(a, src, s, **kw):
                seen.append(src.observations[:300].copy())
                return real(a, src, s, **kw)
            K.store = spy
            try:
                r = K.run_cell(arm, seed, net, d / "carry", life_arm="R4-BK1", cycle=128, **SIZES)
            finally:
                K.store = real
            m = r.pop("_model")
            if arm in ("ALL", "EVEN", "RUNS"):
                first.append(m.replay_buffer.observations[0, 0].copy())      # his first look and body in this cycle
            return r, tj._flat(m), m
        a, wa, ma = cell("EVEN", 0)
        b, wb, _ = cell("EVEN", 0)
        strip = lambda r: json.dumps([{k: v for k, v in L.items() if not k.endswith("_s")} for L in r["lives"]], sort_keys=True)
        assert wa == wb and strip(a) == strip(b), "the same cell twice is not the same cell"
        assert a["decisions"] == 128 and a["updates"] == 128, (a["decisions"], a["updates"])
        assert ma.replay_buffer.size() == 128 and (ma.replay_buffer.old.observations[:, 0] == seen[0][K.kept_rows("EVEN", tj.SEED, 300, 200, 10), 0]).all()
        # the loader is not the chain's own any more (12-26): same rows, scales and temperature as that one gives, and the saved body is not needed
        from sbx import SAC
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from experiments.forge import r1_run as rr
        from experiments.pilot_b2 import PILOT_RULE, pilot_world
        world = pilot_world("R4-BK1", *(PILOT_RULE[k] for k in ("food_floor_only", "eye_frame", "motor_frame", "native_substep")))
        ve = lambda: VecNormalize(DummyVecEnv([lambda: rr.carried_lives_cls()(world(tj.SEED))]), norm_obs=True, norm_reward=False, clip_obs=10.0)
        want = {"j24_arm": "R4-BK1", "seed": tj.SEED}
        o1, _, m1 = rr._carry_load(d / "carry", ve(), SAC, want)
        o2, rms, m2 = K.past(d / "carry", ve(), SAC, want)
        assert m1 == m2 and (o1.env.obs_rms.mean == rms.mean).all() and (o1.env.obs_rms.var == rms.var).all() and o1.env.obs_rms.count == rms.count
        assert float(o1.ent_coef_state.params["log_ent_coef"]) == float(o2.ent_coef_state.params["log_ent_coef"])
        assert o1.replay_buffer.pos == o2.replay_buffer.pos and all((getattr(o1.replay_buffer, x) == getattr(o2.replay_buffer, x)).all() for x in K.COLUMNS)
        body = (d / "carry" / "life.pkl").read_bytes()
        (d / "carry" / "life.pkl").write_bytes(b"a body this code cannot read")
        assert cell("EVEN", 0)[1] == wa, "the saved body changed the cell"
        (d / "carry" / "life.pkl").write_bytes(body)
        from experiments.forge import keep_swap_job as J
        got = J.keep(ma, d / "kept" / "EVEN_1_0")
        assert got["kept"] == "EVEN_1_0" and got["kept_mb"] > 1, got
        assert tj._flat(SAC.load(str(d / "kept" / "EVEN_1_0" / "model.zip"))) == wa and (np.load(d / "kept" / "EVEN_1_0" / "scales.npz")["mean"] == ma.env.obs_rms.mean).all()
        assert J.keep(None, d / "kept" / "x")["kept"] is None, "a brain that cannot be saved must not break the cell"
        n = ma.env.obs_rms.count
        assert 384 + 128 <= n < 384 + 140, f"input scales are not the life's, carried on: {n}"
        c, wc, _ = cell("RUNS", 0)
        e, we, _ = cell("EVEN", 1)
        h, wh, mh = cell("K1R", 0)
        assert wc != wa and we != wa and wh != wa
        births = [r["world"] for r in (a, c, e, h)]
        assert all(x == births[0] for x in births) and len({x.tobytes() for x in first}) == 1, "another net number or store is another world"
        assert mh.replay_buffer.n_seen == 300 + 128 and a["alpha_at_start"] == h["alpha_at_start"] and 0.5 < a["alpha_at_start"] < 1.0, a["alpha_at_start"]
        assert sum(L["decisions"] for L in a["lives"]) == 128 and np.isfinite(a["rate"])
        try:
            cell("EVEN", 0, seed=952)
        except Exception as x:                    # noqa: BLE001
            assert "another run's" in str(x), x
        else:
            raise AssertionError("another seed's life was accepted")
        print({k: v for k, v in a.items() if k != "lives"})
    print("ALL PASS")


if __name__ == "__main__":
    main()
