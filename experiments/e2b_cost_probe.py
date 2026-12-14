"""J53 pre-freeze cost probe (NOT the timing cell, decides no verdict): wall of
1,024 post-warmup decisions (1 SAC update a decision) of one E2B arm, pinned to
ONE core (JACK_PIN_CPU), so S's conv critic is priced against NB on equal terms
before the Kaggle timing cell. Seed 974 (no prereg seed).
    JACK_PIN_CPU=3 python -m experiments.e2b_cost_probe E2B-NB OUT.json"""
import json, os, sys, time


def main(arm: str, out: str, seed: int = 974, n: int = 1024) -> dict:
    from experiments import pilot_b as pb
    from experiments import j24_chain as jc
    from experiments.pilot_b2 import PILOT_RULE, arm_cfg, pilot_world
    pb._single_thread()
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    c = arm_cfg(arm)
    kw = jc._learner_kw(c)
    lr = kw.pop("lr", 3e-4); kw.pop("trace", None)
    ent = kw.pop("ent_coef", 0.1); critic = kw.pop("critic", None)
    world = pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                        PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])
    venv = VecNormalize(DummyVecEnv([lambda: world(seed)]), norm_obs=True,
                        norm_reward=False, clip_obs=10.0)
    venv.seed(seed)
    T = pb.WARMUP + 2 * n
    model = pb.make_b(venv, seed, T, lr, use_sde=True, gamma=c["gamma"], ent_coef=ent,
                      **({} if critic is None else {"critic": critic}))
    t0 = time.time(); model.learn(pb.WARMUP + 64)          # warmup + compile
    t1 = time.time(); model.learn(n, reset_num_timesteps=False)
    t2 = time.time(); model.learn(n, reset_num_timesteps=False)
    t3 = time.time()
    rec = {"arm": arm, "seed": seed, "pin": os.environ.get("JACK_PIN_CPU"),
           "obs_dim": int(venv.observation_space.shape[0]), "warm_compile_s": t1 - t0,
           "dec_s_a": n / (t2 - t1), "dec_s_b": n / (t3 - t2), "cpu_s": time.process_time()}
    json.dump(rec, open(out, "w"), indent=1); print(rec)
    return rec


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
