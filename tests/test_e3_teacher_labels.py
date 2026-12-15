"""E3 (prereg/e3_teacher_labels.md, DRAFT, ruling 227): the labels reach the critic, never the
actor, and they are the labels a kind-painted eye would have shown at that decision.

  labels    E3-A's last 80 numbers == the `bins16` vision of a SEPARATE kind-painted world
            (same seed, same frames, same actions), every decision — the real bins16 code path.
            planted: the same comparison against a world one decision AHEAD must differ
            (else the comparison cannot fire).
  actor     H's first part of E3-A's observation == E2CM-H's observation, byte-for-byte.
  ring      E3-X emits each label 0 decisions late NEVER (derangement), and its values are
            labels some earlier decision really had.
  blind     LabelBlindActor's action distribution is unchanged when the 80 label numbers are
            replaced by noise; planted: sbx's plain actor on the same obs DOES change.

Short smoke (seed 951, 300 random decisions); says nothing about eating.
    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_e3_teacher_labels.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.pilot_b2 import PILOT_RULE, arm_cfg, make_world, pilot_world  # noqa: E402
from experiments.teacher_labels import LABEL_DIMS, TeacherLabels  # noqa: E402

SEED, N = 951, 300
FR = dict(food_floor_only=PILOT_RULE["food_floor_only"], eye_frame=PILOT_RULE["eye_frame"],
          motor_frame=PILOT_RULE["motor_frame"], native_substep=PILOT_RULE["native_substep"])


def world_of(arm):
    return pilot_world(arm, FR["food_floor_only"], FR["eye_frame"], FR["motor_frame"],
                       FR["native_substep"])(SEED)


def kind_world():
    c = arm_cfg("E2CM-H")
    return make_world(SEED, move_cost_dial=c["move_cost_dial"], reward=c["reward"],
                      eye="bins16", paint="kind", terminal_obs=c.get("terminal_obs"), **FR)


def roll(env, acts):
    o, _ = env.reset(seed=SEED)
    out = [o]
    for i, a in enumerate(acts):
        o, r, te, tr, _ = env.step(a)
        out.append(o)
        if te or tr or i == len(acts) // 2:     # a forced new life mid-roll: the kind
            o, _ = env.reset()                   # table must follow a rebuilt world
            out.append(o)
    return np.array(out)


def main():
    fails = []
    a_env, h_env, k_env = world_of("E3-A"), world_of("E2CM-H"), kind_world()
    rng = np.random.default_rng(5)
    acts = [a_env.action_space.sample() * 0 + rng.uniform(-1, 1, a_env.action_space.shape)
            .astype(np.float32) for _ in range(N)]
    A, H, K = roll(a_env, acts), roll(h_env, acts), roll(k_env, acts)
    lab, kv = A[:, -LABEL_DIMS:], K[:, :LABEL_DIMS]
    ok = A.shape[0] == K.shape[0] and np.array_equal(lab, kv)
    print(f"labels == kind world's bins16: {ok}  (nonzero label decisions {int((lab > 0).any(1).sum())}/{len(lab)}, "
          f"food-bin hits {int((lab[:, :16] > 0).any(1).sum())})")
    fails += [] if ok else ["labels"]
    shifted = np.array_equal(lab[:-1], kv[1:])
    print(f"planted (one decision ahead) differs: {not shifted}")
    fails += [] if not shifted else ["planted-shift"]
    if (lab > 0).any(1).sum() == 0:
        fails.append("labels all zero (nothing seen)")
    ok = np.array_equal(A[:, :-LABEL_DIMS], H)
    print(f"actor part == E2CM-H obs: {ok}")
    fails += [] if ok else ["actor-part"]

    x_env = world_of("E3-X")
    X = roll(x_env, acts)
    xl = X[:, -LABEL_DIMS:]
    same_now = sum(np.array_equal(xl[i], lab[i]) and lab[i].any() for i in range(len(lab)))
    known = {r.tobytes() for r in lab} | {np.zeros(LABEL_DIMS, np.float32).tobytes()}
    alien = sum(r.tobytes() not in known for r in xl)
    print(f"E3-X: rows equal to now's (nonzero) {same_now}, rows no decision had {alien}")
    fails += [] if alien == 0 else ["ring-alien"]
    t = x_env.perm
    fails += [] if not (t == np.arange(len(t))).any() else ["ring-fixed-point"]

    # The teacher leaves: a TeacherLabels whose labels go to zeros from decision LEAVE on.
    # Before LEAVE they must equal the kind world's; from LEAVE on all zeros (also across the
    # forced new life at N/2 — the count is over decisions, not lives); actor part untouched.
    from experiments.mouth_eye import MouthEye
    from experiments.pilot_b2 import PILOT_E3_ARMS, E3_LEAVES_AT
    LEAVE = 200                                   # > N/2: the cut falls in the second life
    t_env = world_of("E3-A")
    t_env.leaves_at = LEAVE
    T_ = roll(t_env, acts)
    tl = T_[:, -LABEL_DIMS:]
    # roll's row index: row 0 = reset, row i+1 = step i, plus one extra reset row after
    # step N//2 -> the label of step k (0-based) sits at row k+1 (k <= N//2) or k+2.
    row_of = (lambda k: k + 1 if k <= N // 2 else k + 2)
    cut = row_of(LEAVE - 1)                       # step LEAVE-1 is the first zeroed (t == LEAVE)
    before_ok = np.array_equal(tl[:cut], kv[:cut])
    after_zero = not tl[cut:].any()
    after_had = bool(kv[cut:].any())              # the kind world still saw things: zeros are real
    actor_ok = np.array_equal(T_[:, :-LABEL_DIMS], H)
    print(f"teacher leaves at {LEAVE}: before == kind {before_ok}, after all zero {after_zero} "
          f"(kind world nonzero after: {after_had}), actor part == E2CM-H {actor_ok}")
    fails += [] if (before_ok and after_zero and after_had and actor_ok) else ["teacher-leaves"]
    planted = np.array_equal(tl[:cut + 1], kv[:cut + 1])   # mutant: a cut one step late
    print(f"planted (cut one decision late) caught: {not planted}")
    fails += [] if not planted else ["teacher-leaves-planted"]
    ok = (PILOT_E3_ARMS["E3-A"].get("teacher_leaves_at") == E3_LEAVES_AT == 300_000
          and "teacher_leaves_at" not in PILOT_E3_ARMS["E3-X"])
    print(f"E3-A leaves at 300k, E3-X never: {ok}")
    fails += [] if ok else ["teacher-leaves-cfg"]

    import jax
    import jax.numpy as jnp
    from sbx.common.policies import SquashedGaussianActor
    from experiments.teacher_labels import policy_kwargs
    Blind = policy_kwargs()["actor_class"]
    obs = jnp.asarray(A[:8])
    noisy = obs.at[:, -LABEL_DIMS:].set(jnp.asarray(rng.normal(size=(8, LABEL_DIMS)), jnp.float32))
    for cls, must_change in ((Blind, False), (SquashedGaussianActor, True)):
        m = cls(net_arch=[256, 256], action_dim=int(np.prod(a_env.action_space.shape)))
        p = m.init(jax.random.PRNGKey(0), obs)
        d0, d1 = m.apply(p, obs).distribution.mean(), m.apply(p, noisy).distribution.mean()
        changed = not bool(jnp.allclose(d0, d1))
        print(f"{cls.__name__}: action mean changes with label noise: {changed} (must be {must_change})")
        if changed != must_change:
            fails.append(f"blind-{cls.__name__}")
    print("ALL PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
