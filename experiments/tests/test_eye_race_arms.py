"""J38 owed item 3 (first part): the eye race's arms dict (prereg/eye_race.md).

Known answers, each with a control that must fail:
- every older arm dict is untouched (J24's pins re-asserted) and make_world()
  without the two new keys builds today's world (no relocation, no table);
- each race arm is B20-bins16's learner with resets 50k..450k and the
  relocated world, plus ONLY the change its row names (F-blind = B20's blind
  twin with the same two changes);
- worlds: H-bins16 122 wide; C-hind / T-* 122 + 17; F-blind 122 with all 80
  bins zero; every arm relocates;
- identity: on one fixed action sequence C-hind's first 122 numbers, rewards,
  ends and meals equal H-bins16's (the table only APPENDS), and H relocates
  after every meal; control: H-bins16 built without relocation drifts from
  the race world after the first meal (else relocation never ran).
Seed: SMOKE 3299, outside the race's 3201-3220 (no race seed is stepped
before the row is frozen).
"""
import numpy as np

from experiments import pilot_b2 as P
from experiments.tests import test_j24_arms as J24

SMOKE = 3299


def _world(arm, seed=SMOKE, **over):
    R = P.PILOT_RULE
    if over:
        c = dict(P.PILOT_ER_ARMS[arm], **over)
        P.PILOT_ER_ARMS["_tmp"] = c
        try:
            return P.pilot_world("_tmp", R["food_floor_only"], R["eye_frame"],
                                 R["motor_frame"], R["native_substep"])(seed)
        finally:
            del P.PILOT_ER_ARMS["_tmp"]
    return P.pilot_world(arm, R["food_floor_only"], R["eye_frame"], R["motor_frame"],
                         R["native_substep"])(seed)


def test_old_arms_untouched():
    J24.test_old_arms_untouched()
    J24.test_arms_are_K_row128_with_only_the_eye_changed()
    older = set()
    for d in (P.PILOT_ARMS, P.E2C_ARMS, P.E2C_AUTO_ARMS, P.J17_ARMS, P.J17_HUNT_ARMS,
              P.J24_ARMS, P.J24K1_ARMS, P.PILOT_B20_ARMS, P.PILOT_MF_ARMS):
        older |= set(d)
        for c in d.values():
            assert "relocate_after_meal" not in c and "hindsight" not in c
    assert not older & set(P.PILOT_ER_ARMS)
    w = P.make_world(SMOKE, food_floor_only=True, eye="bins16", paint="kind")
    assert w.relocate_after_meal is False and w.hindsight is None


def test_arms_are_b20_plus_only_the_named_change():
    assert list(P.PILOT_ER_ARMS) == ["H-bins16", "C-hind", "T-randlit", "T-noext", "F-blind"]
    resets = list(range(50_000, 500_000, 50_000))
    want = {"H-bins16": None, "C-hind": "live", "T-randlit": "randlit", "T-noext": "noext"}
    for arm, hs in want.items():
        c = dict(P.PILOT_ER_ARMS[arm])
        assert c.pop("relocate_after_meal") is True
        assert c.pop("hindsight", None) == hs
        assert c.pop("param_resets") == resets
        ref = dict(P.PILOT_B20_ARMS["B20-bins16"])
        ref.pop("param_resets")
        assert c == ref, arm
    c = dict(P.PILOT_ER_ARMS["F-blind"])
    assert c.pop("relocate_after_meal") is True and c.pop("param_resets") == resets
    ref = dict(P.PILOT_B20_ARMS["B20-bins16-blind"])
    ref.pop("param_resets")
    assert c == ref and c["blind"] is True and "hindsight" not in c
    assert P.ER_T == 500_000 and P.ER_SEEDS == tuple(range(3201, 3221))
    assert P.ER_TWIN_SEEDS == P.ER_SEEDS[:5] and SMOKE not in P.ER_SEEDS


def test_worlds():
    for arm, width in (("H-bins16", 122), ("C-hind", 139), ("T-randlit", 139),
                       ("T-noext", 139), ("F-blind", 122)):
        w = _world(arm)
        o, _ = w.reset(seed=SMOKE)
        assert o.shape == (width,), (arm, o.shape)
        assert w.relocate_after_meal is True, arm
        assert w.hindsight == {"C-hind": "live", "T-randlit": "randlit",
                               "T-noext": "noext"}.get(arm), arm
        if arm == "F-blind":
            assert not o[:80].any()
        else:
            assert o[:80].any(), arm      # the smoke world's first look sees something


def _put_on_food(env):
    """Force a meal the relocate test's way: the body set down on a food."""
    w = env.w
    x, y = (float(v) for v in env._food_xy()[0])
    w._place(x, y)
    w.mujoco.mj_forward(w.model, w.data)


def test_hindsight_only_appends_and_relocation_runs(steps=2500):
    H, C = _world("H-bins16"), _world("C-hind")
    N = _world("H-bins16", relocate_after_meal=None)    # control: no relocation
    for env in (H, C, N):
        env.reset(seed=SMOKE)
    rng = np.random.RandomState(0)
    drift = 0
    for t in range(steps):
        if t % 150 == 75:
            for env in (H, C, N):
                _put_on_food(env)
        a = rng.uniform(-1, 1, H.action_space.shape).astype(np.float32)
        rh, rc, rn = H.step(a), C.step(a), N.step(a)
        assert np.array_equal(rh[0], rc[0][:122]), t
        assert rh[1:4] == rc[1:4], t
        assert rh[4]["meals"] == rc[4]["meals"], t
        assert rh[4]["relocations"] == rc[4]["relocations"] <= rh[4]["meals"], t
        if not np.array_equal(rh[0], rn[0]):
            drift += 1
        if rh[2] or rh[3]:
            H.reset(); C.reset()
        if rn[2] or rn[3]:
            N.reset()
    reloc = rh[4]["relocations"]
    assert reloc >= 3, reloc              # the identity saw several relocations
    assert drift > 0                      # control: relocation changed the world
    return rh[4]["meals"], reloc, drift


if __name__ == "__main__":
    test_old_arms_untouched()
    test_arms_are_b20_plus_only_the_named_change()
    test_worlds()
    print("identity meals/relocations/drift:", test_hindsight_only_appends_and_relocation_runs())
    print("PASS")
