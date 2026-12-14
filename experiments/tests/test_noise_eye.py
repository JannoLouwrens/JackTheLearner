"""J53 step 3 arm N (prereg e2b_why_blind): blind_eye.NoiseEye. Run:
    PYTHONPATH=. /data/venvs/jack-std/bin/python -m experiments.tests.test_noise_eye
Checks: (1) N's world is NB's: same seed + same actions -> every number after the vision block
byte-equal for 300 decisions; (2) N's vision block is 1152 wide, ~N(0,1), never NB's numbers and
never repeated between decisions; (3) N carries no food bearing: the e2_diagnosis ridge probe on
N's vision reads <= chance + 0.02 (16 bins, held-out last 25 %), while the SAME probe on NB's vision
over the same decisions reads above it (the planted control: the probe can find bearing when it is
there); (4) Z (blind) zeroes the same block; (5) the dicts it adds leave E2NB-B unchanged."""
import numpy as np

from experiments.pilot_b2 import PILOT_RULE, pilot_world, arm_cfg


def _w(arm, seed):
    return pilot_world(arm, PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                       PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)


def main(n=3000, seed=7311):
    from experiments.blind_eye import NoiseEye, BlindEye
    from experiments.e2_diagnosis import _bearing_bin, _ridge
    assert arm_cfg("E2B-NB") == arm_cfg("E2NB-B")
    nb, nz, z = _w("E2B-NB", seed), _w("E2B-N", seed), _w("E2B-Z", seed)
    assert isinstance(nz, NoiseEye) and isinstance(z, BlindEye) and not isinstance(z, NoiseEye)
    rng = np.random.default_rng(seed)
    o1, _ = nb.reset(seed=seed); o2, _ = nz.reset(seed=seed); o3, _ = z.reset(seed=seed)
    V1, V2, Y, prev = [], [], [], None
    for i in range(n):
        vw = nz.n_vision
        assert vw == 128 * 9 and o1.shape == o2.shape == o3.shape
        if i < 300:
            assert np.array_equal(o1[vw:], o2[vw:]) and np.array_equal(o1[vw:], o3[vw:]), i
            assert not o3[:vw].any()
        assert not np.array_equal(o1[:vw], o2[:vw])
        if prev is not None:
            assert not np.array_equal(prev, o2[:vw])
        prev = o2[:vw].copy()
        V1.append(o1[:vw].copy()); V2.append(o2[:vw].copy()); Y.append(_bearing_bin(nb.unwrapped))
        a = rng.uniform(-1, 1, nb.action_space.shape).astype(np.float32)
        o1, _, t1, r1, _ = nb.step(a); o2, _, t2, r2, _ = nz.step(a); o3, *_ = z.step(a)
        assert (t1, r1) == (t2, r2)
        if t1 or r1:
            o1, _ = nb.reset(); o2, _ = nz.reset(); o3, _ = z.reset()
    V1, V2, Y = np.array(V1), np.array(V2), np.array(Y)
    assert abs(V2.mean()) < 0.01 and abs(V2.std() - 1) < 0.01, (V2.mean(), V2.std())
    k = int(0.75 * n)
    chance = np.bincount(Y[k:], minlength=16).max() / (n - k)
    acc = {}
    for name, V in (("NB", V1), ("N", V2)):
        p = _ridge(V[:k], Y[:k], V[k:])
        acc[name] = float((np.asarray(p) == Y[k:]).mean())
    print(f"held-out bearing: chance {chance:.3f}  NB {acc['NB']:.3f}  N {acc['N']:.3f}")
    assert acc["N"] <= chance + 0.02, acc
    assert acc["NB"] > chance + 0.02, ("planted control: probe must read NB's bearing", acc)
    print("ALL PASS")


if __name__ == "__main__":
    main()
