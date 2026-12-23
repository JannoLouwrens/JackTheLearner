"""`docs/research/prereg/a_pilot_hz.md` (DRAFT): brain A blind on H. Only the eye moves, and the read can say every line.

    PYTHONPATH=. nice -n 19 /data/venvs/jack-std/bin/python experiments/tests/test_a_pilot_hz.py     (no pytest needed)
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from experiments.brain_a import a_pilot_read as R
from experiments.brain_a import in_world as W


REAL = R.PILOT_CFG["hz"]


def refuses(f, *a):
    try:
        f(*a)
    except ValueError:
        return True
    return False


def test_only_the_eye_is_gone():
    h, z = W.make(4105, world="e2h"), W.make(4105, world="e2hz", life_log=tempfile.mkdtemp())
    assert h.observation_space.shape == z.observation_space.shape == (298,)
    (a, _), (b, _) = h.reset(seed=4105), z.reset(seed=4105)
    rng, saw, ends = np.random.RandomState(0), 0, 0
    for _ in range(1500):
        assert not b[:256].any() and np.array_equal(a[256:], b[256:])
        saw += bool(a[:256].any())
        u = rng.uniform(-1, 1, h.action_space.shape).astype(np.float32)
        a, ra, ta, _, _ = h.step(u)
        b, rb, tb, _, _ = z.step(u)
        assert (ra, ta) == (rb, tb)
        if ta:
            ends += 1
            (a, _), (b, _) = h.reset(), z.reset()
    eye = next(w for w in (z, z.env) if type(w).__name__ == "_BlindH")
    assert np.array_equal(eye.observation(np.ones(298)), np.r_[np.zeros(256), np.ones(42)])      # 256, not one more or less
    assert saw > 1000                    # the seeing one does see: the zero test is not empty


def test_the_job_is_h2s_with_name_world_and_cut_moved():
    h2, hz = W.pilot_kernel_body(4105, False, "h2"), W.pilot_kernel_body(4105, False, "hz")
    assert hz == h2.replace("a_pilot_h2_s4105", "a_pilot_hz_s4105").replace('"e2h"', '"e2hz"').replace(
        "False, 'e2h'\n", "False, 'e2hz'\n").replace("deadline_s=PILOT_DEADLINE_S,", "deadline_s=14400,")
    assert hz != h2 and "'e2hz'" in hz
    for bad in (4103, 4106):
        assert refuses(W.pilot_name, bad, False, "hz")
    assert refuses(W.pilot_name, 4105, True, "hz")


def planted():
    tmp_path = Path(tempfile.mkdtemp())

    def life(rate, decisions=75_000):
        return [{"start": 0, "decisions": decisions, "cause": "unfinished", "train": True, "meals": rate * 4 * decisions / 1000}]
    C = dict(REAL, sighted_dir=tmp_path)
    R.PILOT_CFG["hz"] = C
    for f, v in C["sighted"].items():
        (tmp_path / f).write_text(json.dumps({"lives": life(v)}))

    def go(rate, decisions=75_000, world="e2hz"):
        rec = {"seed": 4105, "lr0": False, "world": world, "preset": "a2off", "total": W.PILOT_N,
               "lives": life(rate, decisions)}
        (tmp_path / "a_pilot_hz_s4105.json").write_text(json.dumps(rec))
        return R.read(tmp_path, "hz")["branches"][0]
    return go, tmp_path


def test_every_line():
    go, _ = planted()
    assert go(0.39).startswith("SUNK") and go(0.30).startswith("NOT SETTLED") and go(0.19).startswith("SURVIVES")
    assert go(0.0).startswith("SURVIVES")


def test_short_foreign_or_missing_is_not_read():
    go, d = planted()
    assert go(0.1, decisions=60_000).startswith("not answered")          # 90,000 late decisions of 150,000
    assert not go(0.1, decisions=65_000).startswith("not answered")      # 110,000: a cut life still reads
    assert go(0.1, world="e2h").startswith("not answered")               # a seeing life is never read as blind
    (d / "a_pilot_h_s4103.json").write_text(json.dumps({"lives": []}))
    assert go(0.1).startswith("REFUSED")


def test_live_sighted_records_say_the_text():
    C = REAL
    for f, want in C["sighted"].items():
        p = C["sighted_dir"] / f
        if not p.exists():
            return print("skipped: box only")
        assert round(R.late_rate(json.loads(p.read_text())["lives"]), 3) == want


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k, flush=True)
