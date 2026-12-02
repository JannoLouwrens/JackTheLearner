"""J14 (2): the A2-v1S-enc scorer reads the prereg's window [P - 30K, P) (ruling 78), not the frozen
rows' (0.9 P, P]. Planted cases each way: a row in band, a VOID seed, a control inside the band,
a run whose command is not the frozen arm's. The frozen rows' judge is unchanged by default."""
import json

from experiments.brain_a import rows as R

STEPS = range(4000, 200_001, 4000)          # cartpole: fixed-length episodes, all 4 envs together


def _eps(fn):
    return [[s, fn(s), i] for s in STEPS for i in range(4)]


def _in_window_only(s):
    if 70_000 <= s < 100_000:
        return 478.0
    if 170_000 <= s < 200_000:
        return 778.0
    return 0.0


def _run(seed, control, fn, cmd=None):
    cmd = cmd or (["/usr/bin/python3", "-m", "sheeprl"] + R.enc_expect_cmd(seed, control)
                  + ["fabric.accelerator=cuda", "log_root=/x"])
    return {"name": f"A2v1Senc_s{seed}" + ("_control" if control else ""), "seed": seed,
            "control": control, "cmd": cmd, "cut": False, "rc": 0, "unit": {"ok": True},
            "episodes": _eps(fn)}


def _write(tmp_path, runs_by_file):
    paths = []
    for name, runs in runs_by_file.items():
        p = tmp_path / f"v1s_enc_{name}.json"
        p.write_text(json.dumps({"row": "A2", "runs": runs}))
        paths.append(str(p))
    return sorted(paths)


def test_window_edges():
    eps = [(70_000, 1.0), (96_000, 3.0), (100_000, 100.0)]
    assert R.score_enc(eps, 100_000) == 2.0               # P-30K in, P out
    assert R.score_enc_twin(eps, 100_000) == 51.5         # (P-30K, P]: drops 70K, takes P
    assert R.score_at(eps, 100_000) == 51.5               # (0.9P, P]
    assert R.score_enc([(100_000, 5.0)], 100_000) is None  # nothing in window = VOID, never zero


def test_in_band_row_reads_in_band_only_on_its_own_window(tmp_path):
    paths = _write(tmp_path, {"s10_c": [_run(10, True, lambda s: 20.0), _run(10, False, _in_window_only)],
                              "s11": [_run(11, False, _in_window_only)],
                              "s12": [_run(12, False, _in_window_only)]})
    out = R.enc_score(paths)
    assert out["verdict"] == "PASS", out
    assert all(p["reading"] == "in band" for p in out["points"].values())
    # control: the frozen window on the same data must MISS (the 100K/200K episode scores 0)
    beside = out["beside_not_read"]["(0.9P, P] frozen rows.py"]
    assert all(p["reading"] == "MISS" for p in beside.values())


def test_void_seed_and_control_in_band_and_wrong_command(tmp_path):
    def late_only(s):          # no episode ends in [70K, 100K) with a score... remove them entirely
        return 478.0
    # a seed with no episode in the window -> VOID
    r = _run(12, False, late_only)
    r["episodes"] = [e for e in r["episodes"] if not (70_000 <= e[0] < 100_000)]
    base = {"s10_c": [_run(10, True, lambda s: 20.0), _run(10, False, _in_window_only)],
            "s11": [_run(11, False, _in_window_only)]}
    assert R.enc_score(_write(tmp_path, {**base, "s12": [r]}))["verdict"] == "VOID"
    # a never-trains control inside the band -> VOID
    bad_ctrl = {"s10_c": [_run(10, True, _in_window_only), _run(10, False, _in_window_only)],
                "s11": [_run(11, False, _in_window_only)], "s12": [_run(12, False, _in_window_only)]}
    assert R.enc_score(_write(tmp_path, bad_ctrl))["verdict"] == "VOID"
    # a seed run with a different command (the forbidden global dense_units) -> that seed is VOID,
    # so the row is missing a seed and is NOT JUDGED
    cmd = (["/usr/bin/python3", "-m", "sheeprl"] + R.enc_expect_cmd(12, False)
           + ["algo.dense_units=1024", "fabric.accelerator=cuda", "log_root=/x"])
    out = R.enc_score(_write(tmp_path, {**base, "s12": [_run(12, False, _in_window_only, cmd=cmd)]}))
    assert out["verdict"] == "NOT JUDGED" and any("command differs" in n for n in out["notes"])


def test_frozen_judge_default_is_the_old_window():
    eps = [(s, _in_window_only(s)) for s in STEPS]
    a = R.judge("A2", {0: eps, 1: eps, 2: eps}, [(s, 20.0) for s in STEPS])
    assert a["points"][100_000]["scores"][0] == R.score_at(eps, 100_000)
    assert a["verdict"] == "MISS"
