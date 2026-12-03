"""J37 OPEN 2: A2-off's size-1M check — measured layers vs Ext. Data Table 4 / official `size1m`,
printed and enforced before any GPU step and before any score. Each pass carries a must-fail case.
(The real build needs sheeprl 0.8.5; run `a2_off layers 30` in /data/venvs/jack-a-probe for it.)"""
import json
import os
import pathlib
import re
import tempfile

from experiments.brain_a import a2_off as A

OFFICIAL = "/data/src/dreamerv3_e01491f/dreamerv3/configs.yaml"


def _good():
    m = {k: (list(v) if isinstance(v, list) else v) for k, v in A.EXPECT_1M.items()}
    m["params"] = {"world_model": 521669, "actor": 49666, "critic": 66111}
    return m


def test_expectation_is_the_official_size1m():
    """EXPECT_1M re-derived from the authors' configs.yaml (agent defaults + size1m), not typed in."""
    if not os.path.exists(OFFICIAL):
        print("SKIP (official configs.yaml absent)")
        return
    t = open(OFFICIAL).read()
    rssm = re.search(r"rssm: \{deter: (\d+), hidden: (\d+), stoch: (\d+), classes: (\d+).*?imglayers: (\d+), "
                     r"obslayers: (\d+), dynlayers: (\d+), absolute: \w+, blocks: (\d+)", t).groups()
    s1m = re.search(r"size1m: &size1m\n\s+\.\*\\\.rssm: \{deter: (\d+), hidden: (\d+), classes: (\d+)\}\n"
                    r"\s+\.\*\\\.depth: \d+\n\s+\.\*\\\.units: (\d+)", t).groups()
    deter, hidden, classes, units = map(int, s1m)
    stoch, img, obs, dyn, blocks = int(rssm[2]), int(rssm[4]), int(rssm[5]), int(rssm[6]), int(rssm[7])
    layers = {k: int(re.search(k + r": \{(?:typ: simple\n\s+simple: \{)?.*?layers: (\d+)", t, re.S).group(1))
              for k in ("rewhead", "conhead", "policy", "value")}
    enc = int(re.search(r"enc:\n.*?layers: (\d+)", t, re.S).group(1))
    dec = int(re.search(r"dec:\n.*?layers: (\d+)", t, re.S).group(1))
    bins = int(re.search(r"rewhead: \{.*?bins: (\d+)", t).group(1))
    E = A.EXPECT_1M
    assert (E["deter"], E["rssm_hidden"], E["stoch_x_classes"], E["blocks"]) == (deter, [hidden], stoch * classes, blocks)
    assert (E["imglayers"], E["obslayers"], E["dynlayers"]) == (img, obs, dyn)
    assert (E["enc_layers"], E["dec_layers"]) == (enc, dec)
    assert (E["rew_layers"], E["con_layers"], E["actor_layers"], E["critic_layers"]) == (
        layers["rewhead"], layers["conhead"], layers["policy"], layers["value"])
    assert E["rew_bins"] == E["critic_bins"] == bins
    for k in ("enc_units", "dec_units", "rew_units", "con_units", "actor_units", "critic_units"):
        assert E[k] == [units], k
    assert (deter, hidden, classes) == (512, 64, 4)       # Ext. Data Table 4's three numbers


def test_verdict_passes_the_preset_and_catches_each_mutant():
    assert A.size_verdict(_good())["ok"]
    for k, bad in (("deter", 1024), ("stoch_x_classes", 32 * 16), ("enc_units", [64, 128]),
                   ("actor_layers", 2), ("rssm_hidden", [256]), ("rew_bins", 41)):
        m = _good()
        m[k] = bad
        v = A.size_verdict(m)
        assert not v["ok"] and list(v["mismatch"]) == [k], (k, v)
    m = _good()
    m["params"] = {"world_model": 9_000_000}            # params decide nothing
    assert A.size_verdict(m)["ok"]


def test_report_marks_the_differing_line():
    m = _good()
    m["deter"] = 2048
    v = A.size_verdict(m)
    v["measured"] = m
    lines = A.size_report_lines(v)
    assert lines[0].startswith("SIZE1M MISMATCH")
    assert [l for l in lines if "DIFFERS" in l] == [l for l in lines if l.strip().startswith("deter")]


def test_kernel_measures_before_it_runs_and_skips_on_mismatch():
    b = A.kernel_body(31)
    i_size, i_run = b.index('_res["size1m"] = build_and_measure('), b.index("_r = run_one(")
    assert i_size < i_run
    assert 'if _res["size1m"].get("ok") else []' in b
    compile(b, "kernel", "exec")


def test_score_refuses_a_file_without_an_ok_size_print():
    out = pathlib.Path(tempfile.mkdtemp())
    run = {"name": "A2off_s30", "seed": 30, "twin": False, "episodes": [(200000, 800.0, 0)]}
    (out / "a2off_s30.json").write_text(json.dumps({"row": "A2-off", "runs": [run]}))
    old = A.OUT
    A.OUT = str(out)
    try:
        assert A.main(["x", "score"]) == 5                              # no size1m at all
        (out / "a2off_s30.json").write_text(json.dumps({"size1m": {"ok": False}, "runs": [run]}))
        assert A.main(["x", "score"]) == 5                              # a mismatch
        (out / "a2off_s30.json").write_text(json.dumps({"size1m": {"ok": True}, "runs": [run]}))
        assert A.main(["x", "score"]) == 0                              # sized: read (NOT JUDGED here)
    finally:
        A.OUT = old


if __name__ == "__main__":
    for _n, _f in list(globals().items()):
        if _n.startswith("test_"):
            _f()
            print("PASS", _n)
