"""Row W-1 kernel (built unlaunched, Director 12-03 01:55): body compiles at both levels, carries
J33's pinned triple, refuses to submit on a DRAFT prereg, and its VOID checker catches the two
clauses the rule names — an impl other than jax, a config key differing from 0.2.0's file."""
import json

from experiments.body import w1_walker as W


def _probe(b):
    return b.split('PROBE = r"""')[1].split('"""')[0]


def _clean_lines(env="WalkerWalk", lr=None):
    cfg = dict(W.REFERENCE[env])
    if lr is not None:
        cfg["learning_rate"] = lr
    return ["VERSIONS {}", "IMPL Impl.JAX", "CONFIG " + json.dumps(cfg, sort_keys=True),
            "EVAL {\"step\": 0}", "FINAL {\"step\": 88473600, \"reward\": 950.0}"]


def test_job_and_probe_compile_and_carry_their_arguments():
    for env, seed, lr in (("WalkerWalk", 0, None), ("WalkerWalk", 2, 0.0), ("HumanoidStand", 0, None)):
        _one_body(env, seed, lr)


def _one_body(env, seed, lr):
    b = W.job_body(env, seed, lr)
    compile(b, "job", "exec")
    p = _probe(b)
    compile(p, "probe", "exec")
    assert "ENV, SEED, LR = %r, %d, %r" % (env, seed, lr) in p
    assert 'config_overrides={"impl": "jax"}' in p and "seed=SEED" in p
    for tag in ("VERSIONS ", "IMPL", "CONFIG ", "TRUE_STEPS_EXPECTED", "EVAL ", "FINAL "):
        assert tag in p
    assert repr(W.fetch_name(env, seed, lr)) in b and "__" not in b.replace("__name__", "")


def test_install_line_is_the_box_verified_triple():
    b = W.job_body()
    line = [l for l in b.splitlines() if '"pip", "install"' in l][0]
    for pin in ("jax[cuda12]==0.9.2", "brax==0.14.2", "playground==0.2.0"):
        assert "'%s'" % pin in line


def test_true_steps_match_the_drafts_reading():
    """Draft open 1: WalkerWalk 60M nominal -> 88,473,600 true steps (9 x 9,830,400); J33's
    HumanoidStand kernel logged eval steps every 9,830,400."""
    assert W.expected_true_steps(W.REFERENCE["WalkerWalk"]) == 88_473_600


def test_clean_record_is_valid_and_the_lr0_twin_is_the_one_declared_difference():
    assert W.check_lines(_clean_lines(), "WalkerWalk") == []
    assert W.check_lines(_clean_lines(lr=0.0), "WalkerWalk", lr=0.0) == []
    # an undeclared lr-0 run is a config difference, not a valid seed
    assert W.check_lines(_clean_lines(lr=0.0), "WalkerWalk") != []


def test_planted_impl_other_than_jax_reads_void():
    for bad in ("IMPL Impl.WARP", "IMPL warp", "IMPL Impl.C"):
        lines = [bad if l.startswith("IMPL") else l for l in _clean_lines()]
        assert any("not jax" in v for v in W.check_lines(lines, "WalkerWalk"))
    assert "no IMPL line" in W.check_lines([l for l in _clean_lines() if not l.startswith("IMPL")], "WalkerWalk")


def test_planted_config_key_differing_from_the_020_file_reads_void():
    for k, v in (("num_envs", 1024), ("discounting", 0.99), ("num_resets_per_eval", 1), ("episode_length", 500)):
        cfg = dict(W.REFERENCE["WalkerWalk"], **{k: v})
        lines = [("CONFIG " + json.dumps(cfg)) if l.startswith("CONFIG ") else l for l in _clean_lines()]
        void = W.check_lines(lines, "WalkerWalk")
        assert len(void) == 1 and void[0].startswith("config %s:" % k)
    extra = dict(W.REFERENCE["WalkerWalk"], max_grad_norm=1.0)
    lines = [("CONFIG " + json.dumps(extra)) if l.startswith("CONFIG ") else l for l in _clean_lines()]
    assert W.check_lines(lines, "WalkerWalk") != []
    assert "no CONFIG line" in W.check_lines([l for l in _clean_lines() if not l.startswith("CONFIG")], "WalkerWalk")


def test_kernel_refuses_while_the_prereg_is_draft():
    # was "today: DRAFT"; the sitting froze W-1 12-03 (ruling 152), so the file's state is now FROZEN.
    # The refusal itself is still pinned by the two synthetic lines below.
    assert W.prereg_frozen(W.PREREG.read_text()) is True
    assert W.prereg_frozen("x\n**STATUS: FROZEN 2026-12-03 at abc**\n") is True
    assert W.prereg_frozen("**STATUS: DRAFT — NOT FROZEN**") is False
    # Against a DRAFT copy, never the real (now FROZEN) file: on the real one this call would push a
    # live Kaggle session from inside a test.
    import tempfile
    from pathlib import Path
    draft = Path(tempfile.mkdtemp()) / "w1.md"
    draft.write_text("**STATUS: DRAFT — NOT FROZEN**\n")
    saved, W.PREREG = W.PREREG, draft
    try:
        assert W.main(["w1_walker", "kernel", "--seed", "0"]) == 3
    finally:
        W.PREREG = saved


def test_kaggle_venue_has_its_own_local_file():
    """Ruling 162: the Kaggle s2 must not share a file with the off-venue Colab s2."""
    assert W.local_name("WalkerWalk", 2, None) == W.fetch_name("WalkerWalk", 2, None) == "w1_WalkerWalk_s2.json"
    assert W.local_name("WalkerWalk", 2, None, "kaggle") == "w1_WalkerWalk_s2.kaggle.json"


def _route(tmp, kaggle_msg, venue="kaggle"):
    """Drive main() -> the REAL gpu.submit routing; backends, budget, receipts, job build stubbed."""
    import os
    from experiments import gpu as G
    calls = []
    names = ("run_on_kaggle", "run_on_colab", "build_job", "Budget", "_record_submission", "STDOUT_DIR")
    saved = {n: getattr(G, n) for n in names}
    saved_dl, saved_out = os.environ.get("JACK_ITER_DEADLINE"), W.OUT
    real_budget = G.Budget
    G.run_on_kaggle = lambda *a, **k: (calls.append("kaggle"), G.JobResult("kaggle", False, message=kaggle_msg))[1]
    G.run_on_colab = lambda *a, **k: (calls.append("colab"), G.JobResult("colab", False, message="stub"))[1]
    G.build_job = lambda body: tmp / "job.py"
    G.Budget = lambda *a, **k: real_budget(tmp / "budget.json")
    G._record_submission = lambda entry, log=None: entry
    G.STDOUT_DIR = tmp / "stdout"
    W.OUT = tmp / "out"
    os.environ.pop("JACK_ITER_DEADLINE", None)
    try:
        rc = W.main(["w1", "kernel", "--seed", "2", "--venue", venue])
    finally:
        for n, v in saved.items():
            setattr(G, n, v)
        W.OUT = saved_out
        os.environ.pop("JACK_ITER_DEADLINE", None)
        if saved_dl is not None:
            os.environ["JACK_ITER_DEADLINE"] = saved_dl
    return calls, rc


def test_kaggle_venue_never_fails_over_to_colab_and_a_capacity_refusal_stays_visible():
    import tempfile
    from pathlib import Path
    msg = "push failed: Maximum batch GPU session count of 2 reached."
    calls, rc = _route(Path(tempfile.mkdtemp()), msg)
    assert calls == ["kaggle"] and rc == 1
    # control: without --venue kaggle the same refusal fails over to Colab (the 07:09 s2 path)
    calls, rc = _route(Path(tempfile.mkdtemp()), msg, venue="any")
    assert calls == ["kaggle", "colab"] and rc == 1


def test_kaggle_venue_refuses_a_result_from_another_backend(monkeypatch=None):
    """Planted: if submit ever returned a Colab success, main() must not write the judged file."""
    import tempfile
    from pathlib import Path
    from experiments import gpu as G
    tmp = Path(tempfile.mkdtemp())
    saved = (G.submit, G.build_job, W.OUT)
    G.submit = lambda *a, **k: G.JobResult("colab", True, message="ran")
    G.build_job = lambda body: tmp / "job.py"
    W.OUT = tmp / "out"
    try:
        rc = W.main(["w1", "kernel", "--seed", "2", "--venue", "kaggle"])
    finally:
        G.submit, G.build_job, W.OUT = saved
    assert rc == 4 and not (tmp / 'out').exists()


# --- J41 pilot (ruling 165): --steps-mult 2 on pilot seeds only, HumanoidWalk added ---------------

_W1_BODY_SHA = {   # sha256 of job_body before the J41 edit (12-04): the W-1 path must not move
    ("WalkerWalk", 0, None): "5d6bd5536bdd4b989ce83b53d089fa0f04a39dcde86c8c4c4da01bda2d40f7b0",
    ("WalkerWalk", 2, 0.0): "99ddcc7aa7198543851c7db5f9f2dc5d376c6547ae44bae413bd62ce1a2bca9e",
    ("HumanoidStand", 0, None): "b858243f925462df125e7582f835c5bac992ecbdd3808bc9b98ab277dd93c323",
}


def test_default_job_body_is_byte_equal_to_the_w1_body():
    import hashlib
    for args, sha in _W1_BODY_SHA.items():
        assert hashlib.sha256(W.job_body(*args).encode()).hexdigest() == sha, args
        assert hashlib.sha256(W.job_body(*args, mult=1).encode()).hexdigest() == sha, args


def test_x2_doubles_steps_and_keeps_88M_an_eval_point():
    ref = W.reference("HumanoidWalk", 2)
    assert (ref["num_timesteps"], ref["num_evals"]) == (120_000_000, 19)
    assert W.expected_true_steps(ref) == 176_947_200 == 2 * 88_473_600
    epoch = W.expected_true_steps(ref) // (ref["num_evals"] - 1)
    assert epoch == 9_830_400 and 88_473_600 % epoch == 0
    # only the two declared keys differ from 0.2.0's file
    diff = {k for k in ref if ref[k] != W.REFERENCE["HumanoidWalk"][k]}
    assert diff == {"num_timesteps", "num_evals"}
    assert W.reference("HumanoidWalk", 1) == W.REFERENCE["HumanoidWalk"] == W._BASE


def test_x2_body_compiles_sets_the_keys_and_gets_its_own_file_and_timeout():
    b = W.job_body("HumanoidWalk", 10, None, mult=2)
    compile(b, "job", "exec")
    p = _probe(b)
    compile(p, "probe", "exec")
    assert "p.num_timesteps = 120000000\np.num_evals = 19\n" in p
    assert "'num_timesteps': 120000000" in p and "'num_evals': 19" in p     # in-kernel REF
    assert "6 * 3600" in b and repr("w1_HumanoidWalk_s10_x2.json") in b
    assert '"prereg": "t201_pilot.md"' in b
    assert "__" not in b.replace("__name__", "")
    # x1 pilot seeds (HumanoidStand 10, 11): the W-1 config, the pilot's prereg
    b1 = W.job_body("HumanoidStand", 11, None)
    assert "p.num_timesteps" not in b1 and '"prereg": "t201_pilot.md"' in b1
    assert W.fetch_name("HumanoidStand", 11, None) == "w1_HumanoidStand_s11.json"


def test_x2_record_checks_clean_against_its_reference_and_void_against_w1s():
    cfg = W.reference("HumanoidWalk", 2)
    lines = ["IMPL Impl.JAX", "CONFIG " + json.dumps(cfg, sort_keys=True)]
    assert W.check_lines(lines, "HumanoidWalk", mult=2) == []
    void = W.check_lines(lines, "HumanoidWalk")          # read as a x1 seed: two differences
    assert len(void) == 2
    # planted: a x2 run whose eval count was not doubled is VOID
    bad = dict(cfg, num_evals=10)
    assert W.check_lines(["IMPL Impl.JAX", "CONFIG " + json.dumps(bad)], "HumanoidWalk", mult=2) != []


def test_refusals_multiplier_and_walk_on_row_seeds():
    for seed in range(5):
        assert W.refusal("HumanoidWalk", seed, 2) and W.refusal("HumanoidStand", seed, 2)
        assert W.refusal("WalkerWalk", seed, 2)
        assert W.refusal("HumanoidWalk", seed, 1)               # T2.01 not frozen
        assert W.refusal("WalkerWalk", seed, 1) is None
        try:
            W.job_body("HumanoidWalk", seed, None, mult=2)
            raise AssertionError("job_body built a x2 body for row seed %d" % seed)
        except ValueError:
            pass
    for seed in W.PILOT_SEEDS:
        assert W.refusal("HumanoidWalk", seed, 2) is None and W.refusal("HumanoidStand", seed, 1) is None
    assert W.refusal("HumanoidWalk", 10, 3)
    assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "0", "--steps-mult", "2"]) == 5


def test_pilot_seeds_need_the_pilot_prereg_frozen():
    import tempfile
    from pathlib import Path
    draft = Path(tempfile.mkdtemp()) / "t201_pilot.md"
    draft.write_text("**STATUS: DRAFT**\n")
    saved, W.PILOT_PREREG = W.PILOT_PREREG, draft
    try:
        assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "10", "--steps-mult", "2"]) == 3
        draft.unlink()
        assert W.main(["w1", "kernel", "--env", "HumanoidStand", "--seed", "10"]) == 3
    finally:
        W.PILOT_PREREG = saved


def test_pilot_bodies_measure_the_random_baseline_and_keep_its_line():
    b = W.job_body("HumanoidWalk", 12, None, mult=2)
    p = _probe(b)
    compile(p, "probe", "exec")
    assert p.index('print("FINAL ') < p.index("RANDOM_N") if "RANDOM_N" in p else True
    assert p.index('print("FINAL ') < p.index('print("RANDOM ') < p.index('print("RANDOM_ERR ')
    assert "jax.random.split(k0, 128)" in p and "minval=-1.0, maxval=1.0" in p
    assert '"RANDOM", "RANDOM_ERR")' in b
    for args in _W1_BODY_SHA:              # row bodies never carry it
        assert "RANDOM" not in W.job_body(*args)


# --- T2.01 row (J41 read branch, built 12-05 ahead of the read): --t201-epochs K ----------------

def test_t201_row_ends_at_E_for_every_K_and_K9_is_the_pilots_reference():
    for k in W.ROW_EPOCHS:
        ref = W.reference("HumanoidWalk", 1, k)
        assert W.expected_true_steps(ref) == 88_473_600 + k * 9_830_400, k
        assert ref["num_evals"] == 10 + k
        diff = {x for x in ref if ref[x] != W._BASE[x]}
        assert diff == (set() if k == 0 else {"num_timesteps", "num_evals"}), k
    assert W.reference("HumanoidWalk", 1, 9) == W.reference("HumanoidWalk", 2)
    assert W.reference("HumanoidWalk", 1, 0) == W.reference("HumanoidWalk", 1) == W._BASE
    for bad in (10, -1):
        try:
            W.reference("HumanoidWalk", 1, bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_t201_row_refusals():
    for seed in W.ROW_SEEDS:
        assert W.refusal("HumanoidWalk", seed, 1, 3) is None
        assert W.refusal("HumanoidWalk", seed, 1) is not None        # without the row flag: unchanged
        assert W.refusal("HumanoidStand", seed, 1, 3) and W.refusal("WalkerWalk", seed, 1, 0)
        assert W.refusal("HumanoidWalk", seed, 2, 3)
        assert W.refusal("HumanoidWalk", seed, 1, 10)
    for seed in (3, 4) + W.PILOT_SEEDS:
        assert W.refusal("HumanoidWalk", seed, 1, 3)


def test_t201_row_body_compiles_and_carries_its_terms():
    b = W.job_body("HumanoidWalk", 1, None, epochs=4)
    p = _probe(b)
    compile(b, "job", "exec"); compile(p, "probe", "exec")
    ref = W.reference("HumanoidWalk", 1, 4)
    assert "p.num_timesteps = %d\np.num_evals = 14\n" % ref["num_timesteps"] in p
    assert '"prereg": "t201_mjx.md"' in b and '"row": "T2.01"' in b
    assert repr("t201_HumanoidWalk_s1_e4.json") in b
    assert p.index('print("FINAL ') < p.index('print("RANDOM ')
    assert '"RANDOM", "RANDOM_ERR")' in b
    assert "__" not in b.replace("__name__", "")
    b0 = W.job_body("HumanoidWalk", 0, 0.0, epochs=0)
    assert "p.num_timesteps" not in _probe(b0) and repr("t201_HumanoidWalk_s0_lr0_e0.json") in b0
    # the twin's record checks clean with lr 0 declared, VOID without
    cfg = dict(ref, learning_rate=0.0)
    lines = ["IMPL Impl.JAX", "CONFIG " + json.dumps(cfg, sort_keys=True)]
    assert W.check_lines(lines, "HumanoidWalk", 0.0, 1, 4) == []
    assert W.check_lines(lines, "HumanoidWalk", None, 1, 4) != []
    assert W.check_lines(lines, "HumanoidWalk", 0.0, 1, 5) != []           # planted: wrong E


def test_t201_row_refuses_while_t201_mjx_is_not_frozen():
    import tempfile
    from pathlib import Path
    draft = Path(tempfile.mkdtemp()) / "t201_mjx.md"
    draft.write_text("**STATUS: DRAFT**\n")
    saved, W.T201_PREREG = W.T201_PREREG, draft
    try:
        assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "0", "--t201-epochs", "2"]) == 3
        draft.unlink()
        assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "0", "--t201-epochs", "2"]) == 3
    finally:
        W.T201_PREREG = saved
    # the real file is a DRAFT today
    assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "2", "--t201-epochs", "0"]) == 3
    assert W.main(["w1", "kernel", "--env", "HumanoidWalk", "--seed", "4", "--t201-epochs", "0"]) == 5
