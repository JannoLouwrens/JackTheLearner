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
