"""J37 (2): A2-off's push — refused until FROZEN, one ruled seed per session, Kaggle only.
Nothing here reaches a real backend: build_job/submit/result_json are replaced on every path that
could push (the real prereg is DRAFT today, and a frozen copy is only ever a temp file)."""
import os
import pathlib
import tempfile
import types

from experiments import gpu
from experiments.brain_a import a2_off as A


def _root(status_line):
    d = tempfile.mkdtemp()
    p = pathlib.Path(d, A.PREREG)
    p.parent.mkdir(parents=True)
    p.write_text(f"# A2-off\n\n{status_line}\nbody mentions STATUS: FROZEN later\n")
    return d


def _fake(backend, ok=True):
    calls = []

    def submit(script, **kw):
        calls.append(kw)
        return types.SimpleNamespace(backend=backend, ok=ok, job_id="J", message="m")
    return submit, calls


def _patched(fn):
    def run():
        saved = (gpu.build_job, gpu.result_json, A.OUT, os.environ.get("JACK_ITER_DEADLINE"))
        gpu.build_job = lambda body, **k: pathlib.Path("/dev/null")
        gpu.result_json = lambda sub, name: {"runs": [], "from": sub.backend}
        A.OUT = tempfile.mkdtemp()
        try:
            fn()
        finally:
            gpu.build_job, gpu.result_json, A.OUT, dl = saved
            if dl is None:
                os.environ.pop("JACK_ITER_DEADLINE", None)
            else:
                os.environ["JACK_ITER_DEADLINE"] = dl
    run.__name__ = fn.__name__
    return run


def test_frozen_reader():
    assert not A.prereg_frozen("STATUS: DRAFT — NOT FROZEN.\n")
    assert A.prereg_frozen("**STATUS: FROZEN 12-03**\n")
    assert A.prereg_frozen("STATUS: FROZEN 12-03 (ruling 135)\n")
    assert not A.prereg_frozen("STATUS: DRAFT\nSTATUS: FROZEN\n"), "the first status line decides"
    # the real file was DRAFT until 12-03 10:45; it is FROZEN now (ruling 135), and the reader
    # must say so — the planted cases above keep the DRAFT refusal tested
    assert A.prereg_frozen(pathlib.Path(A.PREREG).read_text())


@_patched
def test_draft_refuses_before_submit():
    sub, calls = _fake("kaggle")
    assert A.main(["a2_off", "kernel", "30"], root=_root("STATUS: DRAFT — NOT FROZEN."), _submit=sub) == 3
    assert calls == []


@_patched
def test_off_rule_seeds_refused():
    sub, calls = _fake("kaggle")
    r = _root("STATUS: FROZEN")
    assert A.main(["a2_off", "kernel", "33"], root=r, _submit=sub) == 2
    assert A.main(["a2_off", "kernel", "31", "--twin"], root=r, _submit=sub) == 2
    assert A.main(["a2_off", "kernel", "30", "31"], root=r, _submit=sub) == 2
    assert calls == []


@_patched
def test_kaggle_only_and_written():
    sub, calls = _fake("kaggle")
    assert A.main(["a2_off", "kernel", "31"], root=_root("STATUS: FROZEN"), _submit=sub) == 0
    assert calls[0]["prefer"] == "kaggle" and calls[0]["fetch"] == ["brain_a_a2off_s31.json"]
    import time
    assert float(os.environ["JACK_ITER_DEADLINE"]) <= time.time()   # deadline NOW: Colab branch skipped
    assert os.path.exists(os.path.join(A.OUT, "a2off_s31.json"))


@_patched
def test_colab_result_refused_not_written():
    sub, _ = _fake("colab")
    assert A.main(["a2_off", "kernel", "30", "--twin"], root=_root("STATUS: FROZEN"), _submit=sub) == 4
    assert os.listdir(A.OUT) == []


def test_size_prints_and_pushes_nothing(capsys=None):
    sub, calls = _fake("kaggle")
    assert A.main(["a2_off", "size", "32"], root=_root("STATUS: DRAFT"), _submit=sub) == 0
    assert calls == []
    assert "200,000 policy steps" in A.size_line(32, False) and "est 2.5 T4-h" in A.size_line(32, False)


if __name__ == "__main__":
    import sys
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f()
                print("PASS", k)
            except Exception as e:
                fails += 1
                print("FAIL", k, repr(e))
    sys.exit(1 if fails else 0)
