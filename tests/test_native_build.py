"""`native_substep.build` survives what killed eye-race unit 10 (12-05).

Three cells in one Kaggle kernel each built the .so into the same path at
once; one saw a half-written file and dlopen raised "file too short", so two
cells ran 0 decisions. Planted:
1. a truncated .so beside the right .c (what a reader of a half-written file
   sees) -> build() rebuilds and loads it. Control: that planted file really
   does fail dlopen (else the plant proves nothing).
2. 4 processes call build() on one empty cache dir at the same instant ->
   every one loads the library.
"""
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments import native_substep as ns  # noqa: E402


def _paths(d):
    tag = ns.mujoco.__version__.replace(".", "_")
    return (os.path.join(d, f"libjack_native_mj{tag}.so"),
            os.path.join(d, f"jack_native_mj{tag}.c"))


def _fresh(d, code):
    """Run `code` in a NEW python (dlopen caches a loaded path per process, and
    each Kaggle cell is its own process) with BUILD_DIR = d; -> (rc, out)."""
    env = dict(os.environ, JACK_NATIVE_DIR=d)
    p = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, %r)\n" % REPO + code],
                       env=env, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-400:]


def test_truncated_so_is_rebuilt():
    d = tempfile.mkdtemp()
    so, _c = _paths(d)
    rc, out = _fresh(d, "from experiments import native_substep as m; m.build()")
    assert rc == 0, out
    good = open(so, "rb").read()
    open(so, "wb").write(good[:64])          # the half-written file
    rc, out = _fresh(d, f"from cffi import FFI; FFI().dlopen({so!r})")
    assert rc != 0 and "OSError" in out, out  # control: the plant is real
    rc, out = _fresh(d, "from experiments import native_substep as m\n"
                        "_f, lib = m.build(); assert hasattr(lib, 'jn_grounded')")
    assert rc == 0, out
    assert open(so, "rb").read() == good     # same compiler, same source -> same bytes


def _child(d, t0, q):
    sys.path.insert(0, REPO)
    os.environ["JACK_NATIVE_DIR"] = d
    from experiments import native_substep as m
    m.BUILD_DIR = d
    while time.time() < t0:
        pass
    try:
        _ffi, lib = m.build()
        q.put(("ok", hasattr(lib, "jn_grounded")))
    except Exception as e:  # noqa: BLE001 — the failure IS the result
        q.put(("err", repr(e)[:200]))


def test_parallel_builders_all_load():
    tmp_path = tempfile.mkdtemp()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.time() + 4.0
    ps = [ctx.Process(target=_child, args=(str(tmp_path), t0, q)) for _ in range(4)]
    for p in ps:
        p.start()
    got = [q.get(timeout=120) for _ in ps]
    for p in ps:
        p.join(30)
    assert got == [("ok", True)] * 4, got
    assert not [f for f in os.listdir(tmp_path) if ".tmp" in f]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
