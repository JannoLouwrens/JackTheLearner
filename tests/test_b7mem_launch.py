"""J29 (5): B7mem's Kaggle chain launcher (pure parts; no kernel is submitted).

  freeze    no job at c848d888^ (row B-7 still a proposal); HEAD (frozen) builds one
            that pins the row's sha.
  refusals  short pin, seed outside 0-3, segment out of range.
  job       compiles; segment 0 starts fresh, segment n copies the ONE mounted carry.
  kernel    fake submit: a cut segment carries on and the next one mounts it; a
            complete segment writes the raw file once; a stalled or crashed segment
            ends the seed as LOST (never re-bought); a second launch of a home seed
            refuses.
  chain     segments back to back; a guard error is waited out, a lost seed reported.

    /data/venvs/jack-std/bin/python tests/test_b7mem_launch.py
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import b7mem_launch as bl  # noqa: E402


def sha(ref):
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", ref],
                          capture_output=True, text=True).stdout.strip()


HEAD, PRE_FREEZE = sha("HEAD"), sha("c848d888^")


def refused(f):
    try:
        f()
    except bl.Refused:
        return True
    return False


def test_freeze():
    assert not bl.frozen(bl.row_at(PRE_FREEZE)), "B-7 was a proposal before c848d888"
    assert bl.row_at(PRE_FREEZE) is not None, "the row existed (as a draft) before the freeze"
    assert refused(lambda: bl.job_body(0, PRE_FREEZE))
    assert bl.frozen(bl.row_at(HEAD))
    import hashlib
    body = bl.job_body(0, HEAD)
    assert hashlib.sha256(bl.row_at(HEAD).encode()).hexdigest() in body


def test_refusals():
    assert refused(lambda: bl.job_body(0, HEAD[:10]))
    assert refused(lambda: bl.job_body(4, HEAD))
    assert refused(lambda: bl.job_body(0, HEAD, segment=bl.MAX_SEGMENTS))
    assert refused(lambda: bl.job_body(0, HEAD, segment=-1))


def test_job():
    b0, b1 = bl.job_body(2, HEAD, 0), bl.job_body(2, HEAD, 1)
    ast.parse(b0), ast.parse(b1)
    assert "if 0:" in b0 and "if 1:" in b1          # carry copy only in a continuation
    for b in (b0, b1):
        assert "'b7mem_s2.carry'" in b and '"--threads", str(4)' in b
        assert repr(HEAD) in b and "--deadline" in b and "'gymnasium==1.4.0'" in b


def _fake(steps, complete=False, rc=0, job="u/jack-cpu-1"):
    """A submit that 'ran' a segment ending at `steps`."""
    calls = []

    def submit(body, **k):
        calls.append(k)
        d = Path(tempfile.mkdtemp())
        rec = {"arm": "B7mem", "seed": 0, "complete": complete,
               "evals": [{"step": s, "ret": -1000.0} for s in range(2000, steps + 1, 1000)]}
        (d / bl.SUMMARY).write_text(json.dumps(
            {"seed": 0, "segment": 0, "pin": HEAD, "row_sha256": "x", "rc": rc, "record": rec,
             "versions": {"torch": "t"}}))
        return SimpleNamespace(artifacts={bl.SUMMARY: str(d / bl.SUMMARY)}, job_id=job,
                               duration_s=27000.0, message="ok")
    return submit, calls


def _tmp_out():
    d = Path(tempfile.mkdtemp())
    bl.OUT, bl.SEGS = d, d / "segments"
    return d


def test_kernel_carry_then_complete():
    _tmp_out()
    s0, c0 = _fake(20000, job="u/k0")
    r0 = bl.kernel(0, HEAD, 0, submit_fn=s0)
    assert r0["next_segment"] == 1 and c0[0]["kernel_sources"] is None
    assert c0[0]["prefer"] == "kaggle-cpu" and not bl.raw_file(0).exists()
    assert refused(lambda: bl.kernel(0, HEAD, 2, submit_fn=s0))        # needs seg 1 first
    assert refused(lambda: bl.kernel(0, "f" * 40, 1, submit_fn=s0))    # other pin
    s1, c1 = _fake(51000, complete=True, job="u/k1")
    raw = bl.kernel(0, HEAD, 1, submit_fn=s1)
    assert c1[0]["kernel_sources"] == ["u/k0"]
    assert raw["complete"] and raw["segments"] == 2 and "lost" not in raw
    assert raw["kernel"]["job_id"] == ["u/k0", "u/k1"]
    assert json.loads(bl.raw_file(0).read_text())["evals"][-1]["step"] == 51000
    assert refused(lambda: bl.kernel(0, HEAD, 2, submit_fn=s1))        # a seed runs once


def test_kernel_stall_and_crash_are_lost():
    _tmp_out()
    bl.kernel(0, HEAD, 0, submit_fn=_fake(20000, job="u/k0")[0])
    raw = bl.kernel(0, HEAD, 1, submit_fn=_fake(20000, job="u/k1")[0])  # did not move
    assert not raw["complete"] and raw["lost"].startswith("stalled")
    d = _tmp_out()
    from experiments.forge import r1_run as rr
    real, rr.CHAIN_FAILED = rr.CHAIN_FAILED, d / "chain_failed"
    try:                                     # crashed: S36 raises, flags, keeps the record
        bl.kernel(0, HEAD, 0, submit_fn=_fake(20000, rc=1)[0])
        raise AssertionError("a crashed segment returned")
    except rr.SegmentFailed as e:
        assert str(e).startswith("SEGMENT 0 FAILED") and (d / "chain_failed" / "b7mem_s0").is_file()
    finally:
        rr.CHAIN_FAILED = real
    raw = json.loads(bl.raw_file(0).read_text())
    assert raw.get("lost") and "next_segment" not in raw


def test_kernel_last_segment_incomplete_is_lost():
    _tmp_out()
    for i in range(bl.MAX_SEGMENTS - 1):
        r = bl.kernel(0, HEAD, i, submit_fn=_fake(10000 * (i + 1), job=f"u/k{i}")[0])
        assert r["next_segment"] == i + 1
    raw = bl.kernel(0, HEAD, bl.MAX_SEGMENTS - 1,
                    submit_fn=_fake(10000 * bl.MAX_SEGMENTS, job="u/kl")[0])
    assert raw["lost"].startswith("not complete")


def test_chain():
    seen, slept = [], []

    def kfn(seed, pin, seg):
        seen.append((seed, seg))
        if seed == 1 and seg == 0 and slept == []:
            raise RuntimeError("Uncommitted changes in tree")
        if seed == 2:
            return {"lost": "stalled"}
        return {"next_segment": 1} if seg == 0 else {"complete": True}
    done = bl.chain([0, 1, 2], HEAD, sleep=slept.append, kernel_fn=kfn)
    assert done == {0: "home", 1: "home", 2: "lost: stalled"}
    assert seen == [(0, 0), (0, 1), (1, 0), (1, 0), (1, 1), (2, 0)] and slept == [bl.GUARD_WAIT_S]


def _with_c_row(f):
    """Run f with row_at returning HEAD's frozen B-7 row plus a B-7c FREEZE mark."""
    real = bl.row_at
    bl.row_at = lambda pin: real(pin) + bl.CHUNK_FROZEN_MARK + " (planted)** test\n"
    try:
        return f()
    finally:
        bl.row_at = real


def test_chunk_b7c_guard_and_composed_config():
    """J39 (1): --chunk 64,32 reaches brain_b_mem's argv; refused until B-7c is FROZEN;
    only the ruled chunk; the default job carries no chunk."""
    plain = bl.job_body(0, HEAD, 0)
    ast.parse(plain)
    assert "'--chunk'" not in plain and '"chunk": None' in plain and "+ []" in plain
    if not bl.frozen_c(bl.row_at(HEAD)):      # until the addendum is sealed, no chunked job
        assert refused(lambda: bl.job_body(0, HEAD, 0, chunk=(64, 32)))
    for bad in ("64,0", "32,16", "200,0"):
        assert refused(lambda: bl.parse_chunk(bad)), bad
    assert bl.parse_chunk("64,32") == (64, 32) and bl.parse_chunk(None) is None
    body = _with_c_row(lambda: bl.job_body(1, HEAD, 0, chunk=(64, 32)))
    ast.parse(body)
    assert "+ ['--chunk', '64,32']" in body and '"chunk": [64, 32]' in body
    assert "'b7c_s1.carry'" in body and "'b7c_s1.json'" in body and "b7mem_s1" not in body
    assert "frozen_c(_row) if [64, 32]" in body


def test_chunk_kernel_writes_own_files():
    d = _tmp_out()
    bl.OUT_C = d / "b7c"
    s0, c0 = _fake(51000, complete=True, job="u/kc")
    bodies = []
    r = _with_c_row(lambda: bl.kernel(2, HEAD, 0, chunk=(64, 32),
                                      submit_fn=lambda b, **k: (bodies.append(b), s0(b, **k))[1]))
    assert c0[0]["fetch"] == [bl.SUMMARY, "b7c_s2.json"]
    assert "'--chunk', '64,32'" in bodies[0]
    assert bl.seg_file(2, 0, (64, 32)).exists() and not bl.seg_file(2, 0).exists()
    assert bl.raw_file(2, (64, 32)).exists() and not bl.raw_file(2).exists()
    assert r["chunk"] == [64, 32] and "next_segment" not in r


if __name__ == "__main__":
    fails = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print(f"{sum(n.startswith('test_') for n in globals()) - fails}/"
          f"{sum(n.startswith('test_') for n in globals())}")
    sys.exit(1 if fails else 0)
