"""J50 (3): A's launcher refuses every race job without `**STATUS-A: FROZEN` (planted preregs)."""
import re
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.brain_a import stage2_launch as L   # noqa: E402


@contextmanager
def refused(match):
    try:
        yield
    except L.Refused as e:
        assert re.search(match, str(e)), (match, str(e))
        return
    raise AssertionError(f"not refused (wanted {match!r})")

DRAFT = (b"# prereg\n\n**STATUS: FROZEN \xe2\x80\x94 B's ARMS ONLY**\n\n"
         b"**STATUS-BMEM: FROZEN \xe2\x80\x94 ruling 198.**\n")
STAMPED = DRAFT + b"\n**STATUS-A: FROZEN \xe2\x80\x94 Director sitting (planted).**\n**A-EYE: e2nb** (planted)\n"
A_DRAFT = DRAFT + b"\n**STATUS-A: DRAFT \xe2\x80\x94 waits on J49.**\n"


def test_unstamped_refused_every_race_seed():
    for text in (None, b"", DRAFT, A_DRAFT):
        for s in L.SEEDS:
            with refused("not stamped"):
                L.guard(s, text)


def test_other_stamps_do_not_open_A():
    # B's and B-mem's FROZEN lines must not read as A's
    assert not L.stamped(DRAFT)
    # the first STATUS-A line wins: a later FROZEN under a DRAFT does not open it
    assert not L.stamped(A_DRAFT + b"**STATUS-A: FROZEN later**\n")


def test_stamped_passes_guard_and_reaches_the_chain_only_then():
    assert L.stamped(STAMPED)
    L.guard(3001, STAMPED)
    fk = FakeKaggle()
    with refused("not stamped"):                       # no stamp: refused before any submit
        L.launch(3001, "HEAD", text=A_DRAFT, **fk.kw(_tmp()))
    assert fk.calls == []
    with refused("names no eye"):          # stamped but no eye named: refused, no default
        L.launch(3001, "HEAD", text=STAMPED.replace(b"**A-EYE: e2nb** (planted)\n", b""), **fk.kw(_tmp()))
    assert fk.calls == []


def test_eye_is_named_never_defaulted():
    assert L.prereg_eye(b"x\n**A-EYE: e2nb** - J53 fix\n") == "e2nb"
    assert L.prereg_eye(b"**A-EYE: `s2`**\n**A-EYE: e2**\n") == "s2"     # the first line wins
    for bad in (b"**A-EYE: pilot**\n", b"**A-EYE: bins16**\n", b"**A-EYE:**\n"):
        with refused("not one of"):
            L.prereg_eye(bad)
    for none in (None, b"", DRAFT):
        with refused("names no eye"):
            L.prereg_eye(none)
    for bad in (None, "", "pilot"):
        with refused("named by the prereg"):
            L.segment_overrides(3001, 0, bad)


def test_non_race_seeds_refused_even_stamped():
    for s in (0, 4101, 4102, 4201, 4202, 3000, 3022):
        with refused("race seeds"):
            L.guard(s, STAMPED)


def test_plan_look_order_and_two_500k_sessions():
    p1 = L.plan(1)
    assert [r["seed"] for r in p1[::2]] == list(range(3001, 3011))
    assert all(r["decisions"] == (r["segment"] * 500_000, (r["segment"] + 1) * 500_000) for r in p1)
    assert [r["seed"] for r in L.plan(2)[::2]] == list(range(3011, 3022))


def test_segment_overrides_carry():
    o0 = L.segment_overrides(3001, 0, "e2nb")
    # seg 0 runs to its boundary, not the whole life (12-14: it passed total=T before); replay = the life
    assert "algo.total_steps=500000" in o0 and "checkpoint.every=500000" in o0 and "buffer.size=1000000" in o0
    assert "+env.wrapper.world=e2nb" in o0 and not any(x.startswith("checkpoint.resume_from") for x in o0)
    with refused("checkpoint"):
        L.segment_overrides(3001, 1, "e2nb")
    o1 = L.segment_overrides(3001, 1, "e2nb", resume_from="/kaggle/input/x/ckpt.ckpt")
    assert "checkpoint.resume_from=/kaggle/input/x/ckpt.ckpt" in o1 and "algo.total_steps=1000000" in o1


def test_carry_source_refuses_what_kaggle_or_the_race_would_not_honour():
    ok = {"seed": 3001, "segment": 0, "kernel": "u/a-s2-3001-seg0", "status": "complete",
          "ckpt": "ckpt_500000_0.ckpt", "ckpt_step": 500_000}
    assert L.carry_source(3001, 0, None) == (None, None)
    assert L.carry_source(3001, 1, ok) == (["u/a-s2-3001-seg0"],
                                           "/kaggle/input/a-s2-3001-seg0/carry_s3001_g0/checkpoint/ckpt_500000_0.ckpt")
    with refused("COMPLETE"):          # J48 12-09: an ERROR kernel cannot be a source
        L.carry_source(3001, 1, dict(ok, status="error"))
    with refused("receipt"):
        L.carry_source(3001, 1, None)
    with refused("not seed 3001 segment 0"):
        L.carry_source(3001, 1, dict(ok, seed=3002))
    with refused("boundary"):          # a cut segment is not a carry
        L.carry_source(3001, 1, dict(ok, ckpt_step=214_000))
    with refused("takes no source"):
        L.carry_source(3001, 0, ok)


def test_segment_job_never_raises_and_says_why():
    def boom(*a, **k):
        raise RuntimeError("planted runner crash")
    r = L.segment_job("/tmp/nonexistent_j50", 3001, 0, "e2nb", run_fn=boom)
    assert r["ok"] is False and "planted runner crash" in r["error"]
    r = L.segment_job("/tmp/nonexistent_j50", 3001, 1, "e2nb", resume_from=None, run_fn=boom)
    assert r["ok"] is False and "previous segment" in r["error"]       # refused before any run


def test_segment_kernel_body_shape():
    b0 = L.segment_kernel_body(3001, 0, "e2nb", None)
    compile(b0, "seg0", "exec")
    assert "segment_job(WORK, 3001, 0, 'e2nb', None" in b0 and "SEG_DEADLINE_S" in b0
    from experiments.brain_a.in_world import kernel_body, _KERNEL_TAIL
    head = kernel_body("flat")
    assert b0.startswith(head[: head.index(_KERNEL_TAIL)])            # the tested preamble, byte-equal
    with refused("named by the prereg"):
        L.segment_kernel_body(3001, 0, "pilot", None)


def test_real_prereg_at_head_is_unstamped_for_A():
    # today (12-09) A waits on J49; when a sitting stamps it, re-point this to a planted draft
    assert not L.stamped(L.prereg_at("HEAD"))


# ---- the chain loop (J50 (3), 12-14): planted Kaggle, never the real one ----------------------------
import os            # noqa: E402
import tempfile      # noqa: E402
from types import SimpleNamespace   # noqa: E402


def _tmp():
    return tempfile.mkdtemp(prefix="j50chain_")


class FakeKaggle:
    """submit/build/result stand-ins. `bad` maps segment -> a fault to plant in that segment."""
    def __init__(self, bad=None, seed=3001, eye="e2nb", seg_t=None):
        self.bad, self.seed, self.eye, self.calls = dict(bad or {}), seed, eye, []
        self.seg_t = seg_t or L.SEG_T

    def kw(self, out):
        return {"submit_fn": self.submit, "build_fn": lambda body: body, "result_fn": self.result, "out_dir": out}

    def submit(self, body, prefer, est_hours, timeout_s, fetch, kernel_sources):
        g = len(self.calls)
        self.calls.append({"body": body, "prefer": prefer, "est": est_hours, "fetch": fetch, "sources": kernel_sources,
                           "nofail": os.environ.get("JACK_NO_FAILOVER")})
        fault = self.bad.get(g)
        return SimpleNamespace(backend="colab" if fault == "colab" else "kaggle", ok=fault != "error",
                               job_id=f"jannolouwrens/jack-fake-g{g}", message="status=error" if fault == "error" else "")

    def result(self, sub, fname):
        g = int(fname.split("_g")[1].split(".")[0])
        fault = self.bad.get(g)
        if fault == "noresult":
            raise ValueError("no receipt artifact and no RESULT line")
        return {"seed": self.seed + (1 if fault == "wrongseed" else 0), "segment": g, "eye": self.eye,
                "ok": fault != "rc1", "rc": 1 if fault == "rc1" else 0, "cut": False,
                "ckpt": f"ckpt_{(g + 1) * self.seg_t}_0.ckpt",
                "ckpt_step": (g + 1) * self.seg_t - (7 if fault == "cutckpt" else 0)}


def test_chain_happy_path_carries_seg0_into_seg1_on_kaggle_only():
    out, fk = _tmp(), FakeKaggle()
    before = os.environ.get("JACK_NO_FAILOVER")
    c = L.launch(3001, "HEAD", text=STAMPED, **fk.kw(out))
    assert c["verdict"] == "DONE" and len(fk.calls) == L.N_SEGS == 2, c
    assert [x["prefer"] for x in fk.calls] == ["kaggle", "kaggle"]
    assert all(x["nofail"] == "1" for x in fk.calls)                 # never re-venued
    assert os.environ.get("JACK_NO_FAILOVER") == before              # restored after
    assert fk.calls[0]["sources"] is None and fk.calls[1]["sources"] == ["jannolouwrens/jack-fake-g0"]
    assert "/kaggle/input/jack-fake-g0/carry_s3001_g0/checkpoint/ckpt_500000_0.ckpt" in fk.calls[1]["body"]
    assert "'e2nb'" in fk.calls[0]["body"]                           # the prereg's eye reached the kernel
    assert fk.calls[0]["fetch"] == ["receipt_s3001_g0.json"]
    assert "seg_t=500000, total=1000000" in fk.calls[0]["body"]      # the race's shape, explicit in the kernel
    assert fk.calls[0]["est"] == L.SEG_EST_H
    assert os.path.isfile(os.path.join(out, "receipt_s3001_g1.json"))
    assert os.path.isfile(os.path.join(out, L.chain_record_name(3001)))


def test_chain_fails_by_name_on_every_planted_fault():
    # (fault, segment) -> FAILED at that segment, with a reason; nothing submitted after it
    cases = {("rc1", 0): "ok=False", ("error", 0): "not ok", ("colab", 0): "re-venued",
             ("noresult", 0): "no receipt", ("wrongseed", 0): "seed 3002",
             ("cutckpt", 0): "not the\nsegment boundary|segment boundary", ("rc1", 1): "ok=False"}
    for (fault, g), why in cases.items():
        out, fk = _tmp(), FakeKaggle(bad={g: fault})
        c = L.launch(3001, "HEAD", text=STAMPED, **fk.kw(out))
        assert c["verdict"] == "FAILED", (fault, c)
        # a cut checkpoint is caught when seg 1 tries to carry it: seg 0 home, seg 1 never pushed
        at = 1 if fault == "cutckpt" else g
        assert c["failed_at"] == at, (fault, c)
        assert re.search(why, c["segments"][-1]["reason"]), (fault, c["segments"][-1])
        assert len(fk.calls) == (1 if fault == "cutckpt" else g + 1), (fault, len(fk.calls))
        assert not os.path.isfile(os.path.join(out, f"receipt_s3001_g{g}.json")) or fault == "cutckpt"


def test_chain_resumes_from_home_receipts_and_refuses_a_bad_one():
    out, fk = _tmp(), FakeKaggle()
    assert L.launch(3001, "HEAD", text=STAMPED, **fk.kw(out))["verdict"] == "DONE"
    fk2 = FakeKaggle()
    assert L.launch(3001, "HEAD", text=STAMPED, **fk2.kw(out))["verdict"] == "DONE" and fk2.calls == []
    os.remove(os.path.join(out, "receipt_s3001_g1.json"))         # seg 1 lost: only seg 1 is re-bought
    fk3 = FakeKaggle()
    c = L.launch(3001, "HEAD", text=STAMPED, **fk3.kw(out))
    assert c["verdict"] == "DONE" and len(fk3.calls) == 1 and fk3.calls[0]["sources"] == ["jannolouwrens/jack-fake-g0"]
    import json
    p = os.path.join(out, "receipt_s3001_g0.json")
    r = json.load(open(p)); r["eye"] = "e2"; json.dump(r, open(p, "w"))  # a home receipt on another eye
    fk4 = FakeKaggle()
    c = L.launch(3001, "HEAD", text=STAMPED, **fk4.kw(out))
    assert c["verdict"] == "FAILED" and c["failed_at"] == 0 and fk4.calls == [], c


# ---- J50's real-Kaggle smoke entry (12-14): timing seeds only, tiny, its own directory -------------
def test_smoke_refuses_race_seeds_big_segments_and_the_race_dir():
    fk = FakeKaggle(seed=4201, seg_t=2000)
    for seed in (3001, 3021, 4103, 1):
        with refused("timing seed"):
            L.smoke(seed, "e2nb", **fk.kw(_tmp()))
    with refused("seg_t"):
        L.smoke(4201, "e2nb", seg_t=L.SMOKE_MAX_SEG_T + 1, **fk.kw(_tmp()))
    with refused("name its eye"):
        L.smoke(4201, "", **fk.kw(_tmp()))
    with refused("race's chain directory"):
        L.smoke(4201, "e2nb", **fk.kw(L.CHAIN_OUT))
    assert fk.calls == []                                            # nothing submitted by any refusal


def test_smoke_runs_the_real_chain_loop_at_its_tiny_shape():
    out, fk = _tmp(), FakeKaggle(seed=4201, seg_t=2000)
    c = L.smoke(4201, "e2nb", seg_t=2000, **fk.kw(out))
    assert c["verdict"] == "DONE" and len(fk.calls) == 2, c
    assert all(x["nofail"] == "1" and x["prefer"] == "kaggle" for x in fk.calls)
    assert all(x["est"] == L.SMOKE_EST_H for x in fk.calls)
    assert "seg_t=2000, total=4000" in fk.calls[0]["body"]           # NOT the race's 500k reaching the kernel
    assert "/carry_s4201_g0/checkpoint/ckpt_2000_0.ckpt" in fk.calls[1]["body"]
    compile(fk.calls[1]["body"], "smoke1", "exec")
    # a planted fault fails the smoke too (the same loop, not a copy)
    out3, fk3 = _tmp(), FakeKaggle(bad={0: "rc1"}, seed=4201, seg_t=2000)
    c3 = L.smoke(4201, "e2nb", seg_t=2000, **fk3.kw(out3))
    assert c3["verdict"] == "FAILED" and c3["failed_at"] == 0 and len(fk3.calls) == 1, c3


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
