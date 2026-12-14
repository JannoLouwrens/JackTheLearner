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


def test_stamped_passes_guard_but_launch_still_refuses_unbuilt_chain():
    assert L.stamped(STAMPED)
    L.guard(3001, STAMPED)
    with refused("chain loop"):
        L.launch(3001, "HEAD", text=STAMPED)
    with refused("names no eye"):          # stamped but no eye named: refused, no default
        L.launch(3001, "HEAD", text=STAMPED.replace(b"**A-EYE: e2nb** (planted)\n", b""))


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


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
