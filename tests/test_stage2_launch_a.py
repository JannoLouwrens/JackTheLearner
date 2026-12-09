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
STAMPED = DRAFT + b"\n**STATUS-A: FROZEN \xe2\x80\x94 Director sitting (planted).**\n"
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
    with refused("not built"):
        L.launch(3001, "HEAD", text=STAMPED)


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
    o0 = L.segment_overrides(3001, 0)
    assert "algo.total_steps=1000000" in o0 and "checkpoint.every=500000" in o0
    assert "+env.wrapper.world=s2" in o0 and not any(x.startswith("checkpoint.resume_from") for x in o0)
    with refused("checkpoint"):
        L.segment_overrides(3001, 1)
    o1 = L.segment_overrides(3001, 1, resume_from="/kaggle/input/x/ckpt.ckpt")
    assert "checkpoint.resume_from=/kaggle/input/x/ckpt.ckpt" in o1


def test_carry_source_refuses_what_kaggle_or_the_race_would_not_honour():
    ok = {"seed": 3001, "segment": 0, "kernel": "u/a-s2-3001-seg0", "status": "complete",
          "ckpt": "ckpt_500000_0.ckpt", "ckpt_step": 500_000}
    assert L.carry_source(3001, 0, None) == (None, None)
    assert L.carry_source(3001, 1, ok) == (["u/a-s2-3001-seg0"],
                                           "/kaggle/input/a-s2-3001-seg0/ckpt_500000_0.ckpt")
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


def test_real_prereg_at_head_is_unstamped_for_A():
    # today (12-09) A waits on J49; when a sitting stamps it, re-point this to a planted draft
    assert not L.stamped(L.prereg_at("HEAD"))


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
    print("ALL PASS")
