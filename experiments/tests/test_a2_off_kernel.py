"""J37 OPEN 1: A2-off's own repeat-1 kernel — overrides, parser, unit check, runner, kernel body.
Each pass carries a case that must fail (a repeat-2 leak, a wrong seed, a mis-counted axis)."""
import contextlib
import pathlib
import sys
import tempfile

from experiments.brain_a import a2_off as A
from experiments.brain_a import rows


@contextlib.contextmanager
def _raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _lines(first_step, envs=range(4), more=()):
    out = [f"Rank-0: policy_step={first_step}, reward_env_{i}={10.0 + i}" for i in envs]
    out += [f"Rank-0: policy_step={s}, reward_env_{i}={r}" for s, i, r in more]
    return "\n".join(out) + "\n"


def test_overrides_carry_the_preset_and_no_repeat2_leak():
    o = A.overrides(30)
    assert "env.action_repeat=1" in o and "algo.replay_ratio=1.0" in o
    assert "env.action_repeat=2" not in o and "algo.replay_ratio=0.5" not in o
    assert "algo.total_steps=200000" in o and "seed=30" in o
    assert "env.wrapper.task_name=swingup" in o and "env.wrapper.domain_name=cartpole" in o
    keys = [x.split("=")[0] for x in o]
    assert len(keys) == len(set(keys)), "Hydra refuses a key given twice"
    assert not any(x.startswith("algo.learning_starts=") for x in o)
    # everything else is rows.BASE byte for byte
    same = [b for b in rows.BASE if not b.startswith(("env.action_repeat=", "algo.replay_ratio="))]
    assert o[:len(same)] == same


def test_twin_takes_no_gradient_step_and_is_seed_30_only():
    o = A.overrides(30, twin=True)
    assert "algo.learning_starts=400000" in o
    with _raises(ValueError):
        A.overrides(31, twin=True)
    for bad in (0, 10, 33):
        with _raises(ValueError):
            A.overrides(bad)
    with _raises(ValueError):
        A.kernel_body(0)


def test_unit_check_wants_4000_for_all_envs_and_refuses_the_repeat2_count():
    assert A.unit_check("no episode yet\n") is None
    ok, why = A.unit_check(_lines(4000))
    assert ok, why
    assert not A.unit_check(_lines(2000))[0]          # what rows.py's repeat-2 axis would print
    assert not A.unit_check(_lines(4000, envs=range(3)))[0]
    assert not A.unit_check(_lines(1000))[0]


def test_env_step_equals_policy_step():
    eps = A.parse_episodes(_lines(4000, more=[(200000, 2, 812.5)]))
    assert eps[0] == (4000, 10.0, 0) and eps[-1] == (200000, 812.5, 2)
    # the scorer reads them on the same axis: the last line lands in the 200K window
    assert A.score([(s, r) for s, r, _ in eps], 200_000) == 812.5


def _fake(tmp_path, first):
    f = tmp_path / "fake_sheeprl.py"
    f.write_text("import time\n"
                 f"print({_lines(first, more=[(200000, 0, 800.0)])!r}, flush=True)\n"
                 "time.sleep(1)\n")
    return (sys.executable, str(f))


def test_runner_keeps_a_good_run_and_kills_a_miscounted_one():
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    good = A.run_one(30, False, str(tmp_path), "cpu", cmd_prefix=_fake(tmp_path, 4000))
    assert good["unit"]["ok"] and good["rc"] == 0 and good["episodes"][-1] == (200000, 800.0, 0)
    assert "env.action_repeat=1" in good["cmd"] and "fabric.accelerator=cpu" in good["cmd"]
    bad = A.run_one(31, False, str(tmp_path), "cpu", cmd_prefix=_fake(tmp_path, 2000))
    assert bad["unit"]["ok"] is False and bad["rc"] != 0     # killed before it finished


def test_rate_verdict_stops_only_above_3_t4_hours():
    # 2.1 T4-h pace (§2: 25.9 steps/s): 1 h -> 93,240 steps -> projects 2.15 h, runs on
    v = A.rate_verdict(3600, 93_240)
    assert not v["stop"] and abs(v["projected_s"] - 7722) < 1
    assert A.rate_verdict(3600, 66_667)["stop"] is False          # projects 2.99999 h
    assert A.rate_verdict(3600, 66_666)["stop"] is True           # projects 3.00002 h
    assert A.rate_verdict(3600, 0)["stop"] is True and A.rate_verdict(3600, 0)["projected_s"] is None


def _slow(tmp_path, first, sleep, flush=True):
    f = tmp_path / f"slow_{first}_{int(flush)}.py"
    head = f"print({_lines(first)!r}, flush={flush})\n" if first else ""
    f.write_text("import time\n" + head + f"time.sleep({sleep})\n")
    return (sys.executable, str(f))


def test_runner_applies_the_first_hour_rate_rule_itself():
    import time
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    t0 = time.time()        # nothing ended in the "first hour" (0.5 s here) -> projects inf -> stopped
    stuck = A.run_one(30, False, str(tmp_path), "cpu", cmd_prefix=_slow(tmp_path, 0, 30), rate_check_s=0.5)
    assert stuck["rate"]["stop"] and stuck["cut"] and time.time() - t0 < 15, stuck
    # 4,000 steps in 0.5 s projects 25 s: runs to its own end, rate written
    fast = A.run_one(30, False, str(tmp_path), "cpu", cmd_prefix=_slow(tmp_path, 4000, 2), rate_check_s=0.5)
    assert fast["rate"] and not fast["rate"]["stop"] and not fast["cut"] and fast["rc"] == 0, fast
    assert fast["rate"]["policy_step"] == 4000


def test_kernel_body_runs_one_seed_into_its_own_file():
    b = A.kernel_body(31)
    assert "[(31, False)]" in b and "'brain_a_a2off_s31.json'" in b
    assert "from experiments.brain_a.a2_off import run_one" in b
    t = A.kernel_body(30, twin=True)
    assert "[(30, True)]" in t and "'brain_a_a2off_s30_twin.json'" in t
    compile(b, "kernel", "exec")


def test_rate_check_sees_a_child_that_never_flushes():
    """sheeprl prints without flush (A2-off s30 was cut at 84,000 steps: the 1-h check read 0 from a
    block-buffered log). An unflushed 4,000-step child must still be seen and run on."""
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    r = A.run_one(30, False, str(tmp_path), "cpu", cmd_prefix=_slow(tmp_path, 4000, 2, flush=False),
                  rate_check_s=0.5)
    assert r["rate"] and r["rate"]["policy_step"] == 4000 and not r["cut"] and r["rc"] == 0, r


if __name__ == "__main__":
    for _n, _f in list(globals().items()):
        if _n.startswith("test_"):
            _f()
            print("PASS", _n)
