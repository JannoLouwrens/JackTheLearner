"""S48: T0.13 credits a key only when some joint change proves it moves the verdict.

Planted decorative keys beside real groups must stay flagged; LT.01's gate gives
the verdict it gave before its C2' label left it.
"""
import itertools

from experiments.tests import lt_01_null_floor as LT
from experiments.tests import t0_13_gates_are_live as T


def _classes(src, m, c=None):
    ns = {}
    exec(compile(src, "<gate>", "exec"), ns)
    return T._key_classes(ns["_check"], src, m, c or {"z": 0})


def test_de_morgan_group_is_slack_and_a_neighbour_is_not():
    k = _classes('''
_claim = lambda a, b: a > 0.5 and b > 0.5
def _check(m, c):
    m["junk"]
    return not _claim(m["a"], m["b"]) and m["ok"]
''',
                 {"a": 0.0, "b": 0.0, "junk": 1.0, "ok": True})
    assert k["redundant"] == ["m['a']", "m['b']"] and k["disarmed"] == ["m['junk']"], k


def test_guard_is_slack_label_picker_is_not():
    k = _classes('''
def _check(m, c):
    if m["food"] == 1.0 and m["fed"] != 1.0:
        return False
    m["label"] = "x" if m["picker"] > 0 else "y"
    return True
''', {"food": 1.0, "fed": 1.0, "picker": 1.0})
    assert k["redundant"] == ["m['food']"] and k["disarmed"] == ["m['picker']"], k


def test_empty_list_assertion_is_live_and_a_crash_is_no_evidence():
    k = _classes('def _check(m, c):\n    return m["bad"] == []\n', {"bad": []})
    assert not k["disarmed"], k
    k = _classes('def _check(m, c):\n    [x["n"] for x in m["rows"]]\n    return m["ok"]\n',
                 {"rows": [], "ok": True})
    assert k["disarmed"] == ["m['rows']"], k


def test_lt01_c2_reads_but_never_decides():
    one = ["free_finite", "burst_finite", "hang_finite", "adv_finite",
           "force_calib_ok", "hang_check_engaged"]
    c = {"oracle_finite": 1.0, "force_calib_ok": 1.0, "oracle_alive": 1.0,
         "oracle_platform": 0.0}
    seen = set()
    for non, adv, eng, out, hang in itertools.product(
            (0.0, 0.3), (0.0, 0.7), (0.0, 1.0), (0.5, 1.0), (0.0, 0.03, 0.2)):
        m = dict.fromkeys(one, 1.0) | {
            "nonladder_rise_ge_bar": non, "adv_ge_bar": adv, "adv_engaged": eng,
            "adv_outclimbed_null": out, "null_engaged_attempts": 0.0,
            "p_hang": hang, "platform_nonladder": 0.0}
        void = non == 0.0 and (eng != 0.0 or out < 1.0)
        got = LT._check(dict(m), c)
        assert (got is True) == (not void and hang == 0.03), (m, got)
        assert (got not in (True, False)) == void, (m, got)
        seen.add(LT.c2_branch(m))
    assert seen == {"G", "G-adv", "U"}


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
