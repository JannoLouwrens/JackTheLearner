"""The one number's rows must match the reads they cite (no retyped figure drifts).

The 2026-12-22 row quotes r3 rung M's base and twin means at 1M. This test
re-derives both from the read of record (`reads.jsonl` look 1, the waiter's
verbatim output) and checks the row says them to three digits. Plain runner:
`python -m tests.test_forge_one_number`.
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ONE = REPO / "experiments" / "forge" / "one_number.json"
R3_READS = REPO / "experiments" / "forge" / "rounds" / "r3" / "reads.jsonl"


def _r3_m():
    for line in R3_READS.read_text().splitlines():
        r = json.loads(line)
        if r["look"] == 1:
            text = r["text"]
            body = text.split("rung M:", 1)[1].split("side line P7:", 1)[0]
            return json.loads(body)
    raise AssertionError("r3 look 1 not on file")


def _first(s):
    return float(re.match(r"\s*([0-9.]+)", s).group(1))


def check(rows, m):
    row = [r for r in rows if r["date"] == "2026-12-22"]
    assert len(row) == 1, "exactly one 12-22 row"
    row = row[0]
    assert f"{_first(row['rate']):.3f}" == f"{m['baseline_mean']:.3f}", "rate != r3 base mean"
    tw = re.search(r"twin ([0-9.]+)", row["floor"]).group(1)
    assert f"{float(tw):.3f}" == f"{m['means']['B+K1-lr0']:.3f}", "floor != r3 twin mean"
    c5 = re.search(r"C5 ([0-9.]+)", row["floor"]).group(1)
    assert f"{float(c5):.3f}" == f"{m['means']['C5']:.3f}", "C5 != r3 control mean"
    assert "accc81cd751a" in row["source"], "source must cite the read's sha"


def test_row_matches_read():
    check(json.loads(ONE.read_text()), _r3_m())


def test_retyped_number_caught():
    rows = json.loads(ONE.read_text())
    m = _r3_m()
    for key, bad in (("rate", "0.819"), ("floor", "never-trains twin 0.019")):
        mut = [dict(r) for r in rows]
        r = [x for x in mut if x["date"] == "2026-12-22"][0]
        r[key] = re.sub(r"^[0-9.]+" if key == "rate" else r"never-trains twin [0-9.]+",
                        bad, r[key])
        try:
            check(mut, m)
        except AssertionError:
            continue
        raise AssertionError(f"mutant on {key} not caught")


def test_new_base_row_matches_round_5():
    from statistics import mean

    from experiments.forge import turned_base as B
    C = B.load()
    t, s = (B.numbers(C[a]) for a in "TS")
    row = [r for r in json.loads(ONE.read_text()) if r["date"] == "2027-01-02"][0]
    assert f"{_first(row['rate']):.3f}" == f"{mean(t['sustained']):.3f}"
    assert f"{mean(t['meals']):.2f} meals per 1k, {mean(t['starved']):.2f} starvations" in row["rate"]
    assert f"{mean(s['sustained']):.3f} ({mean(s['meals']):.2f} meals, {mean(s['starved']):.1f} starvations)" in row["floor"]


if __name__ == "__main__":
    for f in (test_row_matches_read, test_retyped_number_caught, test_new_base_row_matches_round_5):
        f()
        print("ok", f.__name__)
    print("ALL PASS")
