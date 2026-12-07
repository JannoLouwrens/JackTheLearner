#!/usr/bin/env python
"""Render docs/FORGE_SCOREBOARD.md from the forge's rounds (docs/FORGE.md, F1).

    python -m scripts.forge_scoreboard            # write the scoreboard
    python -m scripts.forge_scoreboard --check    # exit 1 if the file is stale
    python -m scripts.forge_scoreboard --dry      # a synthetic round, to stdout only

Reads `experiments/forge/rounds/<round>/{spec.json,results.jsonl[,long.json]}`
and `experiments/forge/one_number.json`. A pure function of those files: no
dates of its own, so `--check` is stable. `long.json` (optional, written after
rung L is judged by `experiments/harness`) is {candidate: "verdict text"}.
A continuation round's `reads.jsonl` (optional) is the transcript of each
time its reader ran: verbatim output + sha256, re-hashed here.
The synthetic round of `--dry` never reaches the real scoreboard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments.forge import Refused, load_round, source_yield, spent  # noqa: E402
from experiments.forge.metric import metric_hash  # noqa: E402

ROUNDS = REPO / "experiments" / "forge" / "rounds"
ONE_NUMBER = REPO / "experiments" / "forge" / "one_number.json"
OUT = REPO / "docs" / "FORGE_SCOREBOARD.md"


def render_continuation(round_dir: Path, *, require_committed: bool = True) -> list:
    """A continuation round (ruling 123): routed by rungs == {L}, not by the
    `parent` key (r2 is a rung-S round carrying `parent` as lineage). No
    ladder, so `load_round`/`source_yield` (judge-locked, S-rung rules) cannot
    read it. Shown as its frozen rule; its rows are read by its own reader,
    never by the ladder's yield."""
    from experiments.forge import _committed_and_clean
    from experiments.forge.continuation import validate_round
    sp = round_dir / "spec.json"
    try:
        if require_committed and not _committed_and_clean(sp):
            raise Refused(f"{sp} is not committed and clean in git")
        spec = json.loads(sp.read_text())
        validate_round(spec)
    except Refused as e:
        return [f"### {round_dir.name} — REFUSED", "", f"Not read: {e}", ""]
    bud, L, par = spec["budget"], spec["rungs"]["L"], spec["parent"]
    pr = spec["outcome"].get("primary", {})
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Continuation of `{par['round']}` (lock `{par['lock']}`; control: {par['control_source']}). "
           f"Baseline `{spec['baseline']}` · rung L {L['decisions']:,} decisions × {len(L['seeds'])} seeds"
           f" · candidates {', '.join(c['id'] for c in spec['candidates'])} · budget "
           f"{bud['core_hours']:g} core-h, {bud['kernel_hours']:g} kernel-h", ""]
    if pr:
        out += [f"Primary: {pr.get('a')} against {pr.get('b')} by `harness.compare`, "
                f"W = {pr.get('W')}, T = {pr.get('T'):,}.", ""]
    reads = render_reads(round_dir)
    if reads:
        return out + reads
    res = round_dir / "results.jsonl"
    out += [("Rows present; the verdict is its own reader's, not this board's."
             if res.is_file() else "Rule frozen; no run read yet."), ""]
    return out


_PRIMARY = re.compile(r"^PRIMARY (\S+) vs (\S+): (\S+) at look (\d+)\s+p1 (\S+)\s+p2 (\S+)")
_BESIDE = re.compile(r"^\s+(\S+)\s+rung-M late-half rate mean (\S+)\s+(.*)$")
# The two-primary output of `r1L_late_read` (ruling 153: look 2 of the frozen
# log-rank AND Test A, printed by ONE command so neither is chosen on the other).
_PRIMARY1 = re.compile(r"^PRIMARY 1 \(frozen log-rank\) (\S+) vs (\S+): (\S+) at look (\d+)\s+p1 (\S+)\s+p2 (\S+)")
_PRIMARY2 = re.compile(r"^PRIMARY 2 \(r1L_late, Test A\) (\S+) vs (\S+) on (\S+): (.+?)\s+"
                       r"keepers (\d+)/(\d+) vs (\d+)/(\d+)\s+Boschloo p (\S+) \(alpha (\S+)\)")
_LATE = re.compile(r"^\s+(\S+)\s+late_rate ((?:\d\.\d\d ?)+)$")
_SANITY = re.compile(r"^\s+sanity \(decides nothing\): (.*)$")
# A harness check's reader (`check2_read`, ORDERS J35): it judges the JUDGE
# (a never-trains copy told from a learner), scores no candidate.
_CHECK = re.compile(r"^CHECK #(\d+) (\S+) vs (\S+): (\S+) at look (\d+)\s+p1 (\S+)\s+\((.*)\)\s+-> (PASS|FAILED)$")
# One leading UTC stamp the CALLER's wrapper wrote (`date -u +%FT%TZ; reader`)
# is allowed; it stays in the hashed text and is skipped only when parsing.
_STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
READ_KEYS = {"look", "attempt", "at", "file", "sha256", "text", "note"}


def reader_lines(text: str) -> list:
    """The reader's own lines: the text minus at most one leading caller stamp."""
    lines = text.splitlines()
    return lines[1:] if lines and _STAMP.match(lines[0]) else lines


# A ruler reader's JSON (`r2_read`, ORDERS J43): the ruler is applied FIRST —
# base below it -> NOT JUDGED and no arm read; only then the locked climb().
_RULER_KEYS = {"OK": {"status", "baseline_mean", "climbers", "means", "control_mean", "reasons"},
               "STOPPED": {"status", "baseline_mean", "climbers", "means", "control_mean", "reasons"},
               "NOT JUDGED (ruler)": {"status", "baseline_mean", "ruler"},
               "INCOMPLETE": {"status", "baseline_n", "rows"}}


def ruler_read(text: str) -> dict:
    """Parse and check a ruler reader's JSON output. Refuses: not JSON, an
    unknown status, keys other than that status's, a climber list (or any arm
    reading) beside NOT JUDGED, a NOT JUDGED whose base is not below its ruler,
    a judged read whose base is below the reader's ruler, a climber whose
    reason is not CLIMBS (or a CLIMBS not in the list), a climber over budget."""
    from experiments.forge.r2_read import RULER
    try:
        d = json.loads("\n".join(reader_lines(text)))
    except ValueError as e:
        raise Refused(f"ruler read is not JSON ({e})") from e
    if not isinstance(d, dict) or d.get("status") not in _RULER_KEYS:
        raise Refused(f"ruler read: unknown status {d.get('status') if isinstance(d, dict) else d!r}")
    st = d["status"]
    if set(d) != _RULER_KEYS[st]:
        extra = sorted(set(d) - _RULER_KEYS[st])
        raise Refused(f"ruler read: status {st!r} with keys {sorted(d)}"
                      + (f" — {extra} beside {st} (no arm is read when the ruler fails)"
                         if st == "NOT JUDGED (ruler)" and extra else ""))
    if st == "NOT JUDGED (ruler)" and not d["baseline_mean"] < d["ruler"]:
        raise Refused(f"ruler read: NOT JUDGED but base {d['baseline_mean']:.4g} is not below "
                      f"the ruler {d['ruler']:.4g}")
    if st in ("OK", "STOPPED"):
        if not d["baseline_mean"] >= RULER:
            raise Refused(f"ruler read: judged although base {d['baseline_mean']:.4g} is below "
                          f"the ruler {RULER}")
        cl, why = d["climbers"], d["reasons"]
        if st == "STOPPED" and cl:
            raise Refused("ruler read: STOPPED (over budget) yet names climbers")
        if set(cl) != {c for c, w in why.items() if w == "CLIMBS"} or len(set(cl)) != len(cl):
            raise Refused(f"ruler read: climbers {cl} disagree with the reasons marked CLIMBS")
        if not set(why) <= set(d["means"]):
            raise Refused("ruler read: a reason for an arm with no mean")
    return d


def load_reads(round_dir: Path) -> list:
    """`reads.jsonl`: one row per time a continuation round's reader was run,
    carrying the reader's printed output VERBATIM and its sha256. The board
    re-hashes the text, so a hand-edited verdict is refused, not rendered.
    The reader prints and writes nothing; this file is the transcript."""
    p = round_dir / "reads.jsonl"
    if not p.is_file():
        return []
    rows = []
    for n, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if set(r) != READ_KEYS:
            raise Refused(f"reads.jsonl line {n}: keys {sorted(r)} are not {sorted(READ_KEYS)}")
        if hashlib.sha256(r["text"].encode()).hexdigest() != r["sha256"]:
            raise Refused(f"reads.jsonl line {n}: the text does not hash to its sha256 (edited by hand?)")
        lines = reader_lines(r["text"]) + ["", ""]
        first = lines[0]
        cm = _CHECK.match(first)
        if cm and (cm.group(4) == "A_DIFFERS") != (cm.group(8) == "PASS"):
            raise Refused(f"reads.jsonl line {n}: check verdict {cm.group(4)} with {cm.group(8)} "
                          "(the reader passes iff A_DIFFERS)")
        if _PRIMARY1.match(first):
            second = lines[1]
            if not _PRIMARY2.match(second):
                raise Refused(f"reads.jsonl line {n}: PRIMARY 1 without PRIMARY 2 on the next line "
                              "(ruling 153: both primaries come from one command)")
        elif first.startswith("{"):
            try:
                ruler_read(r["text"])
            except Refused as e:
                raise Refused(f"reads.jsonl line {n}: {e}") from e
        elif not (first.startswith("REFUSED:") or _PRIMARY.match(first) or cm):
            raise Refused(f"reads.jsonl line {n}: not a reader's output (first line {first[:40]!r})")
        rows.append(r)
    keys = [(r["look"], r["attempt"]) for r in rows]
    if len(set(keys)) != len(keys) or keys != sorted(keys):
        raise Refused("reads.jsonl: (look, attempt) repeated or out of order")
    return rows


def render_reads(round_dir: Path) -> list:
    try:
        rows = load_reads(round_dir)
    except (Refused, ValueError) as e:
        return [f"Reads NOT shown — refused: {e}", ""]
    out = []
    for r in rows:
        lines = reader_lines(r["text"])
        tag = f"**Look {r['look']}, attempt {r['attempt']}** ({r['at']} UTC, reader output sha256 `{r['sha256'][:12]}`)"
        m = _PRIMARY.match(lines[0])
        cm = _CHECK.match(lines[0])
        if _PRIMARY1.match(lines[0]):
            out += render_two_primaries(tag, lines)
        elif cm:
            k, a, b, verdict, look, p1, detail, res = cm.groups()
            out += [f"{tag}: harness check #{k}, {a} against {b} — **{verdict}** at look {look}, "
                    f"p1 {p1} → check **{res}**. This judges the judge (can it tell a never-trains "
                    "copy from a learner?); it scores no candidate and moves no rung.", "",
                    "```", *r["text"].splitlines(), "```", ""]
        elif not m:
            out += [f"{tag}: the reader REFUSED — {lines[0][len('REFUSED:'):].strip()}", ""]
        else:
            a, b, verdict, _, p1, _ = m.groups()
            out += [f"{tag}: primary {a} against {b} — **{verdict}**, p1 {p1}. "
                    "This is the round's only verdict; the rate below decides nothing.", "",
                    "| arm | rung-M late-half sustained rate, mean (beside, decides nothing) | per seed |",
                    "|---|---|---|"]
            out += [f"| `{bm.group(1)}` | {bm.group(2)} | {bm.group(3)} |"
                    for bm in map(_BESIDE.match, lines[1:]) if bm]
            out.append("")
            out += ["```", *lines, "```", ""]
        out += [f"Note: {r['note']}", ""]
    return out


def render_two_primaries(tag: str, lines: list) -> list:
    """`r1L_late_read`'s output: two verdicts, the late rate per seed, a sanity line."""
    a, b, v1, look, p1, p2 = _PRIMARY1.match(lines[0]).groups()
    _, _, seeds, v2, ka, na, kb, nb, p, alpha = _PRIMARY2.match(lines[1]).groups()
    out = [f"{tag}: two primaries from one command (ruling 153).", "",
           f"- Primary 1, frozen log-rank, {a} against {b}: **{v1}** at look {look}, p1 {p1}, p2 {p2}.",
           f"- Primary 2, Test A (late keepers, rate ≥ 0.5), seeds {seeds} only: **{v2}** — "
           f"keepers {ka}/{na} vs {kb}/{nb}, Boschloo p {p} (alpha {alpha}).", ""]
    late = [lm for lm in map(_LATE.match, lines[2:]) if lm]
    if late:
        out += [f"| arm | late-half sustained rate per seed, {seeds} (Test A counts the runs ≥ 0.5) |",
                "|---|---|"]
        out += [f"| `{lm.group(1)}` | {lm.group(2).strip()} |" for lm in late]
        out.append("")
    sanity = [sm.group(1) for sm in map(_SANITY.match, lines[2:]) if sm]
    if sanity:
        out += [f"Sanity, decides nothing: {sanity[0]}.", ""]
    return out + ["```", *lines, "```", ""]


def render_round(round_dir: Path, *, require_committed: bool = True) -> list:
    sp = round_dir / "spec.json"
    if sp.is_file() and set(json.loads(sp.read_text()).get("rungs", {})) == {"L"}:
        return render_continuation(round_dir, require_committed=require_committed)
    try:
        spec, rows = load_round(round_dir, require_committed=require_committed)
        y = source_yield(spec, rows)
    except Refused as e:
        return [f"### {round_dir.name} — REFUSED", "", f"Not read: {e}", ""]
    try:
        reads = load_reads(round_dir)
    except (Refused, ValueError) as e:
        return [f"### {round_dir.name} — REFUSED", "", f"Reads not read: {e}", ""]
    rr = [r for r in reads if reader_lines(r["text"])[:1] and reader_lines(r["text"])[0].startswith("{")]
    if rr:
        if rows:
            return [f"### {round_dir.name} — REFUSED", "",
                    "Not read: rows in results.jsonl beside a ruler reader's read — the board's "
                    "climb() applies no ruler, so it would rank arms the reader may not judge.", ""]
        return render_ruler_round(spec, reads)
    cost, bud = spent(rows), spec["budget"]
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Baseline `{spec['baseline']}` · outcome `{spec['outcome'].get('metric')}` "
           f"(requires eating) · cost {cost['core_hours']:.2f} of {bud['core_hours']:g} core-h, "
           f"{cost['kernel_hours']:.2f} of {bud['kernel_hours']:g} kernel-h", ""]
    if not y["rungs"]:
        out += ["Rule frozen; no rung read yet.", ""]
    for rung, got in y["rungs"].items():
        size = spec["rungs"][rung]
        head = (f"**Rung {rung}** ({size['decisions']:,} decisions × {len(size['seeds'])} seeds): "
                f"{len(got.entrants)} in, {len(got.climbers)} climb")
        if got.status != "OK":
            out += [head + f" — **{got.status}: over budget, the round stops.**", ""]
            continue
        base = got.means.get(spec["baseline"])
        out += [head + f". Baseline {base:.4g}; plain variation (control mean) "
                f"{got.control_mean:.4g}.", "",
                "| arm | source | mean | tiebreak | runs lost | vs baseline | result |",
                "|---|---|---|---|---|---|---|"]
        src = {c["id"]: c["source"] for c in spec["candidates"]}
        lost = {}
        for r in rows:
            if r.get("rung") == rung and r.get("status", "ok") != "ok":
                lost[r["arm"]] = lost.get(r["arm"], 0) + 1

        def line(c, source, result):
            m, tb = got.means.get(c), got.tiebreaks.get(c)
            return (f"| `{c}` | {source} | {'—' if m is None else f'{m:.4g}'} | "
                    f"{'—' if tb is None else f'{tb:.4g}'} | {lost.get(c, 0)} | "
                    f"{'—' if m is None else f'{m - base:+.4g}'} | {result} |")
        out.append(line(spec["baseline"], "baseline", "the thing to beat"))
        out += [line(t, "never trains", "the twin to beat") for t in spec["twins"]]
        for c in sorted(got.entrants, key=lambda c: (-got.means.get(c, float("-inf")),
                                                     -got.tiebreaks.get(c, 0.0))):
            why = got.reasons[c]
            pair = (got.means.get(c), got.tiebreaks.get(c))
            if "equal on the score at the cut" in why and sum(
                    (got.means.get(x), got.tiebreaks.get(x)) == pair for x in got.entrants) == 1:
                why = f"not in the top third (first below the cut, {pair[0]:.4g})"  # tied with nobody
            out.append(line(c, src[c], why))
        if got.yardstick:
            out.append(line(got.yardstick, "control", "yardstick only"))
        tb_name = spec["outcome"].get("tiebreak")
        out += ["", f"Mean = the outcome over the rung's seeds; a lost run (crash, cut, missing) "
                    f"counts 0. Tiebreak{': ' + tb_name if tb_name else ' (none in this rule): 0'}.", ""]
    long_path = round_dir / "long.json"
    if long_path.is_file():
        out += ["**Rung L** (through `experiments/harness`):", ""]
        out += [f"- `{c}`: {v}" for c, v in sorted(json.loads(long_path.read_text()).items())]
        out.append("")
    out += ["| source | in | reached M | reached L | paying (beats plain variation's yield)? |",
            "|---|---|---|---|---|"]
    word = {None: "not read yet", True: "yes", False: "**NO**"}
    for s, t in y["sources"].items():
        out.append(f"| {s} | {t['in']} | {t['M']} | {t['L']} | "
                   f"{'the yardstick' if s == 'control' else word[t['paying']]} |")
    return out + [""]


def render_ruler_round(spec: dict, reads: list) -> list:
    """A rung-S round read by its own ruler reader (r2). Its rows live only in
    the reader's verbatim output; the source table is computed from the LAST
    read by `source_yield`'s rule (share climbing strictly above control's)."""
    from experiments.forge.r2_read import RULER
    src = {c["id"]: c["source"] for c in spec["candidates"]}
    base, twins = spec["baseline"], list(spec.get("twins", []))
    S = spec["rungs"]["S"]
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Baseline `{base}` · outcome `{spec['outcome'].get('metric')}` (requires eating) · rung S "
           f"{S['decisions']:,} decisions × {len(S['seeds'])} seeds · budget {spec['budget']['core_hours']:g} "
           f"core-h, {spec['budget']['kernel_hours']:g} kernel-h · read by its own reader, ruler first "
           f"(base mean ≥ {RULER} or no arm is read).", ""]
    last = None
    for r in reads:
        tag = f"**Look {r['look']}, attempt {r['attempt']}** ({r['at']} UTC, reader output sha256 `{r['sha256'][:12]}`)"
        lines = reader_lines(r["text"])
        if not lines[0].startswith("{"):
            out += [f"{tag}: not a ruler read — shown verbatim.", "", "```", *lines, "```", ""]
            continue
        d = ruler_read(r["text"])
        st = d["status"]
        if st == "NOT JUDGED (ruler)":
            out += [f"{tag}: **NOT JUDGED** — base `{base}` {d['baseline_mean']:.4g} is below the ruler "
                    f"{d['ruler']:.4g}; no arm was read.", ""]
        elif st == "INCOMPLETE":
            out += [f"{tag}: **INCOMPLETE** — {d['baseline_n']} base runs of {len(S['seeds'])}, "
                    f"{d['rows']} rows; nothing judged.", ""]
        else:
            arms = set(d["means"])
            want = {base, *twins, *src}
            if arms != want:
                return out + [f"{tag}: REFUSED — the read's arms {sorted(arms)} are not the spec's "
                              f"{sorted(want)}.", ""]
            if d["means"][base] != d["baseline_mean"]:
                return out + [f"{tag}: REFUSED — base mean {d['baseline_mean']} is not the read's "
                              f"mean for `{base}` {d['means'][base]}.", ""]
            bm, m = d["baseline_mean"], d["means"]
            out += [f"{tag}: ruler passed (base {bm:.4g} ≥ {RULER}) → judged by `climb()`, "
                    f"**{st}**, {len(d['climbers'])} climb"
                    + (f": {', '.join(f'`{c}`' for c in d['climbers'])}" if d["climbers"] else "")
                    + f". Plain variation (control mean) {d['control_mean']:.4g}.", "",
                    "| arm | source | mean | vs baseline | result |", "|---|---|---|---|---|",
                    f"| `{base}` | baseline | {bm:.4g} | — | the thing to beat |"]
            out += [f"| `{t}` | never trains | {m[t]:.4g} | {m[t] - bm:+.4g} | the twin to beat |"
                    for t in twins]
            out += [f"| `{c}` | {src[c]} | {m[c]:.4g} | {m[c] - bm:+.4g} | {d['reasons'].get(c, '—')} |"
                    for c in sorted(src, key=lambda c: -m[c])]
            out.append("")
            last = d
        out += ["```", *lines, "```", "", f"Note: {r['note']}", ""]
    if not reads:
        out += ["Rule frozen; no run read yet.", ""]
    out += ["| source | in | climbed S | reached L | paying (beats plain variation's yield)? |",
            "|---|---|---|---|---|"]
    table = {}
    for c, s in src.items():
        t = table.setdefault(s, {"in": 0, "S": 0})
        t["in"] += 1
        t["S"] += bool(last and c in last["climbers"])
    ctrl = table.get("control")
    for s, t in table.items():
        if s == "control":
            pay = "the yardstick"
        elif not (last and last["status"] == "OK" and ctrl):
            pay = "not read yet"
        else:
            pay = "yes" if t["S"] / t["in"] > ctrl["S"] / ctrl["in"] else "**NO**"
        out.append(f"| {s} | {t['in']} | {t['S']} | 0 | {pay} |")
    return out + [""]


def render(rounds_dir: Path = ROUNDS, one_number: Path = ONE_NUMBER, *,
           require_committed: bool = True) -> str:
    out = ["# FORGE SCOREBOARD — what the lab's rounds found, and what they cost", "",
           "Written by `scripts/forge_scoreboard.py`; do not edit by hand. Rungs S and M only "
           "decide who climbs. Only rung L, through `experiments/harness`, says anything about Jack.",
           "", "## The one number", "",
           "The current baseline's sustained-life rate at the entry rung, beside its floor.", ""]
    readings = json.loads(one_number.read_text()) if one_number.is_file() else []
    if readings:
        out += ["| date | baseline | sustained-life rate | floor | source |", "|---|---|---|---|---|"]
        out += [f"| {r['date']} | {r['baseline']} | {r['rate']} | {r['floor']} | {r['source']} |"
                for r in readings]
    else:
        out.append("No reading yet.")
    out += ["", "## Rounds", ""]
    dirs = sorted(d for d in rounds_dir.iterdir() if d.is_dir()) if rounds_dir.is_dir() else []
    if not dirs:
        out += ["No round has been frozen yet.", ""]
    for d in dirs:
        out += render_round(d, require_committed=require_committed)
    return "\n".join(out).rstrip() + "\n"


def synthetic_round(root: Path) -> Path:
    """A planted round: one winner, one null, one control. For --dry and the tests."""
    h = metric_hash()
    spec = {"round": "dry", "question": "SYNTHETIC — planted numbers, not a result",
            "baseline": "base", "twins": ["base-lr0"],
            "candidates": [
                {"id": "winner", "source": "published", "prior": "planted", "twin": "base-lr0"},
                {"id": "null", "source": "inventor", "prior": "planted", "twin": "base-lr0"},
                {"id": "ctl", "source": "control", "prior": "plain variation", "twin": "base-lr0"}],
            "rungs": {"S": {"decisions": 50_000, "seeds": [1, 2, 3]},
                      "M": {"decisions": 300_000, "seeds": [11, 12, 13, 14, 15]}},
            "outcome": {"metric": "sustained_rate", "requires_eating": True, "metric_sha256": h},
            "budget": {"core_hours": 10, "kernel_hours": 10}}
    score = {"winner": 0.6, "null": 0.1, "ctl": 0.1, "base": 0.1, "base-lr0": 0.05}
    rows = [dict(arm=a, rung="S", seed=s, score=v, core_hours=0.1, kernel_hours=0.0,
                 metric_sha256=h) for a, v in score.items() for s in (1, 2, 3)]
    d = root / "dry"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.dry:
        with tempfile.TemporaryDirectory(dir="/data/tmp" if Path("/data/tmp").is_dir() else None) as t:
            print(render(synthetic_round(Path(t)), Path(t) / "none.json", require_committed=False))
        return 0
    text = render()
    if a.check:
        ok = OUT.is_file() and OUT.read_text() == text
        print("FORGE_SCOREBOARD.md is current" if ok else "FORGE_SCOREBOARD.md is STALE")
        return 0 if ok else 1
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
