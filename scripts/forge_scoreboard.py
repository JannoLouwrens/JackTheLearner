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
import math
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments.forge import Refused, load_round, source_yield, spent  # noqa: E402
from experiments.forge.metric import metric_hash  # noqa: E402
from experiments.harness.prereg import _committed_and_clean  # noqa: E402

ROUNDS = REPO / "experiments" / "forge" / "rounds"
ONE_NUMBER = REPO / "experiments" / "forge" / "one_number.json"
OUT = REPO / "docs" / "FORGE_SCOREBOARD.md"


def rule_line(spec: dict, rest: str) -> str:
    """The line of a round with nothing read. "Rule frozen" is said only of a spec
    whose own `status` begins FROZEN, or that has no `status` (r1, r1L, r1M predate
    the key: their commit was the freeze). Any other status is a draft."""
    st = spec.get("status")
    if st is None or str(st).startswith("FROZEN"):
        return f"Rule frozen; {rest}"
    return "**DRAFT — the rule is NOT frozen**; no seed may run from it and nothing has been read."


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
             if res.is_file() else rule_line(spec, "no run read yet.")), ""]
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


# A waiter that ran the reader (`r3_waiter`) appends ONE trailer when the reader
# exits non-zero: a blank line, this header, then the reader's stderr. It stays in
# the hashed text and is skipped only when parsing, and only with EMPTY stderr: a
# reader that wrote to stderr (a traceback) is not a read the board can show.
_TRAILER = re.compile(r"^# r3_waiter: reader rc=\d+ head=[0-9a-f]+ stderr:$")


def reader_lines(text: str) -> list:
    """The reader's own lines: the text minus at most one leading caller stamp and
    at most one trailing waiter trailer with nothing after it but blank lines."""
    lines = text.splitlines()
    lines = lines[1:] if lines and _STAMP.match(lines[0]) else lines
    hits = [i for i, ln in enumerate(lines) if _TRAILER.match(ln)]
    if len(hits) == 1 and all(not ln.strip() for ln in lines[hits[0] + 1:]):
        lines = lines[:hits[0]]
        while lines and not lines[-1].strip():
            lines.pop()
    return lines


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


# Round 3's reader (`r3_read`, J52) prints TWO parts, always both, in this order:
# "<part>: " + its JSON (indent 1, over several lines) or "<part>: REFUSED: why".
# Each part is read once by the reader; a later run prints the part already read
# as REFUSED, so one transcript can carry a read part beside a refused one.
_PARTS = ("rung M", "side line P7")
_PART = re.compile(r"^(rung M|side line P7):(?: (.*))?$")
_M_JUDGED = {"part", "status", "baseline_mean", "ruler", "zero_scored", "read_at", "entrants",
             "yardstick", "climbers", "means", "tiebreaks", "control_mean", "reasons", "spent"}
_M_KEYS = {"NOT HOME": {"part", "status", "home", "of"},
           "NOT JUDGED (ruler)": {"part", "status", "baseline_mean", "ruler", "zero_scored", "read_at"},
           "OK": _M_JUDGED, "STOPPED": _M_JUDGED}
_SIDE_READ = {"part", "status", "P7_mean", "against", "strictly_above", "P7_by_seed",
              "zero_scored", "read_at"}
_SIDE_KEYS = {"NOT HOME": {"part", "status", "home", "of"}, "PASSES": _SIDE_READ, "FAILS": _SIDE_READ}


def is_parts_read(text: str) -> bool:
    lines = reader_lines(text)
    return bool(lines) and bool(_PART.match(lines[0]))


def parts_read(text: str, spec: dict | None = None) -> dict:
    """Parse and check `r3_read`'s printed output -> {part: dict}. A refused part
    is {"status": "REFUSED", "why": ...}. Refuses: text outside a part, a part
    missing, twice or out of order, a part that is neither JSON nor REFUSED, keys
    other than its status's, and any reading the reader's own rule forbids (see
    `_check_m`, `_check_side`). With `spec`, also checks arms and seeds against it."""
    lines = reader_lines(text)
    chunks, cur = [], None
    for ln in lines:
        m = _PART.match(ln)
        if m:
            cur = [m.group(1), [m.group(2) or ""]]
            chunks.append(cur)
        elif cur is None:
            raise Refused(f"parts read: text before the first part ({ln[:40]!r})")
        elif ln and not ln[0] in " }]":
            raise Refused(f"parts read: a line that is neither a part nor its JSON ({ln[:40]!r})")
        else:
            cur[1].append(ln)
    if [c[0] for c in chunks] != list(_PARTS):
        raise Refused(f"parts read: parts {[c[0] for c in chunks]} are not {list(_PARTS)} "
                      "(the reader prints both, once each, in that order)")
    out = {}
    for name, body in chunks:
        if body[0].startswith("REFUSED:"):
            if any(b.strip() for b in body[1:]):
                raise Refused(f"parts read: {name} REFUSED with more text after it")
            out[name] = {"status": "REFUSED", "why": body[0][len("REFUSED:"):].strip()}
            continue
        try:
            d = json.loads("\n".join(body))
        except ValueError as e:
            raise Refused(f"parts read: {name} is neither REFUSED nor JSON ({e})") from e
        keys = (_M_KEYS if name == "rung M" else _SIDE_KEYS)
        if not isinstance(d, dict) or d.get("status") not in keys:
            raise Refused(f"parts read: {name} has an unknown status "
                          f"{d.get('status') if isinstance(d, dict) else d!r}")
        if set(d) != keys[d["status"]]:
            raise Refused(f"parts read: {name} status {d['status']!r} with keys {sorted(d)}"
                          + (" (no arm is read when the ruler fails)"
                             if d["status"] == "NOT JUDGED (ruler)" else ""))
        if d["part"] != ("M" if name == "rung M" else "side_S.P7"):
            raise Refused(f"parts read: {name} carries part {d['part']!r}")
        if d["status"] == "NOT HOME" and not 0 <= d["home"] < d["of"]:
            raise Refused(f"parts read: {name} NOT HOME with {d['home']} of {d['of']} home")
        (_check_m if name == "rung M" else _check_side)(d, spec)
        out[name] = d
    return out


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _check_m(d: dict, spec: dict | None) -> None:
    from experiments.forge import MAX_LONG
    from experiments.forge.r3_read import RULER_M
    st = d["status"]
    if st == "NOT HOME":
        return
    if d["ruler"] != RULER_M:
        raise Refused(f"rung M: ruler {d['ruler']} is not the frozen {RULER_M}")
    if st == "NOT JUDGED (ruler)":
        if not d["baseline_mean"] < RULER_M:
            raise Refused(f"rung M: NOT JUDGED but base {d['baseline_mean']:.4g} is not below "
                          f"the ruler {RULER_M}")
        return
    if not d["baseline_mean"] >= RULER_M:
        raise Refused(f"rung M: judged although base {d['baseline_mean']:.4g} is below the ruler {RULER_M}")
    cl, why, ins = d["climbers"], d["reasons"], d["entrants"]
    if st == "STOPPED" and cl:
        raise Refused("rung M: STOPPED (over budget) yet names climbers")
    if set(cl) != {c for c, w in why.items() if w == "CLIMBS"} or len(set(cl)) != len(cl):
        raise Refused(f"rung M: climbers {cl} disagree with the reasons marked CLIMBS")
    if set(why) != set(ins):
        raise Refused(f"rung M: reasons for {sorted(why)}, entrants {sorted(ins)}")
    k = min(MAX_LONG, math.ceil(len(ins) / 3))
    if len(cl) > k:
        raise Refused(f"rung M: {len(cl)} climbers, but the next rung is L: at most {k} of "
                      f"{len(ins)} entrants climb")
    if spec is None or st == "STOPPED":
        return
    base, twins = spec["baseline"], list(spec.get("twins", []))
    src = {c["id"]: c["source"] for c in spec["candidates"]}
    if not set(ins) <= set(src):
        raise Refused(f"rung M: entrants {ins} are not all candidates of the spec")
    ys = d["yardstick"]
    if ys is not None and src.get(ys) != "control":
        raise Refused(f"rung M: yardstick {ys!r} is not a control of the spec")
    want = {base, *twins, *ins, *([ys] if ys else [])}
    if set(d["means"]) != want:
        raise Refused(f"rung M: the read's arms {sorted(d['means'])} are not {sorted(want)}")
    if not _close(d["means"][base], d["baseline_mean"]):
        raise Refused(f"rung M: base mean {d['baseline_mean']} is not the read's mean for "
                      f"`{base}` {d['means'][base]}")


def _check_side(d: dict, spec: dict | None) -> None:
    from experiments.forge.r3_read import SIDE_AGAINST
    if d["status"] == "NOT HOME":
        return
    if set(d["against"]) != set(SIDE_AGAINST) or set(d["strictly_above"]) != set(SIDE_AGAINST):
        raise Refused(f"side line P7: compared with {sorted(d['against'])}, the rule names "
                      f"{sorted(SIDE_AGAINST)}")
    p7 = d["P7_mean"]
    for a, m in d["against"].items():
        if d["strictly_above"][a] != (p7 > m):
            raise Refused(f"side line P7: 'strictly above {a}' is {d['strictly_above'][a]} "
                          f"but P7 {p7:.4g} vs {m:.4g}")
    if (d["status"] == "PASSES") != all(d["strictly_above"].values()):
        raise Refused(f"side line P7: {d['status']} disagrees with strictly_above "
                      f"{d['strictly_above']} (passes iff above all three)")
    by = d["P7_by_seed"]
    if not by or not _close(sum(by.values()) / len(by), p7):
        raise Refused("side line P7: P7_mean is not the mean of its seeds")
    if spec is not None and sorted(int(s) for s in by) != sorted(spec["side_S"]["P7"]["seeds"]):
        raise Refused(f"side line P7: seeds {sorted(by)} are not the spec's "
                      f"{spec['side_S']['P7']['seeds']}")


# Round 4's reader (`r4_read`, ORDERS J64, ruling 264) prints ONE JSON a run: read "S"
# (ruler, then the locked climb(); a climb only BUYS a rerun) or read "rerun" (the climbers
# and the seat on fresh seeds; only this names an arm).
_RR_HEAD = {"S": {"read", "seat_mean", "ruler", "zero_scored", "status", "buys_rerun", "read_at"},
            "rerun": {"read", "means", "zero_scored", "kernel_hours_round", "over_budget",
                      "beside_paired_gap", "status", "better_than_the_seat", "read_at"}}
_RR_JUDGED = {"S": {"says", "climbers", "means", "late_meals", "reasons", "spent", "beside_paired_gap"},
              "rerun": {"p", "line"}}


def is_rerun_read(text: str) -> bool:
    try:
        d = json.loads("\n".join(reader_lines(text)))
    except ValueError:
        return False
    return isinstance(d, dict) and "read" in d


def rerun_read(text: str, spec: dict, bought: list | None = None) -> dict:
    """Parse and check one `r4_read` output. `bought` = the arms the S read before it sent to
    a rerun (None: no S read). Refuses what the reader could not have printed."""
    from experiments.forge.r4_power import ALPHA
    from experiments.forge.r4_read import RULER
    d = json.loads("\n".join(reader_lines(text)))
    kind, st = d["read"], d.get("status")
    if kind not in _RR_HEAD or st not in ("NOT HOME", "NOT JUDGED (ruler)", "OK", "STOPPED") \
            or (kind == "rerun" and st == "STOPPED"):
        raise Refused(f"r4 read: unknown read {kind!r} / status {st!r}")
    want = {"read", "status", "home", "of"} if st == "NOT HOME" else \
        _RR_HEAD[kind] | (_RR_JUDGED[kind] if st in ("OK", "STOPPED") else set())
    if set(d) != want:
        raise Refused(f"r4 read {kind}: status {st!r} with keys {sorted(d)}")
    if kind == "rerun" and not bought:
        raise Refused("r4 read: a rerun with no rung-S read before it that bought one")
    if st == "NOT HOME":
        if not 0 <= d["home"] < d["of"]:
            raise Refused(f"r4 read: NOT HOME with {d['home']} of {d['of']} home")
        return d
    base, src = spec["baseline"], {c["id"]: c["source"] for c in spec["candidates"]}
    seat = d["seat_mean"] if kind == "S" else d["means"].get(base, math.nan)
    if not (seat < RULER if st == "NOT JUDGED (ruler)" else seat >= RULER):
        raise Refused(f"r4 read {kind}: {st} with the seat at {seat:.4g}, ruler {RULER}")
    up = d["buys_rerun"] if kind == "S" else d["better_than_the_seat"]
    if kind == "S":
        if d["ruler"] != RULER:
            raise Refused(f"r4 read S: ruler {d['ruler']} is not the frozen {RULER}")
        if st != "OK":
            if up or d.get("climbers"):
                raise Refused(f"r4 read S: {st} yet arms climb or buy a rerun")
            return d
        m, cl, why = d["means"], d["climbers"], d["reasons"]
        if set(m) != {base, *spec["twins"], *src} or set(why) != set(src) or not _close(m[base], seat):
            raise Refused("r4 read S: its arms, reasons or seat mean are not the spec's")
        if cl != [c for c, w in why.items() if w == "CLIMBS"] or len(cl) > math.ceil(len(src) / 3):
            raise Refused(f"r4 read S: climbers {cl} disagree with the reasons, or are too many")
        ctrl = [m[c] for c in src if src[c] == "control"]
        for c in cl:
            if not m[c] > max(m[base], *(m[t] for t in spec["twins"]), *(ctrl if src[c] != "control" else [])):
                raise Refused(f"r4 read S: {c} climbs without beating the seat, its twin and plain variation")
        if up != [c for c in cl if src[c] != "control"]:
            raise Refused(f"r4 read S: buys a rerun for {up}, climbers {cl} (plain variation buys nothing)")
    else:
        m = d["means"]
        if set(m) != {base, *bought}:
            raise Refused(f"r4 read rerun: arms {sorted(m)}, rung S bought {sorted(bought)}")
        if d["over_budget"] != (d["kernel_hours_round"] > spec["budget"]["kernel_hours"]):
            raise Refused("r4 read rerun: over_budget disagrees with its own hours")
        if st != "OK":
            if up:
                raise Refused("r4 read rerun: NOT JUDGED yet names an arm")
            return d
        if set(d["p"]) != set(bought) or not _close(d["line"], ALPHA / len(bought)):
            raise Refused(f"r4 read rerun: the line {d['line']} is not {ALPHA} / {len(bought)} arms")
        if set(up) != {a for a, p in d["p"].items() if p <= d["line"]}:
            raise Refused(f"r4 read rerun: names {up}, but p {d['p']} against {d['line']}")
    gap = d["beside_paired_gap"]
    if set(gap) != set(m) - {base} or any(abs(g["mean"] - (m[a] - m[base])) > 1e-4 for a, g in gap.items()):
        raise Refused(f"r4 read {kind}: the paired gaps are not the means' differences")
    return d


# Round 5 (`r5_turned`, J64, ruling 282) judges two numbers of its own (meals, starvations), not
# `climb()`'s rate, and prints each seed's pair. So the board plays the frozen `judge()` on those
# pairs again and refuses a headline that does not follow from them.
def own_judge(spec: dict):
    if spec.get("own_judge") != "experiments.forge.r5_turned":
        raise Refused(f"unknown own_judge {spec.get('own_judge')!r}")
    from experiments.forge import r5_turned
    return r5_turned


def own_read(text: str, spec: dict) -> dict:
    J = own_judge(spec)
    try:
        d = json.loads("\n".join(reader_lines(text)))
        by = {a: {int(k): tuple(map(float, v)) for k, v in d[a].items()} for a in "TSX"}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise Refused(f"r5 read: not its reader's output ({e!r})") from e
    for a, seeds in (("T", J.SEEDS), ("S", J.SEEDS), ("X", J.TWIN)):
        if sorted(by[a]) != list(seeds) or any(len(v) != 2 or not all(math.isfinite(x) and x >= 0 for x in v)
                                               for v in by[a].values()):
            raise Refused(f"r5 read: arm {a} is not one (meals, starvations) pair on each frozen seed")
    want = J.judge(by["T"], by["S"], by["X"])
    if set(d) != {*want, *"TSX"}:
        raise Refused(f"r5 read: keys {sorted(d)}")
    for k, v in want.items():
        a, b = (x if isinstance(x, list) else [x] for x in (d[k], v))
        same = a == b if isinstance(v, (str, bool)) else (
            len(a) == len(b) and all(isinstance(x, (int, float)) and abs(x - y) < 1.5e-4 for x, y in zip(a, b)))
        if not same:
            raise Refused(f"r5 read: it prints {k} {d[k]!r}, its own seeds give {v!r}")
    return {**d, "by": by}


def render_own_round(round_dir: Path, spec: dict, *, require_committed: bool = True) -> list:
    """A round read by its own frozen judge (r5). One read; a second is refused by load_reads."""
    no = lambda why: [f"### {round_dir.name} — REFUSED", "", f"Not read: {why}", ""]  # noqa: E731
    if require_committed and not _committed_and_clean(round_dir / "spec.json"):
        return no("spec.json is not committed and clean in git")
    if (round_dir / "results.jsonl").exists():
        return no("rows in results.jsonl beside a round read by its own judge")
    try:
        J, reads = own_judge(spec), load_reads(round_dir)
    except (Refused, ValueError) as e:
        return no(e)
    arm, base = spec["candidates"][0], spec["baseline"]
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Baseline `{base}` · {J.T_DEC:,} decisions, the late half judged · {len(J.SEEDS)} fresh seeds paired, the twin "
           f"on {len(J.TWIN)} · priced {spec['priced_kernel_hours']} kernel-h · rule: `{spec['page']}`. \"Eats more\": meals "
           f"p ≤ {J.P_EACH:g} and no more starvations. \"Lives longer\": starvations p ≤ {J.P_EACH:g}, at most {J.RATIO:g} × "
           "the seat's, and no fewer meals. No plain-variation arm flew here, so this round cannot say whether "
           "its source beats plain variation.", ""]
    says = None
    for r in reads:
        tag = f"**Look {r['look']}, attempt {r['attempt']}** ({r['at']} UTC, reader output sha256 `{r['sha256'][:12]}`)"
        lines = reader_lines(r["text"])
        if lines[0].startswith("REFUSED:"):
            out += [f"{tag}: the reader REFUSED — {lines[0][len('REFUSED:'):].strip()}", "", f"Note: {r['note']}", ""]
            continue
        d = own_read(r["text"], spec)
        says, x = d["says"], d["by"]["X"]
        out += [f"{tag}: `{arm['id']}` **{says}**.", "",
                "| arm | seeds | late meals per 1k | late starvations per 100k | p, meals | p, starvations |",
                "|---|---|---|---|---|---|",
                f"| `{base}` | {len(J.SEEDS)} | {d['meals'][1]:.4g} | {d['starvations'][1]:.4g} | — | — |",
                f"| `{arm['id']}` ({arm['source']}) | {len(J.SEEDS)} | {d['meals'][0]:.4g} | {d['starvations'][0]:.4g} | "
                f"{d['p_meals']:.4g} | {d['p_starvations']:.4g} |",
                f"| `{spec['twin']['id']}` (twin, must fail: {'it did' if d['twin_fails'] else '**it did NOT**'}) | {len(J.TWIN)} | "
                f"{d['twin_meals']:.4g} | {sum(v[1] for v in x.values()) / len(x):.4g} | — | — |", ""]
        if says == "NOT SHOWN":
            out += ["Not shown is not \"no better\": the page misses a true gain of a tenth two times in three.", ""]
        out += ["```", *lines, "```", "", f"Note: {r['note']}", ""]
    if not reads:
        out += [rule_line(spec, "no run read yet."), ""]
    word = ("not read yet" if says is None else "no verdict (the twin did not fail)" if says.startswith("NOT READ")
            else "yes; the sitting rules the seat" if says.startswith(("EATS MORE", "LIVES LONGER")) else "**NO**")
    return out + ["| source | in | shown better than the seat? |", "|---|---|---|", f"| {arm['source']} | 1 | {word} |", ""]


def load_reads(round_dir: Path) -> list:
    """`reads.jsonl`: one row per time a continuation round's reader was run,
    carrying the reader's printed output VERBATIM and its sha256. The board
    re-hashes the text, so a hand-edited verdict is refused, not rendered.
    The reader prints and writes nothing; this file is the transcript."""
    p = round_dir / "reads.jsonl"
    if not p.is_file():
        return []
    sp = round_dir / "spec.json"
    own = json.loads(sp.read_text()) if sp.is_file() else {}
    own = own if "own_judge" in own else None
    rows, bought, own_seen = [], None, False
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
        if own is not None and not first.startswith("REFUSED:"):
            try:
                own_read(r["text"], own)
            except Refused as e:
                raise Refused(f"reads.jsonl line {n}: {e}") from e
            if own_seen:
                raise Refused(f"reads.jsonl line {n}: the round is read once")
            own_seen = True
        elif _PRIMARY1.match(first):
            second = lines[1]
            if not _PRIMARY2.match(second):
                raise Refused(f"reads.jsonl line {n}: PRIMARY 1 without PRIMARY 2 on the next line "
                              "(ruling 153: both primaries come from one command)")
        elif is_rerun_read(r["text"]):
            sp = round_dir / "spec.json"
            spec = json.loads(sp.read_text()) if sp.is_file() else {}
            if "rerun" not in spec:
                raise Refused(f"reads.jsonl line {n}: a rung-S / rerun read, but the round's rule has no rerun")
            try:
                d = rerun_read(r["text"], spec, bought)
            except Refused as e:
                raise Refused(f"reads.jsonl line {n}: {e}") from e
            if d["read"] == "S" and d["status"] != "NOT HOME":
                if bought is not None:
                    raise Refused(f"reads.jsonl line {n}: rung S read twice")
                bought = d["buys_rerun"]
        elif first.startswith("{"):
            try:
                ruler_read(r["text"])
            except Refused as e:
                raise Refused(f"reads.jsonl line {n}: {e}") from e
        elif _PART.match(first):
            sp = round_dir / "spec.json"
            try:
                parts_read(r["text"], json.loads(sp.read_text()) if sp.is_file() else None)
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
    if sp.is_file() and "own_judge" in (own := json.loads(sp.read_text())):
        return render_own_round(round_dir, own, require_committed=require_committed)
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
    if "rerun" in spec:
        if rows:
            return [f"### {round_dir.name} — REFUSED", "",
                    "Not read: rows in results.jsonl beside a round read by its own ruler reader — "
                    "the board's climb() applies no ruler, so it would rank arms the reader may not judge.", ""]
        return render_rerun_round(spec, reads)
    if spec.get("side_S") or any(is_parts_read(r["text"]) for r in reads):
        if rows:
            return [f"### {round_dir.name} — REFUSED", "",
                    "Not read: rows in results.jsonl beside a round read by its own ruler reader — "
                    "the board's climb() applies no ruler, so it would rank arms the reader may not judge.", ""]
        return render_parts_round(spec, reads)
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
        out += [rule_line(spec, "no rung read yet."), ""]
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
        out += [rule_line(spec, "no run read yet."), ""]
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


def render_parts_round(spec: dict, reads: list) -> list:
    """A rung-M round with a side line, read part by part by its own reader (r3).
    Rung M: ruler first, then the locked climb() on r2's S rows + M rows. Side
    line P7: passes iff strictly above B+K1, its lr-0 twin and C5 on r2's seeds.
    The source table is from the LAST read of each part; at M a source pays when
    one of its entrants climbs (to climb it must beat the yardstick, the control)."""
    from experiments.forge.r3_read import RULER_M
    src = {c["id"]: c["source"] for c in spec["candidates"]}
    base, twins = spec["baseline"], list(spec.get("twins", []))
    M, side = spec["rungs"]["M"], (spec.get("side_S") or {}).get("P7")
    bud = spec["budget"]
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Baseline `{base}` · outcome `{spec['outcome'].get('metric')}` (requires eating) · rung M "
           f"{M['decisions']:,} decisions × {len(M['seeds'])} seeds (entrants and yardstick named by "
           f"rung S = round 2's read, not re-run)"
           + (f" · side line `P7` {side['decisions']:,} × {len(side['seeds'])} seeds, against round 2's "
              "rows" if side else "")
           + f" · budget {bud['core_hours']:g} core-h, {bud['kernel_hours']:g} kernel-h · read by its own "
           f"reader, each part once, ruler first (base mean at M ≥ {RULER_M} or no arm is read).", ""]
    last_m = last_side = None
    for r in reads:
        tag = f"**Look {r['look']}, attempt {r['attempt']}** ({r['at']} UTC, reader output sha256 `{r['sha256'][:12]}`)"
        lines = reader_lines(r["text"])
        if not _PART.match(lines[0]):
            out += [f"{tag}: not this round's reader — shown verbatim.", "", "```", *lines, "```", ""]
            continue
        p = parts_read(r["text"], spec)
        out += [f"{tag}:", ""]
        d = p["rung M"]
        st = d["status"]
        if st == "REFUSED":
            out += [f"- Rung M: the reader REFUSED — {d['why']}"]
        elif st == "NOT HOME":
            out += [f"- Rung M: NOT HOME — {d['home']} of {d['of']} cells; nothing read."]
        elif st == "NOT JUDGED (ruler)":
            out += [f"- Rung M: **NOT JUDGED** — base `{base}` {d['baseline_mean']:.4g} is below the "
                    f"ruler {d['ruler']:.4g}; no arm was read."]
            last_m = d
        else:
            bm, m, tb = d["baseline_mean"], d["means"], d["tiebreaks"]
            cost = d["spent"]
            out += [f"- Rung M: ruler passed (base {bm:.4g} ≥ {d['ruler']:.4g}) → judged by `climb()`, "
                    f"**{st}**, {len(d['climbers'])} climb"
                    + (f": {', '.join(f'`{c}`' for c in d['climbers'])}" if d["climbers"] else "")
                    + (f". Yardstick `{d['yardstick']}` (control mean {d['control_mean']:.4g})"
                       if d["yardstick"] else "")
                    + f". Cost (rung S's actual + M, the reader's sum): {cost['kernel_hours']:.2f} of "
                    f"{bud['kernel_hours']:g} kernel-h.", ""]
            if st == "OK":
                out += ["| arm | source | mean | late meals a life (tiebreak) | vs baseline | result |",
                        "|---|---|---|---|---|---|",
                        f"| `{base}` | baseline | {bm:.4g} | {tb.get(base, 0):.4g} | — | the thing to beat |"]
                out += [f"| `{t}` | never trains | {m[t]:.4g} | {tb.get(t, 0):.4g} | {m[t] - bm:+.4g} | "
                        "the twin to beat |" for t in twins]
                out += [f"| `{c}` | {src[c]} | {m[c]:.4g} | {tb.get(c, 0):.4g} | {m[c] - bm:+.4g} | "
                        f"{d['reasons'][c]} |" for c in sorted(d["entrants"], key=lambda c: -m[c])]
                if d["yardstick"]:
                    y = d["yardstick"]
                    out.append(f"| `{y}` | control | {m[y]:.4g} | {tb.get(y, 0):.4g} | {m[y] - bm:+.4g} | "
                               "yardstick only |")
            if d["zero_scored"]:
                out += ["", "Scored 0 by the spec's crash line: " + "; ".join(d["zero_scored"])]
            last_m = d
        d = p["side line P7"]
        st = d["status"]
        if st == "REFUSED":
            out += [f"- Side line P7: the reader REFUSED — {d['why']}"]
        elif st == "NOT HOME":
            out += [f"- Side line P7: NOT HOME — {d['home']} of {d['of']} cells; nothing read."]
        else:
            vs = ", ".join(f"`{a}` {v:.4g}{' ✓' if d['strictly_above'][a] else ' ✗'}"
                           for a, v in d["against"].items())
            seeds = " ".join(f"{float(v):.2f}" for _, v in sorted(d["P7_by_seed"].items()))
            out += [f"- Side line P7: **{st}** — mean {d['P7_mean']:.4g} (per seed {seeds}) against "
                    f"round 2's {vs} (passes only strictly above all three)."]
            if d["zero_scored"]:
                out += ["  Scored 0: " + "; ".join(d["zero_scored"])]
            last_side = d
        out += ["", "```", *lines, "```", "", f"Note: {r['note']}", ""]
    if not reads:
        out += [rule_line(spec, "no part read yet."), ""]
    judged = last_m is not None and last_m["status"] == "OK"
    out += ["| source | in at M | climbed M | side line | paying at M (an entrant beat the yardstick)? |",
            "|---|---|---|---|---|"]
    srcs = sorted({src[c] for c in src} | ({side["source"]} if side else set()))
    for s in srcs:
        ins = [c for c in (last_m or {}).get("entrants", []) if src.get(c) == s] if judged else []
        up = [c for c in ins if c in last_m["climbers"]]
        sl = "—"
        if side and side["source"] == s:
            sl = "P7 " + (last_side["status"] if last_side else "not read yet")
        if s == "control":
            pay = "the yardstick"
        elif not judged:
            pay = "not read yet" if last_m is None else "no verdict (not judged)"
        elif not ins:
            pay = "no entrant"
        else:
            pay = "yes" if up else "**NO**"
        out.append(f"| {s} | {len(ins) if judged else '—'} | {len(up) if judged else '—'} | {sl} | {pay} |")
    return out + [""]


def render_rerun_round(spec: dict, reads: list) -> list:
    """A rung-S round whose climb names nothing and only buys a rerun on fresh seeds (r4).
    A source pays only when the RERUN names one of its arms (ruling 264)."""
    from experiments.forge.r4_read import RULER
    src = {c["id"]: c["source"] for c in spec["candidates"]}
    base, S, R, bud = spec["baseline"], spec["rungs"]["S"], spec["rerun"], spec["budget"]
    out = [f"### {spec['round']} — {spec['question']}", "",
           f"Baseline `{base}` · outcome `{spec['outcome'].get('metric')}` (requires eating) · rung S "
           f"{S['decisions']:,} decisions × {len(S['seeds'])} seeds · budget {bud['core_hours']:g} core-h, "
           f"{bud['kernel_hours']:g} kernel-h · read by its own reader, ruler first (base mean ≥ {RULER} or no "
           f"arm is read). **A climb names nothing**: it buys a rerun of the climber and `{base}` on "
           f"{len(R['seeds'])} fresh seeds, and only that test names an arm.", ""]
    s = rr = bought = None
    for r in reads:
        tag = f"**Look {r['look']}, attempt {r['attempt']}** ({r['at']} UTC, reader output sha256 `{r['sha256'][:12]}`)"
        lines = reader_lines(r["text"])
        note = [f"Note: {r['note']}", ""]
        if not is_rerun_read(r["text"]):
            out += [f"{tag}: not a read — shown verbatim.", "", "```", *lines, "```", "", *note]
            continue
        d = rerun_read(r["text"], spec, bought)
        st, name = d["status"], "Rung S" if d["read"] == "S" else "Rerun"
        if st == "NOT HOME":
            out += [f"{tag}: {name} NOT HOME — {d['home']} of {d['of']} cells; nothing read.", "", *note]
            continue
        if d["read"] == "S":
            s, bought = d, d["buys_rerun"]
        else:
            rr = d
        seat = d["seat_mean"] if d["read"] == "S" else d["means"][base]
        if st == "NOT JUDGED (ruler)":
            out += [f"{tag}: {name} **NOT JUDGED** — base `{base}` {seat:.4g} is below the ruler {RULER}; "
                    "no arm is judged.", ""]
        elif st == "STOPPED":
            out += [f"{tag}: {name} **STOPPED** — over budget ({d['spent']['kernel_hours']:.2f} of "
                    f"{bud['kernel_hours']:g} kernel-h); nothing is judged and no rerun is bought.", ""]
        else:
            m, gap = d["means"], d["beside_paired_gap"]
            if d["read"] == "S":
                verdict = (f"**worth a rerun, nothing named**: {', '.join(f'`{a}`' for a in bought)}" if bought
                           else f"**no new arm climbs**; `{base}` keeps the seat and the round is closed")
                out += [f"{tag}: Rung S, ruler passed (base {seat:.4g} ≥ {RULER}) → judged by `climb()`: {verdict}. "
                        f"Cost {d['spent']['kernel_hours']:.2f} of {bud['kernel_hours']:g} kernel-h.", ""]
                last, tb = {**d["reasons"], **{t: "the twin to beat" for t in spec["twins"]}}, d["late_meals"]
                head, val = "late meals a life (tiebreak)", {a: f"{tb[a]:.4g}" for a in m}
            else:
                named = d["better_than_the_seat"]
                verdict = (f"**better than the seat: {', '.join(f'`{a}`' for a in named)}**" if named else
                           f"**nothing named**; `{base}` keeps the seat")
                out += [f"{tag}: Rerun on {len(R['seeds'])} fresh seeds, judged on those alone: {verdict}. Cost of "
                        f"the whole round {d['kernel_hours_round']:g} of {bud['kernel_hours']:g} kernel-h"
                        + (" — **OVER BUDGET**" if d["over_budget"] else "") + ".", ""]
                last = {a: "NAMED" if a in named else "not named" for a in bought}
                head, val = f"p (named at ≤ {d['line']:.4g})", {a: f"{p:.4g}" for a, p in d["p"].items()}
            out += [f"| arm | source | mean | {head} | same-seed gap to base, 95 % (decides nothing) | result |",
                    "|---|---|---|---|---|---|",
                    f"| `{base}` | baseline | {m[base]:.4g} | {val.get(base, '—')} | — | the thing to beat |"]
            out += [f"| `{a}` | {src.get(a, 'never trains')} | {m[a]:.4g} | {val[a]} | {gap[a]['mean']:+.4f} "
                    f"({gap[a]['ci95'][0]:+.4f} to {gap[a]['ci95'][1]:+.4f}) | {last[a]} |"
                    for a in sorted(gap, key=lambda a: -m[a])]
            out.append("")
        if d["zero_scored"]:
            out += ["Scored 0 by the spec's crash line: " + "; ".join(map(str, d["zero_scored"])), ""]
        out += ["```", *lines, "```", "", *note]
    if not reads:
        out += [rule_line(spec, "no run read yet."), ""]
    out += ["| source | in | climbed S (buys a rerun) | named by the rerun | paying? |", "|---|---|---|---|---|"]
    for k in dict.fromkeys(src.values()):
        arms = [c for c in src if src[c] == k]
        up = [c for c in arms if s and c in s.get("climbers", [])]
        won = [c for c in arms if rr and c in rr["better_than_the_seat"]]
        if k == "control":
            pay = "the yardstick"
        elif s is None:
            pay = "not read yet"
        elif s["status"] != "OK" or (rr and rr["status"] != "OK"):
            pay = "no verdict (not judged)"
        elif up and rr is None:
            pay = "waits for the rerun"
        else:
            pay = "yes" if won else "**NO**"
        out.append(f"| {k} | {len(arms)} | {len(up)} | {len(won) if rr else '—'} | {pay} |")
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
