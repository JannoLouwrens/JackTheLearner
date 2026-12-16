#!/usr/bin/env python
"""Append one reader run to a continuation round's `reads.jsonl` — by script,
never retyped (FORGE.md F3: "when a reader runs, append its output to
`reads.jsonl` by script").

    python -m scripts.forge_append_read --round r1L --look 2 --attempt 1 \
        --file /data/jack-logs/forge/r1L/reads/look2.txt --note "..."
    python -m scripts.forge_scoreboard        # then re-render the board

The text is the file's bytes, verbatim; its sha256 is taken here. The row is
checked by the scoreboard's own `load_reads` (keys, hash, a reader's output,
look/attempt in order, two primaries together) on a scratch copy BEFORE the
real file is touched, so a row the board would refuse is never written.
`--at` defaults to the file's modification time (UTC): the moment the reader
wrote it. The script reads and writes nothing else.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from experiments.forge import Refused  # noqa: E402
from scripts.forge_scoreboard import ROUNDS, load_reads  # noqa: E402


def make_row(file: Path, look: int, attempt: int, note: str, at: str | None = None) -> dict:
    raw = file.read_bytes()
    try:
        text = raw.decode()
    except UnicodeDecodeError as e:
        raise Refused(f"{file}: not text ({e})") from e
    if not text.strip():
        raise Refused(f"{file}: empty — a reader that printed nothing is not a read")
    if not note.strip():
        raise Refused("--note is required (what the reader cannot say; 'none' if nothing)")
    if at is None:
        at = dt.datetime.fromtimestamp(file.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    return {"look": look, "attempt": attempt, "at": at, "file": str(file),
            "sha256": hashlib.sha256(raw).hexdigest(), "text": text, "note": note}


def append(round_dir: Path, row: dict) -> None:
    """Validate the round's reads WITH the new row on a scratch copy; write only if it passes."""
    reads = round_dir / "reads.jsonl"
    old = reads.read_text() if reads.is_file() else ""
    if old and not old.endswith("\n"):
        raise Refused(f"{reads}: last line has no newline (hand-edited?)")
    if any(json.loads(ln)["sha256"] == row["sha256"] for ln in old.splitlines() if ln.strip()):
        raise Refused(f"{row['file']}: this exact output is already in {reads}")
    new = old + json.dumps(row) + "\n"
    with tempfile.TemporaryDirectory(dir="/data/tmp" if Path("/data/tmp").is_dir() else None) as t:
        (Path(t) / "reads.jsonl").write_text(new)
        if (round_dir / "spec.json").is_file():   # checks that need the rule (arms, seeds)
            shutil.copy(round_dir / "spec.json", Path(t) / "spec.json")
        load_reads(Path(t))               # raises Refused on anything the board would refuse
    tmp = reads.with_suffix(".jsonl.tmp")
    tmp.write_text(new)
    shutil.move(str(tmp), str(reads))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--look", type=int, required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--at", default=None, help="'YYYY-MM-DD HH:MM' UTC; default = the file's mtime")
    a = ap.parse_args(argv)
    d = ROUNDS / a.round
    try:
        if not (d / "spec.json").is_file():
            raise Refused(f"no round {a.round!r} under {ROUNDS}")
        row = make_row(a.file, a.look, a.attempt, a.note, a.at)
        append(d, row)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    print(f"appended look {a.look} attempt {a.attempt} ({row['sha256'][:12]}) to {d / 'reads.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
