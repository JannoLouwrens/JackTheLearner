"""J66 (docs/research/WORKING_BRAIN.md, gap 1): a saved life keeps ONE true diary.

Plumbing for any brain; nothing here learns, and no run uses it unless it calls it. The brain
saves and resumes itself by its own functions (B: `forge.r1_run._carry_save` / `_carry_load`;
A: its checkpoint + `unbroken_resume`); this wraps them with what neither has:

  * the diary's rows AT the save, in the saved life, so the life can move to another machine;
  * on resume the diary file is made to hold exactly those rows. Rows written after the save
    belong to decisions he will now live again: they go to `<diary>.unlived-<n>`, never deleted;
  * the world and its wrapper hold that one diary object again (a pickle leaves a stale copy);
  * a sha256 per file, checked before anything is loaded: a damaged life refuses, loudly.

    save(d, save_brain, diary)           save_brain(brain_dir)
    brain = resume(d, load_brain, diary_path, worlds)   worlds(brain) -> [JackEnv, ...]
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

MANIFEST = "life.json"
DIARY = "diary.jsonl"
BRAIN = "brain"


class CorruptLife(RuntimeError):
    pass


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(d: Path) -> dict:
    return {str(p.relative_to(d)): _sha(p) for p in sorted(d.rglob("*"))
            if p.is_file() and p.name != MANIFEST}


def _sync(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(d, save_brain, diary) -> Path:
    """Whole or not there: written beside `d`, on the disk before it is renamed, renamed last.
    The previous save survives a kill (tested); a power cut is what the syncs are for (not tested)."""
    d = Path(d)
    tmp, old = d.with_name(d.name + ".tmp"), d.with_name(d.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_brain(tmp / BRAIN)
    (tmp / DIARY).write_text("".join(e.to_json() + "\n" for e in diary.events), encoding="utf-8")
    (tmp / MANIFEST).write_text(json.dumps({"rows": len(diary.events), "sha256": _files(tmp)}))
    for p in (*tmp.rglob("*"), tmp):
        _sync(p)
    shutil.rmtree(old, ignore_errors=True)
    if d.exists():
        d.rename(old)
    tmp.rename(d)
    _sync(d.parent)
    shutil.rmtree(old, ignore_errors=True)
    return d


def check(d) -> dict:
    d = Path(d)
    if not (d / MANIFEST).is_file() and (d.with_name(d.name + ".old") / MANIFEST).is_file():
        d.with_name(d.name + ".old").rename(d)          # killed between save's two renames
    if not (d / MANIFEST).is_file():
        raise CorruptLife(f"{d} is not a whole saved life (no {MANIFEST})")
    m = json.loads((d / MANIFEST).read_text())
    now = _files(d)
    bad = sorted(k for k in set(now) | set(m["sha256"]) if now.get(k) != m["sha256"].get(k))
    if bad:
        raise CorruptLife(f"{d}: {bad} changed since the save")
    return m


def resume(d, load_brain, diary_path, worlds):
    """-> the brain, its worlds writing into the one diary at `diary_path`."""
    from EpisodicMemory import EpisodicMemory
    d, path = Path(d), Path(diary_path)
    m = check(d)
    saved = (d / DIARY).read_text(encoding="utf-8")
    if path.exists():
        there = path.read_text(encoding="utf-8")
        if not there.startswith(saved):
            raise CorruptLife(f"{path} is another life's diary: it does not begin with this "
                              f"life's {m['rows']} rows")
        if there != saved:
            n = 0
            while path.with_name(f"{path.name}.unlived-{n}").exists():
                n += 1
            path.with_name(f"{path.name}.unlived-{n}").write_text(there[len(saved):],
                                                                  encoding="utf-8")
    brain = load_brain(d / BRAIN)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(saved, encoding="utf-8")
    os.replace(tmp, path)
    diary = EpisodicMemory(path=path)
    if len(diary.events) != m["rows"]:
        raise CorruptLife(f"{path}: {len(diary.events)} rows read, {m['rows']} saved")
    for env in worlds(brain):
        env.diary = env.w.diary = diary
    return brain
