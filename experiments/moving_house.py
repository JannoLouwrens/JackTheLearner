"""J66 (docs/research/WORKING_BRAIN.md, "move house"): the hand-over. One file holds the whole creature, and a clean
process that has only this repo and that file can wake him and let him live on.

Plumbing (ruling 248: brain B is a tool here, no seat moves, nothing here learns). `any_moment` can move him only for a
caller who still knows how he was made: his world's options, his normaliser's, his learner's class, his reset rule. The
person who is handed Jack knows none of that, so here all of it is read from his own save.

    python -m experiments.moving_house pack HOME jack.life          a stopped home -> one file; prints its sha256
    python -m experiments.moving_house live jack.life HOME          unpack if HOME is not there yet, wake, live
           [--until N] [--every S] [--sha SHA256] [--anyway]        Ctrl-C: finish the round, save, stop

Refused, loudly: a home whose memory does not match its save, a file that is damaged or lacks a part, a home where
somebody already lives, library versions other than those he was saved under (`--anyway` tries).
NOT made safe: his save holds Python pickles, so waking a file runs what is in it. Only open a file you trust; the
sha256 says it is the one that was sent, not that the sender meant well. Nothing stops two copies living at once."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import pickle
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from experiments import any_moment as am
from experiments import living_brain as LB

REPO, CARD, FORMAT = Path(__file__).resolve().parent.parent, "card.json", 1


def _made_with() -> dict:
    from experiments.brain_b import versions
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {"versions": versions(), "code": git("rev-parse", "HEAD") or None, "chip": platform.machine()}


class _Hashed(io.RawIOBase):
    """Reads through `f`, at most n bytes, and keeps their sha256."""

    def __init__(self, f, n):
        self.f, self.left, self.sha = f, n, hashlib.sha256()

    def read(self, k=-1):
        b = self.f.read(self.left if k is None or k < 0 else min(k, self.left))
        self.left -= len(b)
        self.sha.update(b)
        return b


def pack(home, out) -> dict:
    """-> the card. His home must be stopped; it is read, never changed."""
    home, out = Path(home), Path(out)
    LB.check(home / "life")
    mark = json.loads((home / "life" / LB.BRAIN / "memory.json").read_text())
    files = {f"life/{p.relative_to(home / 'life')}": (p, p.stat().st_size)
             for p in sorted((home / "life").rglob("*")) if p.is_file()}
    if mark["rows"]:                                            # what he lived after the save is not in the save
        files["memory.bin"] = (home / "memory.bin", mark["bytes"])
    card, tmp = {"format": FORMAT, **_made_with(), "sha256": {}}, out.with_name(out.name + ".tmp")
    with tarfile.open(tmp, "w") as tar:
        for name, (p, size) in files.items():
            t = tarfile.TarInfo(name)
            t.size = size
            with open(p, "rb") as f:
                h = _Hashed(f, size)
                try:
                    tar.addfile(t, h)
                except OSError:
                    raise LB.CorruptLife(f"{p} is shorter than his save says") from None
            card["sha256"][name] = h.sha.hexdigest()
        b = json.dumps(card).encode()
        t = tarfile.TarInfo(CARD)
        t.size = len(b)
        tar.addfile(t, io.BytesIO(b))
    if mark["rows"] and card["sha256"]["memory.bin"] != mark["sha256"]:
        tmp.unlink()
        raise LB.CorruptLife(f"{home / 'memory.bin'} is not the memory his save names")
    LB._sync(tmp)
    tmp.rename(out)
    return card


def unpack(file, home, sha: str | None = None, anyway: bool = False) -> dict:
    """-> the card. `home` appears whole or not at all; nothing of his is run here."""
    file, home = Path(file), Path(home)
    if home.exists():
        raise LB.CorruptLife(f"{home} is already there; somebody may live in it")
    if sha and LB._sha(file) != sha:
        raise LB.CorruptLife(f"{file} is not the file that was sent")
    tmp, got, card = home.with_name(home.name + ".moving"), {}, None
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with tarfile.open(file, "r:") as tar:
            for t in tar:
                parts = Path(t.name).parts
                if not t.isreg() or t.name in got or ".." in parts or t.name.startswith("/") or not (
                        t.name in (CARD, "memory.bin") or parts[0] == "life"):
                    raise LB.CorruptLife(f"{file}: a part that does not belong: {t.name!r}")
                if t.name == CARD:
                    card = json.loads(tar.extractfile(t).read())
                    continue
                p = tmp / t.name
                p.parent.mkdir(parents=True, exist_ok=True)
                h = _Hashed(tar.extractfile(t), t.size)
                with open(p, "wb") as f:
                    shutil.copyfileobj(h, f, 1 << 20)
                got[t.name] = h.sha.hexdigest()
    except (tarfile.TarError, ValueError, EOFError) as e:
        raise LB.CorruptLife(f"{file} cannot be read: {e}") from None
    if card is None or card.get("format") != FORMAT:
        raise LB.CorruptLife(f"{file} has no card this code can read")
    bad = sorted(k for k in set(got) | set(card["sha256"]) if got.get(k) != card["sha256"].get(k))
    if bad:
        raise LB.CorruptLife(f"{file}: {bad} missing, added or changed since he was packed")
    LB.check(tmp / "life")
    here = _made_with()
    other = {k: (v, here["versions"].get(k)) for k, v in card["versions"].items() if here["versions"].get(k) != v}
    if other and not anyway:
        raise LB.CorruptLife(f"saved under other versions (his, here): {other}; --anyway to try")
    for k in ("code", "chip"):
        if card[k] != here[k]:
            print(f"note: his {k} was {card[k]}, here it is {here[k]}: he wakes whole, but need not live the very "
                  f"same life", file=sys.stderr)
    for p in (*tmp.rglob("*"), tmp):
        LB._sync(p)
    tmp.rename(home)
    return card


def wake(home) -> am.Being:
    """From the folder alone: world, normaliser, learner's class and reset rule all come from his own save."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def load(d):
        env = pickle.loads(pickle.loads((d / "life.pkl").read_bytes())["env"])
        env.unwrapped.diary = env.unwrapped.w.diary = None      # a stand-in: it must not write in his old diary
        venv = VecNormalize.load(str(d / "normaliser.pkl"), DummyVecEnv([lambda: env]))
        mod, name = json.loads((d / "kind.json").read_text())
        meta = json.loads((d / "carry.json").read_text())
        return am.BrainB.load(d, venv, meta["reset_every"], meta["whole_life"], getattr(importlib.import_module(mod), name))
    return am.Being.wake(home, load, lambda b: [e.unwrapped for e in b.model.env.envs])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="moving_house")
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("pack")
    p.add_argument("home")
    p.add_argument("file")
    p = sub.add_parser("live")
    p.add_argument("file")
    p.add_argument("home")
    p.add_argument("--until", type=int)
    p.add_argument("--every", type=float, default=60.0)
    p.add_argument("--sha")
    p.add_argument("--anyway", action="store_true")
    a = ap.parse_args(argv)
    if a.do == "pack":
        pack(a.home, a.file)
        print(LB._sha(Path(a.file)))
        return
    from experiments import pilot_b as pb
    pb._single_thread()
    if not Path(a.home).exists():
        unpack(a.file, a.home, a.sha, a.anyway)
    b = wake(a.home)
    print("awake", b.brain.decisions, flush=True)
    b.live(until=a.until, every_s=a.every)
    print("asleep", b.brain.decisions, flush=True)


if __name__ == "__main__":
    main()
