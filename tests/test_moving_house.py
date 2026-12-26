"""J66, "move house": brain B's real life (512 decisions, resets, deaths) handed over as ONE file to a clean process.

  whole     killed without warning past half-way, packed, his old home deleted; a process with none of this one's
            environment, in a bare copy of the repo elsewhere, is given the file alone and lives him to the end: same
            nets, optimiser, memory rows and diary as the unbroken life, and nothing under this repo or his old home opened
            by Python (the ear that says so must hear him open his new home)
  mutants   weights that arrive without the memory; a normaliser with SB3's defaults (each must live another life)
  refuses   a flipped byte, a cut file, a part missing or added, a path that climbs out, another sender's sha256,
            other library versions, a home already lived in, a home whose memory is not its save's
Same box, same chip: says nothing about another kind of machine, and nothing about eating or learning.

    PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_moving_house.py
"""
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]
import test_any_moment as ta                    # noqa: E402
from experiments import living_brain as LB      # noqa: E402
from experiments import moving_house as mh      # noqa: E402

CHILD = '''
import json, os, sys
out, plant, old, argv = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4:]
opened = []
def ear(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.abspath(os.fsdecode(args[0]))
        if p.startswith(tuple(old)):
            opened.append(p)
sys.addaudithook(ear)
sys.path[:0] = [".", "tests"]
from experiments import moving_house as mh
real, kept = mh.wake, []
if plant == "default_normaliser":
    from stable_baselines3.common import vec_env as v
    v.VecNormalize.load = staticmethod(lambda path, venv: v.VecNormalize(venv))
def wake(home):
    b = real(home)
    if plant == "weights_only":
        b.brain.memory.reset()
    kept.append(b)
    return b
mh.wake = wake
mh.main(argv)
import test_any_moment as ta
json.dump(dict(ta._print_of(kept[0].brain.model), opened=opened), open(out, "w"))
'''


def _bare_repo(d):
    d.mkdir()
    a = subprocess.Popen(["git", "-C", str(REPO), "archive", "HEAD"], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(d)], stdin=a.stdout, check=True)
    assert a.wait() == 0
    for f in ("experiments/any_moment.py", "experiments/moving_house.py", "tests/test_any_moment.py"):
        shutil.copy(REPO / f, d / f)            # this test is about the files as they are here
    return d


def _elsewhere(repo, out, plant, old, *argv):
    p = subprocess.run([sys.executable, "-c", CHILD, str(out), plant, json.dumps([str(o) for o in old]),
                        *map(str, argv)], cwd=repo, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(repo.parent / "nobody")})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(Path(out).read_text()), p


def test_whole_and_mutants(t):
    ta._run("unbroken", t / "u", t / "u.json")
    want, diary = json.loads((t / "u.json").read_text()), ta._rows(t / "u" / "diary.jsonl")
    home, file = t / "h", t / "jack.life"
    rc, _, seen = ta._run("lives", home, t / "x.json", kill_at=288, delay=.2)
    assert rc == -signal.SIGKILL
    mh.pack(home, file)
    shutil.rmtree(home)
    repo = _bare_repo(t / "repo")
    old, new = [REPO, home], t / "far" / "home"
    got, p = _elsewhere(repo, t / "a.json", "", [*old, new], "live", file, new, "--until", ta.T,
                        "--sha", LB._sha(file))
    woke = int(p.stdout.split()[1])
    assert 0 < woke <= seen + 64 and woke < ta.T, (woke, seen)
    opened = got.pop("opened")
    heard = [o for o in opened if o.startswith(str(new))]
    assert len(heard) > 3, "the ear is deaf: he must have opened his own new home"
    assert len(heard) == len(opened), [o for o in opened if o not in heard][:5]
    assert got == want, (got, want)
    rows = ta._rows(new / "diary.jsonl")
    assert rows == diary and len(diary) >= 4
    print(f"  woke at {woke} of {ta.T}, {len(diary)} deaths in the diary, file {file.stat().st_size / 1e6:.1f} MB; same life")
    for plant in ("weights_only", "default_normaliser"):
        got, _ = _elsewhere(repo, t / "b.json", plant, old, "live", file, t / plant, "--until", ta.T)
        assert got["n"] == want["n"] and got["actor"] != want["actor"], plant


def _remade(src, dst, change):
    """The file with its parts passed through change(dict name -> bytes); the card is not mended."""
    with tarfile.open(src) as tar:
        parts = {m.name: tar.extractfile(m).read() for m in tar}
    change(parts)
    with tarfile.open(dst, "w") as tar:
        for k, v in parts.items():
            m = tarfile.TarInfo(k)
            m.size = len(v)
            tar.addfile(m, io.BytesIO(v))
    return dst


def test_refusals(t):
    home, file = t / "h", t / "jack.life"
    ta._run("lives", home, t / "x.json", kill_at=96, sig=signal.SIGTERM, env={"EVERY_S": "9999"})
    mh.pack(home, file)
    sha = LB._sha(file)

    def refused(why, f, *a, **k):
        try:
            f(*a, **k)
        except LB.CorruptLife as e:
            return print(f"  {why}: {str(e)[:110]}")
        raise AssertionError(f"{why}: not refused")

    def card(p, **new):
        p[mh.CARD] = json.dumps(dict(json.loads(p[mh.CARD]), **new)).encode()

    def flip(p):
        b = bytearray(p["memory.bin"])
        b[len(b) // 2] ^= 1
        p["memory.bin"] = bytes(b)
    bad = {"flipped": flip, "no memory": lambda p: p.pop("memory.bin"), "no card": lambda p: p.pop(mh.CARD),
           "added": lambda p: p.update({"life/extra": b"x"}), "climbs": lambda p: p.update({"life/../../out": b"x"}),
           "other versions": lambda p: card(p, versions={"python": "2.7"})}
    for why, change in bad.items():
        refused(why, mh.unpack, _remade(file, t / "bad.life", change), t / "new")
        assert not (t / "new").exists() and not (t / "out").exists()
    mh.unpack(t / "bad.life", t / "tried", anyway=True)     # the last one, his versions overruled
    (t / "cut.life").write_bytes(file.read_bytes()[:-60_000])
    refused("cut", mh.unpack, t / "cut.life", t / "new")
    refused("other sender", mh.unpack, file, t / "new", sha="0" * 64)
    refused("lived in", mh.unpack, file, home)
    mh.unpack(file, t / "new", sha=sha)
    m = home / "memory.bin"
    whole = m.read_bytes()
    m.write_bytes(whole[:300] + bytes([whole[300] ^ 1]) + whole[301:])
    refused("not his memory", mh.pack, home, t / "z.life")
    m.write_bytes(whole[:-5])
    refused("memory cut", mh.pack, home, t / "z.life")
    assert not (t / "z.life").exists() and LB._sha(file) == sha


if __name__ == "__main__":
    for k in sys.argv[1:] or ("test_refusals", "test_whole_and_mutants"):
        with tempfile.TemporaryDirectory(dir="/data/tmp") as x:
            globals()[k](Path(x))
        print("PASS", k, flush=True)
