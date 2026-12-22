"""T0.05 — a SIGKILL mid-write must not corrupt the checkpoint.

Ephemeral GPUs die without warning: Colab reclaims the VM, Kaggle caps the
session at 12 hours, a spot instance vanishes. The dangerous failure is not
losing progress — it is a checkpoint that was half-written when the process died,
because the next session loads it, gets a truncated or corrupt file, and either
crashes hours later or silently trains from garbage.

Method: a child process trains (every weight goes up by one per step), appends
each finished step to an fsynced side file, then checkpoints it. After a seeded
random 2-20 finished checkpoints the parent polls the in-progress file at
sub-millisecond granularity and SIGKILLs the instant it sees a partial write.
`steps_lost` = last step in the side file - step read back OUT OF THE WEIGHTS.
A step is logged before its checkpoint is written, so a safe writer killed
mid-write loses exactly 1, and a writer even one save behind loses 2.

Until 2026-12-22 (S45) every kill landed in the SECOND write and no loss was
ever read: a writer that saved old state passed. The corrupt check is unchanged.

The v1 hammer killed at a drifting fixed offset and HOPED to hit a write.
Measured on 2026-08-08 after the gate caught it vacuous: torch.save buffers
and flushes in one short burst, so a random kill lands mid-write only ~8-19%
of the time — at 12 attempts the control had a ~35% chance of corrupting
nothing, which makes a pass meaningless. Same pre-registered thresholds here;
only the kill got surgical (targeted kills: control corrupts 12/12, atomic
survives 12/12, three standalone trials).

Control 2: an atomic writer whose payload is 3 steps old. Nothing it leaves is
corrupt, so only `steps_lost` can catch it, and it must, on every kill.

Control 1: the same loop writing non-atomically (torch.save straight to the final
path). Killed mid-write, it must produce a corrupt file, or the test cannot
tell a safe writer from an unsafe one.

RNG state is included in the payload here — T0.04 showed a freshly constructed
model draws different stochastic values, so exact resumption needs it.
"""
from __future__ import annotations

import os
import random
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from ..protocol import Ledger, run_spec
from ..registry import BY_ID

REPO = Path(__file__).resolve().parents[2]
PY = "/data/venvs/jackthelearner/bin/python"
ATTEMPTS = 12

MIN_DEPTHS = 6          # distinct kill depths, or the kills were not spread
STALE_BY = 3

WRITER = textwrap.dedent("""
    import collections, copy, os, sys, time, torch
    outdir, mode, stale_by = sys.argv[1], sys.argv[2], int(sys.argv[3])
    payload = {
        "step": 0,
        "model": {f"w{i}": torch.zeros(256, 256) for i in range(8)},   # ~4 MB, wide enough to be interrupted
        "optim": {f"m{i}": torch.randn(256, 256) for i in range(8)},
        "rng": torch.get_rng_state(),
    }
    final = os.path.join(outdir, "ckpt.pt")
    log = os.open(os.path.join(outdir, "finished"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    old = collections.deque(maxlen=stale_by + 1)
    step = 0
    while True:
        step += 1
        for w in payload["model"].values():
            w += 1                      # the training: state that IS the step count
        payload["step"] = step
        payload["rng"] = torch.get_rng_state()
        os.write(log, b"%d\\n" % step)
        os.fsync(log)                   # step finished; its checkpoint is not yet written
        save = payload
        if mode == "stale":
            old.append(copy.deepcopy(payload))
            save = old[0]
        if mode == "naive":
            torch.save(save, final)     # the naive version
        else:
            tmp = final + ".tmp"
            torch.save(save, tmp)
            os.replace(tmp, final)      # atomic on POSIX: never a partial final file
        time.sleep(0.005)               # a stable complete-state window for the parent to observe
""")


def _ref_size() -> int:
    """Size of a complete checkpoint. Shapes are fixed, so this is stable."""
    import torch

    payload = {
        "step": 0,
        "model": {f"w{i}": torch.randn(256, 256) for i in range(8)},
        "optim": {f"m{i}": torch.randn(256, 256) for i in range(8)},
        "rng": torch.get_rng_state(),
    }
    with tempfile.NamedTemporaryFile(dir="/data", suffix=".pt") as f:
        torch.save(payload, f.name)
        return os.path.getsize(f.name)


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def _last_finished(path: str) -> int:
    """Last whole line of the side file; 0 before the first step."""
    try:
        done = Path(path).read_text().split("\n")[:-1]
    except OSError:
        return 0
    return int(done[-1]) if done else 0


def _hammer(mode: str, seed: int) -> dict:
    """Kill a writer mid-write, repeatedly, and see what the checkpoint still holds."""
    import torch

    ref = _ref_size()
    depths = random.Random(seed).sample(range(2, 21), ATTEMPTS)
    corrupt, checked, in_write, lost, killed_at = 0, 0, 0, [], []
    with tempfile.TemporaryDirectory(dir="/data") as td:
        script = Path(td) / "writer.py"
        script.write_text(WRITER)
        final = os.path.join(td, "ckpt.pt")
        side = os.path.join(td, "finished")
        # The file that is mid-write at the dangerous moment: the naive writer
        # rewrites `final` in place; the atomic writer stages into `.tmp`.
        watch = final if mode == "naive" else final + ".tmp"
        for depth in depths:
            proc = subprocess.Popen(
                [PY, str(script), td, mode, str(STALE_BY)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
            )
            deadline = time.time() + 60
            # Phase 1: `depth` checkpoints must be finished before we strike, i.e.
            # step depth+1 is logged and its write is the next one we see.
            while time.time() < deadline and _last_finished(side) <= depth:
                if proc.poll() is not None:
                    break
                time.sleep(0.0002)   # sub-ms poll, but never a hot spin on a shared box
            # Phase 2: strike the instant we SEE an in-progress partial write.
            while time.time() < deadline:
                s = _size(watch)
                if 0 < s < ref * 0.9:
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.0002)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

            in_write += os.path.exists(final + ".tmp")
            finished = _last_finished(side)
            killed_at.append(finished - 1)
            Path(side).unlink(missing_ok=True)
            if not os.path.exists(final):
                continue
            checked += 1
            try:
                loaded = torch.load(final, map_location="cpu", weights_only=False)
                # Loading is not enough — assert the payload is complete.
                assert set(loaded) == {"step", "model", "optim", "rng"}
                assert len(loaded["model"]) == 8 and len(loaded["optim"]) == 8
                assert loaded["rng"].numel() > 0
                got = int(loaded["model"]["w0"][0, 0])
                assert got == loaded["step"]
                assert all(bool((w == got).all()) for w in loaded["model"].values())
                lost.append(finished - got)
            except Exception:
                corrupt += 1
            for p in (final, final + ".tmp"):
                Path(p).unlink(missing_ok=True)
    return {
        "kills": ATTEMPTS,
        "checkpoints_checked": checked,
        "corrupt": corrupt,
        "kills_with_tmp_left": in_write,
        "losses_read": len(lost),
        "steps_lost": max(lost) if lost else -1,
        "steps_lost_min": min(lost) if lost else -1,
        "distinct_depths": len(set(killed_at)),
        "depth_min": min(killed_at),
        "depth_max": max(killed_at),
    }


def _experiment(seed: int) -> dict:
    return _hammer("atomic", seed)


def _control(seed: int) -> dict:
    stale = _hammer("stale", seed)
    return {**_hammer("naive", seed), **{f"stale_{k}": v for k, v in stale.items()}}


def _check(m: dict, c: dict) -> bool:
    # Atomic writer: never corrupt, and every one of the kills was read back
    # and cost at most one interval, at spread-out depths.
    # Naive control: must corrupt, or the hammer is not hitting writes.
    # Stale control: loads clean every time and must still lose more than one
    # interval every time, or `steps_lost` decides nothing.
    return (m["corrupt"] == 0 and m["checkpoints_checked"] >= 5
            and m["losses_read"] == m["kills"] == ATTEMPTS
            and 0 <= m["steps_lost_min"] and m["steps_lost"] <= 1
            and m["distinct_depths"] >= MIN_DEPTHS
            and c["corrupt"] >= 1
            and c["stale_corrupt"] == 0
            and c["stale_losses_read"] == ATTEMPTS
            and c["stale_steps_lost_min"] > 1)


def run(ledger: Ledger | None = None):
    return run_spec(BY_ID["T0.05"], _experiment, _check, control_fn=_control, ledger=ledger)
