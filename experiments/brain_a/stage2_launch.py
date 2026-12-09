"""J50 (3) — brain A's stage-2 race launcher: the PLAN and the STAMP GUARD (first half).

Shape (freeze sheet (e), ruling 187): A2-off as reproduced, `in_world(world="s2",
preset="a2off", motor_frame="body")`, seeds 3001–3021 in look order (look 1 = 3001–3010,
look 2 = 3011–3021), T 1M a life, carried over TWO Kaggle sessions of 500k decisions each
(`overrides(ckpt_every=..., resume_from=...)`; the checkpoint carries the replay, J14 (d)).

Every race job is refused until the prereg AT THE PIN carries a line beginning
`**STATUS-A: FROZEN` (mirrors `STATUS-BMEM`, j24_launch). Nothing here submits yet:
the cross-session carry (segment 0's checkpoint mounted as segment 1's input) is
box-tested only (`in_world resume-test`) and not built as a chain — `launch()` refuses
by name after the guard, so a stamped prereg cannot fly an unbuilt chain either.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREREG = "docs/research/prereg/stage2_a_vs_b.md"
STAMP = "**STATUS-A:"
SEEDS = tuple(range(3001, 3022))          # look order (S18), same as B
LOOKS = {1: SEEDS[:10], 2: SEEDS[10:]}
T = 1_000_000
SEG_T = 500_000                           # two sessions a life (sheet (e): 5.9–10.1 h each)
N_SEGS = T // SEG_T
TIMING_SEEDS = (0, 4101, 4102, 4201, 4202)   # never race seeds


class Refused(RuntimeError):
    pass


def prereg_at(pin: str, path: str = PREREG) -> bytes | None:
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{path}"], capture_output=True)
    return p.stdout if p.returncode == 0 else None


def stamped(text: bytes | None) -> bool:
    """True iff the FIRST line starting `**STATUS-A:` reads `**STATUS-A: FROZEN`."""
    if not text:
        return False
    for line in text.decode(errors="replace").splitlines():
        if line.startswith(STAMP):
            return line.startswith(STAMP + " FROZEN")
    return False


def guard(seed: int, text: bytes | None) -> None:
    if seed in TIMING_SEEDS or seed not in SEEDS:
        raise Refused(f"stage2_launch: seed {seed} is not one of A's race seeds 3001–3021")
    if not stamped(text):
        raise Refused(f"stage2_launch: A's arm is not stamped — no `{STAMP} FROZEN` line in "
                      f"{PREREG} at the pin; refusing race seed {seed}")


def segment_overrides(seed: int, segment: int, resume_from: str | None = None) -> list:
    """sheeprl overrides for one 500k session of one life (segment 0 or 1)."""
    from experiments.brain_a.in_world import overrides
    if segment not in range(N_SEGS):
        raise Refused(f"stage2_launch: segment {segment} outside 0..{N_SEGS - 1}")
    if segment > 0 and not resume_from:
        raise Refused("stage2_launch: a carried segment needs the previous segment's checkpoint")
    return overrides(total=T, seed=seed, preset="a2off", world="s2", motor="body",
                     ckpt_every=SEG_T, buffer_size=T,
                     resume_from=resume_from if segment else None)


def carry_source(seed: int, segment: int, prev: dict | None) -> tuple:
    """Segment `segment`'s Kaggle source and resume path, from the PREVIOUS segment's receipt
    `prev` = {"seed", "segment", "kernel": "<user>/<slug>", "status", "ckpt": "<file name>",
    "ckpt_step"}. Returns (kernel_sources, resume_from); segment 0 -> (None, None).

    Refuses, by name, every carry Kaggle or the race would not honour:
    - a source kernel whose status is not `complete` — Kaggle refuses an ERROR kernel as a
      kernel source ("not valid kernel sources"; J48 12-09 lost B-mem units 1/2's whole seg 0
      to it: the carries were saved, then a print raised, and nothing could be mounted). So a
      segment kernel must end COMPLETE once its checkpoint is written (the chain's job body).
    - a receipt for another seed or not the immediately previous segment;
    - a checkpoint not AT the segment boundary (a cut life is not a carried life: ruling 197).
    """
    if segment == 0:
        if prev is not None:
            raise Refused("stage2_launch: segment 0 takes no source")
        return None, None
    if not prev:
        raise Refused(f"stage2_launch: segment {segment} of {seed} needs the previous segment's receipt")
    if prev.get("seed") != seed or prev.get("segment") != segment - 1:
        raise Refused(f"stage2_launch: receipt is seed {prev.get('seed')} segment {prev.get('segment')}, "
                      f"not seed {seed} segment {segment - 1}")
    if str(prev.get("status", "")).lower() != "complete":
        raise Refused(f"stage2_launch: source kernel {prev.get('kernel')} ended status="
                      f"{prev.get('status')} — Kaggle mounts only a COMPLETE kernel as a source")
    if prev.get("ckpt_step") != segment * SEG_T or not prev.get("ckpt"):
        raise Refused(f"stage2_launch: source checkpoint at step {prev.get('ckpt_step')}, not the "
                      f"segment boundary {segment * SEG_T} — a cut segment is not a carry")
    slug = str(prev["kernel"]).split("/")[-1]
    return [prev["kernel"]], f"/kaggle/input/{slug}/{prev['ckpt']}"


def plan(look: int = 1) -> list:
    return [{"seed": s, "segment": g, "decisions": (g * SEG_T, (g + 1) * SEG_T)}
            for s in LOOKS[look] for g in range(N_SEGS)]


def launch(seed: int, pin: str, text: bytes | None = None) -> dict:
    guard(seed, prereg_at(pin) if text is None else text)
    raise Refused("stage2_launch: the cross-session carry chain is not built yet "
                  "(J50 (3) second half) — nothing submitted")


def main(argv) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="stage2_launch")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--look", type=int, default=1, choices=(1, 2))
    p.add_argument("--pin", default="HEAD")
    p.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    text = prereg_at(a.pin)
    print("STAMP", "FROZEN" if stamped(text) else "ABSENT", "at", a.pin)
    if a.plan:
        for row in plan(a.look):
            print("PLAN", row)
        return 0
    try:
        launch(a.seed, a.pin, text)
    except Refused as e:
        print("REFUSED", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
