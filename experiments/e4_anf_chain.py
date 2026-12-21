"""E4 part (a) (J61 steps 3-4, ruling 239): the known-answer row's 10 lives on T4.

ANF-SAC vs dense SAC on HalfCheetah at 0.98 noise, 1M steps, seeds 3101-3105
(prereg `docs/research/prereg/e4_learned_eye.md`, part (a)). One Kaggle T4
session a seed, both arms at once - the exact harness the T4 price was measured
on (`e4_anf_timing.render`, venue kaggle-gpu), with evals kept for the score.
The chain is serial and self-advancing: submit seed s, wait for it to come
home, write its record, submit the next.

Refuses unless:
  * the prereg's first `**STATUS-A:` line reads FROZEN at the pin (the freeze
    is the commit; every job checks it out and runs THAT code);
  * JACK_NO_FAILOVER=1 (T4 on Kaggle only);
  * the row cap holds: a seed is submitted only if the hours this row has
    billed plus the next session's estimate stay <= ROW_CAP_H (ruling 239:
    15.0 T4-h). A pair left over is NOT submitted here - it goes to a Kaggle
    CPU seat whole (next worker), never split, never swapped for another seed.

    python -m experiments.e4_anf_chain plan --pin <sha>          # dry-print every job
    JACK_NO_FAILOVER=1 python -m experiments.e4_anf_chain run --pin <sha>
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments import e4_anf_timing as tm

REPO = Path(__file__).resolve().parent.parent
PREREG = "docs/research/prereg/e4_learned_eye.md"
STAMP = "**STATUS-A:"
SEEDS = tuple(range(3101, 3106))
T = 1_000_000
LEARNING_STARTS = 25_000
VENUE = "kaggle-gpu"
# measured whole life on T4 (timing kernel jack-ladder-1797858614): anf 2.90 h,
# dense 2.47 h; a session = setup + the slower life. A life still running at
# CAP_S is killed and recorded as CUT (it scores nothing) - 1.55 x the measured
# life, written before any reproduce run.
EST_SESSION_H = 2.95
CAP_S = 4.5 * 3600
TIMEOUT_S = int(5.25 * 3600)
ROW_CAP_H = 15.0
OUT = Path("/data/jack-logs/e4/a")
# another lane's uncommitted tracked file refuses build_job (gpu.assert_ref_is_current);
# that is a wait, not a failure of this row.
DIRT_RETRIES = 18
DIRT_WAIT_S = 600


class Refused(ValueError):
    pass


def prereg_at(pin: str) -> bytes | None:
    p = subprocess.run(["git", "-C", str(REPO), "show", f"{pin}:{PREREG}"],
                       capture_output=True)
    return p.stdout if p.returncode == 0 else None


def stamped(text: bytes | None) -> bool:
    """True iff the FIRST line starting `**STATUS-A:` reads `**STATUS-A: FROZEN`."""
    if not text:
        return False
    for line in text.decode().splitlines():
        if line.startswith(STAMP):
            return line.startswith(STAMP + " FROZEN")
    return False


def summary_name(seed: int) -> str:
    return f"e4a_s{seed}.json"


def body(pin: str, seed: int, text: bytes | None = None) -> str:
    if seed not in SEEDS:
        raise Refused(f"e4_anf_chain: seed {seed} is not a part (a) seed {SEEDS}")
    text = prereg_at(pin) if text is None else text
    if not stamped(text):
        raise Refused(f"e4_anf_chain: no `{STAMP} FROZEN` line in {PREREG} at {pin[:12]}; "
                      "part (a) is not frozen - refusing")
    return tm.render(pin, VENUE, seed, T, LEARNING_STARTS, CAP_S, summary_name(seed),
                     keep_evals=True)


def whole(raw: dict) -> list[str]:
    """Why a seed's kernel summary is NOT a whole pair (empty list = whole)."""
    why = []
    cells = raw.get("cells") or {}
    for arm in tm.ARMS:
        c = cells.get(arm)
        if not c:
            why.append(f"{arm}: missing")
        elif c.get("capped_at_s"):
            why.append(f"{arm}: CUT at {c['capped_at_s']:.0f} s")
        elif c.get("error") or c.get("rc"):
            why.append(f"{arm}: rc {c.get('rc')}")
        elif c.get("T") != T or "score_last10pct" not in c:
            why.append(f"{arm}: T {c.get('T')} / no score")
        elif c.get("jax_backend") != "gpu":
            why.append(f"{arm}: backend {c.get('jax_backend')}")
    return why


def billed_h(out: Path = OUT) -> float:
    """Hours this row has billed: every attempt record, whole or not."""
    tot = 0.0
    for f in sorted(out.glob("attempt_*.json")):
        tot += float(json.loads(f.read_text()).get("billed_h") or 0.0)
    return tot


def next_est(out: Path = OUT) -> float:
    """The next session's estimate: the longest session seen so far, else the price."""
    seen = [float(json.loads(f.read_text()).get("billed_h") or 0.0)
            for f in sorted(out.glob("attempt_*.json"))]
    return max([EST_SESSION_H] + seen)


def admit(out: Path = OUT) -> tuple[bool, float, float]:
    b, e = billed_h(out), next_est(out)
    return (b + e <= ROW_CAP_H + 1e-9), b, e


def home(seed: int, out: Path = OUT) -> bool:
    return (out / summary_name(seed)).exists()


def run_chain(pin: str, submit_fn=None, out: Path = OUT, sleep=time.sleep,
              text: bytes | None = None) -> dict:
    text = prereg_at(pin) if text is None else text
    if not stamped(text):
        raise Refused(f"e4_anf_chain: part (a) not frozen at {pin[:12]}")
    from experiments import gpu
    if submit_fn is None and not gpu.no_failover():
        raise Refused("e4_anf_chain: T4 on Kaggle only - set JACK_NO_FAILOVER=1")
    out.mkdir(parents=True, exist_ok=True)
    log = {"pin": pin, "seeds": {}}
    for seed in SEEDS:
        if home(seed, out):
            log["seeds"][seed] = "home"
            continue
        ok, b, e = admit(out)
        if not ok:
            left = [s for s in SEEDS if not home(s, out)]
            print(f"ROW CAP: billed {b:.2f} + next {e:.2f} > {ROW_CAP_H} T4-h; "
                  f"left for a CPU seat whole: {left}", flush=True)
            log["left_for_cpu"] = left
            break
        print(f"SUBMIT seed {seed} (billed {b:.2f}, est {e:.2f})", flush=True)
        res = _submit(pin, seed, text, submit_fn, sleep)
        att = {"seed": seed, "pin": pin, "job_id": res.get("job_id"),
               "ok": res.get("ok"), "message": res.get("message", "")[:500],
               "billed_h": res.get("billed_h", 0.0), "t": time.time()}
        raw = res.get("raw")
        why = whole(raw) if raw is not None else ["no summary came home"]
        att["whole"] = not why
        att["why_not"] = why
        (out / f"attempt_{seed}_{int(time.time())}.json").write_text(json.dumps(att, indent=1))
        print("HOME" if not why else "NOT WHOLE", seed, json.dumps(att)[:600], flush=True)
        if why:
            # ruling 197: one relaunch is the next worker's call; the chain stops here
            log["seeds"][seed] = why
            log["stopped"] = f"seed {seed} not whole"
            break
        (out / summary_name(seed)).write_text(json.dumps(
            {"seed": seed, "pin": pin, "kernel": res.get("job_id"),
             "billed_h": att["billed_h"], "raw": raw}, indent=1) + "\n")
        log["seeds"][seed] = "home"
    print("CHAIN END", json.dumps(log), flush=True)
    return log


def _submit(pin, seed, text, submit_fn, sleep) -> dict:
    if submit_fn is not None:
        return submit_fn(pin, seed, body(pin, seed, text))
    from experiments import gpu
    for i in range(DIRT_RETRIES + 1):
        try:
            job = gpu.build_job(body(pin, seed, text))
            break
        except RuntimeError as e:
            if i == DIRT_RETRIES:
                raise
            print(f"build_job refused (try {i}): {str(e)[:300]} - waiting", flush=True)
            sleep(DIRT_WAIT_S)
    name = summary_name(seed)
    sub = gpu.submit(job, prefer="kaggle", gpu="T4", est_hours=EST_SESSION_H,
                     timeout_s=TIMEOUT_S, fetch=[name], fetch_only=True)
    raw = gpu.result_json(sub, name) if (sub.ok and name in sub.artifacts) else None
    return {"job_id": sub.job_id, "ok": sub.ok, "message": sub.message,
            "billed_h": sub.charge_seconds / 3600, "raw": raw}


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run"))
    ap.add_argument("--pin", required=True)
    a = ap.parse_args(argv)
    text = prereg_at(a.pin)
    print("STAMP-A", "FROZEN" if stamped(text) else "ABSENT", "at", a.pin)
    if a.cmd == "plan":
        ok, b, e = admit()
        print(f"row: billed {b:.2f} T4-h, next est {e:.2f}, cap {ROW_CAP_H}, admit {ok}")
        for s in SEEDS:
            bd = body(a.pin, s, text)
            print(f"--- seed {s}: home={home(s)} {len(bd)} chars, "
                  f"T {T}, ls {LEARNING_STARTS}, cap {CAP_S:.0f}s, summary {summary_name(s)}")
        print(body(a.pin, SEEDS[0], text))
        return 0
    run_chain(a.pin)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
