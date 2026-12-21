"""J50 (3) — brain A's stage-2 race launcher: the PLAN and the STAMP GUARD (first half).

Shape (freeze sheet (e), ruling 187): A2-off as reproduced, `in_world(world="s2",
preset="a2off", motor_frame="body")`, seeds 3001–3021 in look order (look 1 = 3001–3010,
look 2 = 3011–3021), T 1M a life, carried over TWO Kaggle sessions of 500k decisions each
(`overrides(ckpt_every=..., resume_from=...)`; the checkpoint carries the replay, J14 (d)).

Every race job is refused until the prereg AT THE PIN carries a line beginning
`**STATUS-A: FROZEN` (mirrors `STATUS-BMEM`, j24_launch) AND names the eye on a line
`**A-EYE: <world>` (no default eye). Built 12-14: the segment job (`segment_job`, its kernel
body `segment_kernel_body`) — run to the boundary, pack a read-only-mountable carry, end
COMPLETE with a receipt; box-tested from a read-only moved carry by
`tests/test_stage2_chain_a_box.py`. Built 12-14 (later): the chain loop `run_chain` — Kaggle only,
receipt harvested + stamped with Kaggle's status, carried by `carry_source`, FAILED (rc 1) on any
bad segment; planted test with a fake submit in `tests/test_stage2_launch_a.py`.
"""
from __future__ import annotations

import os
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
SEG_DEADLINE_S = 11 * 3600                # the runner's cut inside Kaggle's 12-h session (install ~10 min)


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


EYE_TAG = "**A-EYE:"


def prereg_eye(text: bytes | None) -> str:
    """The eye A's race runs on, as the prereg NAMES it: the first line starting `**A-EYE:` whose next
    token is one of in_world's stage-2 worlds (s2, e2, e2nb). There is no default — J50's order: "the
    eye is a parameter the frozen prereg names, never a default". Absent or unknown -> Refused."""
    from experiments.brain_a.in_world import WORLDS
    for line in (text or b"").decode(errors="replace").splitlines():
        if line.startswith(EYE_TAG):
            tok = line[len(EYE_TAG):].strip().strip("*").split()
            eye = tok[0].strip("`*.,;") if tok else ""
            if eye not in WORLDS or eye == "pilot":
                raise Refused(f"stage2_launch: `{EYE_TAG}` names {eye!r}, not one of A's stage-2 worlds "
                              f"{tuple(w for w in WORLDS if w != 'pilot')}")
            return eye
    raise Refused(f"stage2_launch: the prereg names no eye (no `{EYE_TAG} <world>` line) — A has no default eye")


def segment_overrides(seed: int, segment: int, eye: str, resume_from: str | None = None,
                      seg_t: int = SEG_T, total: int = T) -> list:
    """sheeprl overrides for one session of one life. Segment g runs to (g+1)·seg_t decisions
    (sheeprl's resume pops `total_steps` from the saved config, so each session's own total holds);
    the replay is sized for the whole life (`total`) so it never wraps across a cut. Before 12-14 this
    passed total=T to EVERY segment, so segment 0 would have run the whole 1M in one session."""
    from experiments.brain_a.in_world import overrides
    n_segs = total // seg_t
    if segment not in range(n_segs):
        raise Refused(f"stage2_launch: segment {segment} outside 0..{n_segs - 1}")
    if segment > 0 and not resume_from:
        raise Refused("stage2_launch: a carried segment needs the previous segment's checkpoint")
    if not eye or eye == "pilot":
        raise Refused("stage2_launch: the eye must be named by the prereg (prereg_eye), never defaulted")
    return overrides(total=(segment + 1) * seg_t, seed=seed, preset="a2off", world=eye, motor="body",
                     ckpt_every=seg_t, buffer_size=total,
                     resume_from=resume_from if segment else None)


def carry_source(seed: int, segment: int, prev: dict | None, seg_t: int = SEG_T) -> tuple:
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
    if prev.get("ckpt_step") != segment * seg_t or not prev.get("ckpt"):
        raise Refused(f"stage2_launch: source checkpoint at step {prev.get('ckpt_step')}, not the "
                      f"segment boundary {segment * seg_t} — a cut segment is not a carry")
    slug = str(prev["kernel"]).split("/")[-1]
    return [prev["kernel"]], f"/kaggle/input/{slug}/{carry_name(seed, segment - 1)}/checkpoint/{prev['ckpt']}"


# ---- the segment job body (J50 (3) second half, 12-14) ------------------------------------------------
# A carry is the three things sheeprl's resume reads, in the layout it reads them from:
#   carry_s<seed>_g<segment>/config.yaml                                   (fs.run_config: parent(ckpt, 2))
#   carry_s<seed>_g<segment>/checkpoint/ckpt_<step>_0.ckpt
#   carry_s<seed>_g<segment>/checkpoint_buffers/ckpt_<step>_buffer_rank_0.pt   (BufferFiles' fallback)
# It is copied out of sheeprl's timestamped log tree so the next session can mount it read-only.

def carry_name(seed: int, segment: int) -> str:
    return f"carry_s{int(seed)}_g{int(segment)}"


def life_name(seed: int) -> str:
    # ONE name for every segment of a life: a resume merges the SAVED config over the new one
    # (sheeprl cli.resume_from_checkpoint), so log_root and life_log are seg 0's on every segment.
    return f"a_race_s{int(seed)}"


def pack_carry(logdirs, dest: str, seed: int, segment: int, want_step: int) -> dict:
    """Copy the checkpoint at `want_step` (and its replay and config) into dest/carry_name(). Refuses
    a checkpoint not AT the boundary or one without its replay: a cut life is not a carried life."""
    import os
    import shutil
    from experiments.brain_a.in_world import last_checkpoint
    found = [c for c in (last_checkpoint(d) for d in logdirs if d and os.path.isdir(d)) if c]
    if not found:
        raise Refused(f"stage2_launch: no checkpoint under {list(logdirs)}")
    step, ckpt, buf = max(found)
    if step != want_step:
        raise Refused(f"stage2_launch: last checkpoint at step {step}, not the boundary {want_step}")
    if not buf:
        raise Refused(f"stage2_launch: checkpoint {ckpt} carries no replay file")
    cfg = os.path.join(os.path.dirname(os.path.dirname(ckpt)), "config.yaml")
    if not os.path.isfile(cfg):
        raise Refused(f"stage2_launch: no config.yaml beside {ckpt}")
    root = os.path.join(dest, carry_name(seed, segment))
    shutil.rmtree(root, ignore_errors=True)
    for sub, src in (("", cfg), ("checkpoint", ckpt), ("checkpoint_buffers", buf)):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
        shutil.copy2(src, os.path.join(root, sub, os.path.basename(src)))
    return {"seed": seed, "segment": segment, "ckpt": os.path.basename(ckpt), "ckpt_step": step,
            "carry": carry_name(seed, segment),
            "bytes": sum(os.path.getsize(os.path.join(d, f)) for d, _x, fs in os.walk(root) for f in fs)}


def resolve_carry(expected: str, root: str = "/kaggle/input") -> str:
    """Where the previous carry's checkpoint is actually mounted: `expected` if it is a file, else the
    ONE file under `root` with the same carry dir + checkpoint name (Kaggle has mounted sources deeper
    than /kaggle/input/<slug>, J10 11-19). Else raises with what IS mounted — never a fresh start."""
    import os
    if os.path.isfile(expected):
        return expected
    parts = expected.rstrip("/").split("/")
    carry, ckpt = parts[-3], parts[-1]
    hits, seen = [], []
    for d, _x, files in os.walk(root):
        seen.append(d)
        if ckpt in files and os.path.basename(d) == "checkpoint" and os.path.basename(os.path.dirname(d)) == carry:
            hits.append(os.path.join(d, ckpt))
    if len(hits) != 1:
        raise FileNotFoundError(f"carry {carry}/{ckpt}: {len(hits)} candidates {hits}; dirs seen {seen[:40]}")
    return hits[0]


def segment_job(work: str, seed: int, segment: int, eye: str, resume_from: str | None = None,
                seg_t: int = SEG_T, total: int = T, run_fn=None, **run_kw) -> dict:
    """One session of one life: run to the boundary, pack the carry, return the receipt. NEVER raises
    (the kernel must end COMPLETE once its checkpoint is written, else Kaggle refuses it as the next
    segment's source — J48 12-09). `ok` is True only if rc == 0, uncut, and the carry is packed."""
    import os
    import traceback
    rec = {"seed": seed, "segment": segment, "eye": eye, "seg_t": seg_t, "total": total,
           "resume_from": resume_from, "ok": False}
    try:
        from experiments.brain_a import in_world
        run_fn = run_fn or in_world.run
        if segment and resume_from:
            resume_from = resolve_carry(resume_from, run_kw.pop("input_root", "/kaggle/input"))
            rec["resume_resolved"] = resume_from
        run_kw.pop("input_root", None)
        segment_overrides(seed, segment, eye, resume_from, seg_t, total)   # refuses before any run
        name = life_name(seed)
        if segment:   # J60 (c): the resumed process's life clock starts at the checkpoint, not 0
            rec["resume_offset"] = in_world.write_resume_offset(
                os.path.join(work, "lives_" + name), segment * seg_t, segment)
        r = run_fn(work, total=(segment + 1) * seg_t, seed=seed, ckpt_every=seg_t, buffer_size=total,
                   resume_from=resume_from if segment else None, name=name, preset="a2off", world=eye,
                   life_log=os.path.join(work, "lives_" + name), **run_kw)
        rec.update({k: r.get(k) for k in ("rc", "cut", "wall_s", "last_step", "log_tail")})
        rec["run_record"] = os.path.join(work, name + ".json")
        logdirs = [r.get("logdir"), os.path.join(work, "logs_" + name)]
        rec.update(pack_carry(logdirs, work, seed, segment, (segment + 1) * seg_t))
        rec["ok"] = rec.get("rc") == 0 and not rec.get("cut")
    except BaseException as e:   # noqa: BLE001 — the receipt IS the error report
        rec["error"] = repr(e)[:500]
        rec["traceback"] = traceback.format_exc()[-2000:]
    return rec


def receipt_name(seed: int, segment: int) -> str:
    return f"receipt_s{int(seed)}_g{int(segment)}.json"


_SEG_TAIL = r'''
from experiments.brain_a.stage2_launch import segment_job, receipt_name, SEG_DEADLINE_S
_rec = segment_job(WORK, __SEED__, __SEGMENT__, __EYE__, __RESUME__, seg_t=__SEGT__, total=__TOTAL__,
                   device="cuda", deadline_s=SEG_DEADLINE_S)
json.dump(_rec, open(os.path.join(WORK, receipt_name(__SEED__, __SEGMENT__)), "w"), default=str, indent=1)
print("SEGMENT " + json.dumps({k: _rec.get(k) for k in ("seed", "segment", "ok", "rc", "cut", "ckpt_step", "error")},
      default=str), flush=True)
print("DONE", flush=True)
'''


def segment_kernel_body(seed: int, segment: int, eye: str, resume_from: str | None,
                        seg_t: int = SEG_T, total: int = T) -> str:
    """in_world.kernel_body()'s tested preamble, byte-equal up to its tail, + one segment of one life."""
    from experiments.brain_a.in_world import kernel_body, _KERNEL_TAIL
    segment_overrides(seed, segment, eye, resume_from, seg_t, total)   # refuses a bad shape before any text
    flat = kernel_body("flat")
    tail = (_SEG_TAIL.replace("__SEED__", str(int(seed))).replace("__SEGMENT__", str(int(segment)))
            .replace("__EYE__", repr(eye)).replace("__RESUME__", repr(resume_from))
            .replace("__SEGT__", str(int(seg_t))).replace("__TOTAL__", str(int(total))))
    return flat[: flat.index(_KERNEL_TAIL)] + tail


def plan(look: int = 1) -> list:
    return [{"seed": s, "segment": g, "decisions": (g * SEG_T, (g + 1) * SEG_T)}
            for s in LOOKS[look] for g in range(N_SEGS)]


SEG_EST_H = 10.5                          # sheet (e): 5.9–10.1 T4-h a 500k session; the budget gate's estimate
SEG_TIMEOUT_S = SEG_DEADLINE_S + 8 * 3600 # Kaggle's queue can hold a GPU push for hours (12-14: 3 h+) before it runs
CHAIN_OUT = "/data/jack-logs/brain_a/stage2"


def chain_record_name(seed: int) -> str:
    return f"chain_a_s{int(seed)}.json"


def run_chain(seed: int, eye: str, submit_fn, build_fn, result_fn, out_dir: str = CHAIN_OUT,
              n_segs: int = N_SEGS, seg_t: int = SEG_T, est_hours: float | None = None,
              timeout_s: int | None = None) -> dict:
    """The chain loop (J50 (3), 12-14): segment g is submitted on Kaggle ONLY, its receipt harvested,
    stamped with the kernel and Kaggle's own terminal status, and handed to `carry_source` for g+1.
    A home segment's receipt is written to `out_dir` the moment it lands, and a re-run of the chain
    starts from the first segment NOT home (a dead watcher costs no session). Never a silent pass:
    any submit not ok, any non-Kaggle venue, any receipt ok=False, any refused carry -> verdict
    FAILED with the segment and reason (S36's rule). `submit_fn/build_fn/result_fn` are gpu.submit /
    gpu.build_job / gpu.result_json in production and fakes in the planted test."""
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    rec_path = os.path.join(out_dir, chain_record_name(seed))
    chain = {"seed": seed, "eye": eye, "seg_t": seg_t, "n_segs": n_segs, "segments": [], "verdict": None}
    prev = None
    for g in range(n_segs):
        home = os.path.join(out_dir, receipt_name(seed, g))
        try:
            if os.path.isfile(home):
                rec = json.load(open(home))
                if not (rec.get("ok") and str(rec.get("status", "")).lower() == "complete"
                        and rec.get("kernel") and rec.get("eye") == eye):
                    raise Refused(f"stage2_launch: stored receipt {home} is not a COMPLETE ok segment "
                                  f"on eye {eye} — move it aside by hand, never overwrite evidence")
                rec["from"] = "home"
            else:
                sources, resume = carry_source(seed, g, prev, seg_t)
                body = segment_kernel_body(seed, g, eye, resume, seg_t, n_segs * seg_t)
                fname = receipt_name(seed, g)
                old = os.environ.get("JACK_NO_FAILOVER")
                os.environ["JACK_NO_FAILOVER"] = "1"      # a life is never re-venued (ruling 190, J54 10:16)
                try:
                    sub = submit_fn(build_fn(body), prefer="kaggle",
                                    est_hours=SEG_EST_H if est_hours is None else est_hours,
                                    timeout_s=SEG_TIMEOUT_S if timeout_s is None else timeout_s, fetch=[fname], kernel_sources=sources)
                finally:
                    if old is None:
                        os.environ.pop("JACK_NO_FAILOVER", None)
                    else:
                        os.environ["JACK_NO_FAILOVER"] = old
                if getattr(sub, "backend", None) != "kaggle":
                    raise Refused(f"stage2_launch: segment {g} ran on {getattr(sub, 'backend', None)!r}, "
                                  f"not Kaggle — a life is never re-venued")
                if not sub.ok:
                    raise Refused(f"stage2_launch: segment {g} kernel {sub.job_id} not ok: {sub.message}")
                rec = dict(result_fn(sub, fname))
                rec.update({"kernel": sub.job_id, "status": "complete", "from": "kaggle"})
                if rec.get("seed") != seed or rec.get("segment") != g or rec.get("eye") != eye:
                    raise Refused(f"stage2_launch: receipt from {sub.job_id} is seed {rec.get('seed')} "
                                  f"segment {rec.get('segment')} eye {rec.get('eye')}, not {seed}/{g}/{eye}")
                if not rec.get("ok"):
                    json.dump(rec, open(home + ".failed", "w"), default=str, indent=1)
                    raise Refused(f"stage2_launch: segment {g} receipt ok=False (rc={rec.get('rc')}, "
                                  f"cut={rec.get('cut')}, error={str(rec.get('error'))[:200]})")
                json.dump(rec, open(home, "w"), default=str, indent=1)
        except Exception as e:   # noqa: BLE001 — Refused, or a harvest that found no receipt: both FAIL the chain
            chain["segments"].append({"segment": g, "ok": False, "reason": f"{type(e).__name__}: {e}"[:600]})
            chain["verdict"] = "FAILED"
            chain["failed_at"] = g
            json.dump(chain, open(rec_path, "w"), default=str, indent=1)
            return chain
        chain["segments"].append({k: rec.get(k) for k in ("segment", "ok", "kernel", "ckpt", "ckpt_step",
                                                          "wall_s", "from")})
        prev = rec
    chain["verdict"] = "DONE"
    json.dump(chain, open(rec_path, "w"), default=str, indent=1)
    return chain


def launch(seed: int, pin: str, text: bytes | None = None, submit_fn=None, build_fn=None,
           result_fn=None, out_dir: str = CHAIN_OUT) -> dict:
    """Guard (stamp + race seed) -> the eye the prereg names -> the chain. Production uses gpu's
    submit/build_job/result_json; a test passes fakes and never reaches Kaggle."""
    text = prereg_at(pin) if text is None else text
    guard(seed, text)
    eye = prereg_eye(text)
    if submit_fn is None:
        from experiments.gpu import build_job, result_json, submit
        submit_fn, build_fn, result_fn = submit, build_job, result_json
    return run_chain(seed, eye, submit_fn, build_fn, result_fn, out_dir)


SMOKE_SEG_T = 2_000                       # J50's real-Kaggle smoke: 2 × 2k decisions, a timing seed
SMOKE_MAX_SEG_T = 20_000
SMOKE_EST_H = 0.15
SMOKE_OUT = CHAIN_OUT + "/smoke"


def smoke(seed: int, eye: str, seg_t: int = SMOKE_SEG_T, submit_fn=None, build_fn=None,
          result_fn=None, out_dir: str = SMOKE_OUT) -> dict:
    """The last piece of J50's "done when": the REAL chain loop on real Kaggle, two tiny segments of a
    TIMING seed. It bypasses the stamp guard only because it refuses every race seed by name, caps
    seg_t, and writes to its own out_dir (a smoke receipt can never be mistaken for a race segment)."""
    if seed not in TIMING_SEEDS:
        raise Refused(f"stage2_launch: smoke takes a timing seed {TIMING_SEEDS}, not {seed}")
    if not (0 < seg_t <= SMOKE_MAX_SEG_T):
        raise Refused(f"stage2_launch: smoke seg_t {seg_t} outside 1..{SMOKE_MAX_SEG_T}")
    if not eye or eye == "pilot":
        raise Refused("stage2_launch: smoke must name its eye")
    if os.path.realpath(out_dir) == os.path.realpath(CHAIN_OUT):
        raise Refused("stage2_launch: smoke never writes into the race's chain directory")
    if submit_fn is None:
        from experiments.gpu import build_job, result_json, submit
        submit_fn, build_fn, result_fn = submit, build_job, result_json
    return run_chain(seed, eye, submit_fn, build_fn, result_fn, out_dir, n_segs=2, seg_t=seg_t,
                     est_hours=SMOKE_EST_H, timeout_s=SMOKE_EST_H * 3600 + 8 * 3600)


def main(argv) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="stage2_launch")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--look", type=int, default=1, choices=(1, 2))
    p.add_argument("--pin", default="HEAD")
    p.add_argument("--seed", type=int)
    p.add_argument("--smoke", action="store_true", help="2 tiny segments of a timing seed on real Kaggle")
    p.add_argument("--eye")
    p.add_argument("--seg-t", type=int, default=SMOKE_SEG_T)
    a = p.parse_args(argv)
    if a.smoke:
        try:
            chain = smoke(a.seed, a.eye, a.seg_t)
        except Refused as e:
            print("REFUSED", e)
            return 2
        print("SMOKE", chain["verdict"], chain.get("failed_at", ""), chain["segments"], flush=True)
        return 0 if chain["verdict"] == "DONE" else 1
    text = prereg_at(a.pin)
    print("STAMP", "FROZEN" if stamped(text) else "ABSENT", "at", a.pin)
    if a.plan:
        for row in plan(a.look):
            print("PLAN", row)
        return 0
    try:
        chain = launch(a.seed, a.pin, text)
    except Refused as e:
        print("REFUSED", e)
        return 2
    print("CHAIN", chain["verdict"], chain.get("failed_at", ""), chain["segments"][-1:], flush=True)
    return 0 if chain["verdict"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
