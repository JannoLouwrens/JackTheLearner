"""J50 (3) box test, REAL sheeprl on CPU: A's segment job carries a life across a session cut the way
Kaggle will — the carry is packed, the "node" is wiped, and segment 1 resumes from a READ-ONLY copy
mounted somewhere else (a fake /kaggle/input/<slug>/, resolved by walking, as Kaggle has mounted
sources deeper than expected). `in_world resume-test`'s shape (J14 (d)), on the race preset (a2off)
and a race eye (e2nb), through `segment_job`, not by hand.

Clauses (all must hold):
  CARRY    seg 0 rc 0, checkpoint AT the boundary, carry packed (config + ckpt + replay).
  RESUME   seg 1 rc 0 from the read-only moved carry; its replay = seg 0's rows bit for bit (all keys
           but `truncated`, which sheeprl's checkpoint sets on the last saved row by design) + exactly
           SEG/4 new rows a env; its checkpoint at 2·SEG.
  CONTROL  (must fail) the same carry WITHOUT its replay file -> seg 1 is not ok (proves the replay is
           read from the carry, not rebuilt).
  WHOLE    (recorded, not a clause) a whole 2·SEG life on the same seed: how many of its rows equal
           the cut life's. sheeprl does not save the env state, so after the cut they are EXPECTED to
           differ — that is the difference J50's branch asks to be written down.
Run: /data/venvs/jack-a-probe/bin/python tests/test_stage2_chain_a_box.py   (~3-5 CPU-min, nice 19)
"""
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.brain_a import stage2_launch as L          # noqa: E402
from experiments.brain_a import in_world as W                # noqa: E402

SEG, SEED, EYE = 400, 0, "e2nb"     # 400 decisions summed over 4 envs = 100 rows a env; learning_starts 1024
PROBE = "/data/venvs/jack-a-probe/bin/python"
KW = dict(device="cpu", compile_on=False, deadline_s=1800, cmd_prefix=(PROBE, "-m", "sheeprl"))


def readonly(root):
    for d, dirs, files in os.walk(root):
        for f in files:
            os.chmod(os.path.join(d, f), stat.S_IRUSR | stat.S_IRGRP)
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR)


def writable(root):
    for d, dirs, files in os.walk(root):
        os.chmod(d, stat.S_IRWXU)
        for f in files:
            os.chmod(os.path.join(d, f), stat.S_IRUSR | stat.S_IWUSR)


def main():
    base = tempfile.mkdtemp(prefix="j50_chain_", dir="/data/tmp")
    work = os.path.join(base, "working")             # the SAME path on every "node", as /kaggle/working
    inp = os.path.join(base, "input")
    out = {"seg": SEG, "seed": SEED, "eye": EYE, "base": base}
    try:
        r0 = L.segment_job(work, SEED, 0, EYE, None, seg_t=SEG, total=3 * SEG, **KW)
        out["seg0"] = {k: r0.get(k) for k in ("ok", "rc", "ckpt", "ckpt_step", "bytes", "error", "log_tail")}
        carry0 = os.path.join(work, r0.get("carry") or "missing")
        assert r0["ok"] and r0["ckpt_step"] == SEG, ("CARRY", out["seg0"])
        saved = W.buffer_rows(os.path.join(carry0, "checkpoint_buffers",
                                           r0["ckpt"].replace("_0.ckpt", "_buffer_rank_0.pt")))
        # the "kernel output" is mounted read-only, one level deeper than /input/<slug> (resolve by walking)
        mount = os.path.join(inp, "notebooks", "u", "a-race-s0-g0", r0["carry"])
        shutil.copytree(carry0, mount)
        nobuf = os.path.join(inp + "_nobuf", "a-race-s0-g0", r0["carry"])
        shutil.copytree(carry0, nobuf)
        shutil.rmtree(os.path.join(nobuf, "checkpoint_buffers"))
        readonly(inp)
        readonly(inp + "_nobuf")
        shutil.rmtree(work)                           # a new node: nothing of seg 0 but the mount

        prev = dict(r0, status="complete", kernel="u/a-race-s0-g0")
        src, expected = L.carry_source(SEED, 1, prev, seg_t=SEG)
        r1 = L.segment_job(work, SEED, 1, EYE, expected, seg_t=SEG, total=3 * SEG, input_root=inp, **KW)
        out["seg1"] = {k: r1.get(k) for k in ("ok", "rc", "ckpt", "ckpt_step", "resume_resolved", "error",
                                              "log_tail")}
        assert r1["ok"] and r1["ckpt_step"] == 2 * SEG, ("RESUME", out["seg1"])
        carry1 = os.path.join(work, r1["carry"])
        resumed = W.buffer_rows(os.path.join(carry1, "checkpoint_buffers",
                                             r1["ckpt"].replace("_0.ckpt", "_buffer_rank_0.pt")))
        chk = W.resume_check(saved, resumed, SEG // W.NUM_ENVS)
        out["resume_check"] = chk
        assert chk["pass"], ("RESUME buffer", chk)

        shutil.rmtree(work)
        rc = L.segment_job(work, SEED, 1, EYE, expected, seg_t=SEG, total=3 * SEG,
                           input_root=inp + "_nobuf", **KW)
        out["control_nobuf"] = {k: rc.get(k) for k in ("ok", "rc", "error")}
        assert not rc["ok"], ("CONTROL passed: the replay was not read from the carry", out["control_nobuf"])

        # WHOLE (recorded): one uncut life of 2·SEG, checkpointed at the end
        shutil.rmtree(work)
        wd = os.path.join(base, "whole")
        rw = W.run(wd, total=2 * SEG, seed=SEED, ckpt_every=2 * SEG, buffer_size=3 * SEG, name="whole",
                   preset="a2off", world=EYE, **KW)
        cw = W.last_checkpoint(rw["logdir"])
        whole = W.buffer_rows(cw[2]) if cw else None
        if whole:
            import numpy as np
            per = []
            for (nw, ww), (nr, rr) in zip(whole, resumed):
                eq = [all(np.array_equal(ww[k][i], rr[k][i]) for k in ww if k != "truncated")
                      for i in range(min(nw, nr))]
                first_diff = eq.index(False) if False in eq else None
                per.append({"rows": [nw, nr], "equal_rows": sum(eq), "first_differing_row": first_diff})
            out["whole_vs_cut"] = per
        else:
            out["whole_vs_cut"] = {"error": "whole run left no buffer", "rc": rw.get("rc")}
        out["verdict"] = "PASS"
    finally:
        for r in (inp, inp + "_nobuf"):
            if os.path.isdir(r):
                writable(r)
        json.dump(out, open(os.path.join(W.OUT, "j50_chain_box.json"), "w"), default=str, indent=1)
        shutil.rmtree(base, ignore_errors=True)
    print(json.dumps({k: out[k] for k in ("seg0", "seg1", "resume_check", "control_nobuf", "whole_vs_cut")
                      if k in out}, default=str)[:4000])
    print("ALL PASS")


if __name__ == "__main__":
    main()
