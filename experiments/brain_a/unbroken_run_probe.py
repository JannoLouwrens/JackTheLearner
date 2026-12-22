"""J60 (c), ruling 240: ONE real sheeprl cut == unbroken run, box CPU (< 15 CPU-min, no kernel, no ledger).

A at A2-off's preset in E2CM-H (`world="e2h"`, seed 4103, life_log on), all under JACK_UNBROKEN=1 and run
through `python -m experiments.brain_a.unbroken_resume` (the patched dreamer_v3_5 main):
  U  unbroken: 480 decisions (4 envs x 120), checkpoint (with replay) at 400 and at the end;
  B  cut:      resume U's 400 checkpoint to 480 under the flag (brain + world + logger restored);
  C  CONTROL (must differ): the same resume with JACK_UNBROKEN unset (sheeprl's own re-birth).
Read: every env's 120 buffer rows of B vs U, every key; C vs U likewise. PASS iff B == U on every key and
C != U. The claim is the 80 post-cut decisions of the run's stream (whatever the preset trains in them).
A resume logs into the SAVED run's log_root (J14 (d)), so U's final buffer is read BEFORE B overwrites it.
`python -m experiments.brain_a.unbroken_run_probe` (launch detached) -> OUT/unbroken_run/probe.json.

`--learn` (12-22 04:30Z, the 03:45 PASS's stated LIMIT: 0 gradient steps in the window): the same three runs with
ONE extra override `algo.learning_starts=LEARN_STARTS` (280 policy steps = iteration 70, past the 65-row sampled
sequence every env needs), so A2-off's replay_ratio 1.0 trains ~200 gradient steps in U and ~80 after the cut.
Adds a WEIGHTS read on the N2 checkpoints: every tensor of world_model / actor / critic / target_critic /
optimizer / moments / ratio, B vs U and C vs U. Proof that training happened in the window (else VOID, not PASS):
U's weights at N1 != U's weights at N2. PASS iff buffer B == U AND weights B == U AND C differs (buffer or
weights) AND U trained between N1 and N2. -> OUT/unbroken_run_learn/probe.json."""
import json
import os
import shutil
import sys
import glob
import time

import numpy as np

from experiments.brain_a import in_world as W

N1, N2, SEED = 400, 480, 4103
LEARN_STARTS = 280
LEARN = "--learn" in sys.argv
OUT_DIR = os.path.join(W.OUT, "unbroken_run_learn" if LEARN else "unbroken_run")
STATE_KEYS = ("world_model", "actor", "critic", "target_critic", "optimizer", "moments", "ratio")


def _flat(x, pre=""):
    """{path: np array} of every tensor / number inside a (nested) state dict."""
    import torch
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(_flat(v, f"{pre}/{k}"))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            out.update(_flat(v, f"{pre}/{i}"))
    elif isinstance(x, torch.Tensor):
        out[pre] = x.detach().cpu().numpy()
    elif isinstance(x, (int, float, bool, np.number)):
        out[pre] = np.asarray(x)
    return out


def _weights(ckpt):
    import torch
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    return {k: _flat(st[k], k) for k in STATE_KEYS if k in st}


def _wcmp(a, b):
    """Per state key: the paths that differ (or are missing on one side)."""
    out = {}
    for k in sorted(set(a) | set(b)):
        fa, fb = a.get(k, {}), b.get(k, {})
        diff = [p for p in sorted(set(fa) | set(fb)) if p not in fa or p not in fb
                or fa[p].shape != fb[p].shape or not np.array_equal(fa[p], fb[p])]
        out[k] = {"n": len(fa), "differ": len(diff), "first": diff[:5]}
    return {"same": all(v["differ"] == 0 for v in out.values()) and bool(out), "per_key": out}


def _rows(logdir):
    c = W.last_checkpoint(logdir)
    if not c or not c[2]:
        return None, c
    return W.buffer_rows(c[2]), (c[0], c[1], c[2], os.path.getmtime(c[2]))


def _cmp(a, b):
    if a is None or b is None:
        return {"same": False, "why": "missing buffer"}
    per = []
    for (na, ra), (nb, rb) in zip(a, b):
        diff = [k for k in ra if k not in rb or ra[k].shape != rb[k].shape or not np.array_equal(ra[k], rb[k])]
        first = {}
        for k in diff:
            if k in rb and ra[k].shape == rb[k].shape:
                bad = np.nonzero((ra[k] != rb[k]).reshape(len(ra[k]), -1).any(1))[0]
                first[k] = int(bad[0]) if len(bad) else None
        per.append({"rows": [na, nb], "keys_differ": diff, "first_bad_row": first})
    return {"same": len(a) == len(b) and all(p["rows"][0] == p["rows"][1] and not p["keys_differ"] for p in per),
            "per_env": per}


def main() -> int:
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    os.makedirs(OUT_DIR)
    prefix = (W.PROBE_PY, "-m", "experiments.brain_a.unbroken_resume")
    kw = dict(device="cpu", compile_on=False, deadline_s=1500, cmd_prefix=prefix, seed=SEED,
              preset="a2off", world="e2h", ckpt_every=N1, buffer_size=4 * N2,
              extra=[f"algo.learning_starts={LEARN_STARTS}"] if LEARN else None)
    rec = {"N1": N1, "N2": N2, "seed": SEED, "t0": time.time(), "learn": LEARN,
           "learning_starts": LEARN_STARTS if LEARN else "preset (1024 > N2)"}
    os.environ["JACK_UNBROKEN"] = "1"
    u = W.run(OUT_DIR, total=N2, name="u_unbroken", life_log=os.path.join(OUT_DIR, "lives_u"), **kw)
    ru, cu = _rows(u["logdir"])
    c400 = glob.glob(os.path.join(u["logdir"], "**", "checkpoint", f"ckpt_{N1}_0.ckpt"), recursive=True)
    rec["U"] = {"rc": u["rc"], "wall_s": u["wall_s"], "ckpt": cu, "ckpt_400": c400, "tail": u.get("log_tail")}
    if u["rc"] != 0 or ru is None or len(c400) != 1:
        rec["verdict"] = "VOID: unbroken run did not leave both checkpoints"
        json.dump(rec, open(os.path.join(OUT_DIR, "probe.json"), "w"), default=str, indent=1)
        return 1
    for name, flag in (("B", "1"), ("C", None)):
        if flag:
            os.environ["JACK_UNBROKEN"] = flag
        else:
            os.environ.pop("JACK_UNBROKEN", None)
        # a resume runs on the SAVED config: its life_log is U's dir whatever we pass (probe 03:29Z:
        # B's LifeLog refused a snapshot at step 100 against clock 0 — the offset sat in lives_B)
        ll = os.path.join(OUT_DIR, "lives_u")
        W.write_resume_offset(ll, N1, segment=1)
        before = set(glob.glob(os.path.join(OUT_DIR, "**", f"ckpt_{N2}_buffer_rank_0.pt"), recursive=True))
        r = W.run(OUT_DIR, total=N2, name=f"{name}_resume", resume_from=c400[0], life_log=ll, **kw)
        # ... and logs into U's log_root under a new timestamp dir: take the one NEW N2 buffer
        new = sorted(set(glob.glob(os.path.join(OUT_DIR, "**", f"ckpt_{N2}_buffer_rank_0.pt"),
                                   recursive=True)) - before)
        rr, cr = (W.buffer_rows(new[0]), new[0]) if len(new) == 1 else (None, ("new N2 buffers", new))
        rec[name] = {"rc": r["rc"], "wall_s": r["wall_s"], "ckpt": cr, "tail": r.get("log_tail"),
                     "vs_U": _cmp(ru, rr)}
        if LEARN:
            nc = [p.replace("checkpoint_buffers", "checkpoint").replace("_buffer_rank_0.pt", "_0.ckpt")
                  for p in new]
            rec[name]["weights_vs_U"] = (_wcmp(_weights(cu[1]), _weights(nc[0])) if len(nc) == 1
                                         and os.path.exists(nc[0]) else {"same": False, "why": f"ckpt {nc}"})
    b, c = rec["B"]["vs_U"]["same"], rec["C"]["vs_U"]["same"]
    if LEARN:
        tr = _wcmp(_weights(c400[0]), _weights(cu[1]))
        rec["U_trained_in_window"] = {"weights_400_vs_480_differ": not tr["same"],
                                      "per_key": {k: v["differ"] for k, v in tr["per_key"].items()}}
        b = b and rec["B"]["weights_vs_U"]["same"]
        c = c and rec["C"]["weights_vs_U"]["same"]
        if tr["same"]:
            rec["verdict"] = "VOID: U did not train between the cut and the end"
    if "verdict" not in rec:
        rec["verdict"] = ("PASS" if b and not c else "VOID: control also identical" if c else "FAIL")
    json.dump(rec, open(os.path.join(OUT_DIR, "probe.json"), "w"), default=str, indent=1)
    print("UNBROKEN_RUN", rec["verdict"], json.dumps({k: [rec[k]["vs_U"]["same"], rec[k].get("weights_vs_U", {}).get("same")]
                                              for k in ("B", "C")}, default=str), rec.get("U_trained_in_window"),
          flush=True)
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
