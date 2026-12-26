"""e4_d_1m.md's owed check: is H at the old pin (h_1m.md's home rows) the same program as H at the new one, on Kaggle's machine?

Both checkouts live the first 60,000 decisions of ONE 1M life (H, smoke seed 980: no learner seed) side by side in ONE Kaggle CPU
kernel, because two kernels need not share a chip (`same_life`). Past the first redraw of his nets (50,000). Compared: every life,
every replay row in blocks of 1,000 decisions, and every net and optimiser byte at 60,000. All equal -> the home H and Z rows may
be paired with D. Any difference -> they may not: all ten seeds fly D and H, with Z on five (the page's own words). Judges no arm.

    JACK_WATCHER=cpu scripts/launch_detached.sh LOG /data/venvs/jack-std/bin/python -m experiments.e41m_twin fly PIN
`fly` refuses unless the five-seed repeat's read says REPEATS, and unless the pin is pushed; it flies once.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OLD = "9da57d6f23d803ea819e8feef114f4fd09b08a69"          # h_1m.md's pin: H and Z, 3201-3205
SPEC = {"arm": "H1M-H", "seed": 980, "T": 1_000_000, "chunk": 20_000, "chunks": 3}
BLOCK, REPEAT_READ, HOME = 1000, Path("/data/jack-logs/e4/r/read.txt"), Path("/data/jack-logs/e4/1m/two_pins.json")
SUMMARY, CHILD_CAP_S = "two_pins.json", 3 * 3600

# Runs with cwd = the checkout under test, so every import is THAT pin's. `warmup`, `resets`, `starve` exist for the box smoke only.
CHILD = r"""
import hashlib, json, os, sys
s = json.loads(sys.argv[1]); sys.path.insert(0, os.getcwd())
import jax, numpy as np
from experiments import j24_chain as jc, pilot_b as pb, pilot_b2 as p2
from experiments.forge import r1_run as rr
assert os.path.realpath(jc.__file__).startswith(os.path.realpath(os.getcwd()) + os.sep), jc.__file__
if "warmup" in s: pb.WARMUP, pb.TRACE_EVERY = s["warmup"], 64
if "resets" in s:
    _cfg = p2.arm_cfg
    p2.arm_cfg = lambda a: dict(_cfg(a), param_resets=s["resets"])
if "starve" in s:
    from experiments.jack_env import JackEnv
    _step = JackEnv.step
    def step(self, a):
        if int(self.w.decisions) in s["starve"]: self.w.drives.state.e = -1.0
        return _step(self, a)
    JackEnv.step = step
got = {}
def mark(d, model, venv, tr, meta, plant=()):
    h, q, rb = hashlib.sha256(), model.policy, model.replay_buffer
    leaves = [np.asarray(x) for st in (q.actor_state, q.qf_state) for x in jax.tree_util.tree_leaves((st.params, st.opt_state))]
    for x in leaves: h.update(x.tobytes())
    n, b = int(model.num_timesteps), s["block"]
    assert int(rb.pos) == n, ("rows", rb.pos, n)
    rows = [hashlib.sha256(b"".join(np.ascontiguousarray(getattr(rb, k)[i:i + b]).tobytes()
            for k in ("observations", "actions", "rewards", "dones"))).hexdigest()[:16] for i in range(0, n, b)]
    got.update(decisions=n, resets=int(model.reset_idx), nets=h.hexdigest(), net_arrays=len(leaves), rows=rows)
rr._carry_save = mark
r = jc.run_cell_carried(s["arm"], s["seed"], s["T"], carry_dir=s["carry"], chunk=s["chunk"], max_chunks=s["chunks"])
json.dump(dict(got, lives=r["lives"], wall_s=r["wall_s"]), open(s["out"], "w"), default=float)
"""


def run(checkouts: dict, outdir, spec=None, block=BLOCK) -> dict:
    """{name: checkout} side by side -> {name: record}; a child that fails is an error record, never a silent gap."""
    procs, res = [], {}
    for name, (root, over) in {k: v if isinstance(v, tuple) else (v, {}) for k, v in checkouts.items()}.items():
        f = Path(outdir) / f"twin_{name}.json"
        s = dict(spec or SPEC, block=block, out=str(f), carry=str(Path(outdir) / f"twincarry_{name}"), **over)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        procs.append((name, f, subprocess.Popen([sys.executable, "-c", CHILD, json.dumps(s)], cwd=root, env=env,
                                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)))
    for name, f, p in procs:
        try:
            _, err = p.communicate(timeout=CHILD_CAP_S)
        except subprocess.TimeoutExpired:
            p.kill()
            _, err = p.communicate()
        res[name] = json.loads(f.read_text()) if p.returncode == 0 else {"error": f"rc {p.returncode}: {err.decode()[-800:]}"}
    return res


def compare(old: dict, new: dict, want=SPEC["chunk"] * SPEC["chunks"], block=BLOCK) -> dict:
    """SAME only if both ran whole, learned, had their nets redrawn, and nothing differs. An unread check is never SAME."""
    for n, r in (("old", old), ("new", new)):
        if r.get("error") or r.get("decisions") != want or r.get("resets", 0) < 1 or not r.get("net_arrays") \
                or len(r.get("rows") or []) != want // block or not r.get("lives"):
            return {"says": "NOT READ", "why": f"{n}: {str(r.get('error') or 'not whole')[-300:]}"}
    parted = next((i * block for i, (a, b) in enumerate(zip(old["rows"], new["rows"])) if a != b), None)
    diff = [k for k in ("rows", "lives", "nets") if old[k] != new[k]]
    return {"says": "DIFFERENT" if diff else "SAME", "differs_in": diff, "rows_part_in_block_from": parted}


JOB = r"""
import json, os, subprocess as _s, sys as _y
_s.run([_y.executable, "-m", "pip", "install", "-q"] + __PINS__, check=True)
_g = ["git", "-C", "/tmp/jack"]
_s.run(_g + ["fetch", "-q", "--depth", "1", "origin", __OLD__], check=True)
_s.run(_g + ["worktree", "add", "-q", "--detach", "/tmp/jack_old", __OLD__], check=True)
for _d, _p in (("/tmp/jack", __NEW__), ("/tmp/jack_old", __OLD__)):
    assert _s.run(["git", "-C", _d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == _p, (_d, _p)
os.chdir("/tmp/jack")
from experiments import e41m_twin as X
from experiments.j24_launch import host_chip
r = X.run({"old": "/tmp/jack_old", "new": "/tmp/jack"}, "/tmp")
json.dump({"old_pin": __OLD__, "new_pin": __NEW__, "host": host_chip(), "nproc": os.cpu_count(), "spec": X.SPEC, "runs": r,
           "verdict": X.compare(r["old"], r["new"])}, open(os.path.join(os.environ["JACK_OUT"], X.SUMMARY), "w"))
print("DONE", flush=True)
"""


def body(pin: str) -> str:
    from experiments.pilot_b import KERNEL_PINS
    if len(pin) != 40 or set(pin) - set("0123456789abcdef"):
        raise ValueError("the pin must be a full 40-hex sha")
    return JOB.replace("__PINS__", repr(list(KERNEL_PINS))).replace("__OLD__", repr(OLD)).replace("__NEW__", repr(pin))


def may_fly(read=REPEAT_READ, home=HOME) -> str | None:
    """Why not, or None. Needed only if D repeats, and a finished check is never bought twice."""
    if Path(home).exists():
        return f"{home} is already home"
    if not Path(read).exists():
        return "the five-seed repeat is not read yet"
    if '"says": "REPEATS' not in Path(read).read_text():
        return "the repeat does not say REPEATS: e4_d_1m.md is void"
    return None


def fly(pin: str) -> dict:
    from experiments.gpu import build_job, result_json, submit
    if why := may_fly():
        raise SystemExit(f"REFUSED: {why}")
    if subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != pin:
        raise SystemExit("REFUSED: launch from a checkout at the pin")      # build_job clones HEAD and checks it is pushed
    sub = submit(build_job(body(pin)), fetch=[SUMMARY], fetch_only=True, prefer="kaggle-cpu", est_hours=2.0, timeout_s=5 * 3600)
    if not (sub.ok and SUMMARY in sub.artifacts):
        raise SystemExit(f"STOP: the kernel brought nothing home: {sub.message}")
    r = dict(result_json(sub, SUMMARY), job_id=sub.job_id)
    HOME.parent.mkdir(parents=True, exist_ok=True)
    out = HOME if r["verdict"]["says"] != "NOT READ" else HOME.with_name(f"two_pins.failed_{Path(sub.job_id).name}.json")
    out.write_text(json.dumps(r) + "\n")
    print("READ ONCE", r["verdict"], r["host"], out, flush=True)
    return r


if __name__ == "__main__":
    if sys.argv[1:2] != ["fly"] or len(sys.argv) != 3:
        raise SystemExit(__doc__)
    fly(sys.argv[2])
