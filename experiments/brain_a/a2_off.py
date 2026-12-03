"""A2-off — brain A at its authors' CURRENT preset, read at 200K (order J37, ruling 154).

Rule text: `docs/research/prereg/a2_official.md` (DRAFT until frozen under ruling 135). This file is
the row's SCORER only; the kernel (repeat 1, replay_ratio 1.0, its own unit check) is built at launch.
The frozen rows (`rows.py`) are not touched: this arm has its own band, window, seeds and no extension.

Published (Nature 2025 supplement Fig. 5, vector-read, PUBLISHED_PRIORS §33):
    cartpole_swingup  200K env steps  811.4 +- 29.4 (5 seeds)  -> band 752.6 .. 870.2 (rows.py's +-2)
    printed beside, deciding nothing: 120K  645.4 +- 56.1      -> 533.2 .. 757.6
Window: the curve's 40K bin, episodes ENDING in (P - 40K, P]. Env steps = decisions (repeat 1).
Verdict on seeds 30, 31, 32 ONLY: REPRODUCES iff the 3-seed mean @200K lies in the band; the
never-trains twin (seed 30, lr 0) must score below 752.6 @200K, else VOID; no extension; a missing
seed or twin = NOT JUDGED (never re-bought, never scored as zero).
"""
from __future__ import annotations

SEEDS = (30, 31, 32)
TWIN_SEED = 30
POINT = 200_000
BESIDE = 120_000
WINDOW = 40_000
PUBLISHED = {POINT: (811.4, 29.4), BESIDE: (645.4, 56.1)}


def band(mean: float, sd: float) -> tuple:
    return (round(mean - 2 * sd, 1), round(min(1000.0, mean + 2 * sd), 1))


BAND = band(*PUBLISHED[POINT])          # (752.6, 870.2) — ruling 154's numbers
assert BAND == (752.6, 870.2), BAND


def score(episodes, point: int):
    """episodes: [(end_env_step, return)]. Mean return of episodes ending in (P - 40K, P]; None = none."""
    xs = [r for s, r in episodes if point - WINDOW < s <= point]
    return sum(xs) / len(xs) if xs else None


def judge(per_seed: dict, twin_episodes) -> dict:
    """per_seed: {seed: [(end_env_step, return)]}; twin_episodes: the lr-0 copy's, or None."""
    extra = sorted(set(per_seed) - set(SEEDS))
    if extra:
        raise ValueError(f"A2-off is judged on seeds {SEEDS} only; refused: {extra}")
    out = {"row": "A2-off", "band": BAND, "window": "(P-40K, P]", "seeds": sorted(per_seed)}
    missing = sorted(set(SEEDS) - set(per_seed))
    scores = {s: score(e, POINT) for s, e in per_seed.items()}
    twin = score(twin_episodes, POINT) if twin_episodes is not None else None
    out.update(scores=scores, twin=twin)
    out["beside_120K"] = {"band": band(*PUBLISHED[BESIDE]), "deciding": False,
                          "scores": {s: score(e, BESIDE) for s, e in per_seed.items()}}
    if missing or twin_episodes is None:
        out["verdict"] = "NOT JUDGED"
        out["why"] = f"missing seeds {missing}" if missing else "twin missing"
        return out
    if any(v is None for v in scores.values()) or twin is None:
        out["verdict"] = "NOT JUDGED"
        out["why"] = "no episode in the 200K window"
        return out
    if twin >= BAND[0]:
        out["verdict"] = "VOID"
        out["why"] = f"never-trains twin {twin:.1f} not below {BAND[0]}"
        return out
    mean = sum(scores.values()) / len(scores)
    out["mean"] = mean
    if BAND[0] <= mean <= BAND[1]:
        out["verdict"] = "REPRODUCES"
    else:
        out["verdict"] = "MISS ABOVE" if mean > BAND[1] else "MISS BELOW"
    return out


# ---------------------------------------------------------------------------------------------
# KERNEL (prereg OPEN 1). rows.py's runner assumes action repeat 2 (env step = 2 x policy_step, first
# episode line at policy_step 2,000) and stays untouched; this arm has its own overrides, parser,
# unit check and runner. sheeprl's policy_step counts decisions x envs, so at repeat 1 with 4 envs a
# 1,000-frame DMC episode ends at policy_step 4,000 for envs 0-3, and env step = policy_step.
# The twin (OPEN 3 default): rows.py's mechanism, learning_starts = 2 x total -> no gradient step.
# ---------------------------------------------------------------------------------------------
import json as _json
import os as _os
import re as _re
import signal as _signal
import subprocess as _sp
import sys as _sys
import time as _time

ACTION_REPEAT = 1
NUM_ENVS = 4
EPISODE_FRAMES = 1000
FIRST_EPISODE_POLICY_STEP = EPISODE_FRAMES // ACTION_REPEAT * NUM_ENVS   # 4,000
TOTAL_POLICY = POINT // ACTION_REPEAT                                      # 200,000
EP_RE = _re.compile(r"policy_step=(\d+), reward_env_(\d+)=([-+0-9.eE]+|nan|inf)")
TAG = "A2off"


def off_base() -> list:
    """rows.BASE with the two preset changes ruling 154 lists (repeat 1, replay_ratio 1.0 = 1024 /
    (16 x 64)); everything else byte for byte."""
    from experiments.brain_a.rows import BASE
    out = [o for o in BASE if not o.startswith(("env.action_repeat=", "algo.replay_ratio="))]
    assert len(out) == len(BASE) - 2, "rows.BASE lost a key this arm replaces"
    return out + [f"env.action_repeat={ACTION_REPEAT}", "algo.replay_ratio=1.0"]


def overrides(seed: int, twin: bool = False) -> list:
    if seed not in SEEDS:
        raise ValueError(f"A2-off runs seeds {SEEDS} only; refused: {seed}")
    if twin and seed != TWIN_SEED:
        raise ValueError(f"the twin is seed {TWIN_SEED}")
    out = off_base() + ["env.wrapper.domain_name=cartpole", "env.wrapper.task_name=swingup",
                        f"seed={seed}", f"algo.total_steps={TOTAL_POLICY}"]
    if twin:
        out.append(f"algo.learning_starts={2 * TOTAL_POLICY}")
    return out


def parse_episodes(text: str) -> list:
    """Runner stdout -> [(end_env_step, return, env_index)]; env step = policy_step at repeat 1."""
    return [(ACTION_REPEAT * int(m.group(1)), float(m.group(3)), int(m.group(2)))
            for m in EP_RE.finditer(text)]


def unit_check(text: str):
    """None while no episode has ended; else (ok, reason) from the first episode lines."""
    eps = [(int(m.group(1)), int(m.group(2))) for m in EP_RE.finditer(text)]
    if not eps:
        return None
    first = eps[0][0]
    envs = sorted(i for s, i in eps if s == first)
    ok = first == FIRST_EPISODE_POLICY_STEP and envs == list(range(NUM_ENVS))
    return ok, (f"first episode at policy_step={first} for envs {envs} (expect "
                f"{FIRST_EPISODE_POLICY_STEP} for {list(range(NUM_ENVS))})")


def run_one(seed: int, twin: bool, out_dir: str, device: str = "cuda", deadline: float = None,
            cmd_prefix: tuple = None) -> dict:
    """One unmodified sheeprl process; killed at once on a failed unit check (no GPU time spent on a
    mis-counted axis); SIGINT at the deadline, the cut run kept and marked. `cmd_prefix` = tests."""
    name = f"{TAG}_s{seed}" + ("_twin" if twin else "")
    logdir = _os.path.join(out_dir, "logs_" + name)
    cmd = list(cmd_prefix or [_sys.executable, "-m", "sheeprl"]) + overrides(seed, twin) + [
        f"fabric.accelerator={device}", f"log_root={logdir}"]
    logf = _os.path.join(out_dir, name + ".log")
    print("RUN", name, " ".join(cmd), flush=True)
    t0 = _time.time()
    rec = {"name": name, "row": "A2-off", "seed": seed, "twin": twin, "cmd": cmd, "cut": False, "unit": None}
    with open(logf, "w") as log:
        p = _sp.Popen(cmd, cwd=out_dir, stdout=log, stderr=_sp.STDOUT)
        while p.poll() is None:
            _time.sleep(0.2 if cmd_prefix else 5)
            if rec["unit"] is None:
                u = unit_check(open(logf, errors="replace").read())
                if u is not None:
                    rec["unit"] = {"ok": u[0], "reason": u[1]}
                    print("UNIT", name, u[0], u[1], flush=True)
                    if not u[0]:
                        p.kill()
                        break
            if deadline is not None and _time.time() > deadline:
                rec["cut"] = True
                p.send_signal(_signal.SIGINT)
                try:
                    p.wait(120)
                except _sp.TimeoutExpired:
                    p.kill()
                break
        p.wait()
    text = open(logf, errors="replace").read()
    if rec["unit"] is None:
        u = unit_check(text)
        rec["unit"] = None if u is None else {"ok": u[0], "reason": u[1]}
    rec["rc"] = p.returncode
    rec["wall_s"] = round(_time.time() - t0, 1)
    rec["episodes"] = parse_episodes(text)
    if rec["rc"] not in (0, None) and not rec["cut"]:
        rec["log_tail"] = text[-3000:]
    return rec


def fetch_name(seed: int, twin: bool) -> str:
    return f"brain_a_a2off_s{seed}" + ("_twin" if twin else "") + ".json"


DEADLINE_S = 10.5 * 3600      # Kaggle's session cap is 12 h; a seed is priced at ~2.1 T4-h
_KERNEL_TAIL = r"""
import os, time
from experiments.brain_a.a2_off import run_one, fetch_name, DEADLINE_S
_plan = __PLAN__
_t_end = time.time() + DEADLINE_S
_res = {"row": "A2-off", "runs": []}
for _seed, _twin in _plan:
    _r = run_one(_seed, _twin, WORK, "cuda", _t_end)
    _res["runs"].append(_r)
    json.dump(_res, open(os.path.join(WORK, __FETCH__), "w"))
    if not (_r["unit"] or {}).get("ok", False):
        break
print("RESULT " + json.dumps([(x["name"], x.get("rc"), x.get("cut"), len(x.get("episodes", []))) for x in _res["runs"]]), flush=True)
print("DONE", flush=True)
"""


def kernel_body(seed: int, twin: bool = False) -> str:
    """One session = one seed (the twin, when asked, is its own session: lr 0 takes no gradient
    step, so it is cheap but still a separate file). Same tested install head as every A arm."""
    overrides(seed, twin)                   # refuses a seed outside the rule before any push
    from experiments.brain_a.rows import _kernel_head
    return _kernel_head() + (_KERNEL_TAIL.replace("__PLAN__", repr([(seed, twin)]))
                             .replace("__FETCH__", repr(fetch_name(seed, twin))))


# ---- push (J37 (2)): one seed per Kaggle session, Kaggle ONLY, refused until the rule is FROZEN ----
PREREG = "docs/research/prereg/a2_official.md"
OUT = "/data/jack-logs/brain_a/a2off"
EST_HOURS = {False: 2.5, True: 1.0}   # seed ~2.1 T4-h (§2 rate) + install; twin takes no gradient step


def prereg_frozen(text: str) -> bool:
    """The FIRST status line decides; asterisks ignored. A line merely mentioning FROZEN is not it."""
    status = [l.strip().strip("*").strip() for l in text.splitlines()
              if l.strip().lstrip("*").startswith("STATUS:")]
    return bool(status) and status[0].startswith("STATUS: FROZEN")


def local_name(seed: int, twin: bool) -> str:
    return fetch_name(seed, twin).replace("brain_a_", "")


def size_line(seed: int, twin: bool) -> str:
    """OPEN 2's print: what one session costs before it is pushed (the branch stops a seed > 3 T4-h)."""
    return (f"SIZE A2-off s{seed}{' twin' if twin else ''}: {TOTAL_POLICY:,} policy steps, "
            f"est {EST_HOURS[twin]} T4-h, stop rule > 3 T4-h at the first hour's rate, "
            f"box watcher {DEADLINE_S / 3600:.1f} h")


def main(argv, root: str = None, _submit=None) -> int:
    """kernel SEED [--twin]   (one session, Kaggle only; refused unless a2_official.md is FROZEN)
    size SEED [--twin]     (print the session's size, push nothing)
    score                  (judge every harvested a2off file; run ONCE, by the order)"""
    import glob
    root = root or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    cmd = argv[1] if len(argv) > 1 else ""
    twin = "--twin" in argv
    seeds = [int(a) for a in argv[2:] if a.isdigit()]
    if cmd in ("kernel", "size"):
        if len(seeds) != 1:
            print("one seed per session, from", SEEDS)
            return 2
        try:
            overrides(seeds[0], twin)
        except ValueError as e:
            print("REFUSED:", e)
            return 2
        print(size_line(seeds[0], twin), flush=True)
        if cmd == "size":
            return 0
        if not prereg_frozen(open(_os.path.join(root, PREREG)).read()):
            print(f"REFUSED: {PREREG} is not FROZEN (ruling 135). Nothing submitted.")
            return 3
        if _submit is None:
            from experiments.gpu import submit as _submit
        from experiments.gpu import build_job, result_json
        # Kaggle only: gpu.submit skips Colab when the timeout exceeds JACK_ITER_DEADLINE (w1_walker's
        # ruling-162 device); a refusal stays a refusal and the next seat is waited for.
        _os.environ["JACK_ITER_DEADLINE"] = str(_time.time())
        name = fetch_name(seeds[0], twin)
        sub = _submit(build_job(kernel_body(seeds[0], twin)), prefer="kaggle", est_hours=EST_HOURS[twin],
                      timeout_s=int(DEADLINE_S + 1800), fetch=[name], fetch_only=True)
        print("SUBMIT", sub.backend, sub.ok, sub.job_id, sub.message, flush=True)
        if not sub.ok:
            return 1
        if sub.backend != "kaggle":
            print(f"REFUSED: came back from {sub.backend}; A2-off runs on Kaggle only. Not written.")
            return 4
        _os.makedirs(OUT, exist_ok=True)
        dst = _os.path.join(OUT, local_name(seeds[0], twin))
        open(dst, "w").write(_json.dumps(result_json(sub, name)))
        print("WROTE", dst, flush=True)
        return 0
    if cmd == "score":
        per_seed, twin_eps = {}, None
        for p in sorted(glob.glob(_os.path.join(OUT, "a2off_s*.json"))):
            for r in (_json.load(open(p)) or {}).get("runs", []):
                if r.get("twin"):
                    twin_eps = r.get("episodes")
                else:
                    per_seed[r["seed"]] = r.get("episodes")
        print(_json.dumps(judge(per_seed, twin_eps), indent=1, default=str))
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    _sys.exit(main(_sys.argv))
