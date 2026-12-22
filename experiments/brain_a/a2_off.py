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


def run_lost(r: dict):
    """Ruling 163: a run cut (stop rule or deadline), crashed (rc != 0), failed its unit check, or with
    no episode list is LOST -> its seed is NOT JUDGED, never scored from a partial window. None = whole."""
    if r.get("episodes") is None:
        return "no episode list"
    if r.get("cut"):
        return "cut"
    if r.get("rc") not in (0,):
        return f"rc {r.get('rc')}"
    if not (r.get("unit") or {}).get("ok"):
        return "unit check not ok"
    return None


def judge(per_seed: dict, twin_episodes, lost: dict = None) -> dict:
    """per_seed: {seed: [(end_env_step, return)]}; twin_episodes: the lr-0 copy's, or None.
    lost: {seed or "twin": why} from run_lost; any entry -> NOT JUDGED (ruling 163, no substitute)."""
    extra = sorted(set(per_seed) - set(SEEDS))
    if extra:
        raise ValueError(f"A2-off is judged on seeds {SEEDS} only; refused: {extra}")
    out = {"row": "A2-off", "band": BAND, "window": "(P-40K, P]", "seeds": sorted(per_seed)}
    if lost:
        out.update(verdict="NOT JUDGED", why=f"lost runs (ruling 163): {lost}", lost=lost)
        return out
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


# The prereg's stop rule ("a seed's first-hour rate projects > 3 T4-h -> stopped, the rate written"):
# a running Kaggle session's log is invisible to the box, so the KERNEL applies it to itself. Clock =
# the sheeprl process's own wall time (install excluded); projection = elapsed x 200K / last
# episode-end policy_step (compile warm-up counted against it: conservative). Checked once.
RATE_CHECK_S = 3600
RATE_STOP_S = 3 * 3600


def rate_verdict(elapsed_s: float, last_step: int) -> dict:
    proj = float("inf") if last_step <= 0 else elapsed_s * TOTAL_POLICY / last_step
    return {"elapsed_s": round(elapsed_s, 1), "policy_step": int(last_step),
            "projected_s": None if proj == float("inf") else round(proj, 1),
            "stop": proj > RATE_STOP_S}


def run_one(seed: int, twin: bool, out_dir: str, device: str = "cuda", deadline: float = None,
            cmd_prefix: tuple = None, rate_check_s: float = RATE_CHECK_S, clock=None) -> dict:
    """One unmodified sheeprl process; killed at once on a failed unit check (no GPU time spent on a
    mis-counted axis); SIGINT at the deadline, the cut run kept and marked; SIGINT at the first-hour
    rate check if it projects > 3 T4-h (rec["rate"]["stop"]). `cmd_prefix` = tests. `clock` = the rate
    check's clock (default the wall): on a machine that freezes this job for a neighbour, time awake."""
    name = f"{TAG}_s{seed}" + ("_twin" if twin else "")
    logdir = _os.path.join(out_dir, "logs_" + name)
    cmd = list(cmd_prefix or [_sys.executable, "-m", "sheeprl"]) + overrides(seed, twin) + [
        f"fabric.accelerator={device}", f"log_root={logdir}"]
    logf = _os.path.join(out_dir, name + ".log")
    print("RUN", name, " ".join(cmd), flush=True)
    t0 = _time.time()
    clock = clock or _time.time
    c0 = clock()
    rec = {"name": name, "row": "A2-off", "seed": seed, "twin": twin, "cmd": cmd, "cut": False, "unit": None,
           "rate": None}
    with open(logf, "w") as log:
        # PYTHONUNBUFFERED: sheeprl prints episode lines without flush; to a file Python block-buffers
        # (8 KB), so the 1-h rate check read 0 steps and cut s30 at 84,000 (projected 2.38 T4-h).
        p = _sp.Popen(cmd, cwd=out_dir, stdout=log, stderr=_sp.STDOUT,
                      env=dict(_os.environ, PYTHONUNBUFFERED="1"))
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
            if rec["rate"] is None and clock() - c0 >= rate_check_s:
                steps = [int(m.group(1)) for m in EP_RE.finditer(open(logf, errors="replace").read())]
                rec["rate"] = rate_verdict(clock() - c0, max(steps, default=0))
                print("RATE", name, _json.dumps(rec["rate"]), flush=True)
                if rec["rate"]["stop"]:
                    rec["cut"] = True
                    p.send_signal(_signal.SIGINT)
                    try:
                        p.wait(120)
                    except _sp.TimeoutExpired:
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


# ---- OPEN 2 (J37): size 1M layer by layer, measured on the BUILT modules, before any score ----
# The authors' preset (Ext. Data Table 4: hidden 64, 512 recurrent, 4 codes) as the official code
# spells it: /data/src/dreamerv3_e01491f/dreamerv3/configs.yaml L89-L101 (agent defaults) with
# `size1m` L120-L123 applied (rssm deter 512 / hidden 64 / classes 4; units 64). Measured from the
# torch modules sheeprl builds, not from its config keys, so a key the code ignores is caught too.
EXPECT_1M = {"deter": 512, "blocks": 8, "rssm_hidden": [64], "stoch_x_classes": 32 * 4,
             "imglayers": 2, "obslayers": 1, "dynlayers": 1,
             "enc_layers": 3, "enc_units": [64], "dec_layers": 3, "dec_units": [64],
             "rew_layers": 1, "rew_units": [64], "rew_bins": 255, "con_layers": 1, "con_units": [64],
             "actor_layers": 3, "actor_units": [64], "critic_layers": 3, "critic_units": [64],
             "critic_bins": 255}
PARAMS_NOTE = "~0.64M for a 30-number body (dreamer_engineering.md, 'my count'); beside, decides nothing"


def _linears(module, prefix=""):
    """Ordered (name, in, out, blocks) of every Linear / BlockLinear under `module` (by prefix)."""
    out = []
    for n, m in module.named_modules():
        if not n.startswith(prefix):
            continue
        kind = type(m).__name__
        if kind in ("Linear", "BlockLinear") and hasattr(m, "in_features"):
            out.append((n, m.in_features, m.out_features, getattr(m, "blocks", 1)))
    return out


def measure_model(wm, actor, critic) -> dict:
    """The layer-by-layer facts of a built DreamerV3.5 agent (sheeprl 0.8.5 module names)."""
    def unwrap(m):
        return getattr(m, "_forward_module", m)
    enc = _linears(unwrap(wm.encoder))
    rec = unwrap(wm.rssm.recurrent_model)
    gates = rec.gates
    proj = [l for l in _linears(rec) if "projection" in l[0]]
    dyn = [l for l in _linears(rec) if l[0].startswith("hidden")]
    trans = _linears(unwrap(wm.rssm.transition_model))
    rep = _linears(unwrap(wm.rssm.representation_model))
    dec = _linears(unwrap(wm.observation_model))
    dec_body = [l for l in dec if "heads" not in l[0]]
    rew = _linears(unwrap(wm.reward_model))
    con = _linears(unwrap(wm.continue_model))
    act = _linears(unwrap(actor))
    act_body = [l for l in act if "heads" not in l[0]]
    cri = _linears(unwrap(critic))
    stoch_in = [l[1] for l in proj if "stochastic" in l[0]]
    count = lambda *ms: sum(p.numel() for m in ms for p in m.parameters())
    return {"deter": gates.out_features // 3, "blocks": gates.blocks,
            "rssm_hidden": sorted({l[2] for l in proj} | {l[2] for l in trans[:-1]} | {l[2] for l in rep[:-1]}),
            "stoch_x_classes": stoch_in[0] if len(set(stoch_in + [trans[-1][2], rep[-1][2]])) == 1 else
                               ("MISMATCH", stoch_in, trans[-1][2], rep[-1][2]),
            "imglayers": len(trans) - 1, "obslayers": len(rep) - 1, "dynlayers": len(dyn),
            "enc_layers": len(enc), "enc_units": sorted({l[2] for l in enc}),
            "dec_layers": len(dec_body), "dec_units": sorted({l[2] for l in dec_body}),
            "rew_layers": len(rew) - 1, "rew_units": sorted({l[2] for l in rew[:-1]}), "rew_bins": rew[-1][2],
            "con_layers": len(con) - 1, "con_units": sorted({l[2] for l in con[:-1]}),
            "actor_layers": len(act_body), "actor_units": sorted({l[2] for l in act_body}),
            "critic_layers": len(cri) - 1, "critic_units": sorted({l[2] for l in cri[:-1]}),
            "critic_bins": cri[-1][2],
            "params": {"world_model": count(wm), "actor": count(actor), "critic": count(critic)}}


def size_verdict(measured: dict) -> dict:
    """ok iff every EXPECT_1M key measures exactly; params printed beside, deciding nothing."""
    bad = {k: (measured.get(k), v) for k, v in EXPECT_1M.items() if measured.get(k) != v}
    return {"ok": not bad, "mismatch": bad, "params": measured.get("params"), "params_note": PARAMS_NOTE}


def build_and_measure(seed: int, twin: bool = False, obs_dim: int = 5, act_dim: int = 1) -> dict:
    """Compose THIS arm's overrides with sheeprl's own Hydra configs, build the agent on CPU (no
    env, no step), measure it. cartpole: 5 state numbers, 1 continuous action."""
    import gymnasium
    import numpy as np
    from hydra import compose, initialize_config_module
    from lightning import Fabric
    from omegaconf import OmegaConf
    from sheeprl.algos.dreamer_v3_5.agent import build_agent
    from sheeprl.utils.utils import dotdict
    ov = [o for o in overrides(seed, twin) if not o.startswith("algo.compile.")]
    with initialize_config_module("sheeprl.configs", version_base="1.3"):
        cfg = compose("config", overrides=ov + ["fabric.accelerator=cpu", "algo.compile.enabled=False"])
    cfg = dotdict(OmegaConf.to_container(cfg, resolve=True))
    obs = gymnasium.spaces.Dict({"state": gymnasium.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)})
    wm, actor, critic, _tc, _player = build_agent(Fabric(accelerator="cpu", devices=1), [act_dim], True, cfg, obs)
    m = measure_model(wm, actor, critic)
    v = size_verdict(m)
    v["measured"] = m
    return v


def size_report_lines(v: dict) -> list:
    m = v.get("measured", {})
    out = [f"SIZE1M {'OK' if v['ok'] else 'MISMATCH'} (Ext. Data Table 4 / official size1m)"]
    for k, want in EXPECT_1M.items():
        got = m.get(k)
        out.append(f"  {k:16s} ours {got!s:12s} theirs {want!s:12s} {'' if got == want else '<-- DIFFERS'}")
    out.append(f"  params {v.get('params')}  ({PARAMS_NOTE})")
    return out


def fetch_name(seed: int, twin: bool) -> str:
    return f"brain_a_a2off_s{seed}" + ("_twin" if twin else "") + ".json"


DEADLINE_S = 10.5 * 3600      # Kaggle's session cap is 12 h; a seed is priced at ~2.1 T4-h
_KERNEL_TAIL = r"""
import os, time
from experiments.brain_a.a2_off import run_one, fetch_name, DEADLINE_S, build_and_measure, size_report_lines
_plan = __PLAN__
_t_end = time.time() + DEADLINE_S
_res = {"row": "A2-off", "runs": []}
try:   # OPEN 2: the built model is measured against size1m BEFORE any GPU step; a mismatch runs nothing
    _res["size1m"] = build_and_measure(*_plan[0])
except Exception as _e:
    _res["size1m"] = {"ok": False, "error": repr(_e)[:2000]}
print("\n".join(size_report_lines(_res["size1m"])) if "measured" in _res["size1m"] else _res["size1m"], flush=True)
json.dump(_res, open(os.path.join(WORK, __FETCH__), "w"))
for _seed, _twin in (_plan if _res["size1m"].get("ok") else []):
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
    layers [SEED]          (OPEN 2: build the model on CPU, print size1m layer by layer; sheeprl venv)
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
    if cmd == "layers":     # OPEN 2 locally (needs sheeprl 0.8.5: /data/venvs/jack-a-probe)
        v = build_and_measure(seeds[0] if seeds else SEEDS[0], twin)
        print("\n".join(size_report_lines(v)))
        return 0 if v["ok"] else 5
    if cmd == "score":
        per_seed, twin_eps = {}, None
        files = sorted(glob.glob(_os.path.join(OUT, "a2off_s*.json")))
        unsized = [p for p in files if not ((_json.load(open(p)) or {}).get("size1m") or {}).get("ok")]
        if unsized:     # OPEN 2: the size is compared before any score is read
            print("REFUSED: no size1m OK print in", [_os.path.basename(p) for p in unsized], "- nothing scored.")
            return 5
        lost = {}
        for p in files:
            for r in (_json.load(open(p)) or {}).get("runs", []):
                why = run_lost(r)
                if why:
                    lost["twin" if r.get("twin") else r["seed"]] = why
                    continue
                # runner files hold (env_step, return, env_index); judge() wants (env_step, return)
                eps = [(e[0], e[1]) for e in r["episodes"]]
                if r.get("twin"):
                    twin_eps = eps
                else:
                    per_seed[r["seed"]] = eps
        print(_json.dumps(judge(per_seed, twin_eps, lost), indent=1, default=str))
        return 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    _sys.exit(main(_sys.argv))
