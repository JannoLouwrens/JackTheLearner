"""J53 (1): why does seeing make brain B WORSE than blind on E2's eye? Instrument check, names no brain.

(a) Per-channel statistics of the observation over N_STATS random-policy decisions, raw AND as
    brain B sees it after its normaliser (SB3 VecNormalize, norm_obs, clip 10, eps 1e-8 — the
    learner's exact recipe in `pilot_b.run_b`; stats here are the final running stats over the same
    decisions, applied to every decision), for E2's eye (row128, name paint) beside bins16 (S2-B).
(b) Is the food in the eye at all? Label = bearing of the NEAREST floor food in the body frame,
    8 bins of 45 deg. Features = the vision slice ONLY. Ridge (closed form, one-vs-rest least
    squares) and a 2-layer MLP (128 hidden, Adam, early stop on a validation split), trained on the
    first 70 % of N_PROBE random-policy decisions, scored on the last 30 % (held out in time).
    Chance = the held-out majority-class rate. Must-fail control: the same probes on a label
    permuted within the training split (should read chance on held out).

Worlds are brain A's in_world makers (`world="e2"` = pilot_b2.PILOT_E2_ARMS["E2-B"]'s world,
`world="s2"` = S2-B's), which are built by `pilot_world` exactly as B's chains build them.
Random policy = action_space.sample() seeded; seed 7301 (not a race, pilot or timing seed).

    PYTHONPATH=. nice -19 /data/venvs/jack-std/bin/python -m experiments.e2_diagnosis [N_PROBE]
writes /data/jack-logs/e2_diagnosis/e2_diagnosis.json; the text result is docs/research/e2_diagnosis.md.
"""
import json
import math
import os
import sys
import time

import numpy as np

OUT = "/data/jack-logs/e2_diagnosis"
SEED = 7301
N_STATS = 5_000
N_PROBE = 20_000
BINS = 8


def _bearing_bin(u) -> int:
    from experiments.fast_sim import body_yaw
    w = u.w
    me = np.asarray(w.data.xpos[w.rover_bid][:2])
    foods = u._food_xy()
    if len(foods) == 0:
        return -1
    d = foods - me
    f = d[np.argmin(np.linalg.norm(d, axis=1))]
    rel = (math.atan2(f[1], f[0]) - body_yaw(w)) % (2 * math.pi)
    return int(rel // (2 * math.pi / BINS)) % BINS


def collect(world: str, n: int, seed: int = SEED):
    from experiments.brain_a import in_world as iw
    from experiments.jack_env import SENSES
    if world == "e2nb":                  # J53 eye fix: E2-B with paint "namebits", built as iw builds e2
        from experiments.pilot_b2 import PILOT_RULE, pilot_world
        env = pilot_world("E2NB-B", PILOT_RULE["food_floor_only"], PILOT_RULE["eye_frame"],
                          PILOT_RULE["motor_frame"], PILOT_RULE["native_substep"])(seed)
    else:
        env = iw.make(seed, world=world)
    u = env.unwrapped
    env.action_space.seed(seed)
    o, _ = env.reset(seed=seed)
    ob = u.w.observe()
    vw = int(np.asarray(ob["vision"]).size)
    assert SENSES[0] == "vision", SENSES
    X, Y, deaths = np.zeros((n, o.shape[0]), np.float32), np.zeros(n, np.int64), 0
    for i in range(n):
        X[i], Y[i] = o, _bearing_bin(u)
        o, _, te, tr, _ = env.step(env.action_space.sample())
        if te or tr:
            deaths += 1
            o, _ = env.reset()
    return X, Y, vw, deaths


def vecnorm(X: np.ndarray):
    """SB3 VecNormalize: (x - mean) / sqrt(var + 1e-8), clip +-10; final stats over X."""
    mu, var = X.mean(0), X.var(0)
    return np.clip((X - mu) / np.sqrt(var + 1e-8), -10, 10)


def chan_stats(X: np.ndarray, vw: int) -> dict:
    def part(A):
        sd = A.std(0)
        return {"n": int(A.shape[1]), "min": float(A.min()), "max": float(A.max()),
                "mean_of_means": float(A.mean()), "median_sd": float(np.median(sd)),
                "max_sd": float(sd.max()), "n_const(sd<1e-6)": int((sd < 1e-6).sum()),
                "n_near_const(sd<1e-2)": int((sd < 1e-2).sum()),
                "frac_|x|>=9.9": float((np.abs(A) >= 9.9).mean()),
                "sum_var": float(A.var(0).sum())}
    Z = vecnorm(X)
    return {"raw": {"vision": part(X[:, :vw]), "rest": part(X[:, vw:])},
            "normalised": {"vision": part(Z[:, :vw]), "rest": part(Z[:, vw:]),
                           "share_of_input_variance_from_vision":
                               float(Z[:, :vw].var(0).sum() / max(Z.var(0).sum(), 1e-12))}}


def _ridge(Xtr, ytr, Xte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A, B = np.c_[A, np.ones(len(A))], np.c_[B, np.ones(len(B))]
    T = np.eye(BINS)[ytr]
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ T)
    return (B @ W).argmax(1)


def _mlp(Xtr, ytr, Xte, seed=0, epochs=60):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    B = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    y = torch.tensor(ytr)
    nv = len(A) // 8                       # last eighth of train = early-stop validation
    At, yt, Av, yv = A[:-nv], y[:-nv], A[-nv:], y[-nv:]
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, BINS))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    best, state, g = -1.0, None, torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(At), generator=g)
        for i in range(0, len(At), 256):
            idx = perm[i:i + 256]
            loss = torch.nn.functional.cross_entropy(net(At[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = float((net(Av).argmax(1) == yv).float().mean())
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return net(B).argmax(1).numpy()


def _conv(Xtr, ytr, Xte, seed=0, epochs=40, ch=2):
    """(b') a small CIRCULAR 1-D conv over the azimuths (shared weights: the same look is the same
    thing at every bearing — DrQ/SAC-AE's encoder family, cut to one row), then a linear readout.
    Vision is interleaved per azimuth (closeness, texture) for row128 -> reshape (n_az, ch)."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    def shape(X):
        Z = torch.tensor((X - mu) / sd, dtype=torch.float32)
        return Z.view(len(Z), -1, ch).transpose(1, 2)          # (N, ch, n_az)
    A, B, y = shape(Xtr), shape(Xte), torch.tensor(ytr)
    n_az = A.shape[2]
    nv = len(A) // 8
    At, yt, Av, yv = A[:-nv], y[:-nv], A[-nv:], y[-nv:]
    net = torch.nn.Sequential(
        torch.nn.Conv1d(ch, 16, 5, padding=2, padding_mode="circular"), torch.nn.ReLU(),
        torch.nn.Conv1d(16, 16, 5, padding=2, padding_mode="circular"), torch.nn.ReLU(),
        torch.nn.Flatten(), torch.nn.Linear(16 * n_az, BINS))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    best, state, g = -1.0, None, torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(At), generator=g)
        for i in range(0, len(At), 256):
            idx = perm[i:i + 256]
            loss = torch.nn.functional.cross_entropy(net(At[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = float((net(Av).argmax(1) == yv).float().mean())
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return net(B).argmax(1).numpy()


def conv_probe(V: np.ndarray, Y: np.ndarray, seed: int = SEED) -> dict:
    keep = Y >= 0
    V, Y = V[keep], Y[keep]
    cut = int(0.7 * len(V))
    Xtr, ytr, Xte, yte = V[:cut], Y[:cut], V[cut:], Y[cut:]
    yperm = np.random.default_rng(seed).permutation(ytr)
    return {"chance_majority": float(np.bincount(yte, minlength=BINS).max() / len(yte)),
            "conv1d": float((_conv(Xtr, ytr, Xte, ch=V.shape[1] // 128) == yte).mean()),
            "control_permuted_conv1d": float((_conv(Xtr, yperm, Xte, ch=V.shape[1] // 128) == yte).mean())}


def probe(V: np.ndarray, Y: np.ndarray, seed: int = SEED) -> dict:
    keep = Y >= 0
    V, Y = V[keep], Y[keep]
    cut = int(0.7 * len(V))
    Xtr, ytr, Xte, yte = V[:cut], Y[:cut], V[cut:], Y[cut:]
    chance = float(np.bincount(yte, minlength=BINS).max() / len(yte))
    yperm = np.random.default_rng(seed).permutation(ytr)
    acc = lambda p: float((p == yte).mean())   # noqa: E731
    return {"n_train": int(cut), "n_test": int(len(yte)), "chance_majority": chance,
            "ridge": acc(_ridge(Xtr, ytr, Xte)), "mlp": acc(_mlp(Xtr, ytr, Xte)),
            "control_permuted_ridge": acc(_ridge(Xtr, yperm, Xte)),
            "control_permuted_mlp": acc(_mlp(Xtr, yperm, Xte))}


def main_conv(n: int, world: str = "e2") -> int:
    """`conv [N] [e2|e2nb]`: (b') on E2's eye (default) or the namebits eye; same seed/policy/lives as
    main's e2 (collect is deterministic)."""
    t0 = time.process_time()
    X, Y, vw, deaths = collect(world, n)
    r = {"n_probe": n, "deaths": deaths, **conv_probe(X[:, :vw], Y),
         "cpu_s": round(time.process_time() - t0, 1)}
    tag = "" if world == "e2" else "_" + world
    json.dump(r, open(os.path.join(OUT, f"e2_diagnosis_conv{tag}.json"), "w"), indent=1)
    print(f"{world}-conv", json.dumps(r), flush=True)
    return 0


def main(argv) -> int:
    if len(argv) > 1 and argv[1] == "conv":
        os.makedirs(OUT, exist_ok=True)
        return main_conv(int(argv[2]) if len(argv) > 2 else N_PROBE,
                         argv[3] if len(argv) > 3 else "e2")
    worlds, name = ("e2", "s2"), "e2_diagnosis.json"
    if len(argv) > 1 and argv[1] == "namebits":     # J53 eye fix: the fixed eye beside bins16
        worlds, name, argv = ("e2nb", "s2"), "e2_diagnosis_namebits.json", argv[1:]
    n = int(argv[1]) if len(argv) > 1 else N_PROBE
    os.makedirs(OUT, exist_ok=True)
    res = {"seed": SEED, "n_probe": n, "n_stats": N_STATS, "bins": BINS, "worlds": {}}
    for world in worlds:
        t0 = time.process_time()
        X, Y, vw, deaths = collect(world, n)
        r = {"obs_width": int(X.shape[1]), "vision_width": vw, "deaths": deaths,
             "label_missing": int((Y < 0).sum()),
             "stats": chan_stats(X[:N_STATS], vw), "probe_vision_only": probe(X[:, :vw], Y)}
        r["cpu_s"] = round(time.process_time() - t0, 1)
        res["worlds"][world] = r
        print(world, json.dumps({k: r[k] for k in ("obs_width", "vision_width", "deaths", "cpu_s",
                                                  "probe_vision_only")}), flush=True)
    json.dump(res, open(os.path.join(OUT, name), "w"), indent=1)
    print("WROTE", os.path.join(OUT, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
