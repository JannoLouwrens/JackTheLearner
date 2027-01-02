"""The fair look behind turned_dry.py: in fresh hungry births, is the seat's brain (B + K1 + turned memories) fed more often than plain B + K1, or less? A look; it seats nothing.

    python -m experiments.turned_fair fetch | play OUT [back] | read OUT | odds | test

Why: turned_dry.py read LESS (7.1 of 24 lives against 16.8), against r5_turned.md's .37 x the starvations over whole lives. Its older arm was the five brains that never ran dry
in their own births (70 of 70 fed), so picked for being good; and the turned nets end a wipe cycle, his hungriest stretch. Here nobody is picked and both arms stand at the same place.

  T   his 20 turned brains (1481-1500): 500,000 decisions, 50,000 after the last wipe; dressed by turned_dry.fit from his own last look
  Z   the 20 plain B + K1 brains of page `four`'s arm Z (1721-1740): 300,000 decisions, 50,000 after the last wipe; dressed by the SAME fit. Its 16 added senses were always 0, so they are cut off
  s   beside: the nine filed plain brains that are not newborn nets, on their own scales (560k-960k, anywhere in a cycle)
1. HUNGRY BIRTHS: the same 24 births for every brain, seeds 30200-30223, never used; energy .4, ends at his first meal, his death or 1,500 decisions (hungry_strong.py's life).
2. HIS CLOTHES: each T and Z brain lives 4,000 ordinary decisions, world 30400 + its place in its arm; meals, against what ITS OWN kernel recorded for decisions 10,001-50,000 after the last wipe.
   That body went on learning and this one does not, in both arms alike. Worlds: round 4's room, born_free=True, his usual noise (one draw held 32).

RULE, committed 2027-01-02 before any of these lives and before any Z brain was fetched. Unit = the brain; its number = births fed of 24. Exact permutation of the 40 labels, one-sided, .025 each.
  clothes(arm) = meals eaten by the arm's 20 brains / meals their records promise for as many decisions; an arm is ITSELF iff that is >= .67
  MORE        iff T's sum is above Z's at p <= .025, and Z is itself
  LESS        iff Z's sum is above T's at p <= .025, and T is itself
  NOT READ    iff the p is there and the losing arm is not itself: then the look shows a badly dressed net, no brain
  NOT SHOWN   otherwise. Never "the same"
Beside, deciding nothing: of the births, how many ran dry (energy under .25 before a meal), and of those how many were fed after all: does he seldom get stuck, or does he get loose? · s · starvations in part 2.
VOID iff a life is missing or doubled. No extension, no second look.
Limits: T has 200,000 decisions more than Z, so MORE may be age; LESS would be in spite of it. T was born in the older kind of birth, Z in this one. A frozen net is not a learning Jack.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments import mark_look as m
from experiments import turned_dry as d

HOME = Path("/data/jack-logs/turned_fair")
FOUR, R5 = Path("/data/jack-logs/j71/four"), Path("/data/jack-logs/forge/r5/turned")
T_SEEDS, Z_SEEDS, S_SEEDS = d.T_SEEDS, tuple(range(1721, 1741)), (1461, 1462, 1463, 1464, 1465, 1466, 1467, 1468, 1470)
BIRTHS, E0, CAP, DRY, LONG = tuple(range(30200, 30224)), .4, 1500, .25, 4000
P, ITSELF = .025, .67
DRIVERS = [f"{a}{s}" for k in range(20) for a, q in (("T", T_SEEDS), ("Z", Z_SEEDS), ("s", S_SEEDS)) for s in q[k:k + 1]]


def fetch():
    from sbx import SAC
    import base64
    import zipfile

    import cloudpickle
    (HOME / "nets").mkdir(parents=True, exist_ok=True)
    filed = dict(zip(m.DONORS, m.donors()))
    for s in T_SEEDS:
        (HOME / "nets" / f"T{s}.npz").write_bytes((d.HOME / "nets" / f"T{s}.npz").read_bytes())
    for s in S_SEEDS:
        np.savez(HOME / "nets" / f"s{s}.npz", **filed[s])
    for u, s in enumerate(Z_SEEDS, 1):
        out = HOME / "nets" / f"Z{s}.npz"
        if out.exists():
            continue
        k = re.findall(r"^HOME (\S+)$", (FOUR / f"submit_{u}.try.log").read_text(), re.M)[-1]
        subprocess.run(["/data/venvs/kaggle/bin/kaggle", "kernels", "output", k, "-p", str(HOME / "zips"), "--file-pattern", f"brain_four_Z_{s}.zip"], check=True, stdout=subprocess.DEVNULL)
        f = HOME / "zips" / f"brain_four_Z_{s}.zip"
        p = SAC.load(f, device="cpu").policy.actor_state.params["params"]
        j = json.loads(zipfile.ZipFile(f).read("data"))
        norm, raw = (np.asarray(cloudpickle.loads(base64.b64decode(j[q][":serialized:"])), float).ravel() for q in ("_last_obs", "_last_original_obs"))
        if j["num_timesteps"] != 300000 or raw.shape != (138,) or norm[122:].any() or raw[122:].any():
            raise ValueError(f"Z{s}: not his end, or an added sense was not 0")
        net = {f"{x}_{w}": np.asarray(p[x][w], float) for x in p for w in ("kernel", "bias")}
        net["Dense_0_kernel"] = net["Dense_0_kernel"][:122]
        np.savez(out, **d.dressed(net, list(filed.values()), norm[:122], raw[:122]))
        f.unlink()
        print("Z", s, "dressed", flush=True)


def world(seed):
    from experiments import pilot_b2 as b2
    own, R = b2.make_world, b2.PILOT_RULE
    b2.make_world = lambda seed, *a, room=None, **k: own(seed, *a, room=dict(room or {}, born_free=True), **k)
    try:
        env = b2.pilot_world("R4-BK1", R["food_floor_only"], R["eye_frame"], R["motor_frame"], R["native_substep"])(seed)
    finally:
        b2.make_world = own
    if not env.unwrapped.born_free:
        raise ValueError("not this page's world")
    return env


def birth(z, seed) -> dict:
    from experiments import drives
    from experiments.hungry_strong import Actor
    env = world(seed)
    env.reset(seed=seed)
    w = env.unwrapped.w
    i = w.drives.state.i
    w.drives.state, w._prev_drive = drives.DriveState(e=E0, i=i), drives.DriveState(e=E0, i=i)
    o, a, dry, end = env.unwrapped._obs(w.observe()), Actor(z, np.random.default_rng([seed, 0])), None, "cap"
    for t in range(CAP):
        if dry is None and w.drives.state.e < DRY:
            dry = t
        o, _, term, _, info = env.step(a.act(np.asarray(o, float)))
        if info["meals_this_life"] > 0 or term:
            end = "ate" if info["meals_this_life"] > 0 else str(info.get("death_cause"))
            break
    return dict(part="birth", seed=seed, end=end, dry=dry, n=t + 1)


def ordinary(z, seed) -> dict:
    from experiments.hungry_strong import Actor
    env = world(seed)
    o, _ = env.reset(seed=seed)
    a, ate, now, starved = Actor(z, np.random.default_rng([seed, 0x100C])), 0, 0, 0
    for _ in range(LONG):
        o, _, term, trunc, info = env.step(a.act(np.asarray(o, float)))
        now = info["meals_this_life"]
        if term or trunc:
            ate, now, starved = ate + now, 0, starved + (term and info.get("death_cause") == "energy")
            o, _ = env.reset()
    return dict(part="ordinary", seed=seed, meals=int(ate + now), starved=int(starved))


def play(out, back=None):
    Path(out).mkdir(parents=True, exist_ok=True)
    for name in DRIVERS[::-1 if back else 1]:
        f = Path(out, f"{name}.json")
        if f.exists():
            continue
        z = dict(np.load(HOME / "nets" / f"{name}.npz", allow_pickle=False))
        rows = [birth(z, s) for s in BIRTHS]
        if name[0] != "s":
            q = T_SEEDS if name[0] == "T" else Z_SEEDS
            rows.append(ordinary(z, 30400 + q.index(int(name[1:]))))
        part = f.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(rows))
        part.rename(f)
        print(name, "lived", flush=True)


def promised() -> dict:
    """{brain: meals its own record promises for LONG decisions}."""
    from experiments.stay_alive import meals
    out = {}
    for f in sorted(R5.glob("r5_turned_?.json")):
        for k, c in json.loads(f.read_text())["cells"].items():
            if k[0] == "T":
                out["T" + k.split("|")[1]] = LONG / 1000 * meals(c["lives"], 460_000, 500_000)
    for u, s in enumerate(Z_SEEDS, 1):
        c = json.loads((FOUR / f"plate_{u}.json").read_text())["cells"]
        c = [v for k, v in c.items() if v.get("plate") == "Z" and v.get("seed") == s]
        out[f"Z{s}"] = LONG / 1000 * meals(c[0]["lives"], 260_000, 300_000)
    if set(out) != {n for n in DRIVERS if n[0] != "s"}:
        raise ValueError("a record is missing")
    return out


def above(a, b) -> float:
    """Exact: share of all splits of the pooled whole numbers in which a's part sums to at least what it does."""
    a, b = [int(x) for x in a], [int(x) for x in b]
    ways = [dict() for _ in range(len(a) + 1)]
    ways[0][0] = 1
    for x in a + b:
        for k in range(len(a) - 1, -1, -1):
            for s, c in ways[k].items():
                ways[k + 1][s + x] = ways[k + 1].get(s + x, 0) + c
    last = ways[len(a)]
    return sum(c for s, c in last.items() if s >= sum(a)) / sum(last.values())


def judge(fed, clothes) -> dict:
    T, Z = [fed[f"T{s}"] for s in T_SEEDS], [fed[f"Z{s}"] for s in Z_SEEDS]
    up, down, fits = above(T, Z), above(Z, T), {a: clothes[a] >= ITSELF for a in "TZ"}
    says = ("MORE" if fits["Z"] else "NOT READ") if up <= P else ("LESS" if fits["T"] else "NOT READ") if down <= P else "NOT SHOWN"
    return dict(says=says, p_more=round(up, 5), p_less=round(down, 5), clothes=clothes, T=T, Z=Z)


def read_rows(got, promise) -> dict:
    if set(got) != set(DRIVERS):
        raise ValueError("VOID: a brain is missing")
    for n, R in got.items():
        if sorted(r["seed"] for r in R if r["part"] == "birth") != list(BIRTHS) or len(R) != len(BIRTHS) + (n[0] != "s"):
            raise ValueError(f"VOID: {n}'s lives are not the ones asked for")
    B = {n: [r for r in R if r["part"] == "birth"] for n, R in got.items()}
    O = {n: R[-1] for n, R in got.items() if n[0] != "s"}
    arm = lambda a: [n for n in DRIVERS if n[0] == a]
    fed = {n: sum(r["end"] == "ate" for r in R) for n, R in B.items()}
    clothes = {a: round(sum(O[n]["meals"] for n in arm(a)) / sum(promise[n] for n in arm(a)), 3) for a in "TZ"}
    beside = {}
    for a in "TZs":
        L = [r for n in arm(a) for r in B[n]]
        dry = [r for r in L if r["dry"] is not None]
        beside[a] = dict(births=len(L), fed=sum(r["end"] == "ate" for r in L), ran_dry=len(dry), fed_after_all=sum(r["end"] == "ate" for r in dry), by_brain=[fed[n] for n in arm(a)])
        if a != "s":
            beside[a].update(meals=sum(O[n]["meals"] for n in arm(a)), promised=round(sum(promise[n] for n in arm(a)), 1), starved_ordinary=sum(O[n]["starved"] for n in arm(a)))
    return dict(judge(fed, clothes), beside=beside)


def read(out) -> dict:
    f = HOME / "read.json"
    if f.exists():
        raise SystemExit("REFUSED: read once already")
    r = read_rows({p.stem: json.loads(p.read_text()) for p in Path(out).glob("*.json")}, promised())
    f.write_text(json.dumps(r, indent=1))
    return r


def odds(draws=400):
    """A brain's share of births fed: the nine filed brains' own spread (5/14 to 14/14), redrawn and moved by g; then 24 births one by one."""
    rng, own = np.random.default_rng(1), np.array([14, 14, 14, 6, 5, 13, 14, 10, 14]) / 14
    for g in (0, -.1, -.2, -.3):
        hit = 0
        for _ in range(draws):
            x, y = (rng.binomial(24, np.clip(rng.choice(own, 20) + k, .02, .98)) for k in (0, g))
            hit += above(x, y) <= P
        print(f"one arm feeds {-g:.1f} less of its births: seen {hit / draws:.2f}", flush=True)


def test():
    import itertools
    a, b = [3, 5, 9], [1, 5, 2, 4]
    pool = a + b
    brute = np.mean([sum(pool[i] for i in c) >= sum(a) for c in itertools.combinations(range(7), 3)])
    assert abs(above(a, b) - brute) < 1e-12

    def lives(t, z, ate_t=10, ate_z=10):
        n = lambda name: {"T": t, "Z": z, "s": 12}[name[0]] + int(name[1:]) % 3
        return {name: [dict(part="birth", seed=s, end="ate" if k < n(name) else "energy", dry=None if k < 5 else 9) for k, s in enumerate(BIRTHS)]
                + ([dict(part="ordinary", seed=0, meals=ate_t if name[0] == "T" else ate_z, starved=0)] if name[0] != "s" else []) for name in DRIVERS}
    promise = {n: 10. for n in DRIVERS if n[0] != "s"}
    says = lambda *a: read_rows(lives(*a), promise)["says"]
    assert says(18, 10) == "MORE" and says(10, 18) == "LESS" and says(12, 12) == "NOT SHOWN"
    assert says(10, 18, 5) == "NOT READ" and says(18, 10, 10, 5) == "NOT READ" and says(18, 10, 5) == "MORE"
    bad = lives(12, 12)
    bad["T1481"] = bad["T1481"][1:]
    short = lives(12, 12)
    short.pop("Z1730")
    for x in (bad, short):
        try:
            read_rows(x, promise)
        except ValueError:
            continue
        raise AssertionError("a wrong set of lives was read")
    print("tests pass")


if __name__ == "__main__":
    a = sys.argv[1:]
    r = {"fetch": fetch, "play": play, "read": read, "odds": odds, "test": test}[a[0]](*a[1:])
    if r:
        print(json.dumps(r))
