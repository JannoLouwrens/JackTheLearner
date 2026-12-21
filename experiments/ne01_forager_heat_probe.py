"""NE.01 gate-4 diagnosis probe (JACK 2026-12-21, orders stale -> top blocker).

NE.01's last row (11-16, FAIL) has the hand-written forager dying of
hyperthermia at ~1,180 s on 1 of 3 seeds. This replays `_forager` exactly as
the spec runs it (same seeds, same shelter pose) but records the RAW need
state + occlusion + night flag per decision instead of the deltas, and prints
for each seed: alive/cause/death_s, and the last 60 s before death (T, w, f,
occ, night). Read-only: writes nothing to the ledger. Output: one JSON.

    python -m experiments.ne01_forager_heat_probe OUT.json
"""
from __future__ import annotations
import json, sys, time


def main(out_path: str):
    from experiments.tests import ne_01_nobody_survives_by_accident as ne
    from experiments.registry import BY_ID
    spec = BY_ID["NE.01"]
    n = getattr(spec, "seeds", 3)
    seeds = list(range(n)) if isinstance(n, int) else list(n)

    def raw_row(layer):
        s = layer.state
        return [s.e, s.w, s.p, s.T, s.f, s.c, s.i,
                float(layer.last_occlusion), float(layer.is_night()),
                float(layer.t)]
    ne._deltas_row = raw_row
    res = {"seeds": seeds, "cols": "e w p T f c i occ night t".split()}
    for seed in seeds:
        t0 = time.time()
        pose = ne._find_shelter_pose(seed)
        fo = ne._forager(seed, pose["xy"])
        tr = fo.pop("traj").tolist()
        tail = tr[-300:]  # last 60 s at 0.2 s/decision
        res[str(seed)] = {k: v for k, v in fo.items()}
        res[str(seed)]["shelter_xy"] = [float(x) for x in pose["xy"]]
        res[str(seed)]["wall_s"] = round(time.time() - t0, 1)
        res[str(seed)]["tail_every_10"] = [[round(x, 4) for x in r] for r in tail[::10]]
        T = [r[3] for r in tr]
        res[str(seed)]["T_max"] = max(T)
        res[str(seed)]["T_max_at_s"] = tr[T.index(max(T))][9]
        json.dump(res, open(out_path, "w"), indent=1)
        print(seed, fo["alive"], fo["cause"], fo["death_s"], "wall", res[str(seed)]["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
