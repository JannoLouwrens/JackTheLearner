"""J63: the race-on-H arms differ from S2's by the eye alone, and S2's arms are unchanged.

Planted: S2-B / S2-F-blind equal their pre-J63 values (golden from HEAD 293bfd39, verified equal
at build); S2H-B differs from S2-B in exactly {eye, paint, mouth_eye} and equals E2CM-H's values on
them; S2H-F-blind differs from S2-F-blind in exactly {eye, paint} and is blind; both keep the race's
dark eye; the chain carries both and reads them as stage2_read's B / F-blind.
Mutants (must go red): a floor that also carries the mouth eye; an S2H-B that lost the dark eye.
Run: $PY -m experiments.tests.test_s2h_arms
"""
import json

from experiments import j24_chain as jc
from experiments import pilot_b2 as P

_RESETS = list(range(50_000, 1_000_000, 50_000))
_S2 = {"ent_coef": "auto", "eye": "bins16", "eye_blackout": [0.002, [8, 16, 32, 64]],
       "gamma": None, "kind": "b", "lr": None, "move_cost_dial": True, "paint": "kind",
       "param_resets": _RESETS, "reward": "dr100-eat", "terminal_obs": "dying", "trace": True}
S2_GOLD = {"S2-B": json.dumps(_S2, sort_keys=True),
           "S2-F-blind": json.dumps({**_S2, "blind": True}, sort_keys=True)}


def _d(x, y):
    return {k for k in set(x) | set(y) if x.get(k, "<none>") != y.get(k, "<none>")}


def check(arms=None):
    arms = arms or P.PILOT_S2H_ARMS
    fails = []
    b, f = arms["S2H-B"], arms["S2H-F-blind"]
    s2b, s2f, h = P.arm_cfg("S2-B"), P.arm_cfg("S2-F-blind"), P.arm_cfg("E2CM-H")
    if _d(s2b, b) != {"eye", "paint", "mouth_eye"}:
        fails.append(f"S2H-B vs S2-B diff {sorted(_d(s2b, b))}")
    if any(b.get(k) != h.get(k) for k in ("eye", "paint", "mouth_eye")):
        fails.append("S2H-B eye keys != E2CM-H's")
    if _d(s2f, f) != {"eye", "paint"}:
        fails.append(f"S2H-F-blind vs S2-F-blind diff {sorted(_d(s2f, f))}")
    if f.get("eye") != b.get("eye") or f.get("paint") != b.get("paint") or not f.get("blind"):
        fails.append("floor not on B's eye, or not blind")
    for a, c in (("S2H-B", b), ("S2H-F-blind", f)):
        if c.get("eye_blackout") != [0.002, [8, 16, 32, 64]]:
            fails.append(f"{a} lost the dark eye: {c.get('eye_blackout')}")
    for k, want in S2_GOLD.items():
        if json.dumps(P.arm_cfg(k), sort_keys=True) != want:
            fails.append(f"{k} moved from its pre-J63 value")
    for a, r in (("S2H-B", "B"), ("S2H-F-blind", "F-blind")):
        if a not in jc.CARRIED_ARMS or jc.S2_READER_ARM.get(a) != r:
            fails.append(f"chain does not carry/read {a}")
    return fails


def refuses_dark_scorer_on_h(tmp: str) -> list:
    """Planted (J63 12-22): the dark-eye scorer gates on bins16 food bins, so an S2H cell must be
    REFUSED before a decision is taken, with that reason — never scored on MouthEye noise."""
    from experiments.forge import r1_run as rr
    out = []
    for a in jc.S2H_ONLY:
        try:
            jc.run_cell_carried(a, 954, 20_000, carry_dir=tmp)
            out.append(f"{a} ran")
        except rr.Refused as e:
            if "bins16 food bins" not in str(e):
                out.append(f"{a} refused for another reason: {e}")
    return out


def main():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ref = refuses_dark_scorer_on_h(tmp)
    print("dark-scorer refusal on H:", "PASS" if not ref else "FAIL", ref)
    assert not ref
    fails = check()
    bad = {k: dict(v) for k, v in P.PILOT_S2H_ARMS.items()}
    bad["S2H-F-blind"]["mouth_eye"] = "H"
    mut1 = check(bad)
    bad2 = {k: dict(v) for k, v in P.PILOT_S2H_ARMS.items()}
    bad2["S2H-B"].pop("eye_blackout")
    mut2 = check(bad2)
    print("PASS" if not fails else "FAIL", fails)
    print("mutant floor+mouth_eye:", "RED" if mut1 else "GREEN(!)", mut1)
    print("mutant no dark eye:", "RED" if mut2 else "GREEN(!)", mut2)
    assert not fails and mut1 and mut2


if __name__ == "__main__":
    main()
