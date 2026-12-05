"""J43 forge r2: the draft spec must be READABLE by the ladder's own judge before
it is frozen. (12-05 10:10) The 08:15 draft seated the lr-0 twin on 2 of rung
S's 5 seeds; `forge.climb()` reads a twin as complete only on every rung seed,
so every arm would have read INCOMPLETE and no climber could ever be named —
and the draft failed `validate_spec` outright (no candidate `twin`, no
`requires_eating`). The judge is locked and is not edited; the spec is.

(1) the draft passes `validate_spec`; (2) the metric on disk is the spec's
frozen hash; (3) planted rows at the spec's seeds and price: the rule names the
arm that beats base, twin and plain variation, withholds the ones that do not,
and the round stays under its kernel-h line; (4) MUTANT — the old 2-seed twin:
nobody climbs, every arm INCOMPLETE; (5) the committed pre-amendment draft is
refused by the validator; (6) pilot_b2's cells seat the twin on the spec's seeds.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import forge, pilot_b2  # noqa: E402
from experiments.forge.metric import metric_hash  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT = os.path.join(ROOT, "experiments/forge/rounds/r2/spec.json")   # FROZEN 12-05 13:10 (moved from drafts/r2_spec.json)
OLD = "99b6f43f"   # the draft as the 08:15 FREEZE INTENT named it


def _spec():
    return json.load(open(DRAFT))


def _rows(spec, scores, twin_seeds=None):
    S = spec["rungs"]["S"]
    unit_h = 4.46 / 3                      # the spec's priced kernel-h a cell
    out = []
    for arm, sc in scores.items():
        seeds = S["seeds"] if (arm not in spec["twins"] or twin_seeds is None) else twin_seeds
        for s in seeds:
            out.append({"arm": arm, "rung": "S", "seed": s, "score": sc,
                        "core_hours": unit_h * 4, "kernel_hours": unit_h,
                        "metric_sha256": spec["outcome"]["metric_sha256"]})
    return out


SCORES = {"B+K1": 0.35, "B+K1-lr0": 0.0, "P0": 0.20, "P2": 0.60, "P6": 0.30, "C5": 0.36}


def test_draft_passes_the_validator_and_the_metric_is_frozen():
    spec = _spec()
    forge.validate_spec(spec)
    assert metric_hash() == spec["outcome"]["metric_sha256"]
    assert spec["outcome"]["requires_eating"] is True
    assert all(c["twin"] == "B+K1-lr0" for c in spec["candidates"])
    assert spec["rungs"]["S"]["twin"]["B+K1-lr0"] == spec["rungs"]["S"]["seeds"]


def test_climb_names_the_arm_that_beats_base_twin_and_control():
    spec = _spec()
    c = forge.climb(spec, _rows(spec, SCORES), "S")
    assert c.status == "OK", c.reasons
    assert c.reasons["P2"] == "CLIMBS"
    assert c.reasons["C5"] == "CLIMBS"            # plain variation beat the base: that is a finding
    assert "top third" in c.reasons["P6"] and "top third" in c.reasons["P0"]
    assert c.spent["kernel_hours"] <= spec["budget"]["kernel_hours"]
    assert abs(c.spent["kernel_hours"] - 4.46 * spec["budget"]["units"]) < 1e-6
    # an arm above the base but not above plain variation is withheld
    c2 = forge.climb(spec, _rows(spec, dict(SCORES, C5=0.65)), "S")
    assert c2.reasons["P2"].startswith("does not beat plain variation"), c2.reasons


def test_mutant_two_seed_twin_can_never_name_a_climber():
    spec = _spec()
    c = forge.climb(spec, _rows(spec, SCORES, twin_seeds=[1451, 1452]), "S")
    assert c.climbers == []
    assert all(r.startswith("INCOMPLETE") for a, r in c.reasons.items()
               if a in ("P2", "C5")), c.reasons


def test_pre_amendment_draft_is_refused_by_the_validator():
    p = subprocess.run(["git", "-C", ROOT, "show", f"{OLD}:experiments/forge/drafts/r2_spec.json"],
                       capture_output=True)
    assert p.returncode == 0
    try:
        forge.validate_spec(json.loads(p.stdout))
    except forge.Refused:
        return
    raise AssertionError("the 08:15 draft should not pass validate_spec")


def test_cells_seat_the_twin_on_the_specs_seeds():
    spec = _spec()
    tw = sorted(s for a, s in pilot_b2.r2_cells() if a == "R2-BK1-lr0")
    assert tw == spec["rungs"]["S"]["twin"]["B+K1-lr0"] == spec["twin_settings"]["B+K1-lr0"]["seeds"]
    assert len(pilot_b2.r2_cells()) == spec["rungs"]["S"]["cells"] == 3 * spec["budget"]["units"]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
