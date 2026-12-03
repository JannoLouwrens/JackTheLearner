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
