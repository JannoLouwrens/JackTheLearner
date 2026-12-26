"""Do two Kaggle CPU kernels live the same life? Read from finished cells on file; flies nothing, judges no arm.

Some arms are one program until his nets are first redrawn at decision 50,000 (K against K1; B+K1 against P2, which waits for a
life's end; R2's P0, which redraws at 200,000). So a pair that parts BEFORE 50,000 was parted by the machine, not the arm.
Kaggle's chip is not on file, only each kernel's speed.     python -m experiments.same_life"""
import json
from pathlib import Path

ROOT, FIRST_REDRAW = Path("/data/jack-logs"), 50_000
ROUNDS = {"j24/chains": None, "j24k1/chains": None, "forge/r2/chains": None, "forge/r3/chains": None}
TWINS = [("K-bins16", "K1-bins16"), ("K-bins16-blind", "K1-bins16-blind"), ("K-bins16-shuffled", "K1-bins16-shuffled"),
         ("R2-BK1", "R2-P0"), ("R2-BK1", "R2-P2"), ("R3-BK1", "R3-P2")]


def parted(a: list, b: list) -> int | None:
    """The decision by which two lists of lives are known to differ (the end of the shorter of the first unequal lives); None = never."""
    at = 0
    for x, y in zip(a, b):
        if any(x[k] != y[k] for k in ("decisions", "floor_meals", "reward")):
            return at + min(x["decisions"], y["decisions"])
        at += x["decisions"]
    return None


def same(a: list, b: list) -> bool:
    p = parted(a, b)
    return p is None or p >= FIRST_REDRAW


def load(root=ROOT) -> dict:
    out = {}
    for d in ROUNDS:
        for f in sorted((Path(root) / d).glob("*.json")):
            for c in json.loads(f.read_text()).get("cells", {}).values():
                if c.get("rc") == 0 and c.get("lives"):
                    out[(c["pilot_arm"], int(c["seed"]))] = (f"{d}/{f.name}", c["lives"], c.get("decisions_per_s"))
    return out


def pairs(cells: dict) -> list:
    rows = []
    for a, b in TWINS:
        for s in sorted(s for arm, s in cells if arm == a and (b, s) in cells):
            (fa, la, ra), (fb, lb, rb) = cells[(a, s)], cells[(b, s)]
            rows.append({"arms": (a, b), "seed": s, "kernels": (fa, fb), "one_kernel": fa == fb, "same": same(la, lb),
                         "parted_by": parted(la, lb), "speeds": (ra, rb)})
    return rows


def summary(rows: list) -> dict:
    """Cells of one kernel share its chip, so separate kernels are counted as KERNEL PAIRS: same only if every cell in it is."""
    one = [r["same"] for r in rows if r["one_kernel"]]
    two = {}
    for r in rows:
        if not r["one_kernel"]:
            two.setdefault(r["kernels"], []).append(r["same"])
    return {"one_kernel": (sum(one), len(one)), "kernel_pairs": (sum(all(v) for v in two.values()), len(two))}


if __name__ == "__main__":
    rows = pairs(load())
    for r in rows:
        if not r["one_kernel"]:
            print("same " if r["same"] else "PARTS", r["arms"], r["seed"], "parted by", r["parted_by"], "speeds", r["speeds"])
    s = summary(rows)
    print("two arms in ONE kernel, same to the first redraw: %d of %d" % s["one_kernel"])
    print("SEPARATE kernels, same to the first redraw: %d of %d kernel pairs" % s["kernel_pairs"])
