"""E4 part (b)'s ONE reader (prereg/e4_learned_eye.md, STATUS-B; J61). An EYE cook-off's read: which
learned filter lets B eat through raw named rays. Moves no seat by itself.

Per arm X in ARMS and its noise twin X-N, seeds 3101-3103, late meals a life (finished lives
STARTING >= 150,000, `jc.s2_cell`), against the blind row Z. Z flew twice on these seeds, in e2b
(T4) and e2c (CPU), and the same seed moved x0.67-0.80 between them. Each clause is read against
the Z named here, fixed before any seed flew:
  eats      X   > 2   x the HIGHER Z, on >= 2 of 3 seeds
  harms     X   < 0.5 x the LOWER  Z, on >= 2 of 3
  twin eats X-N > 2   x the LOWER  Z, on >= 2 of 3 (the easier bar: a twin that eats kills the credit)
  filters   X-N >= 0.8 x the LOWER Z, on >= 2 of 3 (wording of the branch only, never the credit;
            against the higher Z a blind creature flown again would "fail to filter")
  CREDITED  X eats, its twin was read on all 3 seeds, and the twin does not eat.
A run with no finished late life is named and counts for no clause. Beside, deciding nothing: late
meals per 1k decisions, every life prorated (LESSONS 7b).

Reads raw unit files (`j24_launch --variant e4b`). Judges only when every cell is home, whole, on one
pin; ONCE; only while STATUS-B says FROZEN.
    python -m experiments.e4b_read
"""
import json
import os
import sys
import time
from pathlib import Path

from experiments import e2b_read as E
from experiments import j24_chain as jc
from experiments import stage2_read as R
from experiments.b_late_rate_probe import probe

PREREG = E.ROOT / "docs/research/prereg/e4_learned_eye.md"
STAMP = "**STATUS-B:"
CHAINS = Path("/data/jack-logs/e4/b/chains")
READS = Path("/data/jack-logs/e4/b/reads.jsonl")
ARMS = ("D", "G")             # "A" joins when it is built (after part (a) reproduces)
SEEDS = E.SEEDS
EATS_MULT, HARMS_MULT, FILTERS_MULT, NEED = E.EATS_MULT, E.HARMS_MULT, 0.8, E.NEED
Refused = R.Refused


def frozen(path: Path) -> bool:
    for line in Path(path).read_text().splitlines():
        if line.startswith(STAMP):
            return line.startswith(STAMP + " FROZEN")
    return False


def blind_rows() -> dict:
    """{seed: (lower Z, higher Z)} from e2b's and e2c's once-read cells."""
    rows = [R.load(E.VARIANTS[v]["cells"]).get("Z", {}) for v in ("e2b", "e2c")]
    out = {}
    for s in SEEDS:
        vals = [E._late(r, s, "Z") for r in rows]
        if any(bad for _, bad in vals):
            raise Refused(f"blind row: {[b for _, b in vals if b]}")
        out[s] = tuple(sorted(v for v, _ in vals))
    return out


def load(chains: Path) -> dict:
    """{arm: {seed: cell}} from the raw unit files; Refused, by name, unless all are whole."""
    want = {(a, s) for x in ARMS for a in (x, x + "-N") for s in SEEDS}
    out, bad, pins = {}, [], set()
    for f in sorted(Path(chains).glob("e4b_s*.json")):
        raw = json.loads(f.read_text())
        pins.add(raw.get("pin"))
        for rec in raw["cells"].values():
            c = jc.s2_cell(rec)
            key = (c["arm"], int(c["seed"]))
            if key not in want or key[1] in out.get(key[0], {}):
                bad.append(f"{key} unknown or twice ({f.name})")
            elif not c["complete"] or c["T"] != E.T or c["late_from"] != E.LATE_FROM:
                bad.append(f"{key[0]} s{key[1]} not whole at {E.T:,}: {str(rec.get('error'))[:120]}")
            else:
                c["rate"] = probe(rec)["late_rate_per_1k"]
                out.setdefault(key[0], {})[key[1]] = c
    home = {(a, s) for a, r in out.items() for s in r}
    bad += [f"{a} s{s} not home" for a, s in sorted(want - home)]
    if len(pins) > 1:
        bad.append(f"units ran on {len(pins)} pins")
    if bad:
        raise Refused("; ".join(bad))
    return out


def judge(cells: dict, blind: dict) -> dict:
    out = {"blind": blind, "arms": {}, "named": []}
    for x in ARMS:
        n = dict(eats=0, harms=0, twin_eats=0, filters=0, twin_read=0)
        per = {}
        for s in SEEDS:
            lo, hi = blind[s]
            v, bad = E._late(cells.get(x, {}), s, x)
            t, tbad = E._late(cells.get(x + "-N", {}), s, x + "-N")
            out["named"] += [b for b in (bad, tbad) if b]
            if not bad:
                n["eats"] += v > EATS_MULT * hi
                n["harms"] += v < HARMS_MULT * lo
            if not tbad:
                n["twin_read"] += 1
                n["twin_eats"] += t > EATS_MULT * lo
                n["filters"] += t >= FILTERS_MULT * lo
            per[s] = {"v": v, "twin": t, "rate": (cells.get(x, {}).get(s) or {}).get("rate"),
                      "twin_rate": (cells.get(x + "-N", {}).get(s) or {}).get("rate")}
        eats = n["eats"] >= NEED
        out["arms"][x] = {
            "verdict": "eats" if eats else "harms" if n["harms"] >= NEED else "neither",
            "filters": n["filters"] >= NEED, "twin_eats": n["twin_eats"] >= NEED, "n": n,
            "credited": bool(eats and n["twin_read"] == len(SEEDS) and n["twin_eats"] < NEED),
            "per_seed": per}
    return out


def read(chains: Path = CHAINS, prereg: Path = PREREG, reads: Path = READS) -> dict:
    if not frozen(prereg):
        raise Refused(f"{Path(prereg).name}: part (b) is not FROZEN")
    if Path(reads).exists():
        raise Refused(f"already read once: {reads}")
    out = judge(load(chains), blind_rows())
    out["read_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fd = os.open(reads, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


def show(o: dict) -> None:
    f = lambda v: "none" if v is None else f"{v:.2f}"
    for x, a in o["arms"].items():
        for s, p in a["per_seed"].items():
            lo, hi = o["blind"][s]
            print(f"{x} s{s}: {f(p['v'])}, twin {f(p['twin'])}, blind {lo:.2f}-{hi:.2f}   "
                  f"[per 1k, beside: {f(p['rate'])} / {f(p['twin_rate'])}]")
        print(f"{x}: {a['verdict'].upper()}; twin filters {a['filters']}, twin eats {a['twin_eats']}; "
              f"CREDITED {a['credited']}   {a['n']}")
    for n in o["named"]:
        print("named:", n)


def main() -> int:
    try:
        show(read())
        return 0
    except Refused as e:
        print("REFUSED:", e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
