"""Harness check #2's READER (ORDERS J35, ruling 150; HARNESS_CHECKS row 2):
"a handicapped copy (lr 0) is detected at planned power".

Built BEFORE the r1M lr-0 runs exist, so the read at look 1 is mechanical.
Data: K1's 10 tranche-1 runs from r1L (pin 495a766d, rule 52033df2) against
the never-trains twin E-food-lr0 x 10 = r1L's s1421/1422 + r1M's s1423-1430
(pin 35f328b3 = 495a766d + rounds/r1M/spec.json only). One look,
`compare_looks(K1, lr0)` at n_perm 2000 seed 0; PASS iff A_DIFFERS.

Opens only r1L's `L_g1-*` files (tranche 2 stays unread, ruling 148) and of
those scores only K1 and E-food-lr0 cells. Refuses
  * a missing r1M freeze, or a spec whose sha differs from its freeze;
  * a pin pair whose code differs in anything but r1M's spec file;
  * a kernel file of another round/rung/spec/pin, or a run not listed;
  * an r1M lr-0 run whose settings or world differ from r1L's lr-0 twin;
  * any run missing (named) — it never reads short.
Writes nothing: it prints.

    python -m experiments.forge.check2_read --r1m-freeze <commit>
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from experiments.forge import Refused, check_lock
from experiments.forge.r1_read import _WORLD, rule_settings, score_run
from experiments.forge.r1L_read import ROUND as R1L_ROUND, frozen_sha, harness_lives
from experiments.harness import outcome_sustained
from experiments.harness.looks import compare_looks

REPO = Path(__file__).resolve().parents[2]
R1L_RAW = Path("/data/jack-logs/forge/r1L/raw")
R1M_RAW = Path("/data/jack-logs/forge/r1M/raw")
R1L_PIN = "495a766d8c15e6c76e41e4cc07f9f7df0d7dab4a"
R1M_PIN = "35f328b3679f36aec2442c87acff5d06f5f8f752"
R1M_PATH = "experiments/forge/rounds/r1M/spec.json"
K1, LR0 = "K1", "E-food-lr0"
N_PERM, SEED = 2000, 0


def tranche_cells(spec: dict, t: int = 1) -> set:
    return {(a, s) for g in spec["rungs"]["L"]["tranches"][str(t)]
            for a in g["arms"] for s in g["seeds"]}


def collect(files: dict, *, round_: str, spec: dict, spec_sha: str, pin: str,
            take: set, listed: set) -> dict:
    """{(arm, seed): (score, lives)} for the cells in `take`; every cell in a
    file must be `listed`; other listed arms are skipped unscored."""
    T, late, out = spec["rungs"]["L"]["decisions"], spec["outcome"]["late_frac"], {}
    for name in sorted(files):
        p = files[name]
        if p.get("round") != round_ or p.get("rung") != "L" or p.get("spec_sha256") != spec_sha:
            raise Refused(f"{name}: not round {round_} rung L under its frozen spec")
        if p.get("pin") != pin:
            raise Refused(f"{name}: pin {str(p.get('pin'))[:10]} is not {round_}'s {pin[:10]}")
        for key, rec in sorted((p.get("cells") or {}).items()):
            cell = (rec.get("arm"), rec.get("seed"))
            if key != f"{cell[0]}_s{cell[1]}" or cell not in listed:
                raise Refused(f"{name}: run {key} is not a listed tranche-1 cell of {round_}")
            if cell not in take:
                continue
            if cell in out:
                raise Refused(f"run {key} is in two kernel files")
            got = score_run(rec, T, late)
            if got["status"] == "ok":
                f = rec.get("forge") or {}
                if f.get("code_head") != pin or f.get("rung") != "L" or rec.get("T") != T:
                    raise Refused(f"{name}: {key} is not a rung-L run of the pin {pin[:10]}")
                if f.get("settings") != rule_settings(spec, cell[0]):
                    raise Refused(f"{name}: {key} did not run the rule's settings for its arm")
                if [k for k in _WORLD if (rec.get("world") or {}).get(k) != spec["world"][k]]:
                    raise Refused(f"{name}: {key} ran another world than the rule's")
            out[cell] = (got, harness_lives(rec, got["status"]))
    return out


def read(l_spec: dict, l_files: dict, m_spec: dict, m_files: dict, *, l_sha: str,
         l_freeze: str, m_sha: str, m_freeze: str | None, code_diff: list) -> dict:
    if m_freeze is None:
        raise Refused("r1M is not frozen: no freeze commit given")
    if l_sha != l_freeze or m_sha != m_freeze:
        raise Refused("a round's spec differs from its freeze")
    if sorted(code_diff) != [R1M_PATH]:
        raise Refused(f"pins differ in more than r1M's spec: {sorted(code_diff)}")
    if rule_settings(m_spec, LR0) != rule_settings(l_spec, LR0) or \
            [k for k in _WORLD if m_spec["world"][k] != l_spec["world"][k]]:
        raise Refused("r1M's lr-0 twin is not r1L's (settings or world)")
    bad = [n for n in l_files if not n.startswith("L_g1-")]
    if bad:
        raise Refused(f"tranche-2 files offered (ruling 148 keeps them unread): {bad}")
    lt, mt = tranche_cells(l_spec), tranche_cells(m_spec)
    want_k1 = sorted(c for c in lt if c[0] == K1)
    want_lr0 = sorted(c for c in lt | mt if c[0] == LR0)
    if {c[0] for c in mt} != {LR0} or lt & mt:
        raise Refused("r1M lists a cell that is not a fresh lr-0 seed")
    runs = collect(l_files, round_="r1L", spec=l_spec, spec_sha=l_sha, pin=R1L_PIN,
                   take={c for c in lt if c[0] in (K1, LR0)}, listed=lt)
    runs.update(collect(m_files, round_="r1M", spec=m_spec, spec_sha=m_sha, pin=R1M_PIN,
                        take=mt, listed=mt))
    missing = sorted(set(want_k1 + want_lr0) - set(runs))
    if missing:
        raise Refused(f"runs missing (a dead kernel relaunches once from its carry): {missing}")
    W = l_spec["outcome"]["primary"]["W"]
    T = l_spec["rungs"]["L"]["decisions"]
    a = [outcome_sustained(runs[c][1], W, T) for c in want_k1]
    b = [outcome_sustained(runs[c][1], W, T) for c in want_lr0]
    v = compare_looks(a, b, N_PERM, SEED)
    return {"verdict": v, "pass": v.decision == "A_DIFFERS", "n": (len(a), len(b)),
            "crossed": (sum(o.event for o in a), sum(o.event for o in b)),
            "not_ok": {f"{c[0]}_s{c[1]}": g["status"] for c, (g, _) in runs.items()
                       if g["status"] != "ok"}}


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1m-freeze", default=None, help="commit that froze r1M's spec")
    fz = ap.parse_args(argv).r1m_freeze
    try:
        check_lock(R1L_ROUND)   # ruling 130: no raw file is opened before the lock
        lp = R1L_ROUND / "spec.json"
        m_bytes = _git("show", f"{R1M_PIN}:{R1M_PATH}").stdout
        m_fz = _git("show", f"{fz}:{R1M_PATH}").stdout if fz else b""
        if not m_bytes:
            raise Refused(f"no r1M spec at its pin {R1M_PIN[:10]} (fetch branch r1M-lr0)")
        if fz and not m_fz:
            raise Refused(f"no r1M spec at the freeze {fz}")
        diff = _git("diff", "--name-only", R1L_PIN, R1M_PIN).stdout.decode().split()
        out = read(json.loads(lp.read_text()),
                   {f.name: json.loads(f.read_text()) for f in sorted(R1L_RAW.glob("L_g1-*.json"))},
                   json.loads(m_bytes),
                   {f.name: json.loads(f.read_text()) for f in sorted(R1M_RAW.glob("L_g*.json"))},
                   l_sha=hashlib.sha256(lp.read_bytes()).hexdigest(), l_freeze=frozen_sha(),
                   m_sha=hashlib.sha256(m_bytes).hexdigest(),
                   m_freeze=hashlib.sha256(m_fz).hexdigest() if fz else None, code_diff=diff)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 1
    v = out["verdict"]
    print(f"CHECK #2 K1 vs E-food-lr0: {v.decision} at look {v.look}  p1 {v.p1:.4f}  "
          f"(n_perm {N_PERM}, seed {SEED}; n {out['n']}; crossed {out['crossed']}; "
          f"not ok {out['not_ok']})  -> {'PASS' if out['pass'] else 'FAILED'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
