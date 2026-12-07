"""J31, ruling 197 — the kernel half of stage 2's ONE relaunch for a cap-cut cell.

  identity  an S2-B cell cut after chunk 2 (the base unit's last segment), its
            carry then MOUNTED read-only as the relaunch's `--resume-from` and
            run on into a FRESH carry dir in a new process, IS the uncut cell
            (the same carried runner the race kernels use, never cut): every
            life row, the memory-floor rows, every actor weight, the decisions. The
            relaunch resumes through `find_carry` + `check_receipt`, the exact
            calls the relaunch kernel makes before any cell runs.
  control   a stale carry (the same run's earlier save, chunk 1) and a foreign
            one (another seed's carry.json) are REFUSED by `check_receipt`, and
            `run_parallel(expect=...)` refuses the stale mount before spawning a
            cell. Planted: the stale carry mounted WITHOUT the check silently
            resumes from chunk 1 — re-running decisions the receipt says are done
            (in a real kernel: a segment that cannot reach 1M) — so the check
            guards something the loader alone does not.

Short runs (T 576 = 3 chunks of 192, warm-up 150, trace 64, smoke seed 951 —
never a race seed 3001-3021); they say nothing about eating:

    taskset -c 3 nice -n 19 /data/venvs/jack-std/bin/python tests/test_s2_relaunch_carry.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for p in (str(REPO), str(REPO / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_j24_chain as tc  # noqa: E402  (its short settings, _flat, _strip, _scratch)

ARM, SEED = "S2-B", tc.SEED


def _child(argv):
    """child <unbroken|carried> <carry_dir|-> <max_chunks|-> <out> [<resume_root> <decisions> [nocheck]]"""
    tc._short()
    mode, carry, mc, out = argv[:4]
    keep = {}
    import sbx
    orig = sbx.SAC.learn

    def learn(self, *a, **k):
        keep["model"] = self
        return orig(self, *a, **k)
    sbx.SAC.learn = learn
    if mode == "unbroken":          # the race's own uncut cell: the carried runner, never cut
        from experiments.j24_chain import run_cell_carried
        rec = run_cell_carried(ARM, SEED, tc.T, carry_dir=carry, chunk=tc.CHUNK)
        assert not Path(carry).exists(), "an uncut cell saved a carry"
    else:
        from experiments import j24_launch as jl
        from experiments.j24_chain import run_cell_carried
        src = None
        if len(argv) > 4:
            src = jl.find_carry(argv[4], ARM, SEED)
            if "nocheck" not in argv[6:]:
                jl.check_receipt(src, ARM, SEED, int(argv[5]))
        rec = run_cell_carried(ARM, SEED, tc.T, carry_dir=carry, resume_from=src,
                               chunk=tc.CHUNK, max_chunks=None if mc == "-" else int(mc))
    rec["_actor"] = tc._flat(keep["model"])
    Path(out).write_text(json.dumps(rec))


def _seg(*args):
    p = subprocess.run([sys.executable, __file__, "child", *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(Path(args[3]).read_text())


def test_relaunch_from_mounted_carry_is_the_uncut_cell_and_stale_or_foreign_is_refused():
    from experiments import j24_chain as jc
    from experiments import j24_launch as jl
    from experiments.forge.r1_run import Refused
    with tc._scratch("s2relaunch_") as w:
        name = jc.carry_name(ARM, SEED)
        u = _seg("unbroken", w / "uncut" / name, "-", w / "u.json")
        base = w / "base" / "carry" / name          # the base kernel's output, as mounted
        a = _seg("carried", base, 1, w / "c0.json")
        stale = w / "stale" / "carry" / name
        shutil.copytree(base, stale)                # the same run's earlier save
        b = _seg("carried", base, 1, w / "c1.json")
        assert a["cut"] and b["cut"] and b["decisions"] == 2 * tc.CHUNK, (a["decisions"], b["decisions"])
        r = _seg("carried", w / "relaunch" / name, "-", w / "r.json", w / "base", b["decisions"])
        assert r["decisions"] == u["decisions"] == tc.T
        assert r["segments"][-1]["resumed_from"] == str(base)
        su, sr = tc._strip(u), tc._strip(r)
        assert su == sr, ("relaunched cell is not the uncut one",
                          {k: (su.get(k), sr.get(k)) for k in set(su) | set(sr)
                           if k != "lives" and su.get(k) != sr.get(k)},
                          [(i, {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)})
                           for i, (x, y) in enumerate(zip(su["lives"], sr["lives"])) if x != y][:3],
                          len(su["lives"]), len(sr["lives"]))
        assert u["_actor"] == r["_actor"], "relaunched actor weights differ"
        print(f"identity {ARM}: {len(u['lives'])} lives, cut at {b['decisions']}, relaunched "
              f"from the mounted carry == uncut", flush=True)
        # control: stale and foreign carries refused
        for root, why in ((w / "stale", "stale"),):
            try:
                jl.check_receipt(jl.find_carry(root, ARM, SEED), ARM, SEED, b["decisions"])
                raise AssertionError(f"{why} carry was accepted")
            except Refused:
                pass
        foreign = w / "foreign" / "carry" / name
        shutil.copytree(base, foreign)
        m = json.loads((foreign / "carry.json").read_text())
        m["seed"] = SEED + 1
        (foreign / "carry.json").write_text(json.dumps(m) + "\n")
        try:
            jl.check_receipt(foreign, ARM, SEED, b["decisions"])
            raise AssertionError("foreign carry was accepted")
        except Refused:
            pass
        try:
            jl.run_parallel([(ARM, SEED)], w / "rp", tc.T, carry_root=w / "rp" / "carry",
                            resume_root=w / "stale", expect=[(ARM, SEED, b["decisions"])])
            raise AssertionError("run_parallel ran a stale mount")
        except Refused:
            pass
        assert not (w / "rp" / jl.cell_file(ARM, SEED)).exists(), "a cell ran before the refusal"
        p = _seg("carried", w / "planted" / name, 1, w / "p.json", w / "stale", 0, "nocheck")
        assert p["segments"][-1]["start"] == tc.CHUNK != b["decisions"], \
            "planted: an unchecked stale mount must resume from chunk 1, not the receipt"
        print("control: stale + foreign carries refused; run_parallel refused before any cell; "
              "planted stale resume starts at chunk 1, not the receipt", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _child(sys.argv[2:])
    else:
        test_relaunch_from_mounted_carry_is_the_uncut_cell_and_stale_or_foreign_is_refused()
        print("ALL PASS")
