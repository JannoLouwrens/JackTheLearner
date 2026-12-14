"""J48 (12-14) — a carried S2 world must load in a FRESH process.

  identity  S2-B's world (s2_mem.s2_world, smoke seed 951 — never a race seed),
            pickled after reset, loads in a new interpreter (the next segment's
            kernel) and its native drive twin rebuilds: the extra floor foods
            (obj2...) are back in drives.RESPAWN_S.
  control   planted: the same load with `reregister_respawn` made a no-op dies
            with KeyError on an extra food's name — the failure that ended
            B-mem units 1-3 at segment 1 on 12-10 (chain logs said "home").

    /data/venvs/jack-std/bin/python tests/test_carry_respawn_reload.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CHILD = r"""
import pickle, sys
sys.path.insert(0, sys.argv[1])
if sys.argv[3] == "mutant":
    from experiments.forge import r1_run as rr
    rr.reregister_respawn = lambda world: []
from experiments import drives
assert "obj2" not in drives.RESPAWN_S, "fresh process already has obj2"
with open(sys.argv[2], "rb") as f:
    env = pickle.load(f)
assert "obj2" in drives.RESPAWN_S
print("LOADED")
"""


def main():
    from experiments.s2_mem import s2_world
    env = s2_world(951)
    env.reset(seed=951)
    extras = [n for n in env.unwrapped.w.drives._food if n.startswith("obj") and n not in ("obj0", "obj1")]
    assert extras, "S2 world has no extra floor food: this test would prove nothing"
    with tempfile.TemporaryDirectory() as d:
        pk = Path(d) / "world.pkl"
        import pickle
        with open(pk, "wb") as f:
            pickle.dump(env, f, protocol=pickle.HIGHEST_PROTOCOL)
        res = {}
        for mode in ("fixed", "mutant"):
            r = subprocess.run([sys.executable, "-c", CHILD, str(REPO), str(pk), mode],
                               capture_output=True, text=True, cwd=d)
            res[mode] = r
        ok = res["fixed"].returncode == 0 and "LOADED" in res["fixed"].stdout
        caught = res["mutant"].returncode != 0 and "KeyError" in res["mutant"].stderr
        print(f"extras={extras}  fixed loads: {ok}  mutant dies KeyError: {caught}")
        if not ok:
            print(res["fixed"].stderr[-1500:])
        if not caught:
            print("MUTANT NOT CAUGHT", res["mutant"].stdout, res["mutant"].stderr[-800:])
        assert ok and caught
    print("ALL PASS")


if __name__ == "__main__":
    main()
