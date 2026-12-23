#!/bin/bash
# RUNS ON THE LAPTOP (scp it there, start it with ~/bin/laprun NAME -- bash ~/jack/laptop_brain_b.sh PIN CMD).
# Brain B on its CPU, with the packages of the box's jack-std (experiments/brain_b_laptop.lock.txt).
#   PIN check   packages import and 400 steps of each brain run: about a minute, no result
#   PIN row1b   the known answer: brain_b.py's row 1b rule, unedited, on this machine -> runs/R249/brain_b/row1b.json
#   PIN timing  20,000 decisions of B on eye H in his own world (E2CM-H, timing seed 973), alone: a speed and a memory peak, no meals
#   PIN fit     2, 3, then 4 cells of B side by side (eye H and its blind twin): speed and memory of each (b_side_by_side.py), no meals
#   PIN lean    is lean_replay.py the same memory? B on eye H and its blind twin, 40,000 decisions cut and carried, with SB3's memory and the lean one
set -eu
PIN=${1:?full sha}; CMD=${2:?check, row1b, timing, fit or lean}
E=$HOME/jack/envs/brainb; R=$HOME/jack/tmp/brain_b; OUT=$HOME/jack/runs/R249/brain_b
export UV_CACHE_DIR=$HOME/jack/uv-cache PATH=$HOME/.local/bin:$PATH OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=$R
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
[ -d $R ] || git clone -q https://github.com/JannoLouwrens/JackTheLearner $R
cd $R; git fetch -q; git checkout -q --detach "$PIN"
[ "$(git rev-parse HEAD)" = "$PIN" ] && [ -z "$(git status --porcelain)" ] || { echo "not clean at $PIN"; exit 2; }
if [ ! -f $E/.whole ]; then
  uv venv -q --allow-existing -p 3.12 $E
  uv pip install -q -p $E torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q -p $E --no-deps -r experiments/brain_b_laptop.lock.txt
  touch $E/.whole
fi
$E/bin/python - <<'P'
from experiments import brain_b as b
print("CHECK", b.versions())
for a in ("lib", "ours"):
    c = b.run_row1_cell(a, 976, 400)
    assert c["episodes"] == 2, c
    print("RUNS", a, c["wall_s"], "s", flush=True)
P
if [ "$CMD" = timing ] || [ "$CMD" = fit ] || [ "$CMD" = lean ]; then
  [ -x $E/bin/gcc ] || { printf '#!/bin/sh\nexec %s "$@"\n' "$HOME/jack/envs/cc/bin/jack-cc" > $E/bin/gcc; chmod +x $E/bin/gcc; }
  export JACK_NATIVE_DIR=$E/native PATH=$E/bin:$PATH
  if [ "$CMD" = fit ]; then
    F=$HOME/jack/tmp/brain_b_fit; rm -rf "$F"; mkdir -p "$F" $OUT
    exec $E/bin/python -m experiments.b_side_by_side "$F" "$OUT/fit.json"
  fi
  if [ "$CMD" = lean ]; then
    L=$HOME/jack/tmp/brain_b_lean; rm -rf "$L"; mkdir -p "$L"
    exec $E/bin/python -m experiments.tests.test_lean_replay life "$L"
  fi
  T=$HOME/jack/tmp/brain_b_timing; rm -rf "$T"; mkdir -p "$T" $OUT
  exec $E/bin/python - "$T" "$OUT/timing.json" <<'P'
import json, resource, sys, time
from experiments import brain_b as b, j24_launch as jl
from experiments.brain_a.laptop import AwakeClock
clock, t0 = AwakeClock(), time.time()
r = jl.run_parallel([("E2CM-H", 973)], sys.argv[1], 20_000, carry_root=sys.argv[1] + "/carry")
c = r["E2CM-H_s973"]
out = {k: c.get(k) for k in ("decisions", "wall_s", "cpu_s", "decisions_per_s", "rc", "error")}
out.update(frozen_s=round(clock.frozen, 1), total_wall_s=round(time.time() - t0, 1), versions=b.versions(),
           child_maxrss_gb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, kaggle_cpu_3_a_kernel=31.17)
json.dump(out, open(sys.argv[2], "w"), indent=1, default=str)
print("TIMING", json.dumps(out, default=str), flush=True)
sys.exit(0 if out["decisions"] == 20_000 and not out["error"] else 1)
P
fi
[ "$CMD" = row1b ] || exit 0
mkdir -p $OUT; [ ! -e $OUT/row1b.json ] || { echo "REFUSED: already flown"; exit 2; }
cat > $OUT/ABOUT.json <<'J'
{"title":"Does Jack's other brain learn properly on this laptop?",
"why":"Two brains are competing to be Jack's. The first passed its exam here. The second must pass too before anything it does here counts.",
"how":"It learns to swing up a stick, a small standard exercise, 15 times from nothing. Beside it runs the original published program, and one that never learns.",
"pass":"The average score must land between -314.7 and -282.1, where other researchers' own runs landed. The one that never learns must stay far below.",
"next":"If it passes, his longer lives can run here too, which is much faster than the free online machines."}
J
exec $E/bin/python - "$OUT" <<'P'
import json, os, sys
from experiments import brain_b as b
cells = b.run_parallel(b.row1b_cells(), sys.argv[1] + "/cells", workers=3)
ok = [c for c in cells if "error" not in c]
v = b.verdict_row1(ok, seeds=list(b.ROW1B_SEEDS), ctrl_seeds=list(b.ROW1B_CTRL_SEEDS)) if ok else None
with open(sys.argv[1] + "/row1b.part", "w") as h:
    json.dump({"cells": cells, "verdict": v}, h)
os.replace(sys.argv[1] + "/row1b.part", sys.argv[1] + "/row1b.json")
sys.exit(0 if len(ok) == len(cells) else 1)
P
