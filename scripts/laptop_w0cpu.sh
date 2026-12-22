#!/bin/bash
# RUNS ON THE LAPTOP (scp it there, start it with ~/bin/laprun). His world on its CPU: hand foragers, no learner.
#   bash laptop_w0cpu.sh PIN test             build envs/w0cpu if missing, run the venue tests at PIN
#   bash laptop_w0cpu.sh PIN gate WORKERS     the J63 V6 gate, all 65 cells, into runs/J63/v6_gate/
# Versions are the box's jack-std: python 3.12, mujoco 3.17.0. torch only because survival.py imports it.
set -eu
PIN=${1:?full sha}; CMD=${2:?test or gate}; W=${3:-2}
export UV_CACHE_DIR=$HOME/jack/uv-cache
E=$HOME/jack/envs/w0cpu; R=$HOME/jack/tmp/j63_v6; OUT=$HOME/jack/runs/J63/v6_gate
if [ ! -x $E/bin/gcc ]; then
  uv venv -q --allow-existing -p 3.12 $E
  uv pip install -q -p $E mujoco==3.17.0 numpy==2.5.5 gymnasium==1.4.0 scipy==1.18.1 cffi
  uv pip install -q -p $E torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  printf '#!/bin/sh\nexec %s "$@"\n' "$HOME/jack/envs/cc/bin/jack-cc" > $E/bin/gcc; chmod +x $E/bin/gcc
fi
[ -d $R ] || git clone -q https://github.com/JannoLouwrens/JackTheLearner $R
cd $R; git fetch -q; git checkout -q --detach "$PIN"
[ "$(git rev-parse HEAD)" = "$PIN" ] && [ -z "$(git status --porcelain)" ] || { echo "not clean at $PIN"; exit 2; }
export JACK_NATIVE_DIR=$E/native PATH=$E/bin:$PATH OMP_NUM_THREADS=1 PYTHONPATH=$R
if [ "$CMD" = test ]; then exec python tests/test_venue_v6.py; fi
grep -q '^\*\*STATUS: FROZEN' docs/research/prereg/stage2_venue_v6.md || { echo "prereg is not FROZEN at $PIN"; exit 2; }
[ ! -e $OUT/stage2_venue_v6.json ] || { echo "already flown: $OUT"; exit 2; }
mkdir -p $OUT; echo "$PIN" > $OUT/PIN
python -c "from experiments.stage2_venue_v6 import in_kernel; in_kernel('$OUT', $W)"
