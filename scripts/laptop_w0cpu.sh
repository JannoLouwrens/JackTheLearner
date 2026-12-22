#!/bin/bash
# RUNS ON THE LAPTOP (scp it there, start it with ~/bin/laprun). His world on its CPU: hand foragers, no learner.
#   bash laptop_w0cpu.sh PIN test             build envs/w0cpu if missing, run the venue tests at PIN
#   bash laptop_w0cpu.sh PIN gate WORKERS     the J63 V6 gate, all 65 cells, into runs/J63/v6_gate/
#   bash laptop_w0cpu.sh PIN repeat WORKERS WORLD [venue]   tests, then the candidate's repeat into runs/J63/repeat/
#                                             (55 cells with M on his own senses; 'venue' = the repeat's 25 alone)
# Versions are the box's jack-std: python 3.12, mujoco 3.17.0. torch only because survival.py imports it.
set -eu
PIN=${1:?full sha}; CMD=${2:?test, gate or repeat}; W=${3:-2}
export UV_CACHE_DIR=$HOME/jack/uv-cache
E=$HOME/jack/envs/w0cpu; R=$HOME/jack/tmp/j63_v6; OUT=$HOME/jack/runs/J63/v6_gate
[ "$CMD" = gate ] || R=$HOME/jack/tmp/j63_repeat     # never the checkout a flying gate reads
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
if [ "$CMD" != gate ]; then python tests/test_venue_v6.py; python tests/test_venue_own.py; fi
[ "$CMD" != test ] || exit 0
grep -q '^\*\*STATUS: FROZEN' docs/research/prereg/stage2_venue_v6.md || { echo "prereg is not FROZEN at $PIN"; exit 2; }
if [ "$CMD" = repeat ]; then
  WORLD=${4:?V6 or V6s}; ONLY=${5:-}; OUT=$HOME/jack/runs/J63/repeat
  [ "$ONLY" = venue ] || grep -q '^\*\*STATUS: FROZEN' docs/research/prereg/stage2_venue_own.md || { echo "own-senses prereg is not FROZEN at $PIN"; exit 2; }
  [ ! -e $OUT/stage2_venue_repeat.json ] || { echo "already flown: $OUT"; exit 2; }
  mkdir -p $OUT; echo "$PIN" > $OUT/PIN
  cat > $OUT/ABOUT.json <<'J'
{"title":"Checking the bigger room a second time.",
"why":"We want a world where remembering where food is really helps, so that two kinds of brain can be told apart. One room looked right. A lucky room would not look right twice.",
"how":"No learning here. Hand-written food seekers walk the room on five new layouts: one is told where food is, one only sees, one remembers, one remembers wrongly, one is blind. Others must work out where they are from their own senses.",
"pass":"The one that remembers must eat at least half as much again as the one that only sees, on four of five layouts, and wrong memories must not help.",
"next":"If it holds, Jack's learning brains can be tried in this room."}
J
  exec python -m experiments.stage2_venue_repeat run "$OUT" "$W" "$WORLD" $ONLY
fi
[ ! -e $OUT/stage2_venue_v6.json ] || { echo "already flown: $OUT"; exit 2; }
mkdir -p $OUT; echo "$PIN" > $OUT/PIN
python -c "from experiments.stage2_venue_v6 import in_kernel; in_kernel('$OUT', $W)"
