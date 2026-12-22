#!/bin/bash
# RUNS ON THE LAPTOP under ~/bin/laprun. LAB pilots in his world, envs/w0cpu (built by laptop_w0cpu.sh), no learner.
#   bash laptop_lab.sh PIN MODULE WORKERS "ARM ARM ..." "SEED SEED ..."   arms in order within a seed; seeds in parallel
# Cells already home are skipped. Results: ~/jack/runs/LAB/MODULE/
set -eu
PIN=${1:?full sha}; MOD=${2:?module}; W=${3:?workers}; ARMS=${4:?arms}; SEEDS=${5:?seeds}
E=$HOME/jack/envs/w0cpu; R=$HOME/jack/tmp/lab_repo; export LAB_OUT=$HOME/jack/runs/LAB/$MOD ARMS MOD
mkdir -p "$LAB_OUT"
[ -d "$R" ] || git clone -q https://github.com/JannoLouwrens/JackTheLearner "$R"
cd "$R"; git fetch -q; git checkout -q --detach "$PIN"
[ "$(git rev-parse HEAD)" = "$PIN" ] && [ -z "$(git status --porcelain)" ] || { echo "not clean at $PIN"; exit 2; }
export JACK_NATIVE_DIR=$E/native PATH=$E/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$R
printf '%s\n' $SEEDS | xargs -P "$W" -I{} bash -euc 'for a in $ARMS; do
  [ -s "$LAB_OUT/${a}_s{}.json" ] || python -m "experiments.$MOD" $a {} || exit 255; done'
echo "ALL CELLS HOME"
