#!/bin/bash
# RUNS ON THE LAPTOP. Sent and started by scripts/laptop_run.sh, never by hand:  laptop_job.sh JOB PIN ENV ORDER/RUN CMD
# A clean checkout of its own at PIN, the environment ENV (built if missing), then CMD in bash -eu with $RUN = its run folder.
# The hours it was allowed to run go to jobs/JOB.awake every minute: a job frozen for tradelab, or a laptop asleep, is no hang.
#   w0cpu   his world on the CPU, no learner        brainb  brain B on the CPU (box's jack-std)        world  brain A on the GPU
set -eu
JOB=$1 PIN=$2 ENV=$3 CMD=$5; J=$HOME/jack; E=$J/envs/$ENV; R=$J/tmp/co_$JOB; export RUN=$J/runs/$4
export UV_CACHE_DIR=$J/uv-cache PATH=$HOME/.local/bin:$PATH
[ ! -s "$RUN/PIN" ] || [ "$(cat "$RUN/PIN")" = "$PIN" ] || { echo "REFUSED: begun at another pin: $(cat "$RUN/PIN")"; exit 2; }
[ -d "$R" ] || git clone -q https://github.com/JannoLouwrens/JackTheLearner "$R"
cd "$R"; git fetch -q; git checkout -q --detach "$PIN"
[ "$(git rev-parse HEAD)" = "$PIN" ] && [ -z "$(git status --porcelain)" ] || { echo "REFUSED: not clean at $PIN"; exit 2; }
if [ ! -x "$E/bin/gcc" ]; then
  [ "$ENV" = w0cpu ] || [ "$ENV" = brainb ] || { echo "REFUSED: no environment $ENV here"; exit 2; }
  uv venv -q --allow-existing -p 3.12 "$E"
  uv pip install -q -p "$E" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  if [ "$ENV" = brainb ]; then uv pip install -q -p "$E" --no-deps -r experiments/brain_b_laptop.lock.txt
  else uv pip install -q -p "$E" mujoco==3.17.0 numpy==2.5.5 gymnasium==1.4.0 scipy==1.18.1 cffi; fi
  printf '#!/bin/sh\nexec %s "$@"\n' "$J/envs/cc/bin/jack-cc" > "$E/bin/gcc"; chmod +x "$E/bin/gcc"
fi
T=1; [ "$ENV" != world ] || T=4
# /data is not writable here, so his world's C physics is compiled into the environment (12-23).
export JACK_NATIVE_DIR=$E/native PATH=$E/bin:$PATH CC=$J/envs/cc/bin/jack-cc PYTHONPATH=$R OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
[ "$ENV" = world ] || export JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
[ "$ENV" != brainb ] || export JACK_WATCH=$RUN      # the owner's window: small copies of one life at a time (experiments/watch_b.py)
mkdir -p "$RUN"; echo "$PIN" > "$RUN/PIN"; echo "GOING $JOB at $PIN"
exec python - "$J/jobs/$JOB.awake" "$CMD" <<'P'
import os, subprocess, sys, time
f, cmd = sys.argv[1:]
now = lambda: time.clock_gettime(time.CLOCK_MONOTONIC_RAW)      # the wall clock leaps 5 s here (AwakeClock, 12-23)
p, awake, last, put, rc = subprocess.Popen(["bash", "-euc", cmd], stdin=subprocess.DEVNULL), 0.0, now(), -60.0, None
while rc is None:
    try:
        rc = p.wait(1)
    except subprocess.TimeoutExpired:
        pass
    t = now()
    awake, last = awake + (t - last if t - last < 5 else 0), t
    if rc is not None or awake - put >= 60:
        put = awake
        with open(f + ".part", "w") as h:
            h.write(f"{awake / 3600:.3f}\n")
        os.replace(f + ".part", f)
sys.exit(rc if rc >= 0 else 128 - rc)
P
