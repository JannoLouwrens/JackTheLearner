#!/bin/bash
# RUNS ON THE LAPTOP (scp it there, start it with ~/bin/laprun NAME --gpu -- bash ~/jack/laptop_brain_a.sh PIN CMD).
# Brain A in Jack's own world, on its GPU.
#   PIN world     build the world once and step it: seconds, no learner
#   PIN timing    that, then the 20,000-decision timing cell into runs/R249/timing/ (rates only, says nothing about him).
#                 A try that was frozen for tradelab is no timing and is flown again, three tries at most.
#   PIN smoke     5,000 decisions of a throwaway life (seed 976, eye H zeroed) into tmp/: does the life path run here?
#   PIN life SEED WORLD ORDER/RUN   one whole life (300,000 decisions; e2h = he sees, e2hz = eye zeroed) into runs/ORDER/RUN/.
#                 Only for a FROZEN prereg that names this seed; put its ABOUT.json there first. A begun life is refused, not re-flown.
# What the first try lacked (12-23): his world compiles its C physics into /data, which only the box and Kaggle can
# write. JACK_NATIVE_DIR moves it; `gcc` is zig's, as in laptop_w0cpu.sh.
set -eu
PIN=${1:?full sha}; CMD=${2:?world, timing, smoke or life}
E=$HOME/jack/envs/world; R=$HOME/jack/tmp/brain_a; OUT=$HOME/jack/runs/R249/timing
[ -x $E/bin/gcc ] || { printf '#!/bin/sh\nexec %s "$@"\n' "$HOME/jack/envs/cc/bin/jack-cc" > $E/bin/gcc; chmod +x $E/bin/gcc; }
[ -d $R ] || git clone -q https://github.com/JannoLouwrens/JackTheLearner $R
cd $R; git fetch -q; git checkout -q --detach "$PIN"
[ "$(git rev-parse HEAD)" = "$PIN" ] && [ -z "$(git status --porcelain)" ] || { echo "not clean at $PIN"; exit 2; }
export JACK_NATIVE_DIR=$E/native PATH=$E/bin:$PATH CC=$HOME/jack/envs/cc/bin/jack-cc OMP_NUM_THREADS=4 PYTHONPATH=$R
python - <<'P'
import gymnasium as gym, experiments.brain_a.in_world  # noqa: F401
e = gym.make("experiments.brain_a.in_world:JackWorld-v0", world="s2", motor_frame="body")
o, _ = e.reset(seed=0)
for _ in range(50):
    o, r, d, t, _ = e.step(e.action_space.sample())
    if d or t:
        e.reset()
print("WORLD OK", e.observation_space, flush=True)
P
if [ "$CMD" = smoke ]; then
  S=$HOME/jack/tmp/brain_a_smoke; rm -rf "$S"
  exec python -u -m experiments.brain_a.laptop life --world e2hz --seed 976 --total 5000 --out "$S"
fi
if [ "$CMD" = life ]; then
  SEED=${3:?seed}; WORLD=${4:?e2h or e2hz}; O=$HOME/jack/runs/${5:?ORDER/RUN}
  [ -f "$O/ABOUT.json" ] || { echo "REFUSED: no $O/ABOUT.json (the owner reads it)"; exit 2; }
  exec python -u -m experiments.brain_a.laptop life --world "$WORLD" --seed "$SEED" --out "$O"
fi
[ "$CMD" = timing ] || exit 0
mkdir -p $OUT
cat > $OUT/ABOUT.json <<'J'
{"title":"How fast can Jack live on this laptop?",
"why":"The laptop passed its exam: this brain scored here what other researchers published. Before planning his real training we need to know how long it takes here.",
"how":"The brain lives 20,000 moments in Jack's own world while we hold a stopwatch. That is far too short to learn to eat.",
"pass":"There is no pass or fail. The answer is a speed, to set beside the 15 moments a second of the free online machine.",
"next":"With the speed known, his longer runs can be planned for this laptop."}
J
for i in 1 2 3; do
  echo "TRY $i"
  python -u -m experiments.brain_a.laptop timing --out $OUT && exit 0
  grep -q '"done": true' $OUT/RESULT_timing.json || exit 1     # died or cut: a fault, not a freeze
done
exit 1
