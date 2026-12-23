#!/bin/bash
# RUNS ON THE LAPTOP (scp it there, start it with ~/bin/laprun). His world on its CPU: hand foragers, no learner.
#   bash laptop_w0cpu.sh PIN test             build envs/w0cpu if missing, run the venue tests at PIN
#   bash laptop_w0cpu.sh PIN gate WORKERS     the J63 V6 gate, all 65 cells, into runs/J63/v6_gate/
#   bash laptop_w0cpu.sh PIN repeat WORKERS WORLD [venue]   tests, then the candidate's repeat into runs/J63/repeat/
#                                             (55 cells with M on his own senses; 'venue' = the repeat's 25 alone)
#   bash laptop_w0cpu.sh PIN sitter WORKERS   S on the V6 gate's seeds (stage2_venue_sitter.md), into runs/J63/sitter/, then one
#                                             held gate cell flown again: the same number, or the machine is not the gate's
#   bash laptop_w0cpu.sh PIN v7 WORKERS       J67 (2), the gate (stage2_venue_v7.md, 120 cells), into runs/J67/gate/; the same
#                                             command again flies only the cells that are missing
#   bash laptop_w0cpu.sh PIN planner WORKERS  L, the told forager who plans (stage2_venue_planner.md), into runs/J63/planner/, then one held P cell again
#   bash laptop_w0cpu.sh PIN ahead1 WORKERS   the same forager looking ONE meal ahead, into runs/J63/ahead1/, then the same held P cell
#   bash laptop_w0cpu.sh PIN foodsight        three held V6s gate cells flown again with short sight for FOOD ONLY: the same lives, or not
#   bash laptop_w0cpu.sh PIN own67 WORKERS    J67 (1): M on his own senses in the food-only room (45 cells), into runs/J67/own/; the
#                                             same command again flies only the cells that are missing
#   bash laptop_w0cpu.sh PIN walls67 WORKERS  J67, Ml: M placed by the walls he sees (stage2_venue_walls.md, 25 cells), into runs/J67/walls/;
#                                             the same command again flies only the cells that are missing
# Versions are the box's jack-std: python 3.12, mujoco 3.17.0. torch only because survival.py imports it.
set -eu
PIN=${1:?full sha}; CMD=${2:?test, gate or repeat}; W=${3:-2}
export UV_CACHE_DIR=$HOME/jack/uv-cache
E=$HOME/jack/envs/w0cpu; R=$HOME/jack/tmp/j63_v6; OUT=$HOME/jack/runs/J63/v6_gate
[ "$CMD" = gate ] || R=$HOME/jack/tmp/j63_repeat     # never the checkout a flying gate reads
[ "$CMD" != own67 ] || R=$HOME/jack/tmp/j67_own       # its own, so V7's gate can be started while this flies
[ "$CMD" != walls67 ] || R=$HOME/jack/tmp/j67_walls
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
if [ "$CMD" != gate ]; then python tests/test_venue_v6.py; fi
if [ "$CMD" != gate ] && [ "$CMD" != sitter ] && [ "$CMD" != v7 ] && [ "$CMD" != planner ] && [ "$CMD" != ahead1 ] && [ "$CMD" != foodsight ]; then python tests/test_venue_own.py; fi   # the sitter uses none of it
[ "$CMD" != test ] || exit 0
if [ "$CMD" = foodsight ]; then
  S=$HOME/jack/runs/J63/foodsight; mkdir -p $S; echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Seeing food only when near, but the walls from afar.",
"why":"In the test room Jack could see nothing beyond a step and a half, so he could not know where he was. Now only food is hidden when far. We check that this leaves the earlier results standing.",
"how":"No learning here. Three hand-written food seekers walk a layout they walked before.",
"pass":"They must live exactly the same lives as before, meal for meal.",
"next":"If so, earlier results count for the new room and Jack's own brains can be tried in it."}
J
  for f in R M M-x; do python -c "
import json,sys; from experiments import stage2_venue as v, stage2_venue_v6 as v6
f=sys.argv[1]; g=json.load(open('$OUT/stage2_venue_v6.json'))['cells']['V6s|%s|4501'%f]
kw=dict(v6.V6, food_sight_range=1.5); kw.pop('sight_range')
with v6.world('V6s', kw): r=v.run_cell('V6s', f, 4501, v.N_DEC)
json.dump({'forager':f,'same_lives':r['lives']==g['lives'],'lives':len(g['lives']),'decisions':r['decisions'],'meals':r['all_per_1k'],'held':g['all_per_1k']}, open('$S/%s.json'%f,'w'))" $f & done; wait
  cat $S/R.json $S/M.json $S/M-x.json > $S/all.txt; [ "$(grep -o '"decisions": 40000' $S/all.txt | wc -l)" = 3 ]; cat $S/all.txt; exit 0
fi
if [ "$CMD" = own67 ]; then
  grep -q '^\*\*J67 STATUS: FROZEN' docs/research/prereg/stage2_venue_own.md || { echo "J67's section is not FROZEN at $PIN"; exit 2; }
  python tests/test_j67_own.py; S=$HOME/jack/runs/J67/own; mkdir -p $S
  [ ! -e $S/PIN ] || [ "$(cat $S/PIN)" = "$PIN" ] || { echo "begun at another pin: $(cat $S/PIN)"; exit 2; }
  echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Can he find his way back to food with only his own senses?",
"why":"In the bigger room it pays to remember where food was. But so far the one who remembers was told where he is. Jack is never told.",
"how":"No learning here. Hand-written food seekers walk five new layouts. Three of them must work out where they are by adding up what they feel: their speed, their balance, or every turn.",
"pass":"One that uses only felt senses must eat at least half as much again as one with no memory, on four of five layouts, and wrong memories must not help.",
"next":"If one does, we know which sense he needs. If none does, he must find his place by the walls he sees."}
J
  exec python -m experiments.j67_own run "$S" "$W"
fi
if [ "$CMD" = walls67 ]; then
  python tests/test_j67_own.py; python tests/test_j67_walls.py; S=$HOME/jack/runs/J67/walls; mkdir -p $S
  [ ! -e $S/PIN ] || [ "$(cat $S/PIN)" = "$PIN" ] || { echo "begun at another pin: $(cat $S/PIN)"; exit 2; }
  echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Can he tell where he is from the walls he sees?",
"why":"In the bigger room it pays to remember where food was, if you know where you are. Adding up what he feels was not enough. Animals look at the room.",
"how":"No learning here. A hand-written food seeker works out his place only from what Jack's own eye shows him and how fast he feels himself move. He walks five new layouts beside one with no memory and one who is told his place.",
"pass":"He must eat at least half as much again as the one with no memory, on four of five layouts, and wrong memories must not help.",
"next":"If he does, Jack's senses already hold what he needs, and no new sense is built before his brains are compared."}
J
  exec python -m experiments.j67_walls run "$S" "$W"
fi
if [ "$CMD" = v7 ]; then
  python tests/test_venue_sitter.py; python tests/test_venue_v7.py; S=$HOME/jack/runs/J67/gate; mkdir -p $S
  [ ! -e $S/PIN ] || [ "$(cat $S/PIN)" = "$PIN" ] || { echo "begun at another pin: $(cat $S/PIN)"; exit 2; }
  echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Is this the room where a good memory pays?",
"why":"We want a world where remembering where food is really helps, so that two kinds of brain can be told apart. The last try came close but its test had weak spots; they are mended here.",
"how":"No learning here. Six hand-written food seekers walk ten new layouts: one is told where food is, one only sees, one remembers, one remembers wrongly, one waits where he ate, one is blind.",
"pass":"The one that remembers must eat at least half as much again as the one that only sees, the one that waits and the one that remembers wrongly, on eight of ten layouts. Wrong memories must not help.",
"next":"If it holds, Jack's learning brains can be tried in this room."}
J
  exec python -m experiments.stage2_venue_v7 run "$S" "$W"
fi
if [ "$CMD" = planner ]; then
  python tests/test_venue_planner.py; S=$HOME/jack/runs/J63/planner; mkdir -p $S; echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Does thinking ahead pay in this room?",
"why":"We want to compare a brain that imagines the future with one that does not. That is only fair in a world where thinking ahead can help.",
"how":"No learning here. A hand-written food seeker is told where all the food is and when it grows back, and plans its next five meals. It walks the same layouts as one that just goes to the nearest food.",
"pass":"If planning eats at least a fifth more on four of five layouts, this room rewards thinking ahead. If not, it only rewards finding and remembering.",
"next":"The answer goes to the Director, who chooses the room Jack's brains are compared in."}
J
  python -m experiments.stage2_venue_planner run "$S" "$W"
  exec python -c "import json; from experiments import stage2_venue_v6 as v; g=json.load(open('$OUT/stage2_venue_v6.json'))['cells']['V6|P|4501']; r=v.gate_cell('V6','P',4501); print('SAME MACHINE' if r['lives']==g['lives'] else 'DIFFERENT', r['per_1k'], g['per_1k'])"
fi
if [ "$CMD" = ahead1 ]; then
  python tests/test_venue_planner.py; S=$HOME/jack/runs/J63/ahead1; mkdir -p $S; echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Was it planning, or just knowing when food is ready?",
"why":"A food seeker that plans five meals ahead ate about a tenth more than one that walks to the nearest food. Perhaps it only gained by knowing when food grows back.",
"how":"No learning here. The same hand-written food seeker walks the same layouts, but looks only one meal ahead.",
"pass":"If it eats as much as the five-meal planner, thinking further ahead earns nothing in this room.",
"next":"The answer goes to the Director, who chooses the room Jack's brains are compared in."}
J
  python -m experiments.stage2_venue_planner run "$S" "$W" 1
  exec python -c "import json; from experiments import stage2_venue_v6 as v; g=json.load(open('$OUT/stage2_venue_v6.json'))['cells']['V6|P|4501']; r=v.gate_cell('V6','P',4501); print('SAME MACHINE' if r['lives']==g['lives'] else 'DIFFERENT', r['per_1k'], g['per_1k'])"
fi
if [ "$CMD" = sitter ]; then
  python tests/test_venue_sitter.py; S=$HOME/jack/runs/J63/sitter; mkdir -p $S; echo "$PIN" > $S/PIN
  cat > $S/ABOUT.json <<'J'
{"title":"Does he have to remember where food was, or only to wait there?",
"why":"In the bigger room a food seeker with a memory ate twice as much as one without. But food grows back in the same spot, so perhaps standing still after a meal does as well.",
"how":"No learning here. One hand-written food seeker eats, then waits. It remembers no place. It walks the same five layouts the others walked.",
"pass":"If waiting does nearly as well as remembering, this room does not test memory and we must change it.",
"next":"The answer goes to the Director, who chooses the room Jack's brains are compared in."}
J
  python -m experiments.stage2_venue_sitter run "$S" "$W"
  exec python -c "import json; from experiments import stage2_venue_v6 as v; g=json.load(open('$OUT/stage2_venue_v6.json'))['cells']['V6s|R|4501']; r=v.gate_cell('V6s','R',4501); print('SAME MACHINE' if r['lives']==g['lives'] else 'DIFFERENT', r['per_1k'], g['per_1k'])"
fi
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
