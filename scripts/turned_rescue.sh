#!/bin/bash
# turned_rescue.sh PIN r5a|r5b   Stands behind one waiter of prereg/r5_turned.md: our poll gives up at 11 h, Kaggle lets a CPU kernel run 12, and after that STOP
#   the waiter's later units never fly. This fetches the kernel that was pushed (a reattach: no second kernel), flies the later units through the frozen waiter,
#   and reads ONCE as it would. A unit that comes home not whole is set aside unread and named: its one relaunch (the page's branch) is a worker's.
#   Launch from MAIN: JACK_WATCHER=cpu JACK_DETACHED_EST_S=0 scripts/launch_detached.sh /data/jack-logs/forge/r5/turned/rescue_r5a.log scripts/turned_rescue.sh PIN r5a
#   Ends in READ ONCE | HOME, the other reads | nothing to rescue | STOP. Test: tests/test_turned_rescue.py
set -u
FIX=$(cd "$(dirname "$0")" && pwd)/rescue_path; PIN=${1:?pin}; U=${2:?r5a or r5b}
case "$U" in r5a) L="1 3 5";; r5b) L="2 4 6";; *) echo "STOP: r5a or r5b"; exit 2;; esac
cd "${TURNED_WT:-/data/wt/r5-turned}" || { echo "STOP: no worktree"; exit 1; }
export TURNED_OUT="${TURNED_OUT:-/data/jack-logs/forge/r5/turned}"
O=$TURNED_OUT; P=${TURNED_POLL_S:-60}; PY=(nice -n 19 "${TURNED_PY:-/data/venvs/jack-std/bin/python}"); W=$O/wait_$U.log
until grep -qE '^STOP: unit [0-9] did not come home' "$W"; do
  grep -qE '^HOME, |^[^ ]+ READ ONCE$|^STOP: the reader refused' "$W" && { echo "nothing to rescue: $(grep -E '^HOME, |READ ONCE$|^STOP' "$W" | tail -n 1)"; exit 0; }
  sleep "$P"
done
echo "$(date -u +%FT%TZ) $(grep -E '^STOP: unit' "$W" | tail -n 1)"
rc0() { "${TURNED_JQ:-/data/venvs/jackthelearner/bin/python}" -c 'import json,sys; c=json.load(open(sys.argv[1]))["cells"]; sys.exit(not (len(c)==4 and all(r.get("rc")==0 and not r.get("error") and r.get("decisions")==500000 for r in c.values())))' "$1"; }
fetch() {  # the kernel this unit's own log says was pushed
  local slug; slug=$(grep -o 'kaggle push [^ ]*: rc=0' "$O/submit_r5-$1.try.log" | grep -oE 'jack-cpu-[0-9]+' | tail -n 1); [ -n "$slug" ] || return 1
  echo "$(date -u +%FT%TZ) unit $1: fetching $slug"
  PYTHONPATH=$FIX JACK_REUSE_KERNEL=$slug JACK_WATCHER=cpu JACK_NO_FAILOVER=1 "${PY[@]}" -m experiments.lab_turned_learn submit "r5-$1" "$PIN" > "$O/rescue_r5-$1.try.log" 2>&1; }
bad=
for n in $L; do
  f=$O/r5_turned_$n.json; t=$O/submit_r5-$n.try.log
  if [ ! -s "$f" ]; then
    grep -q 'successfully pushed' "$t" 2>/dev/null || bash scripts/turned_wait.sh "$PIN" "r5-$n"
    [ -s "$f" ] || { grep -q 'successfully pushed' "$t" 2>/dev/null && fetch "$n"; }
  fi
  if [ ! -s "$f" ]; then bad="$bad $n"; echo "unit $n: not home"
  elif rc0 "$f"; then echo "$(date -u +%FT%TZ) unit $n: home whole"
  else mv "$f" "$f.partial"; bad="$bad $n"; echo "unit $n: not whole, set aside as $f.partial"; fi
done
[ -z "$bad" ] || { echo "STOP: units$bad need the page's one relaunch"; exit 1; }
for n in 1 2 3 4 5 6; do [ -s "$O/r5_turned_$n.json" ] || { echo "HOME, the other reads"; exit 0; }; done
exec 9>"$O/read.lock"; flock 9; [ -s "$O/read.txt" ] && { echo "HOME, read already"; exit 0; }
end=$(( $(date +%s) + 21*86400 ))
until "${PY[@]}" -m experiments.forge.r5_turned read > "$O/read.tmp" 2>&1; do
  grep -q 'the seat is home on' "$O/read.tmp" && [ "$(date +%s)" -lt "$end" ] || { cat "$O/read.tmp"; echo "STOP: the reader refused"; exit 1; }
  sleep "${TURNED_READ_S:-1800}"
done
mv "$O/read.tmp" "$O/read.txt"; echo "$(date -u +%FT%TZ) READ ONCE"; cat "$O/read.txt"
