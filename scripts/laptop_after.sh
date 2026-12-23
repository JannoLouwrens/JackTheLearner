#!/bin/bash
# RUNS ON THE LAPTOP, inside its own laprun job: hold CMD back until two other jobs are over, so two heavy CPU jobs never meet.
#   ~/bin/laprun j67-walls -- bash ~/jack/laptop_after.sh j67-gate j68-l7 40 -- bash ~/jack/laptop_walls67.sh PIN walls67 2
# FIRST must end (its .rc file); SECOND then gets MIN minutes to start (it may never start), and is waited for if it does.
# Costs nothing while it waits. A laptop restart ends it: start it again. Test: scripts/test_laptop_after.sh
set -u
[ $# -ge 5 ] && [ "$4" = -- ] || { sed -n 2,6p "$0"; exit 2; }
A=$1 B=$2 MIN=$3; shift 4; P=${AFTER_POLL_S:-60}; J=${AFTER_JOBS:-$HOME/jack/jobs}
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
on() { ${AFTER_ACTIVE:-systemctl --user is-active -q} "jack-$1"; }
echo "waiting for $A, then $B"
while on "$A" || [ ! -s "$J/$A.rc" ]; do sleep "$P"; done
echo "$(date -u +%FT%TZ) $A is over (rc $(cat "$J/$A.rc")); $B has $MIN minutes to start"
end=$(( $(date +%s) + MIN*60 ))
until on "$B" || [ "$(date +%s)" -ge "$end" ]; do sleep "$P"; done
while on "$B"; do sleep "$P"; done
echo "$(date -u +%FT%TZ) going"
exec "$@"
