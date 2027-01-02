#!/bin/bash
# seat_next.sh: while it waits no other waiter may submit; once its unit is pushed they may, though its kernel still runs; a started unit is refused.
set -u
here=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d "${TMPDIR:-/data/tmp}/seatnext.XXXX"); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/wt/scripts" "$T/out"; export PLATE_OUT=$T/out JACK_SEAT_LOCK=$T/line.lock NEXT_POLL_S=1
# the waiter's stand-in: waits for the file `seat`, then pushes as the real one does, then its kernel runs until the file `home`
cat > "$T/wt/scripts/plate_wait.sh" <<'W'
#!/bin/bash
[ "$JACK_SEAT_LOCK" = "$PLATE_OUT/$1/own_$3.lock" ] || { echo "WRONG LOCK"; exit 9; }
while [ ! -e "$PLATE_OUT/seat" ]; do sleep .2; done
echo "Kernel version 1 successfully pushed." > "$PLATE_OUT/$1/submit_$3.try.log"
while [ ! -e "$PLATE_OUT/home" ]; do sleep .2; done
echo "HOME: $3"; exit 4
W
chmod +x "$T/wt/scripts/plate_wait.sh"
free() { ( exec 8>"$JACK_SEAT_LOCK"; flock -n 8 ); }
bad=0; ok() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1 ($2, want $3)"; bad=1; fi; }
free; ok "the line's lock is free before" $? 0
bash "$here/seat_next.sh" "$T/wt" again PIN timing > "$T/log" 2>&1 & p=$!
sleep 2; free; ok "nobody else submits while it waits" $? 1
touch "$T/out/seat"; sleep 3; free; ok "the line goes on once it is pushed" $? 0
kill -0 $p; ok "and its own kernel is still watched" $? 0
touch "$T/out/home"; wait $p; ok "the waiter's own end is handed on" $? 4
grep -q "HOME: timing" "$T/log"; ok "and its words" $? 0
bash "$here/seat_next.sh" "$T/wt" again PIN timing > /dev/null; ok "a started unit is refused" $? 1
free; ok "a refusal leaves the lock free" $? 0
# two first units: the second gives up by default, and with NEXT_LOCK_S waits its turn
rm -f "$T/out/seat" "$T/out/home" "$T"/out/again/*
bash "$here/seat_next.sh" "$T/wt" again PIN 1 > "$T/log1" 2>&1 & p=$!
sleep 1; NEXT_LOCK_S=1 bash "$here/seat_next.sh" "$T/wt" again PIN 10 > "$T/log10"; ok "an impatient second gives up" $? 1
NEXT_LOCK_S=60 bash "$here/seat_next.sh" "$T/wt" again PIN 10 > "$T/log10" 2>&1 & q=$!
sleep 2; [ ! -s "$T/log10" ]; ok "a patient one waits behind the first" $? 0
touch "$T/out/seat"; sleep 5; [ -s "$T/out/again/submit_1.try.log" ] && [ -s "$T/out/again/submit_10.try.log" ]; ok "both are pushed, one after the other" $? 0
free; ok "and the line is free again" $? 0
touch "$T/out/home"; wait $p $q
exit $bad
