#!/bin/bash
# scripts/l7_after_gate.sh on planted gate reads: only a gate that names V7 starts L7.
set -u; cd "$(dirname "$0")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; bad=0
try() { # name, read.json, waiter.log, wanted word
  d=$T/$1; mkdir -p "$d/g"; [ -z "$2" ] || { echo "$2" > "$d/g/read.json"; cp "$d/g/read.json" "$d/g/read.txt"; }; echo "$3" > "$d/g/waiter.log"
  o=$(L7_GATE=$d/g L7_OUT=$d/o L7_HOURS=0 LAPTOP_POLL_S=1 L7_START="echo STARTED" scripts/l7_after_gate.sh sha 2>&1 | tail -1)
  case $o in *"$4"*) echo "ok $1" ;; *) echo "BAD $1: $o"; bad=1 ;; esac
}
try pass '{"venues": ["V7"], "gate_broken": false}' x STARTED
try fails '{"venues": [], "gate_broken": false}' x "GATE NO"
try broken '{"venues": [], "gate_broken": true}' x "GATE NO"
try odd '{"venues": ["V7"]}' x "GATE UNREADABLE"
try stopped '' 'STOP: j67-gate failed' "ended without a read"
try never '' 'waiting' "no gate read in time"
exit $bad
