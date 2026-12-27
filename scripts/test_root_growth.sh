#!/usr/bin/env bash
# Planted test for root_growth.sh (S40): a dir that grew 20 MB and a NEW 15 MB dir
# are named, a dir that grew 1 MB is not, report never writes the cache; and the
# worker's / refusal line carries the report. Control: a report that compares to
# nothing (no record) must not name the grown dir.
set -u
T=$(mktemp -d /data/tmp/rgtest.XXXX); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/big" "$T/small" "$T/still"
S=$(dirname "$0")/root_growth.sh; fail=0
run() { ROOT_DU_CACHE=$T/c.tsv ROOT_DU_DIRS="$T/*[!v]" bash "$S" "$@"; }
head -c 5M /dev/urandom > "$T/big/a"; head -c 2M /dev/urandom > "$T/small/a"
run snap; before=$(cat "$T"/c.*.tsv)
head -c 20M /dev/urandom > "$T/big/b"; head -c 1M /dev/urandom > "$T/small/b"
mkdir "$T/new"; head -c 15M /dev/urandom > "$T/new/a"
out=$(run report)
echo "$out" | grep -q "$T/big +20 MB (now 25), $T/new +15 MB (now 15)$" || { echo "FAIL report: $out"; fail=1; }
echo "$out" | grep -q "$T/small" && { echo "FAIL 1 MB growth named"; fail=1; }
[ "$(cat "$T"/c.*.tsv)" = "$before" ] || { echo "FAIL report wrote the cache"; fail=1; }
# S50: growth a LATER slot has already recorded is still named for 24 h; what is older than the base goes
n=$(date +%s); mv "$T"/c.*.tsv "$T/c.$((n-90000)).tsv"; cp "$T"/c.*.tsv "$T/c.$((n-180000)).tsv"; run snap
out=$(run report); echo "$out" | grep -q "$T/big +20 MB" || { echo "FAIL 24 h: $out"; fail=1; }
[ "$(ls "$T"/c.*.tsv | wc -l)" = 2 ] && [ ! -e "$T/c.$((n-180000)).tsv" ] || { echo "FAIL prune"; fail=1; }
rm "$T"/c.*.tsv; ctl=$(run report)
echo "$ctl" | grep -q "+20 MB" && { echo "FAIL control: named growth with no baseline"; fail=1; }
grep -q 'ABORT: only ${FREE_GB}GB free on / .*root_growth.sh" report)' "$(dirname "$0")/ladder_loop.sh" \
  || { echo "FAIL ladder_loop's / refusal does not carry the report"; fail=1; }
# planted refusal: the ladder's own / ABORT line, run with 1 GB free after 20 MB grew
run snap; head -c 20M /dev/urandom > "$T/still/a"
L=$(grep '^  say "ABORT: only ${FREE_GB}GB free on /' "$(dirname "$0")/ladder_loop.sh")
line=$(ROOT_DU_CACHE=$T/c.tsv ROOT_DU_DIRS="$T/*[!v]" REPO=$(cd "$(dirname "$0")/.." && pwd) \
  FREE_GB=1 MIN_FREE_GB=3 bash -c "say() { echo \"\$*\"; }; $L")
echo "$line" | grep -q "^ABORT: only 1GB free on / (need 3GB); grew since .*: $T/still +20 MB" \
  || { echo "FAIL planted refusal: $line"; fail=1; }
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
