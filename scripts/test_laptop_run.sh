#!/bin/bash
# laptop_run.sh on a planted laptop: every refusal is named and starts nothing; a good job starts once, is read once, leaves two receipts.
# Run: bash scripts/test_laptop_run.sh   (exit 0 = green; ~20 s)
set -u
cd "$(dirname "$(realpath "$0")")/.."; T=$(mktemp -d "${TMPDIR:-/data/tmp}/lr.XXXX"); trap 'rm -rf "$T"' EXIT; fail=0
mkdir "$T/bin"; export T LAPTOP_LOGS=$T/logs LAPTOP_RECEIPTS=$T/receipts LAPTOP_POLL_S=0.1 LAPTOP_DETACH=$T/bin/detach PIN
printf '#!/bin/bash\nl=$1; shift; "$@" > "$l" 2>&1; true\n' > "$T/bin/detach"
cat > "$T/bin/ssh" <<'S'
#!/bin/bash
[[ " $* " == *" asus "* ]] || exec /usr/bin/ssh "$@"          # git's own
c=${@: -1}; [ ! -e "$T/offline" ] || exit 255
case $c in
  true) ;;
  *"echo gone"*) echo rc="${JRC:-0}" ;;                      # laptop_wait's look
  *"echo on"*) [ -z "${ON:-}" ] || echo "on $ON" ;;
  *laprun*) echo "$c" >> "$T/started"; [ -z "${LAPRUN_NO:-}" ] || exit 1; echo STARTED jack-x ;;
  *.awake*echo*) echo "${JRC:-0} 1.5" ;;
esac
S
printf '#!/bin/bash\ncase ${@: -1} in asus:*) ;; *) echo whole > "${@: -1}";; esac\n' > "$T/bin/scp"; chmod +x "$T/bin/"*; export PATH=$T/bin:$PATH
WALLS=docs/research/prereg/stage2_venue_walls.md; DRAFT=docs/research/prereg/a_eye_paired.md; PUSHED=$(git rev-parse origin/main)
go() { # NAME WANT_RC WANT_WORDS WANT_STARTS WANT_RECEIPTS PAGE
  rm -f "$T/started" "$T/receipts"; mkdir -p "$T/logs/j0/$1"; [ "$1" = noabout ] || echo '{}' > "$T/logs/j0/$1/ABOUT.json"
  out=$(scripts/laptop_run.sh "J0/$1" "${E:-w0cpu}" 2 "$6" x.json 'echo "$RUN"; true' 2>&1); rc=$?; out+=$(cat "$T/logs/j0/$1/waiter.log" 2>/dev/null)
  n=$(cat "$T/started" 2>/dev/null | wc -l) r=$(cat "$T/receipts" 2>/dev/null | wc -l)
  if [ $rc = "$2" ] && [[ $out == *"$3"* ]] && [ "$n" = "$4" ] && [ "$r" = "$5" ]; then echo "PASS $1"; else echo "FAIL $1: rc=$rc starts=$n receipts=$r :: $out"; fail=1; fi; }
has() { grep -q -- "$2" "$T/$1" && echo "PASS   $3" || { echo "FAIL   $3: $(cat "$T/$1")"; fail=1; }; }
PIN=$PUSHED
go home     0 "READ ONCE" 1 2 "$WALLS"
has receipts '"awake_h": 1.5.*"ok": true.*"rc": 0' "the receipt has the exit code and the hours awake"
has receipts "\"pin\": \"$PUSHED\"" "and the whole pin"
has started 'laprun j0-home  -- bash tmp/job_j0-home.sh j0-home' "started under laprun with its own script"
go home     2 "already read" 0 0 "$WALLS"
E=world go gpu 0 "READ ONCE" 1 2 -
has started 'laprun j0-gpu --gpu --' "brain A goes to the freezable GPU lane"
PIN=3073c6b3; go draft 2 "does not say" 0 0 "$DRAFT"; PIN=$PUSHED   # a past commit: there the page stays a draft for good
go stamp    2 "does not say" 0 0 "$WALLS:STATUS-B"
go noabout  2 "ABOUT.json" 0 0 -
E=nope go env 2 "no environment nope" 0 0 -
touch "$T/offline"; go offline 2 "cannot be reached" 0 0 -; rm "$T/offline"
PIN=$(git commit-tree -p HEAD -m x "HEAD^{tree}"); go unpushed 2 "is not pushed" 0 0 -; PIN=$PUSHED
export JRC=137; go died 1 "failed (rc=137)" 1 2 -; has receipts '"ok": false.*"rc": 137' "a killed job is not ok"; unset JRC
export LAPRUN_NO=1; go nostart 1 "did not start" 1 2 -; unset LAPRUN_NO
export ON=$PUSHED; go again 0 "ATTACHED" 0 2 -; ON=other; go other 1 "another pin" 0 0 -; unset ON
exit $fail
