#!/bin/bash
# Planted test for laptop_wait.sh: fake `ssh`/`scp` on PATH play a scripted laptop, one word per look.
# Run: bash scripts/test_laptop_wait.sh   (exit 0 = green; ~10 s)
set -u
W=${LAPTOP_WAIT:-$(dirname "$(realpath "$0")")/laptop_wait.sh}; T=$(mktemp -d "${TMPDIR:-/data/tmp}/lw.XXXX"); trap 'rm -rf "$T"' EXIT; fail=0
mkdir "$T/bin"
cat > "$T/bin/ssh" <<'S'
#!/bin/bash
w=$(head -1 "$PLAN"); [ "$(wc -l < "$PLAN")" -le 1 ] || sed -i 1d "$PLAN"
[ "$w" = offline ] && exit 255; echo "$w"
S
printf '#!/bin/bash\necho x >> "$PLAN.copies"\necho "${CELLS:-whole}" > "${@: -1}"\n' > "$T/bin/scp"; chmod +x "$T/bin/"*
go() { # NAME PLAN WANT_RC WANT_WORDS WANT_READS [reader]
  export PLAN=$T/$1.plan; [[ $2 == *$'\n'* ]] && printf '%s\n' "$2" > "$PLAN" || printf '%s\n' $2 > "$PLAN"; mkdir -p "$T/$1"
  out=$(PATH=$T/bin:$PATH LAPTOP_POLL_S=0.1 timeout 20 bash "$W" job jack/runs/x.json "$T/$1" "${H:-1}" -- ${6:-sh -c "echo r >> $T/$1.reads; cat {}"} 2>&1); rc=$?
  n=$(cat "$T/$1.reads" 2>/dev/null | wc -l)
  if [ $rc = "$3" ] && [[ $out == *"$4"* ]] && [ "$n" = "$5" ]; then echo "PASS $1"; else echo "FAIL $1: rc=$rc reads=$n :: $out"; fail=1; fi; }
R() { printf 'echo r >> %s; cat "$1"\n' "$T/$1.reads" > "$T/$1.sh"; echo "sh $T/$1.sh {}"; }
go home    "running offline running rc=0" 0 "READ ONCE" 1 "$(R home)"
go home    "running rc=0"                 0 "already read" 1 "$(R home)"
go stale   "rc=0"                         1 "already ended at the first look" 0 "$(R stale)"
export LAPTOP_ENDED_OK=1; go ended "rc=0" 0 "READ ONCE" 1 "$(R ended)"; unset LAPTOP_ENDED_OK
go failed  "running rc=137"               1 "failed (rc=137)" 0 "$(R failed)"
go gone    "running gone"                 1 "left no exit code" 0 "$(R gone)"
go blip    "gone running rc=0"            0 "READ ONCE" 1 "$(R blip)"
go hang    $'running 0.4\nrunning 1.2' 1 "awake 1.2 h" 0 "$(R hang)"
H=0.0001 go pause $'running 0\nrunning 0\nrunning 0\nrunning 0\nrunning 0\nrunning 0\nrunning 0\nrc=0' 0 "READ ONCE" 1 "$(R pause)"   # 0.7 s on the clock, 0.36 allowed, none awake
H=0.0001 go clock "running" 1 "awake not told" 0 "$(R clock)"
go refused "running rc=0"                 1 "REFUSED by the reader" 0 false
[ ! -e "$T/refused/read.txt" ] || { echo "FAIL refused: left a read.txt"; fail=1; }
[ ! -e "$T/failed.plan.copies" ] || { echo "FAIL failed: copied a dead job's file"; fail=1; }
mkdir -p "$T/twin"; ( exec 9> "$T/twin/.wait.lock"; flock 9; go twin "running rc=0" 1 "another waiter" 0 "$(R twin)"; exit $fail ) || fail=1
exit $fail
