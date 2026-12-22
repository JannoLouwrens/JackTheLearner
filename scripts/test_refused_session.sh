#!/usr/bin/env bash
# S43: a session that exits rc=0 having produced nothing must not be logged as a
# finished run (12-17: a usage hook refused every organ in ~25 s; the overseer
# logged "verdict: ON TRACK"). Runs the four REAL wrappers, paths re-pointed at a
# throwaway repo, against a stub `claude` that (a) refuses, (b) does the work.
# (b) is the control: a wrapper that calls every run refused fails it.
# Mutant: SRC=<dir with the old wrappers> must be red on (a) for all four.
set -u
M=$(cd "$(dirname "$0")/.." && pwd); SRC="${SRC:-$M/scripts}"; fail=0
T=$(mktemp -d /data/tmp/refused.XXXX); trap 'rm -rf "$T"' EXIT
chk() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected [$3], got [$2]"; fail=1; fi; }

setup() {   # a fresh repo + logs; every page is a finished one from an EARLIER run
  rm -rf "$T/r" "$T/l"; mkdir -p "$T/r/scripts" "$T/r/docs" "$T/r/experiments" "$T/l" "$T/bin"
  cp "$M"/scripts/lib_{seal,credits,liveness}.sh "$T/r/scripts/"
  for w in overseer field_watch review ladder_loop; do
    sed -e "s#/home/opc/jackthelearner#$T/r#g; s#/data/jack-logs#$T/l#g; s#/tmp/jack-#$T/l/jack-#g" "$SRC/$w.sh" > "$T/r/scripts/$w.sh"
  done
  echo "MANAGER_MODEL=m MANAGER_FALLBACK=m WORKER_MODEL=m WORKER_FALLBACK=m CLAUDE_CLI=stub; PATH=$T/bin:\$PATH" > "$T/r/scripts/models.env"
  cat > "$T/r/scripts/lib_usage.sh" <<'E'
MODEL_FLOOR=95
usage_gate() { :; }; pace_gate() { :; }; model_gate() { :; }; usage_ledger() { :; }
model_chain() { echo "$2"; }; chain_reading() { echo "$3"; }
E
  echo 'pause_gate() { :; }' > "$T/r/scripts/lib_pause.sh"
  echo 'philosophy_card() { :; }; card_readable() { :; }' > "$T/r/scripts/lib_card.sh"
  echo 'proc_declare() { :; }; proc_prune_declarations() { :; }; proc_snapshot() { :; }; proc_leaks() { :; }; proc_memory_report() { :; }; mem_receipts_trim() { :; }; mem_receipts_mark() { :; }; notice_exited_dispatches() { :; }' > "$T/r/scripts/lib_procwatch.sh"
  printf '#!/bin/sh\n' | tee "$T/r/scripts/seat_queue.sh" > "$T/r/scripts/root_growth.sh"; chmod +x "$T/r/scripts/"*.sh
  # idle_skip stub: `check` runs the slot, `mark` overwrites the record
  printf 'import sys\nif sys.argv[1] == "mark": open("%s/l/idle_skip.json", "w").write(sys.argv[2])\n' "$T" > "$T/r/scripts/idle_skip.py"
  echo "LAST REAL SLOT" > "$T/l/idle_skip.json"
  for p in ladder overseer review field_watch; do echo "do $p" > "$T/r/scripts/${p}_prompt.md"; done
  echo '{"results": {}}' > "$T/r/experiments/ledger.json"
  printf '# ORDERS\nDirector sitting: 2000-01-01 00:00 UTC\n' > "$T/r/docs/ORDERS.md"
  echo "VERDICT: ON TRACK" > "$T/r/docs/OVERSIGHT.md"
  echo "NOMINATED x" | tee "$T/r/docs/FIELD_WATCH.md" > "$T/r/docs/FIELD_WATCH_LOG.md"
  echo "STRENGTHEN x" > "$T/r/docs/PROGRESS.md"; echo "| date | mode |" > "$T/r/docs/PROGRESS_LOG.md"
  git -C "$T/r" init -q; git -C "$T/r" config user.email t@t; git -C "$T/r" config user.name t
  git -C "$T/r" add -A
  local old; old="$(date -d '2 days ago' +%s) +0000"
  GIT_AUTHOR_DATE="$old" GIT_COMMITTER_DATE="$old" git -C "$T/r" commit -qm "earlier run"
}
stub() { printf '#!/bin/bash\ncat > /dev/null\ncd %s/r\n%s\necho "AUTO-STOP: all tool calls are blocked."\nexit 0\n' "$T" "$1" > "$T/bin/claude"; chmod +x "$T/bin/claude"; }
run() { ( cd "$T/r" && timeout 60 bash "scripts/$1.sh" ${2:-} ) > "$T/out" 2>&1 < /dev/null; }
end() { grep -aE ' (audit|sweep|iteration) end ' "$T/l/$1.log" 2>/dev/null | tail -1 | cut -d' ' -f2- ; }
none() { end "$1" | grep -c 'rc=75 — .*NONE (session refused or produced nothing)'; }

# (a) refused. Two clerks' commits land meanwhile: they must not vouch for the worker.
REFUSE='echo x >> experiments/cpu.txt; git add experiments/cpu.txt; git commit -qm "regate sweep: planted"; git commit -q --allow-empty -m "overseer: schedule missed — planted"'
setup; stub "$REFUSE"
run overseer;    chk "overseer refused: NONE" "$(none overseer)" 1
chk "overseer refused: no verdict borrowed from the old page" "$(end overseer | grep -c 'ON TRACK')" 0
chk "overseer refused: no-op state and pacing exemption not consumed" "$(ls "$T/l" | grep -cE 'overseer_(noop|pace)')" 0
run field_watch; chk "field_watch refused: NONE" "$(none field_watch)" 1
run review;      chk "review refused: NONE" "$(none review)" 1
chk "review refused: no 'sitting completed' row" "$(grep -c 'sitting completed' "$T/r/docs/PROGRESS_LOG.md")" 0
chk "review refused: the day's sitting is still owed" "$(ls "$T/l" | grep -E '^review-(deferred|last-sitting)$')" "review-deferred"
run ladder_loop jack; chk "ladder refused: NONE" "$(none ladder)" 1
chk "ladder refused: dead-man clock not reset" "$(grep -c 'iteration end rc=0' "$T/l/ladder.log")" 0
chk "ladder refused: counted as lost" "$(wc -l < "$T/l/lost_iterations.log" 2>/dev/null || echo 0)" 1
chk "ladder refused: idle record put back" "$(cat "$T/l/idle_skip.json")" "LAST REAL SLOT"

# (b) control: the same rc=0, with the artifact.
setup
stub 'echo "VERDICT: DRIFTING" > docs/OVERSIGHT.md; git commit -qam "audit"'
run overseer;    chk "overseer worked" "$(end overseer)" "audit end rc=0 — verdict: DRIFTING"
stub 'echo "NOMINATED y" >> docs/FIELD_WATCH.md'
run field_watch; chk "field_watch worked" "$(end field_watch)" "sweep end rc=0 — 2 nomination lines"
stub 'sed -i "s/^Director sitting:.*/Director sitting: 2000-01-02 00:00 UTC/" docs/ORDERS.md; git commit -qam "sitting"'
run review;      chk "review worked" "$(end review)" "sweep end rc=0 — 1 strengthen lines"
chk "review worked: trend row" "$(grep -c 'sitting completed' "$T/r/docs/PROGRESS_LOG.md")" 1
stub 'echo w > w; git add w; git commit -qm "J1: work"'
run ladder_loop jack; chk "ladder worked (commit)" "$(end ladder)" "iteration end rc=0 — 0 -> 0 demonstrated"
chk "ladder worked: idle record moved on" "$(cat "$T/l/idle_skip.json")" "end"
stub 'echo "state: x" >> docs/ORDERS.md'
run ladder_loop system; chk "ladder worked (state line only)" "$(end ladder)" "iteration end rc=0 — 0 -> 0 demonstrated"
[ $fail = 0 ] && echo PASS || echo FAIL; exit $fail
