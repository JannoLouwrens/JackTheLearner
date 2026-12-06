#!/bin/bash
# lib_procwatch.sh — did this iteration leave compute running on a shared box?
#
# THE SCAR, 2026-08-30 (52nd audit, FOR THE BUILDER B2). PID 3749514 —
# `python -c "x=0 / while 1: x+=1"`, a verification aid for the `_cpu_fraction`
# fix in `1296ca3` — was orphaned to `ppid 1` with `cwd=/home/opc/jackthelearner`
# and burned **1.26 core-hours** of a 4-core box shared with paying tenants
# before an auditor found it by hand. `SYSTEM.md` says "leave no process
# running" and "stay under ~1.5 GB RAM"; until this file, that rule was enforced
# by NOTHING. `tmp_reaper.sh` reaps scratch *directories* and explicitly avoids
# processes; `ladder_loop.sh` had no process check on any exit path.
#
# WHY PROSE COULD NEVER BE THE GUARD. Most iteration reports carry a sentence
# like *"no leftover compute — the only `pgrep` match is the grep's own shell"*.
# It is voluntary, and both iterations straddling the scar simply omitted it.
# Worse, the 00:07 iteration printed a **full `ps` dump** to prove its own
# detached run was alive and did not notice a second project python at 99.7% CPU
# in the same output: **a liveness check that scans for one known pid cannot see
# an unknown one.** It looks for presence; this file looks for EXCESS. That is
# the generalisation, and it is the same shape as the review-liveness scar one
# level up — the organ that would notice is not the organ that failed.
#
# THE DETECTOR MUST BOUND ITSELF TO ITS OWN KIND, or it becomes the bug it
# reports. `pgrep -u opc -f '/data/venvs/jackthelearner'` — the auditor's own
# instrument — matches the **builder's `claude` process**, because the venv path
# is written in `ladder_prompt.md` and the whole prompt sits in that process's
# argv. That is `lib_credits.sh`'s `tail -5` lesson in a third costume: a
# substring detector over a shared surface. So the predicate here is
# START-ANCHORED on argv[0] (a path *quoted inside* a command line can never
# trip it), with one deliberate second arm for a python whose argv[0] is bare
# (`python3 -c ...`) but whose cwd is the repo — which is exactly the scar.
#
# WHAT IT DELIBERATELY DOES NOT DO:
#   - it never kills. A detached registered run is legitimate and must survive
#     the iteration that launched it (that is the whole point of dispatch.sh).
#     An unattributable pid is NAMED, with its cpu time and command line, and
#     the next reader decides. The audit asked for exactly this.
#   - it only sees python-shaped compute. A stray `ffmpeg` is out of scope;
#     every leak this project has actually had was a project python.
#   - it cannot tell the owner's interactive session from a leak, when that
#     session runs python from the repo. It says so in the line it prints.
#
# ATTRIBUTION, and why a bare pid is not enough. `launch_detached.sh` and
# `dispatch.sh` legitimately leave a process running, so they DECLARE it here.
# A declaration is `pid:starttime`, never a bare pid: pids are recycled, and a
# stale declaration that silently adopts an unrelated process would turn this
# guard into a laundering service. Children of a declared pid are attributed
# through the ppid chain, because `run.py` forks the actual work.
#
# Run:  bash scripts/test_lib_procwatch.sh     (exit 0 = all green)

JACK_REPO="${JACK_REPO:-/home/opc/jackthelearner}"
JACK_VENV="${JACK_VENV:-/data/venvs/jackthelearner/}"
JACK_PROC_DECL="${JACK_PROC_DECL:-/data/jack-logs/declared_pids}"
JACK_AWAITING="${JACK_AWAITING:-/data/jack-logs/awaiting}"
# Peak-RSS receipts, self-reported by run_spec at exit (142nd audit FTB 3).
# Format (tab-separated): pid:starttime, ISO timestamp, peak MB, spec label.
# The WRITER records the fact; the ceiling policy lives only in the reader.
JACK_MEM_RECEIPTS="${JACK_MEM_RECEIPTS:-/data/jack-logs/mem_receipts}"
# SYSTEM.md's "~1.5 GB RAM" ceiling, as a number a predicate can read. Do NOT
# raise it to match observed behaviour — T2.00 peaked at 7.57 GB and T0.07
# records 6.99 GB on a green row, and whether that means the specs are in
# breach or the ceiling is stale is an OWNER question (63rd audit, FOR THE
# OWNER §1), not a default's. Until it is answered this file measures and
# names; it does not gate and it does not relax.
JACK_MEM_CEILING_MB="${JACK_MEM_CEILING_MB:-1536}"

# ------------------------------------------------------------------ /proc ---
# Field 22 of /proc/PID/stat is start time in clock ticks since boot: unique
# per pid *incarnation*, which is what makes a declaration forgery-proof under
# pid reuse. Everything before ") " is skipped because field 2 (comm) may
# contain spaces and parens; after the split, ppid is field 2 and starttime 20.
_proc_stat_field() {
  local pid="$1" n="$2" s rest
  s=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1
  rest=${s##*") "}
  [ "$rest" = "$s" ] && return 1
  # shellcheck disable=SC2086
  set -- $rest
  [ $# -ge "$n" ] || return 1
  eval "printf '%s' \"\${$n}\""
}

proc_starttime() { _proc_stat_field "$1" 20; }
_proc_ppid()     { _proc_stat_field "$1" 2; }

# CPU seconds actually consumed (utime+stime, fields 14+15 -> 12+13 here).
proc_cpu_seconds() {
  local pid="$1" u s hz
  u=$(_proc_stat_field "$pid" 12) || return 1
  s=$(_proc_stat_field "$pid" 13) || return 1
  hz=$(getconf CLK_TCK 2>/dev/null || echo 100)
  echo $(( (u + s) / hz ))
}

# proc_key PID -> "pid:starttime", empty when the pid is gone.
proc_key() {
  local st
  st=$(proc_starttime "$1") || return 1
  [ -n "$st" ] || return 1
  printf '%s:%s' "$1" "$st"
}

proc_cmdline() {
  tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | cut -c1-160
}

# Peak RSS in MB — VmHWM (the high-water mark), never VmRSS: a watcher that
# samples CURRENT usage misses any spike that rose and fell between samples,
# which is exactly how a 7.57 GB peak coexisted with every report reading
# healthy (63rd audit B2). Empty or unreadable -> rc 1, never 0 MB.
proc_peak_rss_mb() {
  local kb
  kb=$(awk '/^VmHWM:/{print $2; exit}' "/proc/$1/status" 2>/dev/null)
  [ -n "$kb" ] || return 1
  echo $(( kb / 1024 ))
}

# ------------------------------------------------------------- predicate ---
# Is this process THIS PROJECT'S compute? Start-anchored, never a substring of
# a whole command line — see the header.
_proc_is_ours() {
  local pid="$1" argv0 exe cwd
  [ -O "/proc/$pid" ] || return 1
  argv0=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | head -1)
  [ -n "$argv0" ] || return 1          # kernel thread: no argv at all
  case "$argv0" in "$JACK_VENV"*) return 0 ;; esac
  # Second arm: the scar itself. A bare `python -c ...` started from the repo
  # resolves its exe to the system python (the venv's bin/python is a symlink
  # to it, so exe alone can never tell the two apart) — the repo cwd is what
  # marks it as this project's.
  exe=$(readlink "/proc/$pid/exe" 2>/dev/null)
  case "$exe" in *python*) ;; *) return 1 ;; esac
  cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null)
  case "$cwd" in "$JACK_REPO"|"$JACK_REPO"/*) return 0 ;; esac
  return 1
}

# ------------------------------------------------------------- awaiting ----
# proc_await SPEC_ID PID [LABEL] — record that a REGISTERED RUN was launched
# detached and its result is OWED: an `AWAITING` row that outlives the
# iteration which wrote it.
#
# THE SCAR, 2026-09-03 (67th audit B2, LESSONS "a handoff that promises a
# mechanism is making a capability claim"). The 18:07 iteration launched
# LF.01 detached, declared the pid correctly, wrote "the background waiter
# will wake me when the row lands" in its report, and exited 61 seconds
# later. There was no waiter — a process that ends cannot wait. The row (the
# longest life this project has ever run) landed at 18:32 with NOTHING
# scheduled to read it, and every instrument read green, because nothing in
# this repo watched for the ABSENCE of a harvest. `proc_declare` attributes
# the process; this row attributes the RESULT. They answer different
# questions — "is this pid legitimate?" vs "did anyone read what it wrote?"
#
# Format (tab-separated, one row per launch, beside declared_pids):
#   <spec_id> \t <since ISO-8601> \t <pid:starttime> \t <label>
# The consumer is `run next` (experiments/run.py:_awaiting_unresolved): a row
# whose spec has a ledger entry with ran_at >= since is RESOLVED and pruned;
# a row whose pid is still alive is PENDING (informational); a row with no
# ledger entry and no live pid REFUSES unit selection until a human or an
# iteration harvests the log or records the loss. Refusing `next` — not
# killing, not auto-harvesting — is the correct failure direction: the next
# reader decides, but it cannot NOT decide.
proc_await() {
  local spec="$1" pid="$2" label="${3:-launch_detached}" key
  key=$(proc_key "$pid") || { echo "proc_await: pid $pid is already gone" >&2; return 1; }
  mkdir -p "$(dirname "$JACK_AWAITING")" 2>/dev/null
  printf '%s\t%s\t%s\t%s\n' "$spec" "$(date -u +%FT%T)" "$key" "$label" \
    >> "$JACK_AWAITING"
}

# ----------------------------------------------------------- declaration ---
# proc_declare PID [LABEL] — record a process this system MEANT to leave running.
proc_declare() {
  local pid="$1" label="${2:-undeclared-purpose}" key
  key=$(proc_key "$pid") || { echo "proc_declare: pid $pid is already gone" >&2; return 1; }
  mkdir -p "$(dirname "$JACK_PROC_DECL")" 2>/dev/null
  printf '%s\t%s\t%s\n' "$key" "$(date -Iseconds)" "$label" >> "$JACK_PROC_DECL"
}

_proc_declared() {
  local key="$1"
  [ -f "$JACK_PROC_DECL" ] || return 1
  cut -f1 "$JACK_PROC_DECL" 2>/dev/null | grep -qxF "$key"
}

# A child of a declared process is declared: `run.py` forks the real work, and
# `dispatch.sh` declares the watcher it can see. Bounded walk — /proc can lie
# about ancestry mid-teardown and this must never spin.
_proc_attributed() {
  local pid="$1" hops=0 key
  while [ "$hops" -lt 24 ] && [ "$pid" -gt 1 ] 2>/dev/null; do
    key=$(proc_key "$pid") || return 1
    _proc_declared "$key" && return 0
    pid=$(_proc_ppid "$pid") || return 1
    hops=$((hops + 1))
  done
  return 1
}

# Stamp-then-drop declarations whose process is gone, so the file cannot grow
# without bound and cannot accumulate keys that a recycled pid might one day
# match. (It cannot — the starttime differs — but a file nobody prunes is a
# file nobody reads.)
#
# TWO STEPS, NOT ONE (99th audit B3, third asking). A dead row is first
# STAMPED `EXITED <ts>` and only dropped on the NEXT prune. The one-step
# delete left a window in which a reader could not tell a live detached run
# from a stale row — `run_spec T0.21` exited at 12:18 and was still declared
# bare at 12:37 — and it erased the very fact a paced-out slot would need to
# notice a finished dispatch (a run that ENDED is information, not garbage).
# The prune now also runs on the iteration's exit paths, so the stamp appears
# within the slot that saw the death, not an hour later.
proc_prune_declarations() {
  local tmp now
  [ -f "$JACK_PROC_DECL" ] || return 0
  tmp=$(mktemp) || return 0
  now=$(date -Iseconds)
  while IFS=$'\t' read -r key rest; do
    [ -n "$key" ] || continue
    if [ "$(proc_key "${key%%:*}" 2>/dev/null)" = "$key" ]; then
      printf '%s\t%s\n' "$key" "$rest"                       # alive: keep
    else
      case "$rest" in
        *"	EXITED "*) ;;                                     # dead+stamped: drop
        *) printf '%s\t%s\tEXITED %s\n' "$key" "$rest" "$now" ;;  # dead: stamp
      esac
    fi
  done < "$JACK_PROC_DECL" > "$tmp"
  mv "$tmp" "$JACK_PROC_DECL" 2>/dev/null || rm -f "$tmp"
}

# ---------------------------------------------------------------- notice ---
# notice_exited_dispatches [LANE] — the READ side of the EXITED-stamp
# lifecycle (99th audit B6; moved here from ladder_loop.sh 2026-09-19).
# HARVEST_PATHS are four in-repo files, but detached runs write their
# artifacts to /data — a finished dispatch is invisible to the harvest, so
# every EXITED-stamped dispatch/run_spec/detached row is said loudly.
# NOTICING ONLY — committing the interpretation belongs to an unpaced
# iteration, and the add -A ban stands.
#
# THE ORDERING CONTRACT, and it is the reason this function lives beside
# proc_prune_declarations: THE NOTICE MUST RUN BEFORE THE PRUNE AT EVERY
# CALL SITE. The prune's second pass DROPS dead+stamped rows, and the
# slot-END prune has already stamped anything that died with the previous
# session — so a notice called after a prune reads a swept file and is
# structurally blind to every prior-slot death, the exact class it exists
# to announce. Measured, not argued (2026-09-19): the 09:5x and 10:1x
# PS.06 losses, both declared and both stamped at their slots' exits,
# produced no notice at the 10:07 or 11:07 starts because the live path
# called prune first. test_lib_procwatch.sh pins the sequence both ways.
notice_exited_dispatches() {
  # $1 names the lane so the log line is honest about who is speaking:
  # PACE-SKIP (the original wiring) or LIVE (102nd audit RANK 2 / Review
  # 1^9 item 2 — a slot that RUNS never called this, so the 06:09 LT.01
  # death produced no notice anywhere and was found by a human reading ps).
  local lane="${1:-PACE-SKIP}"
  local decl="${JACK_PROC_DECL:-/data/jack-logs/declared_pids}"
  [ -r "$decl" ] || return 0
  while IFS="$(printf '\t')" read -r key ts desc exited; do
    case "$exited" in EXITED*) ;; *) continue ;; esac
    case "$desc" in *dispatch*|*run_spec*|*detached*) ;; *) continue ;; esac
    say "${lane} NOTICE: declared dispatch '${desc}' (${key}) is ${exited} — a finished detached run may hold artifacts outside the harvest paths (/data); the next unskipped iteration should read them"
  done < "$decl"
}

# ------------------------------------------------------------- snapshot ----
# proc_snapshot -> one "pid:starttime" per line, sorted.
proc_snapshot() {
  local d pid key
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    _proc_is_ours "$pid" || continue
    key=$(proc_key "$pid") || continue
    printf '%s\n' "$key"
  done | sort
}

# proc_leaks BEFORE_SNAPSHOT [sayfn]
#
# Names every project process that (a) was not running before, and (b) nobody
# declared. Sets PROC_LEAK_N. Returns 0 when the box is clean, 1 when it is not,
# so a caller can refuse to write a silent `rc=0`.
PROC_LEAK_N=0
proc_leaks() {
  local before="$1" sayfn="${2:-:}" d pid key n=0
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    _proc_is_ours "$pid" || continue
    key=$(proc_key "$pid") || continue
    case "
$before" in *"
$key"*) continue ;; esac
    _proc_attributed "$pid" && continue
    n=$((n + 1))
    "$sayfn" "LEFTOVER PROCESS $key — $(proc_cpu_seconds "$pid")s CPU, cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null), cmd: $(proc_cmdline "$pid")"
  done
  PROC_LEAK_N=$n
  if [ "$n" -gt 0 ]; then
    "$sayfn" "LEFTOVER: ${n} project process(es) started during this iteration and still running, declared by nobody. NOT killed — a declared detached run is legitimate and an undeclared one may be the owner's session. Attribute it or kill it: SYSTEM.md forbids leaving compute on a box with paying tenants (52nd audit B2; the scar cost 1.26 core-hours)."
    return 1
  fi
  return 0
}

# mem_receipts_mark -> byte offset of the receipt file now (0 if absent).
# Taken at slot START so the harvest below reads only THIS slot's receipts: a
# breach belongs to the slot whose work produced it, and re-reporting last
# week's lines every hour would bury the one that matters.
mem_receipts_mark() { stat -c %s "$JACK_MEM_RECEIPTS" 2>/dev/null || echo 0; }

# mem_receipts_trim — bound the receipt log. Call ONLY at slot start, BEFORE
# mem_receipts_mark: a trim moves byte offsets, so trimming after a mark is
# taken would make the harvest read garbage. ~100 B/receipt; 4000 lines is
# weeks of full regate sweeps.
mem_receipts_trim() {
  local tmp
  [ -f "$JACK_MEM_RECEIPTS" ] || return 0
  [ "$(wc -l < "$JACK_MEM_RECEIPTS" 2>/dev/null || echo 0)" -gt 4000 ] || return 0
  tmp=$(mktemp) || return 0
  tail -n 2000 "$JACK_MEM_RECEIPTS" > "$tmp" &&
    mv "$tmp" "$JACK_MEM_RECEIPTS" 2>/dev/null || rm -f "$tmp"
}

# proc_memory_report [sayfn] [receipts_mark]
#
# The OTHER half of the rule this file's header cites. SYSTEM.md says "leave
# no process running" AND "stay under ~1.5 GB RAM"; until 2026-09-03 only the
# first half had a line of code reading a quantity, and the header claimed
# both — a guard's comment is a capability claim and law 1 binds it (63rd
# audit B2; the miss was found with T2.00 at 7.57 GB, 5x the ceiling, live).
#
# TWO ARMS, and the claim is exactly their union (142nd audit FTB 3 — the
# first arm alone claimed "a memory breach is defined by what it did" while
# only seeing what is still alive: T6.01's child peaked at 2129 MB inside the
# 00:07 slot, exited with it, and no MEMORY line exists for that slot):
#   1. LIVE SCAN — every current project python whose peak rss (VmHWM)
#      exceeds the ceiling. Deliberately ALL of them, not just this
#      iteration's: a leak is defined by when a process started; a memory
#      breach by what it did, and a pre-existing or DECLARED process over the
#      ceiling is exactly the case that went unseen (a declaration attributes
#      a pid, it does not waive the RAM constraint).
#   2. RECEIPT HARVEST — when $2 (a mem_receipts_mark taken at slot start) is
#      given, receipts appended since it are read and any EXITED process-tree
#      whose self-reported peak (run_spec's getrusage ru_maxrss, written at
#      recording time) exceeds the ceiling is named too. A key still alive is
#      skipped — arm 1 already names it from the kernel's own counter.
#
# STILL BLIND, said rather than implied: a child killed before run_spec's
# receipt line (OOM kill, SIGKILL mid-run) reports nothing, and an ad-hoc
# python that never calls run_spec and exits before slot end was never in
# either population. Same discipline as proc_leaks: NAME, NEVER KILL.
# Sets PROC_MEM_N. Returns 0 when nothing is over, 1 otherwise.
PROC_MEM_N=0
proc_memory_report() {
  local sayfn="${1:-:}" mark="${2:-}" d pid mb key label n=0
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    _proc_is_ours "$pid" || continue
    mb=$(proc_peak_rss_mb "$pid") || continue
    [ "$mb" -gt "$JACK_MEM_CEILING_MB" ] || continue
    key=$(proc_key "$pid") || continue
    n=$((n + 1))
    "$sayfn" "MEMORY $key — peak rss ${mb} MB (VmHWM) over the ${JACK_MEM_CEILING_MB} MB ceiling, $(proc_cpu_seconds "$pid")s CPU, cmd: $(proc_cmdline "$pid")"
  done
  if [ -n "$mark" ] && [ -r "$JACK_MEM_RECEIPTS" ]; then
    # Max per pid:starttime — a --gate sweep writes one receipt per spec from
    # one process, and the kernel's high-water mark is monotone, so the max is
    # the process's true peak and the label is its LAST spec, an attribution
    # bound (peak_rss_inherited's caveat), not a culprit.
    while IFS=$'\t' read -r key mb label; do
      [ -n "$key" ] || continue
      [ "$(proc_key "${key%%:*}" 2>/dev/null)" = "$key" ] && continue  # alive: arm 1's
      n=$((n + 1))
      "$sayfn" "MEMORY $key (EXITED) — peak rss ${mb} MB (ru_maxrss, self-reported by run_spec at recording time) over the ${JACK_MEM_CEILING_MB} MB ceiling, last receipt: run_spec ${label}"
    done < <(tail -c "+$((mark + 1))" "$JACK_MEM_RECEIPTS" 2>/dev/null |
      awk -F'\t' -v OFS='\t' -v ceil="$JACK_MEM_CEILING_MB" '
        NF >= 4 && $3 + 0 > mx[$1] { mx[$1] = $3 + 0; lab[$1] = $4 }
        END { for (k in mx) if (mx[k] > ceil) print k, mx[k], lab[k] }')
  fi
  PROC_MEM_N=$n
  if [ "$n" -gt 0 ]; then
    "$sayfn" "MEMORY: ${n} project process(es) whose peak rss exceeds the ${JACK_MEM_CEILING_MB} MB ceiling (SYSTEM.md ~1.5 GB, on a box with paying tenants). NOT killed, and a declaration is not a waiver — named so the excess is a number instead of an anecdote; whether the ceiling itself is right is on the owner's desk (63rd audit B2)."
    return 1
  fi
  return 0
}

# waiter_seat NAME LOGDIR [ARGS...] — the waiters' shared seat (S31 (2), ruling
# 190). Calls the caller's `kcall ARGS` until it is home or lost; returns 0 done,
# 1 pushed-then-failed (never re-bought), 9 non-capacity refusal, 2 past
# $WAITER_STOP (epoch). Only `successfully pushed` seats a try: 12-06 v3's
# `push .*rc=0` matched a REFUSED push's line and wrote a twin off unrun.
# Retries only on a capacity refusal, every $WAITER_NAP s (default 300).
waiter_seat() {
    _wn=$1 _wd=$2; shift 2; _wt=0
    while :; do
        [ -n "${WAITER_STOP:-}" ] && [ "$(date +%s)" -gt "$WAITER_STOP" ] \
            && { echo "$(date -u +%FT%TZ) $_wn past stop — unlaunched"; return 2; }
        _wt=$((_wt + 1)); echo "$(date -u +%FT%TZ) $_wn try $_wt"
        kcall "$@" > "$_wd/$_wn.try.log" 2>&1; _wr=$?
        cat "$_wd/$_wn.try.log" >> "$_wd/$_wn.log"
        [ $_wr -eq 0 ] && { echo "$(date -u +%FT%TZ) $_wn DONE rc=0"; return 0; }
        grep -q "successfully pushed" "$_wd/$_wn.try.log" \
            && { echo "$(date -u +%FT%TZ) $_wn pushed but failed rc=$_wr (not re-bought)"; return 1; }
        grep -q "session count\|session busy" "$_wd/$_wn.try.log" \
            || { echo "$(date -u +%FT%TZ) $_wn non-capacity refusal rc=$_wr — lane stops"; return 9; }
        sleep "${WAITER_NAP:-300}"
    done
}
