# The owner's usage stop: 80 % since 2026-12-22 (owner: "just make Jack stop when usage is at
# 80% ... we want to give Trade Lab a lot"). Was 95 % from 2026-11-11, 90 % from 2026-08-09.
# Read live from the CLI before every session, so an owner's reset is seen at the next slot.
# Rules, each paid for once — the history is in git log of this file and in
# docs/DECISIONS_RESOLVED.md:
#  - UNKNOWN IS NOT ZERO: an unreadable meter aborts, override or not.
#  - An owner resume (.usage-resumed: ceiling + expiry) is the only thing that
#    lifts a KNOWN ceiling, and it expires at the weekly reset.
#  - One retry separates a blink from an outage (2 failures in ~500 reads, Aug).
#  - A read at or past the stop is confirmed by a second read; a disagreeing confirm
#    is a blink, acted on fresh and witnessed by a "blink" ledger row (154th B3).
#    This does NOT fix a persistent false reading (10-19/20) — that is
#    usage_attribution.py's METER-NON-MONOTONE to report.
_usage_pct() {
  local organ="${1:-unknown}" p p2
  p=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --pct 2>/dev/null)
  case "$p" in ''|*[!0-9]*)
    sleep "${JACK_USAGE_RETRY_SLEEP:-5}"
    p=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --pct 2>/dev/null);;
  esac
  case "$p" in ''|*[!0-9]*) :;; *)
    if [ "$p" -ge "${USAGE_STOP:-80}" ]; then
      sleep "${JACK_USAGE_RETRY_SLEEP:-5}"
      p2=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --pct 2>/dev/null)
      case "$p2" in ''|*[!0-9]*) :;; *)
        [ "$p2" -lt "${USAGE_STOP:-80}" ] && usage_ledger "$organ" blink
        p="$p2";;
      esac
    fi;;
  esac
  printf '%s' "$p"
}

# PACING — a line from PACE_FLOOR at the reset to the stop at week's end; ahead
# of it the slot is skipped (added 2026-08-24: W32/W33 went dark from Friday and
# 30.9 free GPU-h expired unspent). OFF by default since 2026-11-11, owner:
# "go to claude 95% then stop only then" — JACK_PACE=on restores it. It never
# lifts the stop, fails OPEN on an unreadable week position, and an owner
# resume suspends it.
USAGE_STOP=${JACK_USAGE_STOP:-80}
PACE_FLOOR=${JACK_PACE_FLOOR:-25}
PACE_CAP=$USAGE_STOP

# pace_gate <log-fn> [organ]  -> 0 = proceed, 1 = skip this iteration (not a stop)
pace_gate() {
  local say_fn="${1:-say}" organ="${2:-unknown}" pct elapsed allow
  [ "${JACK_PACE:-off}" = "on" ] || return 0     # owner 2026-11-11: "stop only then"
  [ -n "${JACK_NO_PACE:-}" ] && return 0
  [ -f "$REPO/.usage-resumed" ] && return 0
  elapsed=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --week-elapsed 2>/dev/null)
  case "$elapsed" in ''|*[!0-9]*) return 0;; esac          # unknown -> fail open
  pct=$(_usage_pct "$organ")
  case "$pct" in ''|*[!0-9]*) return 0;; esac              # usage_gate already ruled
  # Round the line UP: truncating divides the last point away, so the line
  # would top out at 89 and the final point of an untouched 90% ceiling would
  # be unreachable — a pace line must converge ON the limit, not beside it.
  allow=$(( PACE_FLOOR + ((PACE_CAP - PACE_FLOOR) * elapsed + 99) / 100 ))
  if [ "$pct" -ge "$allow" ]; then
    # Both meters, and the gate named (27th audit, B3): the old line printed one
    # bare percent and read as "the loop is ${pct}% spent" when the builder's own
    # model meter can sit 20+ points hotter, ungated. The extra CLI read costs a
    # few seconds and only on the skip path — the path where no iteration runs.
    local mdl mpct extra attrib
    mdl="$(_meter_family "${JACK_LOOP_MODEL:-opus}")"; mdl="${mdl^}"
    mpct=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --model "$mdl" --pct 2>/dev/null)
    case "$mpct" in ''|*[!0-9]*) extra="week:${mdl} unreadable";; *) extra="week:${mdl} ${mpct}% (not the gate)";; esac
    # D26's armed default (iv) MEASURE ONLY: the line carries this project's own
    # share of the shared meter and the dark-slot streak; nothing is gated on it.
    attrib=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/usage_attribution.py" --line 2>/dev/null) || attrib=""
    [ -n "$attrib" ] || attrib="attribution unreadable (this project's own share unknown, NOT zero)"
    # 89th B2: `allow` converges on PACE_CAP = the hard stop; printed so it is seen.
    usage_ledger "$organ" skipped none     # 154th B1: pct + resets as a pair, never blocks
    "$say_fn" "PACING: acting on 'week:all models' ${pct}% at ${elapsed}% of the week (line ${allow}%, rising to ${PACE_CAP}% at week's end = the hard stop, so the line always converges); ${extra}; ${attrib} — skipping, budget held for later in the week$(_meter_said)"
    return 1
  fi
  return 0
}

# usage_gate <log-fn> [organ]  -> 0 = proceed, 1 = stop
#
# 154th audit B1: every refusal path now appends a usage_ledger row
# ("phase":"refused"). A gate-refused slot used to write NOTHING to the
# attribution ledger, so when a false meter reading refused 18 organ slots in
# fifteen hours (2026-10-19/20: 95% held across 15 reads inside a window that
# later read 0%), the 18 readings the gate acted on existed only as English in
# four different logs. The row is its own fresh CLI read so pct and `resets`
# land as a pair from one invocation — which is what the METER-NON-MONOTONE
# invariant needs — while the pct the gate ACTED on stays in the say-line.
# Never blocks: usage_ledger swallows every failure. [organ] defaults to
# "unknown" so an un-migrated caller still records the event.
usage_gate() {
  local say_fn="${1:-say}" organ="${2:-unknown}"
  local pct override_ceiling override_until now
  pct=$(_usage_pct "$organ")
  case "$pct" in ''|*[!0-9]*)
    usage_ledger "$organ" refused none
    "$say_fn" "ABORT: usage unreadable — refusing to run$(_meter_said)"
    return 1;; esac
  if [ "$pct" -lt "${USAGE_STOP:-80}" ]; then return 0; fi

  local f="$REPO/.usage-resumed"
  if [ -f "$f" ]; then
    override_ceiling=$(awk -F= '/^ceiling=/{print $2}' "$f" | tr -dc '0-9')
    override_until=$(awk -F= '/^until=/{print $2}' "$f" | tr -dc '0-9')
    now=$(date +%s)
    if [ -n "$override_until" ] && [ "$now" -ge "$override_until" ]; then
      usage_ledger "$organ" refused none
      "$say_fn" "owner resume EXPIRED at $(date -d @"$override_until" -Iseconds) — back to the ${USAGE_STOP:-80}% stop at ${pct}%$(_meter_said)"
      rm -f "$f"
      return 1
    fi
    if [ -n "$override_ceiling" ] && [ "$pct" -lt "$override_ceiling" ]; then
      "$say_fn" "RESUMED BY OWNER — ${pct}% weekly (ceiling ${override_ceiling}%, expires $(date -d @"$override_until" -Iseconds))"
      return 0
    fi
    usage_ledger "$organ" refused none
    "$say_fn" "STOPPED at ${pct}% — past the owner's resume ceiling of ${override_ceiling}%$(_meter_said)"
    return 1
  fi
  usage_ledger "$organ" refused none
  "$say_fn" "STOPPED at ${pct}% weekly usage — all agents paused until the owner resumes$(_meter_said)"
  return 1
}

# THE MODEL FLOOR — D14 option (b), effective reading (fired 2026-08-30): a model
# whose own weekly line is at/over MODEL_FLOOR is not attempted; the slot is
# refused only when EVERY model in the chain is capped (the literal reading —
# refuse whenever the primary is capped — cost 19 aborts and 4 verdicts on
# 08-30 and is kept selectable in chain_reading). Only Fable has its own line;
# Opus/Sonnet exit 2 and FAIL OPEN here on purpose — their spend is inside the
# all-models pool usage_gate already refuses on. Lowering the floor only
# refuses more.
MODEL_FLOOR=${JACK_MODEL_FLOOR:-95}

# _meter_family <model> -> the word the weekly meter uses for it. The meter prints
# "week:Opus", never a full id, so a pinned id (claude-opus-5-6) must be mapped back
# or its own weekly line is never matched and the gate silently fails open.
_meter_family() {
  case "$1" in *opus*) echo opus;; *fable*) echo fable;; *sonnet*) echo sonnet;; *haiku*) echo haiku;; *) echo "$1";; esac
}

# model_gate <model> [say-fn]  -> 0 = this model may be attempted, 1 = refuse it
model_gate() {
  local mdl="$1" say_fn="${2:-say}" cap mpct
  cap="$(_meter_family "$mdl")"; cap="${cap^}"   # claude_usage.py labels are capitalised
  mpct=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" \
           --model "$cap" --pct 2>/dev/null)
  case "$mpct" in ''|*[!0-9]*) return 0;; esac   # no separate line -> fail open
  [ "$mpct" -lt "$MODEL_FLOOR" ] && return 0
  "$say_fn" "REFUSING ${mdl} — week:${cap} ${mpct}% is at or past the ${MODEL_FLOOR}% model floor (D14 option (b), effective reading); not attempting it"
  return 1
}

# model_chain <say-fn> <primary> [fallback...]
#   -> prints, one per line, the models that may be attempted, in order.
#      EMPTY OUTPUT means every model in the chain is weekly-exhausted and the
#      slot must be refused without consuming it.
# Deduplicates, because FALLBACK_MODELS may name the primary (the old inline
# walk skipped it with `[ "$FB" = "$MODEL" ] && continue`).
model_chain() {
  local say_fn="$1" m seen=""; shift
  for m in "$@"; do
    case " $seen " in *" $m "*) continue;; esac
    seen="$seen $m"
    model_gate "$m" "$say_fn" && printf '%s\n' "$m"
  done
  return 0
}

# chain_reading <reading> <primary> <chain>  -> the chain that reading permits.
#
# D14's LITERAL reading kept live and switchable, because the entry promises
# "if the owner prefers the other reading, one line settles it" and the builder
# took the other reading a day before the default fired. That promise is only
# true if the alternative is a crontab variable rather than a rewrite:
#   JACK_MODEL_READING=literal  -> refuse the SLOT whenever the primary is
#                                  capped, never walk to a fallback.
# Measured cost of `literal` on 2026-08-30 (51st audit): 19 aborts, 4 lost
# verdicts, the ladder's 84 -> 91 movement. It is not the default and it is not
# deleted; a reading nobody can select is a reading the owner cannot choose.
chain_reading() {
  local reading="$1" primary="$2" chain="$3"
  [ -z "$chain" ] && return 0
  case "$reading" in
    literal) [ "${chain%%
*}" = "$primary" ] || return 0;;
  esac
  printf '%s\n' "$chain"
}

# usage_ledger <organ> <phase> [model] — D15 (d): every organ appends
#   {"organ","ts","model","pct","model_pct","resets","phase"[,"raw"]}
# to /data/jack-logs/usage_ledger.jsonl, one CLI read per row, so attribution is
# read, not inferred. The model is the one that RAN (a parameter, 76th B1);
# models with no own line record model_pct null. `resets` comes off the same
# line as pct, so a pct falling inside one window is provable (154th B1/B2).
# An unreadable read records the CLI's first line as "raw" (S41). Never blocks.
# Refusal/skip lines end with the meter line read (S14): call after usage_ledger.
_meter_said() { printf " — meter read: '%s'" "${USAGE_LAST_METER:-unreadable}"; }

usage_ledger() {
  local organ="$1" phase="$2" mdl="${3:-${JACK_LOOP_MODEL:-opus}}" out wk pct mpct resets raw
  out=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" 2>/dev/null)
  wk=$(printf '%s\n' "$out" | grep -im1 'week:all models')
  pct=$(printf '%s\n' "$wk" | grep -oE '[0-9]+%' | head -1 | tr -d '%')
  mpct=$(printf '%s\n' "$out" | grep -im1 "week:$(_meter_family "$mdl")" | grep -oE '[0-9]+%' | head -1 | tr -d '%')
  resets=$(printf '%s\n' "$wk" | sed -n 's/.*resets //p' | tr -d '"\\')
  USAGE_LAST_METER="$wk"                  # S14: the refusal line quotes this read
  raw=""                                  # S41: an unreadable read keeps what the CLI said
  case "$pct" in ''|*[!0-9]*) pct=null
    raw=$(printf '%s\n' "$out" | head -1 | cut -c1-200 | tr -d '"\\'); USAGE_LAST_METER="$raw";; esac
  case "$mpct" in ''|*[!0-9]*) mpct=null;; esac
  if [ -n "$resets" ]; then resets="\"$resets\""; else resets=null; fi
  # JACK_USAGE_LEDGER is for tests: fixture refusals must not reach production.
  printf '{"organ":"%s","ts":"%s","model":"%s","pct":%s,"model_pct":%s,"resets":%s,"phase":"%s"%s}\n' \
    "$organ" "$(date -u -Iseconds)" "$mdl" "$pct" "$mpct" "$resets" "$phase" "${raw:+,\"raw\":\"$raw\"}" \
    >> "${JACK_USAGE_LEDGER:-/data/jack-logs/usage_ledger.jsonl}" 2>/dev/null || true
}

# dark_banner — S41 (c). The meter read "unreadable" 12-19 07:22 → 12-21 06:37
# and the only trace was 190 identical refusals in logs nobody reads. When the
# ledger's unreadable streak passes 6 h, put ONE dated line at the top of
# docs/PROGRESS.md (the owner's page) and commit it by name, once per UTC day.
# Gates nothing: the slot still refuses; this only makes the silence loud.
dark_banner() {
  local say_fn="${1:-say}" hit since raw today line f="$REPO/docs/PROGRESS.md"
  hit=$(/data/venvs/jackthelearner/bin/python "$REPO/scripts/claude_usage.py" --dark-since "${JACK_DARK_HOURS:-6}" 2>/dev/null) || return 0
  since="${hit%%$'\t'*}"; raw="${hit#*$'\t'}"; today=$(date -u +%F)
  grep -q "^> MACHINE DARK .*(noted $today)" "$f" 2>/dev/null && return 0
  line="> MACHINE DARK since $since: usage meter unreadable — $raw (noted $today)"
  { printf '%s\n' "$line"; grep -v '^> MACHINE DARK ' "$f"; } > "$f.tmp" && mv "$f.tmp" "$f" || return 0
  if (cd "$REPO" && git commit -q -m "machine dark: usage meter unreadable since $since (S41 banner, ladder_loop.sh)" -- docs/PROGRESS.md); then
    "$say_fn" "DARK BANNER: PROGRESS.md stamped — unreadable since $since"
    (cd "$REPO" && git push -q 2>/dev/null) || "$say_fn" "DARK BANNER: push failed — next stamp retries"
  fi
}
