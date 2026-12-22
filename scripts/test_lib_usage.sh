#!/bin/bash
# Self-test for scripts/lib_usage.sh — the gates that decide whether the builder
# runs at all.
#
# WHY THIS FILE EXISTS. Three functions decide whether any organ on this box
# executes: `usage_gate` (the owner's 90% stop), `pace_gate` (the line), and now
# `model_gate`/`model_chain` (D14's model floor). Until 2026-08-30 not one of
# them had a test, and their failures are the most expensive this project has
# had: `lib_credits.sh`'s third-wording scar cost two uncounted dead slots, and
# the 44th audit fitted a REGRESSION to `pace_gate`'s allowance line — a closed
# arithmetic form — and derived "243 hours to clear" 40 minutes before the gap
# closed to 1. An organ nobody can test is an organ everybody guesses about.
#
# The governing rule applies to conduct code too: a capability may only be
# claimed by a test that could have failed. Each case below fails if the gate
# stops doing what its comments say.
#
# Run:  bash scripts/test_lib_usage.sh     (exit 0 = all green)
set -uo pipefail

REAL_REPO=/home/opc/jackthelearner
FAIL=0
LOGLINE=""
say() { LOGLINE="$LOGLINE$*
"; }

ok()  { printf '  ok    %s\n' "$1"; }
bad() { printf '  FAIL  %s\n     %s\n' "$1" "$2"; FAIL=$((FAIL + 1)); }
chk() { [ "$2" = "$3" ] && ok "$1" || bad "$1" "expected [$3], got [$2]"; }

# ---------------------------------------------------------------- the stub ---
# lib_usage.sh shells out to "$REPO/scripts/claude_usage.py" for every reading,
# so a fake REPO is the whole seam. JACK_TEST_MAP drives it:
#   all=<pct>            -> `--pct` with no --model
#   <model>=<pct>        -> `--model <M> --pct`
#   <model>=             -> that model has NO separate weekly line (exit 2),
#                           which is the real behaviour of Opus and Sonnet
#   elapsed=<pct>        -> `--week-elapsed`
#   full=<text>          -> the NO-FLAG call (usage_ledger's full read); `|`
#                           becomes a newline so one map value can carry the
#                           real multi-line meter output. No commas in values
#                           (the map splits on them) — the fixture drops the
#                           comma the real `resets` string carries, which the
#                           sed in usage_ledger does not care about.
#   <key>=<v1>;<v2>      -> SEQUENTIAL reads: the Nth call for that key gets the
#                           Nth value (last one repeats; an empty element exits
#                           2). Added for the 154th-audit B3 two-read STOP
#                           confirmation, which a static map cannot exercise —
#                           a blink IS two calls disagreeing. State lives in a
#                           .seq_<key> counter file that run_case clears.
# A key that is absent exits 2 with no output, same as the real tool.
TMP=$(mktemp -d) || exit 1
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/scripts"
cat > "$TMP/scripts/claude_usage.py" <<'PY'
import os, sys
args = sys.argv[1:]
key = "all" if args else "full"
if "--model" in args:
    key = args[args.index("--model") + 1].lower()
if "--week-elapsed" in args:
    key = "elapsed"
table = dict(
    kv.split("=", 1) for kv in os.environ.get("JACK_TEST_MAP", "").split(",") if kv
)
val = table.get(key)
if not val:
    sys.exit(2)
if ";" in val:
    seq = val.split(";")
    cf = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".seq_" + key)
    n = int(open(cf).read()) if os.path.exists(cf) else 0
    open(cf, "w").write(str(n + 1))
    val = seq[min(n, len(seq) - 1)]
    if not val:
        sys.exit(2)
print(val.replace("|", "\n"))
PY
REPO="$TMP"
# THE GATES NOW WRITE LEDGER ROWS ON THEIR REFUSAL PATHS (154th audit B1), so
# this must be set BEFORE any gate is exercised: a self-test's fixture refusals
# must not append rows to the production attribution ledger.
JACK_USAGE_LEDGER="$TMP/usage_ledger.jsonl"; export JACK_USAGE_LEDGER
# The retry sleeps are real 5 s pauses in production; a self-test that pays
# them on every unreadable/confirm case is a self-test nobody runs.
JACK_USAGE_RETRY_SLEEP=0; export JACK_USAGE_RETRY_SLEEP
# shellcheck source=/dev/null
# The fixtures below are arithmetic at a 90% stop with the pace line ON. The
# live defaults moved on 2026-11-11 (stop 95%, pacing off — owner's ruling); the
# MECHANISM is what this file tests, so it pins the constants it was written for.
export JACK_USAGE_STOP=90 JACK_PACE=on
# ...and the model whose own meter the fixtures supply (`fable=NN`). The worker
# default became opus on 2026-11-11, which has no separate meter line.
export JACK_LOOP_MODEL=fable
. "$REAL_REPO/scripts/lib_usage.sh"

run_case() { LOGLINE=""; JACK_TEST_MAP="$1"; export JACK_TEST_MAP; : > "$JACK_USAGE_LEDGER"; rm -f "$TMP/scripts/".seq_* 2>/dev/null; }

echo "model_gate — D14's model floor"

# The case that fired on 2026-08-30: Fable pinned at 100 all day.
run_case "fable=100"
model_gate fable say; chk "a model at 100% is refused" "$?" "1"
case "$LOGLINE" in *"REFUSING fable"*"100%"*) ok "the refusal names the model and the reading";;
  *) bad "the refusal names the model and the reading" "log was [$LOGLINE]";; esac

# The boundary is INCLUSIVE. D14 says "at a 95% floor"; 95 must refuse.
run_case "fable=95"
model_gate fable say; chk "the 95% boundary refuses (>=, not >)" "$?" "1"
run_case "fable=94"
model_gate fable say; chk "94% is attempted" "$?" "0"
chk "an attempted model logs nothing" "$LOGLINE" ""

# 2026-12-22: the lanes run a PINNED id; the meter still prints the family word.
run_case "opus=100"
model_gate claude-opus-5-6 say; chk "a pinned id is refused on its family's meter" "$?" "1"
run_case "opus=94"
model_gate claude-opus-5-6 say; chk "a pinned id under the floor is attempted" "$?" "0"

# FAILING OPEN on an unreadable line is the deliberate departure from
# usage_gate's UNKNOWN-IS-NOT-ZERO rule, and it is what keeps Opus runnable.
# If this ever flips, the loop aborts every slot forever on the fallback model.
run_case "fable=100"
model_gate opus say; chk "a model with NO separate line is attempted" "$?" "0"

# A floor above 100 is the no-op escape hatch: exactly today's behaviour.
run_case "fable=100"
MODEL_FLOOR=101; model_gate fable say; chk "floor 101 disables the gate" "$?" "0"
MODEL_FLOOR=95

echo
echo "model_chain — which models the slot may attempt"

# THE MEASURED CASE OF 2026-08-30, and the whole reason for the (b-effective)
# reading: Fable exhausted, Opus with no line. The literal reading aborted the
# slot here; 19 iterations and 4 registered verdicts rode on it not doing that.
run_case "fable=100,opus=,sonnet="
chk "fable capped -> the chain is the fallbacks, NOT empty" \
    "$(model_chain say fable opus sonnet | tr '\n' ' ')" "opus sonnet "

run_case "fable=10,opus=,sonnet="
chk "nothing capped -> the primary stays first" \
    "$(model_chain say fable opus sonnet | tr '\n' ' ')" "fable opus sonnet "

# The abort branch. Unreachable with the stock chain (only Fable has a line),
# which is exactly why it needs a test rather than a run to prove it works.
run_case "fable=100,opus=99,sonnet=100"
chk "every model capped -> EMPTY chain (the slot is refused)" \
    "$(model_chain say fable opus sonnet)" ""

# FALLBACK_MODELS may name the primary; the old inline walk skipped it and the
# rewrite must not attempt it twice at ~50 minutes a go.
run_case "opus="
chk "the primary is not attempted twice" \
    "$(model_chain say opus opus sonnet | tr '\n' ' ')" "opus sonnet "

echo
echo "chain_reading — D14's two readings, and what each costs"

# THE FORK, reduced to one assertion each. Same inputs — the exact state of
# 2026-08-30, Fable at 100% with a live Opus fallback — and opposite outcomes.
run_case "fable=100,opus=,sonnet="
LIVE=$(model_chain say fable opus sonnet)
chk "effective: the primary is capped, the slot still runs on opus" \
    "$(chain_reading effective fable "$LIVE" | tr '\n' ' ')" "opus sonnet "
chk "literal: the primary is capped, so the SLOT is refused" \
    "$(chain_reading literal fable "$LIVE")" ""

run_case "fable=10,opus=,sonnet="
LIVE=$(model_chain say fable opus sonnet)
chk "literal: an uncapped primary runs normally" \
    "$(chain_reading literal fable "$LIVE" | tr '\n' ' ')" "fable opus sonnet "

chk "an already-empty chain stays empty, and prints no blank line" \
    "$(chain_reading effective fable "" | wc -c)" "0"

# An unknown value must not silently become `literal` — that would delete
# iterations on a typo.
run_case "fable=100,opus=,sonnet="
LIVE=$(model_chain say fable opus sonnet)
chk "an unrecognised reading behaves as effective, never as literal" \
    "$(chain_reading LiTeRaL-ish fable "$LIVE" | tr '\n' ' ')" "opus sonnet "

echo
echo "pace_gate — the line is arithmetic, not a race"

# The 44th audit regressed a slope out of a closed form. The line is
# PACE_FLOOR + ceil((PACE_CAP-PACE_FLOOR)*elapsed/100), and these cases pin it.
unset JACK_NO_PACE
run_case "all=85,elapsed=95,fable=100"
pace_gate say; chk "85% at 95% of the week proceeds (line 87)" "$?" "0"
run_case "all=87,elapsed=95,fable=100"
pace_gate say; chk "87% at 95% of the week SKIPS (line 87, >=)" "$?" "1"
case "$LOGLINE" in *"week:all models"*"not the gate"*)
    ok "the skip line prints both meters and names the gate";;
  *) bad "the skip line prints both meters and names the gate" "log was [$LOGLINE]";; esac
run_case "all=30,elapsed=0,fable=1"
pace_gate say; chk "the floor is 25 at the reset (30% skips)" "$?" "1"
run_case "all=89,elapsed=100,fable=1"
pace_gate say; chk "the line converges ON 90, not beside it (89 proceeds)" "$?" "0"

# FAILS OPEN on an unreadable week position — deliberate: usage_gate already
# refused on an unreadable meter one function above.
run_case "all=99"
pace_gate say; chk "unreadable week position fails open" "$?" "0"

echo
echo "usage_gate — the owner's 90% stop"

run_case "all=89"
usage_gate say; chk "89% proceeds" "$?" "0"
run_case "all=90"
usage_gate say; chk "90% stops (>=, not >)" "$?" "1"
case "$LOGLINE" in *"paused until the owner resumes"*) ok "the stop names the resume";;
  *) bad "the stop names the resume" "log was [$LOGLINE]";; esac

# UNKNOWN IS NOT ZERO. This is the one place unreadable must REFUSE, and it is
# the opposite of model_gate's rule — if these two ever converge, one of them
# has been changed by someone who did not read why.
run_case ""
usage_gate say; chk "an unreadable meter refuses to run" "$?" "1"
case "$LOGLINE" in *"ABORT: usage unreadable"*) ok "the abort says the meter was unreadable";;
  *) bad "the abort says the meter was unreadable" "log was [$LOGLINE]";; esac

# An override lifts a KNOWN ceiling, never a blind one.
printf 'ceiling=95\nuntil=%s\n' "$(( $(date +%s) + 3600 ))" > "$TMP/.usage-resumed"
run_case "all=92"
usage_gate say; chk "an owner resume lifts 92% under a 95% ceiling" "$?" "0"
run_case ""
usage_gate say; chk "an owner resume does NOT lift an unreadable meter" "$?" "1"
run_case "all=96"
usage_gate say; chk "past the resume ceiling still stops" "$?" "1"
printf 'ceiling=95\nuntil=1\n' > "$TMP/.usage-resumed"
run_case "all=92"
usage_gate say; chk "an EXPIRED resume stops" "$?" "1"
[ -f "$TMP/.usage-resumed" ] && bad "an expired resume is deleted" "the file survived" \
                             || ok "an expired resume is deleted"

echo
echo "the two-read STOP confirmation — 154th audit B3 (blink class ONLY)"

# A blink caught in the act: the first read crosses the stop, the confirm
# disagrees. Before B3 one bad read paused every agent on the box (the
# two-in-500 class documented at the top of lib_usage.sh); now the gate acts on
# the confirmed read, and the overridden one gets its witness as a "blink" row.
run_case "all=95;42,full=week:all models [#] 42% resets Oct 26 4:59am (UTC)"
usage_gate say builder; chk "a 95->42 blink PROCEEDS on the confirmed read" "$?" "0"
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"organ":"builder"'*'"phase":"blink"'*)
    ok "the overridden first read writes its blink row";;
  *) bad "the overridden first read writes its blink row" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

# Two agreeing reads stop exactly as today — this is the clause that makes B3
# a confirmation and not a loosening. The say-line carries the CONFIRMED value.
run_case "all=95;92,full=week:all models [#] 92% resets Oct 26 4:59am (UTC)"
usage_gate say builder; chk "95 then 92 — both past the stop — still STOPS" "$?" "1"
case "$LOGLINE" in *"STOPPED at 92%"*) ok "the stop acts on the confirmed read, not the blink";;
  *) bad "the stop acts on the confirmed read, not the blink" "log was [$LOGLINE]";; esac
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"phase":"refused"'*) ok "an agreeing pair writes refused, never blink";;
  *) bad "an agreeing pair writes refused, never blink" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

# An unreadable confirm keeps the first read: a readable stop never converts to
# a proceed (or an abort) on a failed second read.
run_case "all=95;,full=week:all models [#] 95% resets Oct 26 4:59am (UTC)"
usage_gate say builder; chk "95 then unreadable still STOPS on the first read" "$?" "1"
case "$LOGLINE" in *"STOPPED at 95%"*) ok "the unreadable-confirm stop quotes the first read";;
  *) bad "the unreadable-confirm stop quotes the first read" "log was [$LOGLINE]";; esac

# The confirm fires ONLY at the crossing. Below the stop there is one read; if
# a second were taken here it would see 95 and wrongly stop.
run_case "all=89;95"
usage_gate say builder; chk "89 proceeds on ONE read (no confirm below the stop)" "$?" "0"

echo
echo "usage_ledger + the refusal rows — 154th audit B1"

# The resets string, parsed as a PAIR with pct from one invocation. This is the
# field METER-NON-MONOTONE (B2) keys on; if the pair ever comes from two reads,
# the invariant it checks stops being an invariant.
FULL="session [#] 18%|week:Fable [#] 12% resets Oct 26 4:59am (UTC)|week:all models [#] 92% resets Oct 26 4:59am (UTC)"
run_case "full=$FULL"
usage_ledger tester probe fable
ROW=$(tail -1 "$JACK_USAGE_LEDGER")
case "$ROW" in *'"pct":92'*) ok "usage_ledger records the all-models pct";;
  *) bad "usage_ledger records the all-models pct" "row was [$ROW]";; esac
case "$ROW" in *'"resets":"Oct 26 4:59am (UTC)"'*) ok "the resets window rides beside it";;
  *) bad "the resets window rides beside it" "row was [$ROW]";; esac
case "$ROW" in *'"model_pct":12'*) ok "the model line is matched case-insensitively";;
  *) bad "the model line is matched case-insensitively" "row was [$ROW]";; esac
printf '%s' "$ROW" | /data/venvs/jackthelearner/bin/python -c 'import json,sys; json.loads(sys.stdin.read())' \
  && ok "the row is valid JSON" || bad "the row is valid JSON" "row was [$ROW]"

# A meter with NO resets text must write null, not an empty string — the same
# unreadable contract as pct.
run_case "full=week:all models [#] 92%"
usage_ledger tester probe fable
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"resets":null'*) ok "a missing resets string is null";;
  *) bad "a missing resets string is null" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

# THE SCAR CASE. On 2026-10-19/20 the 90% stop refused 18 organ slots on a
# reading that violated the meter's own window invariant, and not one of those
# 18 readings was recorded anywhere a program could check. A refusal now writes
# the row; a proceed still writes nothing (the organ's own start row follows).
run_case "all=92,full=week:all models [#] 92% resets Oct 26 4:59am (UTC)"
usage_gate say builder
ROW=$(tail -1 "$JACK_USAGE_LEDGER")
case "$ROW" in *'"organ":"builder"'*'"phase":"refused"'*) ok "a 90%-stop refusal writes its row, organ named";;
  *) bad "a 90%-stop refusal writes its row, organ named" "row was [$ROW]";; esac
run_case "all=89,full=week:all models [#] 89% resets Oct 26 4:59am (UTC)"
usage_gate say builder
chk "a slot that PROCEEDS writes no gate row" "$(wc -c < "$JACK_USAGE_LEDGER")" "0"

# The unreadable abort is a refusal too — it writes a row with null readings,
# because a slot lost to a blind meter is still a lost slot.
run_case ""
usage_gate say overseer
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"organ":"overseer"'*'"pct":null'*'"phase":"refused"'*)
    ok "an unreadable-meter abort records a null-reading row";;
  *) bad "an unreadable-meter abort records a null-reading row" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

# A pace skip is a DECLINED slot, not a stop; it gets its own phase so the two
# are never conflated in the ledger — yesterday's misattribution (blackout
# blamed on the pacer when the hard stop fired) is exactly that conflation.
run_case "all=87,elapsed=95,fable=100,full=week:all models [#] 87% resets Oct 26 4:59am (UTC)"
pace_gate say builder
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"organ":"builder"'*'"phase":"skipped"'*)
    ok "a pace skip writes its row as skipped, not refused";;
  *) bad "a pace skip writes its row as skipped, not refused" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

# S14: the STOPPED and PACING lines quote the meter line (pct + reset time).
run_case "all=96,full=week:all models [#] 96% resets Nov 26 9am (UTC)"
usage_gate say builder
case "$LOGLINE" in *"STOPPED at 96%"*"meter read: 'week:all models [#] 96% resets Nov 26 9am (UTC)'"*)
    ok "a STOPPED line carries the meter line and its reset";;
  *) bad "a STOPPED line carries the meter line and its reset" "log was [$LOGLINE]";; esac
run_case "all=87,elapsed=95,fable=100,full=week:all models [#] 87% resets Oct 26 4:59am (UTC)"
pace_gate say builder
case "$LOGLINE" in *"PACING"*"meter read: 'week:all models [#] 87% resets Oct 26 4:59am (UTC)'"*)
    ok "a PACING skip line carries the meter line and its reset";;
  *) bad "a PACING skip line carries the meter line and its reset" "log was [$LOGLINE]";; esac

# An un-migrated caller (no organ argument) still records the event rather than
# silently reverting to the write-nothing behaviour B1 exists to end.
run_case "all=92,full=week:all models [#] 92% resets Oct 26 4:59am (UTC)"
usage_gate say
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"organ":"unknown"'*'"phase":"refused"'*)
    ok "a caller passing no organ records as unknown";;
  *) bad "a caller passing no organ records as unknown" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac

echo "S41 — the meter's raw text, the new screen, the dark banner"
# The screen the CLI printed on 2026-12-21 (cli 2.1.347). The old regex wanted
# "used · resets" adjacent, so "· day 3 of 7 ·" silently dropped `resets`.
got=$(cd "$REAL_REPO" && /data/venvs/jackthelearner/bin/python -c '
from scripts.claude_usage import parse
d = parse("You are currently using your subscription\nCurrent week (all models): 9% used · day 3 of 7 · resets Dec 25, 8pm (UTC)\n")
print(d["week:all models"]["pct"], d["week:all models"]["resets"])')
chk "the 12-21 screen keeps pct AND its reset" "$got" "9 Dec 25, 8pm (UTC)"

# An unreadable read records what the CLI said, in the ledger and the refusal line.
run_case "full=usage unavailable — CLI said: Please run /login"
usage_gate say builder
case "$(tail -1 "$JACK_USAGE_LEDGER")" in *'"pct":null'*'"raw":"usage unavailable — CLI said: Please run /login"'*)
    ok "an unreadable row carries the CLI's own words";;
  *) bad "an unreadable row carries the CLI's own words" "row was [$(tail -1 "$JACK_USAGE_LEDGER")]";; esac
case "$LOGLINE" in *"ABORT: usage unreadable"*"Please run /login"*) ok "the ABORT line quotes it";;
  *) bad "the ABORT line quotes it" "log was [$LOGLINE]";; esac

# The banner: a real claude_usage.py over a fixture ledger, a scratch git repo.
D=$(mktemp -d); mkdir -p "$D/scripts" "$D/docs"; cp "$REAL_REPO/scripts/claude_usage.py" "$D/scripts/"
printf '# PROGRESS\nbody\n' > "$D/docs/PROGRESS.md"
git -C "$D" init -q && git -C "$D" add docs && git -C "$D" -c user.email=t@t -c user.name=t commit -qm init
old=$(date -u -d '-8 hours' -Iseconds); new=$(date -u -d '-1 hours' -Iseconds); now=$(date -u -Iseconds)
banner() { ( REPO="$D"; JACK_USAGE_LEDGER="$D/l.jsonl"; export JACK_USAGE_LEDGER GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t; dark_banner say ); }
nlines() { grep -c '^> MACHINE DARK ' "$D/docs/PROGRESS.md"; }
printf '{"ts":"%s","pct":100}\n{"ts":"%s","pct":null,"raw":"Please run /login"}\n{"ts":"%s","pct":null}\n' "$old" "$old" "$now" > "$D/l.jsonl"
banner; banner
chk "dark 8 h: exactly one banner line after two slots" "$(nlines)" "1"
chk "...committed once, by name" "$(git -C "$D" rev-list --count HEAD)" "2"
case "$(head -1 "$D/docs/PROGRESS.md")" in "> MACHINE DARK since "*"Please run /login (noted $(date -u +%F))") ok "...at the top, with the CLI's words";;
  *) bad "...at the top, with the CLI's words" "line was [$(head -1 "$D/docs/PROGRESS.md")]";; esac
printf '{"ts":"%s","pct":null}\n{"ts":"%s","pct":50}\n{"ts":"%s","pct":null}\n' "$old" "$new" "$now" > "$D/l.jsonl"
git -C "$D" checkout -q -- docs; sed -i '/^> MACHINE DARK /d' "$D/docs/PROGRESS.md"
banner; chk "dark 1 h after a readable row: no banner" "$(nlines)" "0"
rm -rf "$D"

echo
if [ "$FAIL" = 0 ]; then echo "ALL GREEN"; exit 0; fi
echo "${FAIL} FAILURE(S)"; exit 1
