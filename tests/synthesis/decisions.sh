#!/bin/sh
# Real test that `ster decisions synthesize` writes labelled decisions
# through Stado's inference alternatives: each state is asked of `stado
# capabilities call inference --consumer ster`, through the built binary and
# the real Stado STER_TEST_STADO names (first on PATH as `stado`), in a home
# under this run's directory whose registry places Brama nowhere.
#
#   Nothing answers: the run is refused with `ster.inference`'s unanswered
#   cause (exit 69), naming the `stado capabilities attestation record`
#   command that answers the request Stado kept, and no set is written. No
#   statement is recorded in Stado: one the test recorded would stand in for
#   the model.
#
# Every command, its exit status and output go to the run's report.txt.
#
# Usage: STER=.build/kompilator/debug/ster STER_TEST_STADO=<stado> tests/synthesis/decisions.sh
set -eu
cd "$(dirname "$0")/../.."
BIN=$(cd "$(dirname "${STER:?set STER to the ster binary under test}")" && pwd)/$(basename "$STER")
STADO=${STER_TEST_STADO:?set STER_TEST_STADO to the real stado executable}
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/synthesis/decisions-$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT/home" "$ROOT/bin" "$ROOT/tmp" "$ROOT/storage"
ln -s "$STADO" "$ROOT/bin/stado"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

export HOME="$ROOT/home" PATH="$ROOT/bin:$PATH" TMPDIR="$ROOT/tmp"
export WC_STORAGE_BACKEND=local WC_LOCAL_STORAGE_PATH="$ROOT/storage"
unset STADO_INFERENCE_ORDER STADO_ATTESTATIONS STADO_CAPABILITIES_RECORD STADO_CONFIG STADO_BIN STADO_BIN_DIR

fail() {
  echo "FAIL: $1" | tee -a "$REPORT" >&2
  exit 1
}
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$("$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania' "$ROOT/stderr" || [ $? -eq 1 ])
  printf '$ ster %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "ster $* exited $status, expected $expected: $err"
}
contains() {
  case "$2" in
    *"$3"*) echo "ok: $1" >>"$REPORT" ;;
    *) fail "$1: expected '$3' in: $2" ;;
  esac
}

"$STADO" config init >>"$REPORT" 2>&1
jq -n '{domain: "a report of the sea", questions: {weather: {type: "choice", instructions: "how is the sea ?", criteria: {calm: null, storm: null}}}}' \
  >"$ROOT/schema.json"
CALM="The sea lies flat under a clear sky. Boats rest at anchor in the harbor."
STORM="Waves crash against the rocks and the wind howls. Thunder rolls over the harbor."
SYNTH="decisions synthesize --schema $ROOT/schema.json --generator-model wisent-backend/chat/primary --per-option 1 --retry-multiplier 3 --temperature 0.7 --max-tokens 200"

nothing_answering_is_refused_and_the_request_kept() {
  # shellcheck disable=SC2086
  run 69 $SYNTH --output "$ROOT/refused.json"
  contains "refusal names the call" "$err" "no inference alternative answered \`$ROOT/bin/stado capabilities call inference --consumer ster"
  contains "refusal names Stado's cause" "$err" "Stado's cause stado.capabilities.alternatives.none-answers: "
  contains "refusal names how to answer the kept request" "$err" "stado capabilities attestation record inference --consumer ster"
  [ ! -e "$ROOT/refused.json" ] || fail "a refused run wrote a decision set"
}

nothing_answering_is_refused_and_the_request_kept

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
