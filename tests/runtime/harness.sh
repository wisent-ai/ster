# shellcheck shell=sh
# What every real test under tests/runtime/ shares: the binary, the run's
# own directory and home under target/real-tests/runtime/, the report each
# command, its exit status and its output are written to, the four-layer
# Llama fixture `<program> model fixture create` writes from
# docs/examples/model/fixture.json, and the checks a test makes of a
# refusal. HOME and HF_HOME point inside the run's directory.
#
# A test names its area and sources this file, from any depth below tests/:
#   AREA=steer . "$(dirname "$0")/harness.sh"
# BINARY selects the binary, default .build/kompilator/debug/<program>.
set -eu
# The checkout the sourcing script lives in, however deep below tests/ it is.
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
. tests/support/names.sh
# Candle appends a backtrace to an error's words when these are
# set; a refusal is asserted as the sentence the product writes without one.
unset RUST_BACKTRACE RUST_LIB_BACKTRACE
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/runtime/$AREA-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
export HOME="$ROOT/home" HF_HOME="$ROOT/home/huggingface"
mkdir -p "$HOME"
export TMPDIR="$HOME"
echo "revision: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# run EXPECTED ARGS...: <program> ARGS, its output in $out and $err, its status
# required to be EXPECTED.
run() {
  expected=$1
  shift
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$("$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  # grep exits 1 when every line was a wait line; any other failure stops the run.
  err=$(grep -v '^czekam\|^koniec czekania\|^blad czekania' "$ROOT/stderr" || [ $? -eq 1 ])  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/grep.html
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
said() {
  case "$err" in
    *"$1"*) ;;
    *) fail "expected '$1' in the refusal, got: $err" ;;
  esac
}
passed() { echo "ok: $1" >>"$REPORT"; }
# request OPERATION BODY: the program's `request OPERATION` with BODY on standard
# input; its NDJSON events in $out, the last one in $result, its exit status
# in $status, which must be the result event's status.
request() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(printf '%s' "$2" | "$BIN" request "$1" 2>"$ROOT/stderr")
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' request %s <<< %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$1" "$2" "$status" "$out" "$(cat "$ROOT/stderr")" >>"$REPORT"
  result=$(printf '%s\n' "$out" | tail -n 1)
  [ "$(echo "$result" | jq -r .type)" = result ] || fail "${OWN_ID} request $1 ended without a result event: $out"
  [ "$(echo "$result" | jq -r .status)" = "$status" ] || fail "${OWN_ID} request $1 exited $status and its result says otherwise: $result"
}
# refused STATUS CAUSE SENTENCE: the request ended in STATUS with the
# declared CAUSE, its error the whole SENTENCE.
refused() {
  [ "$status" -eq "$1" ] || fail "expected status $1, got $status: $out"
  [ "$(echo "$result" | jq -r .json.cause.id)" = "$2" ] || fail "expected cause $2, got: $result"
  [ "$(echo "$result" | jq -r .json.error)" = "$3" ] || fail "expected the refusal '$3', got: $result"
}
# generate EXPECTED MODEL PROMPT [ARGS...]: one greedy token of MODEL's
# answer to PROMPT.
generate() {
  expected=$1
  model=$2
  prompt=$3
  shift 3
  run "$expected" generate --model "$model" --prompt "$prompt" --max-new-tokens 1 --temperature 0 --seed 1 "$@"
}

MODEL="$ROOT/base"
cp docs/examples/model/fixture.json docs/examples/model/config.json docs/examples/model/vocabulary.json "$ROOT/"
"$BIN" model fixture create --from "$ROOT/fixture.json" --output "$MODEL" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
generate 0 "$MODEL" "describe the sea ."
passed "the fixture encodes a prompt and answers"
