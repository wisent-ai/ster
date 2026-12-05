# shellcheck shell=sh
# What every real test under tests/runtime/ shares: the binary, the run's
# own directory and home under target/real-tests/runtime/, the report each
# command, its exit status and its output are written to, the four-layer
# Llama fixture `<program> model fixture create` writes from
# docs/examples/model/fixture.json, and the checks a test makes of a
# refusal. Every command runs under tests/support/isolated.sh's `isolated`:
# HOME, TMPDIR and HF_HOME are folders of the run's directory, and nothing
# else of the caller's environment but PATH reaches the program.
#
# A test names its area and sources this file, from any depth below tests/:
#   AREA=steer . "$(dirname "$0")/harness.sh"
# BINARY selects the binary, default .build/kompilator/debug/<program>.
set -eu
# The checkout the sourcing script lives in, however deep below tests/ it is.
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/runtime/$AREA-$RUN"
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# Every command runs through `isolated`: only PATH, the run's own HOME and TMPDIR, the
# authority's empty configuration and local store, and what this harness exports below.
. tests/support/isolated.sh
# The account the onboarding runtime keeps a person's star request for: a
# fictional one, never the operator's (wisent-onboarding-client refuses none).
export HF_HOME="$ROOT/home/huggingface" USER=example-person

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
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" </dev/null)
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: the program's standard error, its wait lines left out, is the
# PARTs with one hole between each two (`holed`); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# request OPERATION BODY: the program's `request OPERATION` with BODY on standard
# input; its NDJSON events in $out, the last one in $result, its exit status
# in $status, which must be the result event's status.
request() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(printf '%s' "$2" | isolated "$BIN" request "$1" 2>"$ROOT/stderr")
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
# Setup: the fixture every runtime test loads.
isolated "$BIN" model fixture create --from "$ROOT/fixture.json" --output "$MODEL" >>"$REPORT" 2>&1 \
  || fail "the fixture could not be written"
# Setup: the fixture answers a prompt before any test leans on it.
generate 0 "$MODEL" "describe the sea ."
passed "the fixture encodes a prompt and answers"
