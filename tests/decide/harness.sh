# shellcheck shell=sh
# What every real test under tests/decide/ shares: the binary, the run's own
# directory and home under target/real-tests/decide/, the report each
# command, its exit status and its output are written to, and the checkpoint
# the decisions are read from.
#
# The checkpoint is the four-layer Llama `<program> model fixture create` writes
# from docs/examples/model/fixture.json, with the answer letters A, B and C
# added to its vocabulary (and its vocab_size raised to match), so a choice
# of up to three options can be read from it. It is written under the run's
# directory as $MODEL; `ok.json` there is a request it answers.
#
# A test names its area and sources this file, from any depth below
# tests/decide/:
#   AREA=request . "$(dirname "$0")/harness.sh"
# BINARY selects the binary, default .build/kompilator/debug/<program>.
set -eu
# The checkout the sourcing script lives in: tests/decide/remote/ is one
# folder deeper than tests/decide/.
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/decide/$AREA-$RUN"
mkdir -p "$ROOT/home" "$ROOT/spec"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh); its Hugging Face cache lies inside that home.
. tests/support/isolated.sh
export HF_HOME="$ROOT/home/huggingface"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
# run EXPECTED ARGS...: <program> ARGS with standard input from $INPUT (default
# /dev/null), its output in $out and $err, its status required to be EXPECTED.
run() {
  expected=$1
  shift
  set +e
  out=$(isolated "$BIN" "$@" 2>"$ROOT/stderr" <"${INPUT:-/dev/null}")
  status=$?
  set -e
  err=$(unwaited <"$ROOT/stderr")
  printf '$ '"${OWN_ID}"' %s\nexit: %s\nstdout: %s\nstderr: %s\n\n' "$*" "$status" "$out" "$err" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $err"
}
# said PART...: the last command's standard error, its wait lines aside, is the whole
# refusal: the one PART, or the PARTs with the system's words between them (holed,
# tests/support/isolated.sh).
said() {
  holed "$err" "$@" || fail "expected the refusal '$*' (its holes the system's words), got: $err"
}
passed() { echo "ok: $1" >>"$REPORT"; }
# This account's user id, as a refusal naming a file's owner writes it.
ME=$(id -u)
# request NAME JQ: a copy of ok.json through JQ, its path in $REQUEST.
request() {
  REQUEST="$ROOT/$1.json"
  jq "$2" "$ROOT/ok.json" >"$REQUEST"
}

# Setup: the lettered checkpoint every decide test reads.
MODEL="$ROOT/model"
cp docs/examples/model/fixture.json "$ROOT/spec/"
jq '.modelTokens += [{"content": "A"}, {"content": "B"}, {"content": "C"}]' \
  docs/examples/model/vocabulary.json >"$ROOT/spec/vocabulary.json"
jq '.vocab_size += 3' docs/examples/model/config.json >"$ROOT/spec/config.json"
isolated "$BIN" model fixture create --from "$ROOT/spec/fixture.json" --output "$MODEL" >>"$REPORT" 2>&1 \
  || fail "the lettered fixture could not be written"
jq -n '{state: "the sea is calm", questions: {
  weather: {type: "choice", instructions: "how is the sea ?", criteria: {calm: null, storm: null}},
  loud: {type: "noul", instructions: "is the sea loud ?"}}}' >"$ROOT/ok.json"
DECIDE="decide --model $MODEL --chat-template off"
