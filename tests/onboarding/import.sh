#!/bin/sh
# Real test of the program's `onboarding --import-pairs`, through the built binary
# under this run's own HOME, XDG_STATE_HOME and XDG_DATA_HOME: a set that is
# not a pair set is rejected (exit 1) and completes nothing; a real set is
# copied into the workspace with its pair count, made active, and completes
# first use with the copy as its evidence; a later run says so; the same set
# again is unchanged, and a different set under the same name is a conflict
# (exit 1) that keeps the first.
#
# Usage: tests/onboarding/import.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/onboarding/import-$RUN"
mkdir -p "$ROOT/home" "$ROOT/source"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
STATE="$ROOT/state/$OWN_ID/first-use.json"
WS="$ROOT/data/$OWN_ID"
SRC="$ROOT/source"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
. tests/support/isolated.sh
export XDG_STATE_HOME="$ROOT/state" XDG_DATA_HOME="$ROOT/data"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1
}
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
# said PART...: standard error, its wait lines left out, is the PARTs with one hole
# between each two (`holed`, tests/support/isolated.sh); one PART is it whole.
said() {
  holed "$err" "$@" || fail "expected the refusal '$*', got: $err"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }

cp docs/examples/pairs.json "$SRC/calm.json"
jq '.pairs |= .[0:2]' "$SRC/calm.json" >"$SRC/other.json"
printf '{"not": "pairs"}' >"$SRC/malformed.json"
# The form the product says a pair set is, in its refusals.
FORM="the JSON \`$OWN_PROGRAM pairs add\`, \`$OWN_PROGRAM pairs import\` or \`$OWN_PROGRAM pairs synthesize\` writes, {\"trait_name\": \"<trait>\", \"pairs\": [{\"positive\": \"<text>\", \"negative\": \"<text>\"}]} as docs/examples/pairs.json shows"

a_malformed_set_completes_nothing() {
  # Setup: first use begins.
  isolated "$BIN" onboarding >>"$REPORT" 2>&1 || fail "the walkthrough did not begin"
  run 1 onboarding --import-pairs "$SRC/malformed.json"
  # The hole is the file's permission bits.
  said "Error: reading the pair set $SRC/malformed.json: it is JSON of another form than the pair set, which is $FORM: a field it requires is missing, a field holds another type or value, or it is a document of another kind; observed: path: $SRC/malformed.json (a file, 16 bytes, mode " \
    ", owner uid $(id -u)); at line 1, column 6 the reader answered: unknown field \`not\`, expected \`trait_name\` or \`pairs\` at line 1 column 6; fix: name the pair set, which is $FORM; the reader's answer names the field that differs"
  check "the report says rejected" "$(echo "$out" | jq -r .status)" "rejected"
  check "first use is not complete" "$(jq -r .status "$STATE")" "in_progress"
  [ ! -e "$WS/workspace.json" ] || fail "a rejected import wrote $WS/workspace.json"
  passed a_malformed_set_completes_nothing
}

a_real_set_completes_first_use() {
  run 0 onboarding --import-pairs "$SRC/calm.json"
  # The import's report, then the line that says first use is complete.
  check "the report says imported with the set's pair count" \
    "$(echo "$out" | sed '$d' | jq -r '[.status, .id, .pair_count] | join(" ")')" "imported calm 8"
  check "the run says first use is complete" "$(echo "$out" | tail -n 1)" \
    "${OWN_NAME} first-use journey complete: the imported pair set is active for training and evaluation."
  check "the copy is in the workspace" "$(jq '.pairs | length' "$WS/pairs/calm.json")" "8"
  check "the workspace records its pair count" "$(jq -r '.pair_sets[] | [.id, .pair_count] | join(" ")' "$WS/workspace.json")" "calm 8"
  check "the set is active" "$(jq -r .active_pair_set "$WS/workspace.json")" "calm"
  check "first use is complete" "$(jq -r .status "$STATE")" "completed"
  check "its evidence is the import" "$(jq -c '.evidence | [.contrastive_pair_set_imported, .pair_set_path]' "$STATE")" \
    "[true,\"$WS/pairs/calm.json\"]"
  # Read back: a later walkthrough.
  run 0 onboarding
  check "a later run says first use is done" "$out" \
    "${OWN_NAME} first-use journey is already complete: a contrastive pair set was imported."
  passed a_real_set_completes_first_use
}

existing_work_is_never_replaced() {
  # Setup: the same set again leaves the workspace as it is.
  run 0 onboarding --import-pairs "$SRC/calm.json"
  check "the same set is unchanged" "$(echo "$out" | sed '$d' | jq -r .status)" "unchanged"
  before=$(cat "$WS/workspace.json")
  run 1 onboarding --import-pairs "$SRC/other.json" --name calm
  said "Error: importing $SRC/other.json as calm: pair-set name conflicts with existing content; observed: calm holds $WS/pairs/calm.json, a different set; fix: choose another --name to preserve $WS/pairs/calm.json"
  check "the report says conflicting" "$(echo "$out" | jq -r .status)" "conflicting"
  check "the first set keeps its pairs" "$(jq '.pairs | length' "$WS/pairs/calm.json")" "8"
  check "the workspace is unchanged" "$(cat "$WS/workspace.json")" "$before"
  passed existing_work_is_never_replaced
}

a_malformed_set_completes_nothing
a_real_set_completes_first_use
existing_work_is_never_replaced

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
