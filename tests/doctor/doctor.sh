#!/bin/sh
# Real test of `<program> doctor` through the built binary, in a home of the run's
# own under target/real-tests/doctor.
#
#   * every functionality `<program> errors list` declares with an entry point is
#     in the diagnosis exactly once, worked, failed or skipped with why;
#   * a fresh home has no active pair set: `<program>.workspace.active` fails with
#     the workspace's own whole sentence and fix (src/failures/workspace/manage.rs),
#     and the diagnosis exits 1;
#   * after a pair set is imported everything that is tried works, and the
#     diagnosis exits 0;
#   * a telemetry directory that cannot be written fails `<program>.telemetry`
#     naming the directory and how to fix it (src/cli/admin/doctor.rs);
#   * `<program> request doctor` answers the findings `<program> doctor --json` prints.
#
# Usage: tests/doctor/doctor.sh
#   BINARY   the binary, default .build/kompilator/debug/<program>
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/doctor/$RUN"
REPORT="$ROOT/report.txt"
mkdir -p "$ROOT/data" "$ROOT/state"
echo "revision: $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"
# The binary runs under this run's own home and temporary folder, never the operator's
# (tests/support/isolated.sh), its data and telemetry in folders of the run.
. tests/support/isolated.sh
export XDG_DATA_HOME="$ROOT/data" WISENT_TELEMETRY_HOME="$ROOT/state"
# Port 9, the IANA discard port: nothing is sent anywhere.
export WISENT_TELEMETRY_COLLECTOR_URL="http://[::1]:9/api/analytics/mobile/collect"
export WISENT_SUPPORT_URL="http://[::1]:9/v1/public/reports"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1  # https://pubs.opengroup.org/onlinepubs/9799919799/functions/exit.html
}
passed() { echo "ok: $1" >>"$REPORT"; }
# run EXPECTED NAME ARGS...: the command's stdout in $ROOT/NAME.out, its stderr in $ROOT/NAME.err.
run() {
  expected=$1 name=$2
  shift 2
  set +e
  isolated "$BIN" "$@" >"$ROOT/$name.out" 2>"$ROOT/$name.err" </dev/null
  status=$?
  set -e
  echo "${OWN_ID} $* -> $status" >>"$REPORT"
  [ "$status" -eq "$expected" ] || fail "${OWN_ID} $* exited $status, expected $expected: $(cat "$ROOT/$name.err")"
}
state() {
  jq -r --arg id "$2" '.[] | select(.operation == $id) | .state' "$ROOT/$1.out"
}
# The workspace's refusal when no pair set is active and none is held, without its
# `Error: ` (NO_ACTIVE, src/failures/workspace/manage.rs).
NO_ACTIVE="choosing the pair set to read: no active $OWN_NAME pair set; observed: the workspace holds none"
NO_ACTIVE_FIX="pass --pairs, select an imported set with \`$OWN_PROGRAM workspace select <id>\`, or import one with \`$OWN_PROGRAM workspace import\`"

a_fresh_home_diagnoses_every_functionality_and_fails_the_active_set() {
  # Setup: the functionalities the catalogue declares with an entry point.
  run 0 catalogue errors list
  jq -r '[.functionalities[] | select((.entries // []) | length > 0) | .operation] | sort | .[]' "$ROOT/catalogue.out" >"$ROOT/declared.txt"
  [ -s "$ROOT/declared.txt" ] || fail "${OWN_ID} errors list declares no functionality with an entry point"
  run 1 fresh doctor --json
  jq -r '[.[].operation] | sort | .[]' "$ROOT/fresh.out" >"$ROOT/diagnosed.txt"
  diff "$ROOT/declared.txt" "$ROOT/diagnosed.txt" >"$ROOT/coverage.diff" ||
    fail "the diagnosis and the catalogue's functionalities with an entry point differ: $(cat "$ROOT/coverage.diff")"
  [ "$(state fresh "${OWN_ID}.workspace.active")" = fails ] || fail "a home without a pair set does not fail ${OWN_ID}.workspace.active"
  jq -e --arg id "${OWN_ID}.workspace.active" --arg detail "$NO_ACTIVE" --arg remedy "$NO_ACTIVE_FIX" \
    '.[] | select(.operation == $id) | .detail == $detail and .remedy == $remedy' "$ROOT/fresh.out" >/dev/null ||
    fail "${OWN_ID}.workspace.active fails without its whole sentence and fix: $(cat "$ROOT/fresh.out")"
  for skipped in "${OWN_ID}.workspace.import" "${OWN_ID}.workspace.select" "${OWN_ID}.workspace.remove"; do
    [ "$(state fresh "$skipped")" = skipped ] || fail "$skipped is tried, though it changes the user's data"
  done
  [ "$(state fresh "${OWN_ID}.telemetry")" = works ] || fail "${OWN_ID}.telemetry does not work in a writable home: $(cat "$ROOT/fresh.out")"
  passed a_fresh_home_diagnoses_every_functionality_and_fails_the_active_set
}

the_diagnosis_line_of_a_failure_names_its_fix() {
  run 1 fresh-lines doctor
  grep -Fqx "failed  ${OWN_ID}.workspace.active: $NO_ACTIVE; fix: $NO_ACTIVE_FIX" "$ROOT/fresh-lines.out" ||
    fail "the line for ${OWN_ID}.workspace.active is not its whole sentence and fix: $(cat "$ROOT/fresh-lines.out")"
  passed the_diagnosis_line_of_a_failure_names_its_fix
}

an_imported_set_makes_everything_tried_work() {
  cp docs/examples/pairs.json "$ROOT/calm.json"
  # Setup: a pair set imported and active.
  run 0 import workspace import "$ROOT/calm.json"
  run 0 ready doctor --json
  jq -e 'all(.[]; .state != "fails")' "$ROOT/ready.out" >/dev/null || fail "a set-up home still fails: $(cat "$ROOT/ready.out")"
  [ "$(state ready "${OWN_ID}.workspace.active")" = works ] || fail "the imported set is not the active one"
  passed an_imported_set_makes_everything_tried_work
}

# The system's words for the refused write are the hole after the directory.
an_unwritable_telemetry_directory_fails_telemetry() {
  chmod 0500 "$ROOT/state"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  run 1 unwritable doctor --json
  chmod 0700 "$ROOT/state"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  [ "$(state unwritable "${OWN_ID}.telemetry")" = fails ] || fail "an unwritable telemetry directory does not fail ${OWN_ID}.telemetry"
  detail=$(jq -r --arg id "${OWN_ID}.telemetry" '.[] | select(.operation == $id) | .detail' "$ROOT/unwritable.out")
  holed "$detail" "writing in $ROOT/state: " "" || fail "the telemetry failure does not name the directory: $detail"
  jq -e --arg id "${OWN_ID}.telemetry" --arg remedy "make $ROOT/state writable for this user, or set WISENT_TELEMETRY_HOME to one that is" \
    '.[] | select(.operation == $id) | .remedy == $remedy' "$ROOT/unwritable.out" >/dev/null ||
    fail "the telemetry failure does not say how to fix it: $(cat "$ROOT/unwritable.out")"
  passed an_unwritable_telemetry_directory_fails_telemetry
}

# The desktop's Diagnosis screen reads the same findings through the request.
the_request_answers_the_findings_doctor_prints() {
  set +e
  echo '{}' | isolated "$BIN" request doctor >"$ROOT/request.out" 2>"$ROOT/request.err"
  status=$?
  set -e
  echo "${OWN_ID} request doctor -> $status" >>"$REPORT"
  [ "$status" -eq 0 ] || fail "${OWN_ID} request doctor exited $status: $(cat "$ROOT/request.err")"  # https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html
  jq -s -e '[.[] | select(.type == "result")] | length == 1 and .[0].status == 0 and .[0].json.status == 0 and (.[0].json.findings | length) > 0' \
    "$ROOT/request.out" >/dev/null || fail "${OWN_ID} request doctor does not answer the findings: $(cat "$ROOT/request.out")"
  jq -s -r '.[] | select(.type == "result") | .json.findings | sort_by(.operation) | map(.operation + " " + .state) | .[]' "$ROOT/request.out" >"$ROOT/request.txt"
  jq -r 'sort_by(.operation) | map(.operation + " " + .state) | .[]' "$ROOT/ready.out" >"$ROOT/ready.txt"
  diff "$ROOT/ready.txt" "$ROOT/request.txt" >/dev/null || fail "the request's findings differ from ${OWN_ID} doctor --json's"
  passed the_request_answers_the_findings_doctor_prints
}

a_fresh_home_diagnoses_every_functionality_and_fails_the_active_set
the_diagnosis_line_of_a_failure_names_its_fix
an_imported_set_makes_everything_tried_work
an_unwritable_telemetry_directory_fails_telemetry
the_request_answers_the_findings_doctor_prints

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
