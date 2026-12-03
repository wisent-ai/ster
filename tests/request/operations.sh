#!/bin/sh
# Real test of the desktop requests that read the workspace and write a pair
# set without a model, through the program's `request` itself, under the run's own
# HOME and XDG_DATA_HOME:
#
#   * `workspace/show` answers what the program's `workspace show` prints, for an empty
#     workspace (which it does not create) and for one holding an imported
#     set, and a workspace of another schema fails (status 1) naming it;
#   * `pairs/save` writes the set it is given and answers its path and pair
#     count; a blank path and no entries are refused before anything runs
#     (status 2), and an entry with a blank side fails (status 1) with
#     nothing written;
#   * `support/report` without a description is refused before anything is
#     sent or kept (status 2). Filing a report is tests/support/support.sh,
#     against a real support service.
#
# Usage: tests/request/operations.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
set -eu
cd "$(dirname "$0")/../.."
. tests/support/names.sh
BIN=${BINARY:-.build/kompilator/debug/${OWN_ID}}
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ROOT="$PWD/target/real-tests/request/operations-$RUN"
mkdir -p "$ROOT/home"
ROOT=$(cd "$ROOT" && pwd -P)
REPORT="$ROOT/report.txt"
WS="$ROOT/data/$OWN_ID"
export HOME="$ROOT/home" XDG_DATA_HOME="$ROOT/data" XDG_STATE_HOME="$ROOT/state"
mkdir -p "$HOME"
export TMPDIR="$HOME"
# Support is a name that never resolves, and telemetry lives in the run's
# own directory: a refused report reaches neither.
export WISENT_SUPPORT_URL="https://support.invalid/v1/public/reports" WISENT_TELEMETRY_HOME="$ROOT/telemetry"
echo "revision: $(git --no-optional-locks rev-parse HEAD)$(git --no-optional-locks diff --quiet || echo ' (dirty)')" >"$REPORT"
echo "binary: $BIN" >>"$REPORT"

fail() {
  echo "FAIL: $*" | tee -a "$REPORT" >&2
  exit 1
}
# request EXPECTED OPERATION BODY: the body on stdin; $result is the last
# event, whose status and the process's must both be EXPECTED.
request() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(printf '%s' "$3" | "$BIN" request "$2" 2>"$ROOT/stderr")
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' request %s <<< %s\nexit: %s\nstdout: %s\n\n' "$2" "$3" "$status" "$out" >>"$REPORT"
  result=$(printf '%s\n' "$out" | tail -n 1)
  [ "$status" -eq "$1" ] || fail "${OWN_ID} request $2 exited $status, expected $1: $out"
  [ "$(echo "$result" | jq -r .status)" = "$1" ] || fail "the result event of $2 is not status $1: $result"
}
check() {
  [ "$2" = "$3" ] || fail "$1: got '$2', expected '$3'"
  echo "ok: $1 = $2" >>"$REPORT"
}
passed() { echo "ok: $1" >>"$REPORT"; }

a_request_shows_the_workspace() {
  request 0 workspace/show '{}'
  check "an empty workspace" "$(echo "$result" | jq -S -c .json)" '{"active_pair_set":null,"pair_sets":[],"schema":"'"${OWN_ID}"'.workspace.v1"}'
  [ ! -e "$WS" ] || fail "showing an empty workspace created $WS"
  cp docs/examples/pairs.json "$ROOT/calm.json"
  "$BIN" workspace import "$ROOT/calm.json" >>"$REPORT" 2>&1 || fail "the pair set could not be imported"
  request 0 workspace/show '{}'
  check "the imported set is shown active" "$(echo "$result" | jq -r '.json.pair_sets[0] | [.id, .active, .pair_count, .path] | join(" ")')" \
    "calm true 8 $WS/pairs/calm.json"
  check "the active set is named" "$(echo "$result" | jq -r .json.active_pair_set)" "calm"
  shown=$("$BIN" workspace show 2>>"$REPORT") || fail "${OWN_ID} workspace show failed"
  check "the request answers what the CLI prints" "$(echo "$result" | jq -S -c .json)" "$(echo "$shown" | jq -S -c .)"
  passed a_request_shows_the_workspace
}

a_workspace_of_another_schema_is_named() {
  jq '.schema = "'"${OWN_ID}"'.workspace.v0"' "$WS/workspace.json" >"$ROOT/workspace.json"
  cp "$ROOT/workspace.json" "$WS/workspace.json"
  request 1 workspace/show '{}'
  check "the schema is named" "$(echo "$result" | jq -r .json.error)" \
    "reading the ${OWN_NAME} workspace $WS/workspace.json: unsupported ${OWN_NAME} workspace schema ${OWN_ID}.workspace.v0; this ${OWN_ID} reads ${OWN_ID}.workspace.v1; observed: schema: ${OWN_ID}.workspace.v0; fix: read it with the ${OWN_ID} that wrote it"
  check "the cause is named" "$(echo "$result" | jq -r .json.cause.id)" "workspace-schema"
  check "the document is left as it was" "$(cat "$WS/workspace.json")" "$(cat "$ROOT/workspace.json")"
  passed a_workspace_of_another_schema_is_named
}

a_request_saves_a_pair_set() {
  request 0 pairs/save "{\"path\": \"$ROOT/saved/set.json\", \"traitName\": \"calm\", \"entries\": [{\"positive\": \"Still.\", \"negative\": \"Loud.\"}, {\"positive\": \"Quiet.\", \"negative\": \"Noisy.\"}]}"
  check "the answer names the set" "$(echo "$result" | jq -r '[.json.path, .json.pairCount] | join(" ")')" "$ROOT/saved/set.json 2"
  check "the set names its trait" "$(jq -r .trait_name "$ROOT/saved/set.json")" "calm"
  check "the set holds the entries in order" "$(jq -r '[.pairs[] | .positive, .negative] | join(" ")' "$ROOT/saved/set.json")" \
    "Still. Loud. Quiet. Noisy."
  passed a_request_saves_a_pair_set
}

a_save_without_a_path_or_entries_is_refused() {
  request 2 pairs/save "{\"traitName\": \"calm\", \"entries\": [{\"positive\": \"Still.\", \"negative\": \"Loud.\"}]}"
  check "a blank path is refused" "$(echo "$result" | jq -r .json.error)" \
    "checking the pairs save request: pairs save requires the path the pair set is written to: the request's path field is absent or blank; observed: path: \"\"; fix: give the request's path field the path the pair set is written to, as the command line takes it in \`${OWN_ID} pairs add\`'s --pairs"
  check "its cause" "$(echo "$result" | jq -r .json.cause.id)" "field-blank"
  request 2 pairs/save "{\"path\": \"$ROOT/empty.json\", \"traitName\": \"calm\", \"entries\": []}"
  check "no entries are refused" "$(echo "$result" | jq -r .json.error)" \
    "checking the pairs save request: pairs save requires at least 1 pair: the request's entries list holds 0; observed: entries: 0 entries; fix: give the request's entries list at least 1 pair, as the command line takes them in \`${OWN_ID} pairs add\`'s --positive and --negative"
  check "its cause" "$(echo "$result" | jq -r .json.cause.id)" "list-short"
  [ ! -e "$ROOT/empty.json" ] || fail "a refused save wrote $ROOT/empty.json"
  passed a_save_without_a_path_or_entries_is_refused
}

a_save_with_a_blank_side_writes_nothing() {
  request 1 pairs/save "{\"path\": \"$ROOT/blank.json\", \"traitName\": \"calm\", \"entries\": [{\"positive\": \"Still.\", \"negative\": \"Loud.\"}, {\"positive\": \"Quiet.\", \"negative\": \" \"}]}"
  check "the blank side is named" "$(echo "$result" | jq -r .json.error)" \
    "checking pair set $ROOT/blank.json: pair set $ROOT/blank.json contains an empty positive or negative prompt; observed: pair 1 has an empty negative; fix: write that side with \`${OWN_ID} pairs edit --pairs <file> --index 1 --negative <text>\`, or take the pair out with \`${OWN_ID} pairs remove --pairs <file> --index 1\`"
  check "its cause" "$(echo "$result" | jq -r .json.cause.id)" "pair-set-blank-prompt"
  [ ! -e "$ROOT/blank.json" ] || fail "a failed save wrote $ROOT/blank.json"
  passed a_save_with_a_blank_side_writes_nothing
}

a_report_without_a_description_is_refused() {
  request 2 support/report '{"description": "   ", "subject": "Juniper Vale cannot import"}'
  check "the description is asked for" "$(echo "$result" | jq -r .json.error)" \
    "checking the support/report request: support/report requires what you were doing and what happened: the request's description field is absent or blank; observed: description: \"   \"; fix: give the request's description field what you were doing and what happened, as the command line takes it in --description of \`${OWN_ID} support report\`"
  check "its cause" "$(echo "$result" | jq -r .json.cause.id)" "field-blank"
  request 0 support/status '{}'
  check "no report is kept" "$(echo "$result" | jq -c .json.reports)" "[]"
  passed a_report_without_a_description_is_refused
}

a_request_shows_the_workspace
a_workspace_of_another_schema_is_named
a_request_saves_a_pair_set
a_save_without_a_path_or_entries_is_refused
a_save_with_a_blank_side_writes_nothing
a_report_without_a_description_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
