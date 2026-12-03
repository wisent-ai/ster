#!/bin/sh
# Real test of the GitHub star request (`<program>.star`), through the program's `star`
# and the program's `request star/*` in the run's own home: dismissing and resetting
# it, a journey file that holds no journey set aside by a reset, stored
# progress whose count the runtime does not read (refused until a reset
# counts from zero), and a state directory XDG_STATE_HOME makes impossible,
# because a file stands where the directory belongs. The run's home is
# tests/runtime/harness.sh's, and XDG_STATE_HOME points inside it.
#
# Usage: tests/onboarding/star.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=onboarding-star . "$(dirname "$0")/../runtime/harness.sh"
export XDG_STATE_HOME="$HOME/.local/state"

run 0 star status
[ "$(echo "$out" | jq -r .stage)" = "counting" ] || fail "a fresh home's star request is not counting: $out"
passed "a fresh home's star request is counting"

JOURNEY="$HOME/.local/state/$OWN_ID/onboarding.json"
# request OPERATION: the program's `request OPERATION` with no fields; its result line in $out.
request() {
  set +e  # failure: the request's result line is what this case checks (jq below), whatever the program exits with
  out=$(printf '{}' | "$BIN" request "$1" 2>/dev/null | tail -n 1)
  set -e
  printf '$ '"${OWN_ID}"' request %s\nresult: %s\n\n' "$1" "$out" >>"$REPORT"
  [ "$(echo "$out" | jq -r .status)" = 0 ] || fail "${OWN_ID} request $1 did not complete: $out"
}

a_request_is_dismissed_until_it_is_reset() {
  run 0 star dismiss
  [ "$(echo "$out" | jq -r .stage)" = "dismissed" ] || fail "star dismiss did not dismiss the request: $out"
  [ -f "$JOURNEY" ] || fail "the dismissal is not kept in $JOURNEY"
  run 0 star status
  [ "$(echo "$out" | jq -r .stage)" = "dismissed" ] || fail "a dismissed request reads back as: $out"
  run 0 star reset
  [ "$(echo "$out" | jq -r '[.stage, .actions] | join(" ")')" = "counting 0" ] || fail "star reset did not count from zero: $out"
  request star/dismiss
  [ "$(echo "$out" | jq -r .json.stage)" = "dismissed" ] || fail "request star/dismiss did not dismiss the request: $out"
  request star/status
  [ "$(echo "$out" | jq -r .json.stage)" = "dismissed" ] || fail "request star/status reads: $out"
  request star/reset
  [ "$(echo "$out" | jq -r .json.stage)" = "counting" ] || fail "request star/reset did not count from zero: $out"
  passed a_request_is_dismissed_until_it_is_reset
}

a_reset_sets_aside_a_journey_file_that_holds_no_journey() {
  echo "garbage" >"$JOURNEY"
  run 1 star status
  said "Error: reading the GitHub star request kept in $JOURNEY: the onboarding runtime could not keep the request's journey state, for the reason its answer below names; observed: $JOURNEY (a file, 8 bytes, mode "
  said "; XDG_STATE_HOME $XDG_STATE_HOME; HOME $HOME; USER ${USER:-unset}; the runtime answered: storage unavailable: $JOURNEY (8 bytes) is not a journey state (expected value at line 1 column 1); \`$OWN_PROGRAM star reset\` sets it aside and counts from zero; fix: do what the runtime's answer names for its reason; a file that holds no journey state is set aside by \`$OWN_PROGRAM star reset\`"
  [ "$(cat "$JOURNEY")" = "garbage" ] || fail "a refused status changed $JOURNEY"
  run 0 star reset
  [ "$(echo "$out" | jq -r .stage)" = "counting" ] || fail "a reset over a garbled journey file did not count from zero: $out"
  set -- "$JOURNEY".unreadable-*
  [ -f "$1" ] || fail "the garbled journey file was not set aside beside itself"
  [ "$(cat "$1")" = "garbage" ] || fail "the file set aside does not keep what it held"
  said "${OWN_ID}: $JOURNEY held no journey state; it was set aside as $1 and the count starts from zero"
  run 0 star status
  [ "$(echo "$out" | jq -r .stage)" = "counting" ] || fail "the request after the reset reads: $out"
  passed a_reset_sets_aside_a_journey_file_that_holds_no_journey
}

# A count the runtime does not read as a whole number, as a hand edit or
# another runtime could leave it in the stored progress.
a_journey_the_runtime_refuses_is_refused() {
  run 0 star reset
  jq '.progress |= map_values(.answers += [{"question_id": "successful_actions", "answer_value": "five", "source_screen_id": "counting"}])' \
    "$JOURNEY" >"$ROOT/edited.json"
  mv "$ROOT/edited.json" "$JOURNEY"
  before=$(cat "$JOURNEY")
  bytes=$(wc -c <"$JOURNEY" | tr -d ' ')
  run 1 star status
  said "Error: reading the GitHub star request kept in $JOURNEY: the onboarding runtime refused the star-request journey: the journey it carries or the progress stored for it holds a screen, stage, repository or count the runtime does not read; observed: $JOURNEY (a file, $bytes bytes, mode "
  said ", owner uid $(id -u)); repository https://github.com/wisent-ai/${OWN_ID}; the runtime answered: invalid journey: the recorded count of successful_actions is \"five\", not a whole number, in $JOURNEY; \`$OWN_PROGRAM star reset\` counts from zero; fix: \`$OWN_PROGRAM star reset\` counts from zero with the journey this $OWN_PROGRAM carries; if it refuses too, install a $OWN_PROGRAM release built with a current wisent-onboarding-client"
  [ "$(cat "$JOURNEY")" = "$before" ] || fail "a refused status changed $JOURNEY"
  set +e  # failure: the request's result line is what this case checks (jq below), whatever the program exits with
  out=$(printf '{}' | "$BIN" request star/status 2>/dev/null | tail -n 1)
  set -e
  printf '$ '"${OWN_ID}"' request star/status\nresult: %s\n\n' "$out" >>"$REPORT"
  [ "$(echo "$out" | jq -r .json.cause.id)" = "journey-invalid" ] || fail "the request was not refused as journey-invalid: $out"
  run 0 star reset
  [ "$(echo "$out" | jq -r '[.stage, .actions] | join(" ")')" = "counting 0" ] || fail "star reset did not count from zero: $out"
  [ "$(jq '[.progress[].answers[]] | length' "$JOURNEY")" = 0 ] || fail "the reset kept the count it could not read in $JOURNEY"
  run 0 star status
  [ "$(echo "$out" | jq -r .stage)" = "counting" ] || fail "the request after the reset reads: $out"
  passed a_journey_the_runtime_refuses_is_refused
}

a_request_is_dismissed_until_it_is_reset
a_reset_sets_aside_a_journey_file_that_holds_no_journey
a_journey_the_runtime_refuses_is_refused

a_state_directory_that_cannot_be_made_is_refused() {
  echo "not a directory" >"$ROOT/blocker"
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  err=$(XDG_STATE_HOME="$ROOT/blocker" "$BIN" star dismiss 2>&1 >/dev/null </dev/null)
  status=$?
  set -e
  printf '$ XDG_STATE_HOME=%s '"${OWN_ID}"' star dismiss\nexit: %s\nstderr: %s\n\n' "$ROOT/blocker" "$status" "$err" >>"$REPORT"
  [ "$status" -eq 1 ] || fail "${OWN_ID} star dismiss exited $status, expected 1: $err"
  said "dismissing the GitHub star request kept in $ROOT/blocker/$OWN_ID/onboarding.json"
  said "XDG_STATE_HOME $ROOT/blocker"
  said "the runtime answered: storage unavailable"
  # The runtime's typed StorageError names its own reason and fix, which the
  # refusal quotes and defers to instead of a remedy of its own.
  said "do what the runtime's answer names for its reason"
  set +e  # failure: the request's result line is what this case checks (jq below), whatever the program exits with
  out=$(printf '{}' | XDG_STATE_HOME="$ROOT/blocker" "$BIN" request star/dismiss 2>/dev/null | tail -n 1)
  set -e
  printf '$ XDG_STATE_HOME=%s '"${OWN_ID}"' request star/dismiss\nresult: %s\n\n' "$ROOT/blocker" "$out" >>"$REPORT"
  [ "$(echo "$out" | jq -r .json.cause.id)" = "journey-storage" ] \
    || fail "the request was not refused as journey-storage: $out"
  [ "$(cat "$ROOT/blocker")" = "not a directory" ] || fail "the file standing in the way was changed"
  passed a_state_directory_that_cannot_be_made_is_refused
}

a_state_directory_that_cannot_be_made_is_refused
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
