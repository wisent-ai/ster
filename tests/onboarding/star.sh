#!/bin/sh
# Real test of the GitHub star request (`<program>.star`), through the program's `star`
# and the program's `request star/*` in the run's own home: dismissing and resetting
# it, a journey file that holds no journey set aside by a reset, stored
# progress whose count the runtime does not read (refused until a reset
# counts from zero), and a state directory XDG_STATE_HOME makes impossible,
# because a file stands where the directory belongs. The run's home is
# tests/runtime/harness.sh's, and XDG_STATE_HOME points inside it. Each test
# runs one command; the others it needs are marked `# Setup:` or `# Read back:`.
#
# Usage: tests/onboarding/star.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=onboarding-star . "$(dirname "$0")/../runtime/harness.sh"
export XDG_STATE_HOME="$ROOT/home/.local/state"
JOURNEY="$XDG_STATE_HOME/$OWN_ID/onboarding.json"
UID_OWNER=$(id -u)
REPOSITORY="https://github.com/$OWN_OWNER_REPOSITORY"

# stage FIELD: the stage of the document in $out at FIELD (`.stage`, `.json.stage`).
stage() { echo "$out" | jq -r "$1"; }

# garble: a journey file that holds no journey, 8 bytes.
garble() {
  echo "garbage" >"$JOURNEY"
}

# miscount: stored progress whose count of successful actions is no whole
# number, as a hand edit or another runtime could leave it.
miscount() {
  jq '.progress |= map_values(.answers += [{"question_id": "successful_actions", "answer_value": "five", "source_screen_id": "counting"}])' \
    "$JOURNEY" >"$ROOT/edited.json"
  mv "$ROOT/edited.json" "$JOURNEY"
}

# garbled STEP: the whole refusal of STEP (`reading`) over the garbled journey file.
# The holes are the file's and its directory's permission bits and the
# directory's size, which the system decides.
garbled() {
  said "Error: $1 the GitHub star request kept in $JOURNEY: the onboarding runtime could not keep the request's journey state, for the reason its answer below names; observed: $JOURNEY (a file, 8 bytes, mode " \
    ", owner uid $UID_OWNER); its directory $XDG_STATE_HOME/$OWN_ID (a directory, " \
    ", owner uid $UID_OWNER); XDG_STATE_HOME $XDG_STATE_HOME; HOME $ROOT/home; USER $USER; the runtime answered: storage unavailable: $JOURNEY (8 bytes) is not a journey state (expected value at line 1 column 1); \`$OWN_PROGRAM star reset\` sets it aside and counts from zero; fix: do what the runtime's answer names for its reason; a file that holds no journey state is set aside by \`$OWN_PROGRAM star reset\`"
}

star_status_says_where_the_request_stands() {
  run 0 star status
  [ "$(stage .stage)" = counting ] || fail "a fresh home's star request is not counting: $out"

  # Setup: a journey file that holds no journey.
  garble
  run 1 star status
  garbled reading
  [ "$(cat "$JOURNEY")" = garbage ] || fail "a refused status changed $JOURNEY"

  # Setup: a fresh journey, then a count the runtime does not read.
  isolated "$BIN" star reset >>"$REPORT" 2>&1 || fail "the setup's star reset failed"
  miscount
  before=$(cat "$JOURNEY")
  bytes=$(wc -c <"$JOURNEY" | tr -d ' ')
  run 1 star status
  # The hole is the file's permission bits, which the system decides.
  said "Error: reading the GitHub star request kept in $JOURNEY: the onboarding runtime refused the star-request journey: the journey it carries or the progress stored for it holds a screen, stage, repository or count the runtime does not read; observed: $JOURNEY (a file, $bytes bytes, mode " \
    ", owner uid $UID_OWNER); repository $REPOSITORY; the runtime answered: invalid journey: the recorded count of successful_actions is \"five\", not a whole number, in $JOURNEY; \`$OWN_PROGRAM star reset\` counts from zero; fix: \`$OWN_PROGRAM star reset\` counts from zero with the journey this $OWN_PROGRAM carries; if it refuses too, install a $OWN_PROGRAM release built with a current wisent-onboarding-client"
  [ "$(cat "$JOURNEY")" = "$before" ] || fail "a refused status changed $JOURNEY"
  # Setup: back to a journey the next test starts from.
  isolated "$BIN" star reset >>"$REPORT" 2>&1 || fail "the setup's star reset failed"
  passed star_status_says_where_the_request_stands
}

star_dismiss_stops_the_request_until_a_reset() {
  run 0 star dismiss
  [ "$(stage .stage)" = dismissed ] || fail "star dismiss did not dismiss the request: $out"
  [ -f "$JOURNEY" ] || fail "the dismissal is not kept in $JOURNEY"
  # Read back: the dismissal is what status reads.
  isolated "$BIN" star status >"$ROOT/status.json" 2>>"$REPORT" || fail "the read-back star status failed"
  [ "$(jq -r .stage "$ROOT/status.json")" = dismissed ] || fail "a dismissed request reads back as: $(cat "$ROOT/status.json")"

  # Setup: a file where the state directory belongs.
  echo "not a directory" >"$ROOT/blocker"
  export XDG_STATE_HOME="$ROOT/blocker"
  run 1 star dismiss
  # The runtime's typed StorageError names its own reason and fix, which the
  # refusal quotes and defers to: those words are the hole.
  said "Error: dismissing the GitHub star request kept in $ROOT/blocker/$OWN_ID/onboarding.json: the onboarding runtime could not keep the request's journey state, for the reason its answer below names; observed: $ROOT/blocker/$OWN_ID/onboarding.json (not inspectable (NotADirectory)); its directory $ROOT/blocker/$OWN_ID (not inspectable (NotADirectory)); XDG_STATE_HOME $ROOT/blocker; HOME $ROOT/home; USER $USER; the runtime answered: " \
    "; fix: do what the runtime's answer names for its reason; a file that holds no journey state is set aside by \`$OWN_PROGRAM star reset\`"
  [ "$(cat "$ROOT/blocker")" = "not a directory" ] || fail "the file standing in the way was changed"
  export XDG_STATE_HOME="$ROOT/home/.local/state"
  passed star_dismiss_stops_the_request_until_a_reset
}

star_reset_counts_from_zero() {
  # Setup: a dismissed request.
  isolated "$BIN" star dismiss >>"$REPORT" 2>&1 || fail "the setup's star dismiss failed"
  run 0 star reset
  [ "$(echo "$out" | jq -r '[.stage, .actions] | join(" ")')" = "counting 0" ] || fail "star reset did not count from zero: $out"
  [ -z "$err" ] || fail "a reset of a journey it reads said: $err"

  # Setup: a journey file that holds no journey.
  garble
  run 0 star reset
  [ "$(stage .stage)" = counting ] || fail "a reset over a garbled journey file did not count from zero: $out"
  set -- "$JOURNEY".unreadable-*
  [ -f "$1" ] || fail "the garbled journey file was not set aside beside itself"
  [ "$(cat "$1")" = garbage ] || fail "the file set aside does not keep what it held"
  said "${OWN_ID}: $JOURNEY held no journey state; it was set aside as $1 and the count starts from zero"

  # Setup: a count the runtime does not read.
  miscount
  run 0 star reset
  [ "$(echo "$out" | jq -r '[.stage, .actions] | join(" ")')" = "counting 0" ] || fail "star reset did not count from zero: $out"
  [ "$(jq '[.progress[].answers[]] | length' "$JOURNEY")" = 0 ] || fail "the reset kept the count it could not read in $JOURNEY"
  passed star_reset_counts_from_zero
}

request_star_status_answers_its_document() {
  request star/status '{}'
  [ "$status" -eq 0 ] || fail "request star/status did not complete: $result"
  [ "$(echo "$result" | jq -r .json.stage)" = counting ] || fail "request star/status reads: $result"

  # Setup: a count the runtime does not read.
  miscount
  request star/status '{}'
  [ "$(echo "$result" | jq -r .json.cause.id)" = journey-invalid ] || fail "the request was not refused as journey-invalid: $result"
  # Setup: back to a journey the next test starts from.
  isolated "$BIN" star reset >>"$REPORT" 2>&1 || fail "the setup's star reset failed"
  passed request_star_status_answers_its_document
}

request_star_dismiss_answers_its_document() {
  request star/dismiss '{}'
  [ "$status" -eq 0 ] || fail "request star/dismiss did not complete: $result"
  [ "$(echo "$result" | jq -r .json.stage)" = dismissed ] || fail "request star/dismiss did not dismiss the request: $result"

  export XDG_STATE_HOME="$ROOT/blocker"
  request star/dismiss '{}'
  [ "$(echo "$result" | jq -r .json.cause.id)" = journey-storage ] \
    || fail "the request was not refused as journey-storage: $result"
  [ "$(cat "$ROOT/blocker")" = "not a directory" ] || fail "the file standing in the way was changed"
  export XDG_STATE_HOME="$ROOT/home/.local/state"
  passed request_star_dismiss_answers_its_document
}

request_star_reset_answers_its_document() {
  request star/reset '{}'
  [ "$status" -eq 0 ] || fail "request star/reset did not complete: $result"
  [ "$(echo "$result" | jq -r .json.stage)" = counting ] || fail "request star/reset did not count from zero: $result"
  passed request_star_reset_answers_its_document
}

star_status_says_where_the_request_stands
star_dismiss_stops_the_request_until_a_reset
star_reset_counts_from_zero
request_star_status_answers_its_document
request_star_dismiss_answers_its_document
request_star_reset_answers_its_document

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
