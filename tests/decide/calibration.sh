#!/bin/sh
# Real test of how reading and writing a calibration fails
# (`<program>.decide.calibration`, `<program>.decide.calibrate`) through the built
# binary, on the lettered fixture tests/decide/harness.sh writes.
#
# `<program> calibrate` is checked to fit and write a calibration on two labelled
# examples first, and `<program> decide --calibration` to read it back. Each test
# then names a missing, unreadable or broken calibration, one fitted for
# another model, or an output that cannot be written, and checks the
# declared sentence and exit status.
#
# Usage: tests/decide/calibration.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=calibration . "$(dirname "$0")/harness.sh"

jq '{examples: [(. + {answers: {weather: "calm"}}),
  (.state = "a storm and loud waves" | . + {answers: {weather: "storm", loud: true}})]}' \
  "$ROOT/ok.json" >"$ROOT/examples.json"
CALIBRATE="calibrate --model $MODEL --chat-template off --examples $ROOT/examples.json --ece-bins 10"
# Setup: the calibration every test below reads.
run 0 $CALIBRATE --output "$ROOT/calibration.json"
jq -e '.schema == "'"${OWN_ID}"'-calibration/1" and .temperature > 0' "$ROOT/calibration.json" >/dev/null \
  || fail "calibrate wrote no calibration: $(cat "$ROOT/calibration.json")"
# Read back: decide reads it.
run 0 $DECIDE --request "$ROOT/ok.json" --calibration "$ROOT/calibration.json"
passed "a calibration is fitted, written and read back"

# calibration NAME JQ: a copy of the written calibration through JQ, its path
# in $CALIBRATION.
calibration() {
  CALIBRATION="$ROOT/$1.json"
  jq "$2" "$ROOT/calibration.json" >"$CALIBRATION"
}

a_missing_calibration_is_refused() {
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$ROOT/absent.json"
  said "Error: reading calibration $ROOT/absent.json: no file is there: nothing at $ROOT/absent.json is the calibration named; observed: path: $ROOT/absent.json (absent); its directory $ROOT; the system answered: " \
    "; fix: name a calibration \`$OWN_PROGRAM calibrate --output $ROOT/absent.json\` wrote for this model (\`ls -ln $ROOT\` shows what that directory holds), or leave --calibration out to read raw probabilities"
  passed a_missing_calibration_is_refused
}

a_directory_named_as_the_calibration_is_refused() {
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$ROOT/spec"
  said "Error: reading the calibration $ROOT/spec: $ROOT/spec is a directory, and the calibration is one file; observed: path: $ROOT/spec (a directory, " \
    " bytes, mode " ", owner uid $ME); error kind " "; the system answered: " \
    "; fix: name the file that holds the calibration, not a directory; \`ls -ln $ROOT/spec\` shows what the directory holds"
  passed a_directory_named_as_the_calibration_is_refused
}

a_calibration_that_is_not_json_is_refused() {
  printf 'temperature = 1' >"$ROOT/broken.json"
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$ROOT/broken.json"
  said "Error: reading the calibration $ROOT/broken.json: it is not JSON, and the calibration is the JSON \`$OWN_PROGRAM calibrate --output <file>\` writes: it is another kind of file, or one broken by hand; observed: path: $ROOT/broken.json (a file, 15 bytes, mode " \
    ", owner uid $ME); the JSON reader stopped at line " ", column " ": " \
    "; fix: name the calibration, which is the JSON \`$OWN_PROGRAM calibrate --output <file>\` writes, or repair the JSON of $ROOT/broken.json at line " ", column " ""
  passed a_calibration_that_is_not_json_is_refused
}

a_calibration_of_another_schema_is_refused() {
  calibration old '.schema = "'"${OWN_ID}"'-calibration/0"'
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$CALIBRATION"
  said "Error: reading calibration $CALIBRATION: it declares schema \"${OWN_ID}-calibration/0\", and this $OWN_NAME reads ${OWN_ID}-calibration/1; observed: schema: \"${OWN_ID}-calibration/0\"; fix: fit it again with this $OWN_NAME: \`$OWN_PROGRAM calibrate --examples <labelled.json> --output $CALIBRATION\`"
  passed a_calibration_of_another_schema_is_refused
}

a_calibration_with_a_temperature_of_zero_is_refused() {
  calibration cold '.temperature = 0'
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$CALIBRATION"
  said "Error: reading calibration $CALIBRATION: its temperature is 0, and the logits are divided by it, so only a positive number is a temperature; observed: temperature: 0; fix: fit it again with \`$OWN_PROGRAM calibrate --examples <labelled.json> --output $CALIBRATION\`; a fitted temperature is always positive"
  passed a_calibration_with_a_temperature_of_zero_is_refused
}

a_calibration_for_another_model_is_refused() {
  calibration other '.model = "another/model"'
  run 1 $DECIDE --request "$ROOT/ok.json" --calibration "$CALIBRATION"
  said "Error: applying calibration $CALIBRATION: it was fitted for model another/model, and a temperature fitted on one checkpoint says nothing about another; observed: calibration model: another/model; loaded model: $MODEL; fix: fit a calibration for $MODEL with \`$OWN_PROGRAM calibrate --model $MODEL --examples <labelled.json> --output <file>\`, or name the calibration fitted for it"
  passed a_calibration_for_another_model_is_refused
}

a_calibration_under_a_file_is_refused() {
  run 1 $CALIBRATE --output "$ROOT/ok.json/calibration.json"
  said "Error: creating the directory of the calibration $ROOT/ok.json/calibration.json: the path runs through a file: $ROOT/ok.json is not a directory, so nothing can be created below it; observed: path: $ROOT/ok.json/calibration.json; $ROOT/ok.json: a file, $(wc -c <"$ROOT/ok.json" | tr -d ' ') bytes, mode " \
    ", owner uid $ME; nothing was written; the system answered: " \
    "; fix: name a path that runs through directories only, or move $ROOT/ok.json out of the way"
  passed a_calibration_under_a_file_is_refused
}

a_calibration_in_a_read_only_directory_is_refused() {
  mkdir -p "$ROOT/closed"
  chmod 555 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  run 1 $CALIBRATE --output "$ROOT/closed/calibration.json"
  chmod 755 "$ROOT/closed"  # https://pubs.opengroup.org/onlinepubs/9799919799/utilities/chmod.html
  said "Error: writing the calibration $ROOT/closed/calibration.json: this account may not change $ROOT/closed or $ROOT/closed/calibration.json: their permission bits or owner keep this account out; observed: path: $ROOT/closed/calibration.json (absent); directory $ROOT/closed (a directory, " \
    " bytes, mode 555, owner uid $ME); a calibration that was there may be emptied or cut short; the system answered: " \
    "; fix: give this account write access to $ROOT/closed (\`chmod u+w $ROOT/closed\` as its owner), or name a path in a directory it may write"
  [ ! -e "$ROOT/closed/calibration.json" ] || fail "a calibration was written into the read-only directory"
  passed a_calibration_in_a_read_only_directory_is_refused
}

zero_confidence_bins_are_refused() {
  run 2 calibrate --model "$ROOT/absent-model" --examples "$ROOT/absent.json" \
    --output "$ROOT/never.json" --ece-bins 0
  said "Error: checking the calibration settings: the expected calibration error is measured over equal-width confidence bins, and zero bins measure nothing; observed: --ece-bins 0; fix: give --ece-bins a whole number of 1 or more, such as 10"
  [ ! -e "$ROOT/never.json" ] || fail "a calibration was written with zero bins"
  passed zero_confidence_bins_are_refused
}

a_missing_calibration_is_refused
a_directory_named_as_the_calibration_is_refused
a_calibration_that_is_not_json_is_refused
a_calibration_of_another_schema_is_refused
a_calibration_with_a_temperature_of_zero_is_refused
a_calibration_for_another_model_is_refused
a_calibration_under_a_file_is_refused
a_calibration_in_a_read_only_directory_is_refused
zero_confidence_bins_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
