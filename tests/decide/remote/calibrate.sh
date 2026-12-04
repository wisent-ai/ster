#!/bin/sh
# Real test of the program's `request calibrate` (docs/guide/desktop-requests.md)
# through the built binary, on the lettered fixture tests/decide/harness.sh
# writes: the body on standard input names the model, the labelled examples
# and the calibration to write; the request ends in a completed result whose
# document is the calibration it wrote, byte for byte the file `<program>
# calibrate` writes from the same inputs, and the examples are left as they
# were. A body without eceBins, with zero bins, or without its model,
# examples or output is refused (status 2) and writes nothing.
#
# Usage: tests/decide/remote/calibrate.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=calibrate-request . "$(dirname "$0")/../harness.sh"

jq '{examples: [(. + {answers: {weather: "calm"}}),
  (.state = "a storm and loud waves" | . + {answers: {weather: "storm", loud: true}})]}' \
  "$ROOT/ok.json" >"$ROOT/examples.json"
EXAMPLES=$(cat "$ROOT/examples.json")
# calibrate BODY: the request on stdin; its events in $out, the last in
# $result, its exit status in $status, which must be the result's.
calibrate() {
  set +e  # failure: the exit status is what this case checks: it is kept in status just below, and set -e comes back after it
  out=$(printf '%s' "$1" | isolated "$BIN" request calibrate 2>"$ROOT/stderr")
  status=$?
  set -e
  printf '$ '"${OWN_ID}"' request calibrate <<< %s\nexit: %s\nstdout: %s\n\n' "$1" "$status" "$out" >>"$REPORT"
  result=$(printf '%s\n' "$out" | tail -n 1)
  [ "$(echo "$result" | jq -r .status)" = "$status" ] || fail "${OWN_ID} request calibrate exited $status and its result says otherwise: $result"
}
# refused CAUSE SENTENCE: refused before anything ran, with CAUSE and the
# whole SENTENCE, and no calibration written.
refused() {
  [ "$status" -eq 2 ] || fail "expected status 2, got $status: $out"
  [ "$(echo "$result" | jq -r .json.cause.id)" = "$1" ] || fail "expected cause $1, got: $result"
  [ "$(echo "$result" | jq -r .json.error)" = "$2" ] || fail "expected the refusal '$2', got: $result"
  [ ! -e "$ROOT/never.json" ] || fail "a refused request wrote $ROOT/never.json"
}

a_calibration_is_fitted_and_written() {
  calibrate "{\"model\": \"$MODEL\", \"chatTemplate\": \"off\", \"examples\": \"$ROOT/examples.json\", \"output\": \"$ROOT/request.json\", \"eceBins\": 10}"
  [ "$status" -eq 0 ] || fail "calibrate did not complete: $out"
  jq -e '.schema == "'"${OWN_ID}"'-calibration/1" and .temperature > 0' "$ROOT/request.json" >/dev/null \
    || fail "the request wrote no calibration: $(cat "$ROOT/request.json")"
  [ "$(echo "$result" | jq -S -c .json)" = "$(jq -S -c . "$ROOT/request.json")" ] \
    || fail "the result is not the calibration written: $result"
  [ "$(cat "$ROOT/examples.json")" = "$EXAMPLES" ] || fail "the request changed the examples it read"
  # Read back: the command line fits the same calibration from the same inputs.
  run 0 calibrate --model "$MODEL" --chat-template off --examples "$ROOT/examples.json" --ece-bins 10 --output "$ROOT/cli.json"
  cmp -s "$ROOT/request.json" "$ROOT/cli.json" || fail "the request wrote another calibration than ${OWN_ID} calibrate"
  # Read back: decide reads the calibration the request wrote.
  run 0 $DECIDE --request "$ROOT/ok.json" --calibration "$ROOT/request.json"
  passed a_calibration_is_fitted_and_written
}

a_body_without_bins_is_refused() {
  body="{\"model\": \"$MODEL\", \"examples\": \"$ROOT/examples.json\", \"output\": \"$ROOT/never.json\"}"
  size=$(printf '%s' "$body" | wc -c | tr -d ' ')
  calibrate "$body"
  refused body-shape "reading the body of request calibrate: request body does not match the operation schema: a field calibrate requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: $size bytes; at line 1, column $size: missing field \`eceBins\` at line 1 column $size; fix: send the body docs/guide/desktop-requests.md gives for calibrate: one JSON object with the fields it names, in camelCase"
  passed a_body_without_bins_is_refused
}

a_body_with_zero_bins_is_refused() {
  calibrate "{\"model\": \"$MODEL\", \"examples\": \"$ROOT/examples.json\", \"output\": \"$ROOT/never.json\", \"eceBins\": 0}"
  refused bins-none "checking the calibration settings: the expected calibration error is measured over equal-width confidence bins, and zero bins measure nothing; observed: --ece-bins 0; fix: give --ece-bins a whole number of 1 or more, such as 10"
  passed a_body_with_zero_bins_is_refused
}

a_body_without_its_model_is_refused() {
  calibrate "{\"examples\": \"$ROOT/examples.json\", \"output\": \"$ROOT/never.json\", \"eceBins\": 10}"
  refused field-blank "checking the calibrate request: calibrate requires a model (a Hugging Face Hub id or a checkpoint directory): the request's model field is absent or blank; observed: model: \"\"; fix: give the request's model field a model (a Hugging Face Hub id or a checkpoint directory), as the command line takes it in --model"
  passed a_body_without_its_model_is_refused
}

a_body_without_its_examples_is_refused() {
  calibrate "{\"model\": \"$MODEL\", \"output\": \"$ROOT/never.json\", \"eceBins\": 10}"
  refused field-blank "checking the calibrate request: calibrate requires the path of a labelled example set: the request's examples field is absent or blank; observed: examples: \"\"; fix: give the request's examples field the path of a labelled example set, as the command line takes it in --examples"
  passed a_body_without_its_examples_is_refused
}

a_body_with_a_blank_output_is_refused() {
  calibrate "{\"model\": \"$MODEL\", \"examples\": \"$ROOT/examples.json\", \"output\": \" \", \"eceBins\": 10}"
  refused field-blank "checking the calibrate request: calibrate requires the path the calibration artifact is written to: the request's output field is absent or blank; observed: output: \" \"; fix: give the request's output field the path the calibration artifact is written to, as the command line takes it in --output"
  passed a_body_with_a_blank_output_is_refused
}

a_calibration_is_fitted_and_written
a_body_without_bins_is_refused
a_body_with_zero_bins_is_refused
a_body_without_its_model_is_refused
a_body_without_its_examples_is_refused
a_body_with_a_blank_output_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
