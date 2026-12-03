#!/bin/sh
# Real test of the program's `request parity` (docs/guide/desktop-requests.md)
# through the built binary on the four-layer fixture (hidden_size 64, 67
# tokens): a parity file whose one record reads 128 tokens against a
# [128, 64] tensor of the fixture's own model.safetensors, as
# tests/steering/vectors/parity.sh compares it, ends in a completed result
# comparing all 128 positions, the report the program's `parity` prints, and leaves
# the parity file and the states as they were. A body that names no model or
# no parity file, or names it with a number, is refused (status 2). The
# run's home and fixture are tests/runtime/harness.sh's.
#
# Usage: tests/steering/requests/parity.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-parity . "$(dirname "$0")/../../runtime/harness.sh"
INPUT="$ROOT/parity.json"
cp "$MODEL/model.safetensors" "$ROOT/states.safetensors"
echo "{\"records\": [{\"tokenIds\": $(jq -nc '[range(128) | . % 67]'), \"hidden\": \"states.safetensors\", \"tensor\": \"model.layers.0.mlp.up_proj.weight\"}]}" >"$INPUT"
cp "$INPUT" "$ROOT/parity.copy.json"

a_reference_is_compared_as_the_cli_compares_it() {
  request parity "{\"model\":\"$MODEL\",\"input\":\"$INPUT\"}"
  [ "$status" -eq 0 ] || fail "parity did not complete: $out"
  [ "$(echo "$result" | jq '.json.records[0].positions')" = 128 ] || fail "the request compared other than 128 positions: $result"
  answered=$(echo "$result" | jq -cS .json)
  run 0 parity --model "$MODEL" --input "$INPUT"
  [ "$answered" = "$(echo "$out" | jq -cS .)" ] || fail "the request's report is not the one ${OWN_ID} parity prints: $answered"
  cmp -s "$INPUT" "$ROOT/parity.copy.json" || fail "comparing changed $INPUT"
  cmp -s "$ROOT/states.safetensors" "$MODEL/model.safetensors" || fail "comparing changed the reference states"
  passed a_reference_is_compared_as_the_cli_compares_it
}

a_request_without_a_model_is_refused() {
  request parity "{\"input\":\"$INPUT\"}"
  refused 2 field-blank "checking the parity request: parity requires a model (a Hugging Face Hub id or a checkpoint directory): the request's model field is absent or blank; observed: model: \"\"; fix: give the request's model field a model (a Hugging Face Hub id or a checkpoint directory), as the command line takes it in --model"
  passed a_request_without_a_model_is_refused
}

a_request_without_a_parity_file_is_refused() {
  request parity "{\"model\":\"$MODEL\"}"
  refused 2 field-blank "checking the parity request: parity requires the path of a parity records file: the request's input field is absent or blank; observed: input: \"\"; fix: give the request's input field the path of a parity records file, as the command line takes it in --input"
  passed a_request_without_a_parity_file_is_refused
}

# serde_json stops at the value it cannot take: the byte after the 1, the
# body's last but one.
a_parity_file_named_by_a_number_is_refused() {
  body="{\"model\":\"$MODEL\",\"input\":1}"
  at=$((${#body} - 1))
  request parity "$body"
  refused 2 body-shape "reading the body of request parity: request body does not match the operation schema: a field parity requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: ${#body} bytes; at line 1, column $at: invalid type: integer \`1\`, expected a string at line 1 column $at; fix: send the body docs/guide/desktop-requests.md gives for parity: one JSON object with the fields it names, in camelCase"
  passed a_parity_file_named_by_a_number_is_refused
}

a_reference_is_compared_as_the_cli_compares_it
a_request_without_a_model_is_refused
a_request_without_a_parity_file_is_refused
a_parity_file_named_by_a_number_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
