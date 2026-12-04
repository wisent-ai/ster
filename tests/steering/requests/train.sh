#!/bin/sh
# Real test of the program's `request vector/train` (docs/guide/desktop-requests.md)
# through the built binary on the four-layer fixture: the body on standard
# input names the model, the example pairs and the artifact to write; the
# request streams the pairs it reads as log events and ends in a completed
# result whose summary describes the artifact it wrote, byte for byte the
# file the program's `vector train` writes from the same inputs. A body that names no
# model, no pairs or no output, or holds a field of another type, is refused
# (status 2) and writes nothing. The run's home and fixture are
# tests/runtime/harness.sh's.
#
# Usage: tests/steering/requests/train.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-train . "$(dirname "$0")/../../runtime/harness.sh"
PAIRS="$PWD/docs/examples/pairs.json"
unwritten() {
  [ ! -e "$ROOT/out.json" ] || fail "a refused request wrote $ROOT/out.json"
}

a_direction_is_trained_and_written() {
  artifact="$ROOT/request.json"
  request vector/train "{\"model\":\"$MODEL\",\"pairs\":\"$PAIRS\",\"output\":\"$artifact\",\"layers\":\"1,2\"}"
  [ "$status" -eq 0 ] || fail "vector/train did not complete: $out"
  echo "$out" | jq -e -s 'any(.[]; .type == "log" and .chunk == "reading pair 1/8\n")' >/dev/null \
    || fail "the request streamed no progress of the pairs it read: $out"
  [ "$(jq -r '[.model, .trait_name, .method, .precision, .hidden_size] | join(" ")' "$artifact")" = "$MODEL calm caa f32 64" ] \
    || fail "the written artifact describes another fit: $(jq -c 'del(.vectors)' "$artifact")"
  [ "$(jq -c '[.vectors[] | [.layer, (.values | length)]]' "$artifact")" = "[[1,64],[2,64]]" ] \
    || fail "the written artifact holds other layers than 1 and 2 at width 64"
  [ "$(echo "$result" | jq -c '[.json.artifact.layers[] | [.layer, .width]]')" = "[[1,64],[2,64]]" ] \
    || fail "the result describes other layers than the artifact holds: $result"
  answered=$(echo "$result" | jq -cS .json)
  run 0 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/cli.json" --layers 1,2
  cmp -s "$artifact" "$ROOT/cli.json" || fail "the request wrote another artifact than ${OWN_ID} vector train"
  [ "$answered" = "$(echo "$out" | jq -cS .)" ] || fail "the request's summary is not the one ${OWN_ID} vector train prints: $answered"
  passed a_direction_is_trained_and_written
}

a_request_without_a_model_is_refused() {
  request vector/train "{\"pairs\":\"$PAIRS\",\"output\":\"$ROOT/out.json\"}"
  refused 2 field-blank "checking the vector/train request: vector/train requires a model (a Hugging Face Hub id or a checkpoint directory): the request's model field is absent or blank; observed: model: \"\"; fix: give the request's model field a model (a Hugging Face Hub id or a checkpoint directory), as the command line takes it in --model"
  unwritten
  passed a_request_without_a_model_is_refused
}

a_request_without_pairs_is_refused() {
  request vector/train "{\"model\":\"$MODEL\",\"output\":\"$ROOT/out.json\"}"
  refused 2 field-blank "checking the vector/train request: vector/train requires the path of a pair set: the request's pairs field is absent or blank; observed: pairs: \"\"; fix: give the request's pairs field the path of a pair set, as the command line takes it in --pairs"
  unwritten
  passed a_request_without_pairs_is_refused
}

a_request_with_a_blank_output_is_refused() {
  request vector/train "{\"model\":\"$MODEL\",\"pairs\":\"$PAIRS\",\"output\":\"  \"}"
  refused 2 field-blank "checking the vector/train request: vector/train requires the path the steering artifact is written to: the request's output field is absent or blank; observed: output: \"  \"; fix: give the request's output field the path the steering artifact is written to, as the command line takes it in --output"
  unwritten
  passed a_request_with_a_blank_output_is_refused
}

# serde_json stops at the value it cannot take: the byte after the 1, the
# body's last but one.
layers_of_another_type_are_refused() {
  body="{\"model\":\"$MODEL\",\"pairs\":\"$PAIRS\",\"output\":\"$ROOT/out.json\",\"layers\":1}"
  at=$((${#body} - 1))
  request vector/train "$body"
  refused 2 body-shape "reading the body of request vector/train: request body does not match the operation schema: a field vector/train requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: ${#body} bytes; at line 1, column $at: invalid type: integer \`1\`, expected a string at line 1 column $at; fix: send the body docs/guide/desktop-requests.md gives for vector/train: one JSON object with the fields it names, in camelCase"
  unwritten
  passed layers_of_another_type_are_refused
}

a_direction_is_trained_and_written
a_request_without_a_model_is_refused
a_request_without_pairs_is_refused
a_request_with_a_blank_output_is_refused
layers_of_another_type_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
