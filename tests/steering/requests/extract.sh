#!/bin/sh
# Real test of the program's `request extract` (docs/guide/desktop-requests.md)
# through the built binary on the four-layer fixture: the states of the
# example prompt set at layers 1 and 2 are written where the body says,
# one record per prompt holding a 64-wide state per layer, the prompts it
# reads streamed as log events, and the file is byte for byte the one
# The program's `extract` writes from the same inputs. A body that names no model, no
# prompt set or no output, or holds a field of another type, is refused
# (status 2) and writes nothing. The run's home and fixture are
# tests/runtime/harness.sh's.
#
# Usage: tests/steering/requests/extract.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-extract . "$(dirname "$0")/../../runtime/harness.sh"
PROMPTS="$PWD/docs/examples/prompts.json"
unwritten() {
  [ ! -e "$ROOT/out.json" ] || fail "a refused request wrote $ROOT/out.json"
}

the_states_of_a_prompt_set_are_written() {
  states="$ROOT/request/states.json"
  request extract "{\"model\":\"$MODEL\",\"input\":\"$PROMPTS\",\"output\":\"$states\",\"layers\":\"1,2\"}"
  [ "$status" -eq 0 ] || fail "extract did not complete: $out"
  [ "$(echo "$result" | jq -r .json.path)" = "$states" ] || fail "the result names another file than $states: $result"
  echo "$out" | jq -e -s 'any(.[]; .type == "log" and .chunk == "extracting prompt 1/2\n")' >/dev/null \
    || fail "the request streamed no progress of the prompts it read: $out"
  [ "$(jq -r '[.product, .model, .hidden_size] | join(" ")' "$states")" = "${OWN_ID} $MODEL 64" ] \
    || fail "the written states name another model: $(jq -c 'del(.records)' "$states")"
  [ "$(jq -c '[.records[].prompt]' "$states")" = "$(jq -c .prompts "$PROMPTS")" ] \
    || fail "the written records are not the prompts of $PROMPTS in order"
  jq -e 'all(.records[]; (.layers | keys) == ["1", "2"] and all(.layers[]; length == 64 and all(.[]; type == "number")))' \
    "$states" >/dev/null || fail "a written record holds other layers than 1 and 2, or a state that is not 64 numbers"
  run 0 extract --model "$MODEL" --input "$PROMPTS" --output "$ROOT/cli.json" --layers 1,2
  cmp -s "$states" "$ROOT/cli.json" || fail "the request wrote other states than ${OWN_ID} extract"
  passed the_states_of_a_prompt_set_are_written
}

a_request_without_a_model_is_refused() {
  request extract "{\"input\":\"$PROMPTS\",\"output\":\"$ROOT/out.json\"}"
  refused 2 field-blank "checking the extract request: extract requires a model (a Hugging Face Hub id or a checkpoint directory): the request's model field is absent or blank; observed: model: \"\"; fix: give the request's model field a model (a Hugging Face Hub id or a checkpoint directory), as the command line takes it in --model"
  unwritten
  passed a_request_without_a_model_is_refused
}

a_request_without_a_prompt_set_is_refused() {
  request extract "{\"model\":\"$MODEL\",\"output\":\"$ROOT/out.json\"}"
  refused 2 field-blank "checking the extract request: extract requires the path of a prompt set ({\"prompts\": [...]}): the request's input field is absent or blank; observed: input: \"\"; fix: give the request's input field the path of a prompt set ({\"prompts\": [...]}), as the command line takes it in --input"
  unwritten
  passed a_request_without_a_prompt_set_is_refused
}

a_request_without_an_output_is_refused() {
  request extract "{\"model\":\"$MODEL\",\"input\":\"$PROMPTS\"}"
  refused 2 field-blank "checking the extract request: extract requires the path the activations are written to: the request's output field is absent or blank; observed: output: \"\"; fix: give the request's output field the path the activations are written to, as the command line takes it in --output"
  passed a_request_without_an_output_is_refused
}

# serde_json stops at the value it cannot take: the byte after the 2, the
# body's last but one.
layers_of_another_type_are_refused() {
  body="{\"model\":\"$MODEL\",\"input\":\"$PROMPTS\",\"output\":\"$ROOT/out.json\",\"layers\":2}"
  at=$((${#body} - 1))
  request extract "$body"
  refused 2 body-shape "reading the body of request extract: request body does not match the operation schema: a field extract requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: ${#body} bytes; at line 1, column $at: invalid type: integer \`2\`, expected a string at line 1 column $at; fix: send the body docs/guide/desktop-requests.md gives for extract: one JSON object with the fields it names, in camelCase"
  unwritten
  passed layers_of_another_type_are_refused
}

the_states_of_a_prompt_set_are_written
a_request_without_a_model_is_refused
a_request_without_a_prompt_set_is_refused
a_request_without_an_output_is_refused
layers_of_another_type_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
