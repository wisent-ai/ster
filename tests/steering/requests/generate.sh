#!/bin/sh
# Real test of the program's `request generate` (docs/guide/desktop-requests.md)
# through the built binary on the four-layer fixture: a greedy continuation
# of a prompt, unsteered and steered by an artifact the program's `vector train`
# wrote, ends in a completed result whose text is the one the program's `generate`
# prints for the same model, prompt, budget, temperature and seed, and the
# artifact it read is left as it was. A body that names no model, no prompt,
# a steering part without its artifact, or leaves out the token budget, is
# refused (status 2). The run's home and fixture are
# tests/runtime/harness.sh's.
#
# Usage: tests/steering/requests/generate.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=request-generate . "$(dirname "$0")/../../runtime/harness.sh"
PROMPT="describe the sea ."
VECTOR="$ROOT/calm.json"
run 0 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$VECTOR" --layers 1,2
cp "$VECTOR" "$ROOT/calm.copy.json"

a_prompt_is_continued_as_the_cli_continues_it() {
  request generate "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"maxNewTokens\":4,\"temperature\":0,\"seed\":1}"
  [ "$status" -eq 0 ] || fail "generate did not complete: $out"
  text=$(echo "$result" | jq -r .json.text)
  run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 4 --temperature 0 --seed 1
  [ "$text" = "$out" ] || fail "the request continued '$PROMPT' as '$text', ${OWN_ID} generate as '$out'"
  passed a_prompt_is_continued_as_the_cli_continues_it
}

a_steered_prompt_is_continued_as_the_cli_continues_it() {
  request generate "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"steering\":[{\"vector\":\"$VECTOR\",\"strength\":4}],\"maxNewTokens\":4,\"temperature\":0,\"seed\":1}"
  [ "$status" -eq 0 ] || fail "steered generate did not complete: $out"
  text=$(echo "$result" | jq -r .json.text)
  run 0 generate --model "$MODEL" --prompt "$PROMPT" --vector "$VECTOR" --strength 4 \
    --max-new-tokens 4 --temperature 0 --seed 1
  [ "$text" = "$out" ] || fail "the request steered '$PROMPT' to '$text', ${OWN_ID} generate to '$out'"
  cmp -s "$VECTOR" "$ROOT/calm.copy.json" || fail "steering with $VECTOR changed it"
  passed a_steered_prompt_is_continued_as_the_cli_continues_it
}

a_request_without_a_model_is_refused() {
  request generate "{\"prompt\":\"$PROMPT\",\"maxNewTokens\":1,\"temperature\":0,\"seed\":1}"
  refused 2 field-blank "checking the generate request: generate requires a model (a Hugging Face Hub id or a checkpoint directory): the request's model field is absent or blank; observed: model: \"\"; fix: give the request's model field a model (a Hugging Face Hub id or a checkpoint directory), as the command line takes it in --model"
  passed a_request_without_a_model_is_refused
}

a_request_without_a_prompt_is_refused() {
  request generate "{\"model\":\"$MODEL\",\"maxNewTokens\":1,\"temperature\":0,\"seed\":1}"
  refused 2 field-blank "checking the generate request: generate requires the text the model continues: the request's prompt field is absent or blank; observed: prompt: \"\"; fix: give the request's prompt field the text the model continues, as the command line takes it in --prompt"
  passed a_request_without_a_prompt_is_refused
}

a_steering_part_without_its_artifact_is_refused() {
  request generate "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"steering\":[{\"vector\":\"\",\"strength\":1}],\"maxNewTokens\":1,\"temperature\":0,\"seed\":1}"
  refused 2 field-blank "checking the generate request: generate requires the path of a steering artifact: the request's steering[0].vector field is absent or blank; observed: steering[0].vector: \"\"; fix: give the request's steering[0].vector field the path of a steering artifact, as the command line takes it in --vector"
  passed a_steering_part_without_its_artifact_is_refused
}

# The product assumes no token budget; serde_json names the field it misses once
# the object closes, at the body's last byte.
a_request_without_a_token_budget_is_refused() {
  body="{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"temperature\":0,\"seed\":1}"
  request generate "$body"
  refused 2 body-shape "reading the body of request generate: request body does not match the operation schema: a field generate requires is missing, a field it does not take is present, or a field holds another type or value than it takes; observed: ${#body} bytes; at line 1, column ${#body}: missing field \`maxNewTokens\` at line 1 column ${#body}; fix: send the body docs/guide/desktop-requests.md gives for generate: one JSON object with the fields it names, in camelCase"
  passed a_request_without_a_token_budget_is_refused
}

a_prompt_is_continued_as_the_cli_continues_it
a_steered_prompt_is_continued_as_the_cli_continues_it
a_request_without_a_model_is_refused
a_request_without_a_prompt_is_refused
a_steering_part_without_its_artifact_is_refused
a_request_without_a_token_budget_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
