#!/bin/sh
# Real test of constrained decoding (`<program>.grammar`) — `<program> generate
# --regex` and `--json-schema`, and the generate request's `regex` — through
# the built binary on the four-layer fixture, whose word-level vocabulary a
# decoder joins with spaces:
#
# - every answer sampled under a pattern, at any seed, is one the pattern
#   matches whole, and ends the moment nothing more can follow;
# - a prompt set and the request answer under a pattern as one prompt does;
# - a schema whose first character no token spells leaves only an end of
#   sequence, so the answer is empty;
# - an unreadable pattern, a schema keyword no mask enforces, a malformed
#   schema and a pattern past the state limit are refused before any
#   weight is read.
#
# Usage: tests/runtime/grammar.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=grammar
. "$(dirname "$0")/harness.sh"

PROMPT="describe the sea ."
ABSENT="$ROOT/no-such-model"
CALM="the (sea|lake) is (calm|still)"
# The fixes the product declares for an unreadable pattern and for a schema keyword no mask enforces.
PATTERN_FIX='write the pattern with literals, ., classes such as [a-z] and [^"], \d \w \s and their capitals, groups (...) and (?:...), |, and the repeats *, +, ? and {n,m}; backreferences and lookaround have no token mask'
SCHEMA_FIX="constrain the answer with type, properties, required, items, minItems, maxItems, enum, const, minLength, maxLength, pattern, anyOf, oneOf and local \$ref, and check what the schema leaves out on the answer; a value of any shape (true, no type, no items, json_object, a tool without parameters) nests as deep as the host declares in ${OWN_PREFIX}JSON_DEPTH"

every_sampled_answer_is_a_match() {
  for seed in 1 2 3 4; do
    run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 1 --seed "$seed" --chat-template off --regex "$CALM"
    printf '%s' "$out" | grep -Eqx "$CALM" || fail "seed $seed answered outside the pattern: $out"
  done
  passed every_sampled_answer_is_a_match
}

an_answer_ends_once_nothing_can_follow() {
  run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --regex "the sea"
  [ "$out" = "the sea" ] || fail "the pattern 'the sea' was answered as '$out'"
  passed an_answer_ends_once_nothing_can_follow
}

a_prompt_set_holds_to_the_pattern() {
  # Setup: the answer the prompt alone is given under the pattern.
  alone=$(isolated "$BIN" generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --regex "$CALM" 2>>"$REPORT") \
    || fail "the prompt alone was not answered"
  jq -n --arg prompt "$PROMPT" '{prompts: [$prompt, "question : describe the evening lake ."]}' >"$ROOT/prompts.json"
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/answers.json" --batch-rows 2 \
    --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --regex "$CALM"
  [ "$(jq -r '.[0].model_output' "$ROOT/answers.json")" = "$alone" ] || fail "the prompt set answered otherwise than the prompt alone: $(cat "$ROOT/answers.json")"
  jq -r '.[1].model_output' "$ROOT/answers.json" | grep -Eqx "$CALM" || fail "the second prompt answered outside the pattern: $(cat "$ROOT/answers.json")"
  passed a_prompt_set_holds_to_the_pattern
}

the_request_holds_to_the_pattern() {
  # Setup: the answer the command gives the prompt under the pattern.
  alone=$(isolated "$BIN" generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --regex "$CALM" 2>>"$REPORT") \
    || fail "the prompt alone was not answered"
  request generate "$(jq -cn --arg model "$MODEL" --arg prompt "$PROMPT" --arg regex "$CALM" \
    '{model: $model, prompt: $prompt, maxNewTokens: 8, temperature: 0, seed: 1, chatTemplate: "off", regex: $regex}')"
  [ "$status" -eq 0 ] || fail "the generate request did not complete: $out"
  [ "$(echo "$result" | jq -r .json.text)" = "$alone" ] || fail "the request answered otherwise than the command: $result"
  passed the_request_holds_to_the_pattern
}

a_schema_the_vocabulary_cannot_spell_ends_at_once() {
  echo '{"type": "object", "properties": {"depth": {"type": "integer"}}, "required": ["depth"]}' >"$ROOT/depth.json"
  run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --json-schema "$ROOT/depth.json"
  [ -z "$out" ] || fail "no token spells {, and the answer was '$out'"
  passed a_schema_the_vocabulary_cannot_spell_ends_at_once
}

an_unreadable_pattern_is_refused() {
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --regex "the (sea"
  said "Error: reading the pattern the (sea: a group is opened and never closed at character 9; observed: the (sea; fix: $PATTERN_FIX"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --regex '(the)\1'
  said "Error: reading the pattern (the)\\1: \\1 is a backreference, a boundary or an escape this compiler does not read at character 8; observed: (the)\\1; fix: $PATTERN_FIX"
  passed an_unreadable_pattern_is_refused
}

a_schema_keyword_without_a_mask_is_refused() {
  echo '{"type": "integer", "minimum": 0}' >"$ROOT/bounded.json"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --json-schema "$ROOT/bounded.json"
  said "Error: reading the JSON schema: minimum at # states a condition no automaton over characters checks, and leaving it unchecked would answer something the schema refuses; observed: #: 0; fix: $SCHEMA_FIX"
  passed a_schema_keyword_without_a_mask_is_refused
}

a_malformed_schema_is_refused() {
  echo '{"type": "string", "enum": "calm"}' >"$ROOT/enum.json"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --json-schema "$ROOT/enum.json"
  said 'Error: reading the JSON schema: #/enum is "calm", and it must be a list of at least one value; observed: #/enum: "calm"; fix: give #/enum as a list of at least one value'
  passed a_malformed_schema_is_refused
}

a_pattern_past_the_state_limit_is_refused() {
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --regex "a{4294967296}"
  said "Error: compiling the grammar a{4294967296}: its repeats unroll to more than 4294967295 states, more than a state index names; observed: more than 4294967295 states; fix: bound the repeats lower, or leave a bound open (* or {n,}) instead of spelling a large one out"
  passed a_pattern_past_the_state_limit_is_refused
}

a_value_of_any_shape_without_a_declared_depth_is_refused() {
  echo '{"type": "array"}' >"$ROOT/untyped.json"
  run 2 generate --model "$ABSENT" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --json-schema "$ROOT/untyped.json"
  said "Error: reading the JSON schema: items at # is a value of any shape, which nests as many arrays or objects deep as ${OWN_PREFIX}JSON_DEPTH declares, and this host declares no depth; observed: #: {\"type\":\"array\"}; fix: $SCHEMA_FIX"
  passed a_value_of_any_shape_without_a_declared_depth_is_refused
}

every_sampled_answer_is_a_match
an_answer_ends_once_nothing_can_follow
a_prompt_set_holds_to_the_pattern
the_request_holds_to_the_pattern
a_schema_the_vocabulary_cannot_spell_ends_at_once
an_unreadable_pattern_is_refused
a_schema_keyword_without_a_mask_is_refused
a_malformed_schema_is_refused
a_pattern_past_the_state_limit_is_refused
a_value_of_any_shape_without_a_declared_depth_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
