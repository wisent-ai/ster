#!/bin/sh
# Real test of structured output in the program's `serve` — `response_format` and a
# forcing `tool_choice` — through the built binary on the four-layer
# fixture:
#
# - a `regex` format holds every choice to its pattern, at temperature 1 and
#   at 0, where it answers as the program's `generate --regex` does, its finish
#   reason `stop` once the pattern is whole;
# - a `json_schema` format whose first character no token spells answers an
#   empty text;
# - a schema keyword no mask enforces, a format of no known type, a format
#   beside a forcing tool_choice, and a forced function the request does not
#   declare are refused with 400.
#
# Usage: tests/serve/structured.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=serve-structured
. "$(dirname "$0")/../runtime/harness.sh"

PORT=$((49152 + ($$ + 6211) % 16000))
PROMPT="describe the sea ."
CALM="the (sea|lake) is (calm|still)"
TOOLS='[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"harbor": {"type": "string"}}, "required": ["harbor"]}}}]'

ask() {
  code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X POST \
    -H 'Content-Type: application/json' --data "$3" "http://[::1]:$PORT$2")
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X POST %s %s\nstatus: %s\nanswer: %s\n\n' "$2" "$3" "$code" "$answer" >>"$REPORT"
  [ "$code" = "$1" ] || fail "POST $2 answered $code, expected $1: $answer"
}
# told PART...: the answer's error message is the PARTs with one hole between each
# two (`holed`, tests/support/isolated.sh); one PART is it whole.
told() {
  holed "$(echo "$answer" | jq -r .error.message)" "$@" || fail "expected the answer '$*', got: $answer"
}

run 0 generate --model "$MODEL" --prompt "$PROMPT" --max-new-tokens 8 --temperature 0 --seed 1 --chat-template off --regex "$CALM"
GREEDY=$out

isolated_exec "$BIN" serve --model "$MODEL" --listen "[::1]:$PORT" --batch-rows 2 --kv-block-tokens 4 --kv-blocks 64 \
  --max-new-tokens 8 --temperature 0 --seed 1 --max-body-bytes 16384 >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null' EXIT
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done

a_pattern_holds_every_choice() {
  body=$(jq -cn --arg prompt "$PROMPT" --arg pattern "$CALM" \
    '{prompt: $prompt, max_tokens: 8, temperature: 1, seed: 3, n: 4, response_format: {type: "regex", pattern: $pattern}}')
  ask 200 /v1/completions "$body"
  for index in 0 1 2 3; do
    echo "$answer" | jq -r ".choices[$index].text" | grep -Eqx "$CALM" || fail "choice $index answered outside the pattern: $answer"
  done
  echo "$answer" | jq -e '[.choices[].finish_reason] == ["stop", "stop", "stop", "stop"]' >/dev/null \
    || fail "a choice the pattern ended did not finish with stop: $answer"
  body=$(jq -cn --arg prompt "$PROMPT" --arg pattern "$CALM" \
    '{prompt: $prompt, max_tokens: 8, temperature: 0, seed: 1, response_format: {type: "regex", pattern: $pattern}}')
  ask 200 /v1/completions "$body"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$GREEDY" ] || fail "the server answered the pattern otherwise than generate ($GREEDY): $answer"
  passed a_pattern_holds_every_choice
}

a_schema_no_token_begins_answers_nothing() {
  body=$(jq -cn --arg prompt "$PROMPT" \
    '{prompt: $prompt, max_tokens: 8, response_format: {type: "json_schema", json_schema: {name: "depth", schema: {type: "object", properties: {depth: {type: "integer"}}, required: ["depth"]}}}}')
  ask 200 /v1/completions "$body"
  echo "$answer" | jq -e '.choices[0].text == "" and .choices[0].finish_reason == "stop"' >/dev/null \
    || fail "no token spells {, and the answer was not empty: $answer"
  passed a_schema_no_token_begins_answers_nothing
}

a_format_or_a_forced_call_that_cannot_hold_is_refused() {
  body=$(jq -cn --arg prompt "$PROMPT" \
    '{prompt: $prompt, response_format: {type: "json_schema", json_schema: {name: "n", schema: {type: "integer", maximum: 9}}}}')
  ask 400 /v1/completions "$body"
  told "reading the JSON schema: maximum at # states a condition no automaton over characters checks, and leaving it unchecked would answer something the schema refuses; observed: #: 9; fix: constrain the answer with type, properties, required, items, minItems, maxItems, enum, const, minLength, maxLength, pattern, anyOf, oneOf and local \$ref, and check what the schema leaves out on the answer; a value of any shape (true, no type, no items, json_object, a tool without parameters) nests as deep as the host declares in ${OWN_PREFIX}JSON_DEPTH"
  body="{\"prompt\": \"$PROMPT\", \"response_format\": {\"type\": \"yaml\"}}"
  ask 400 /v1/completions "$body"
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes: response_format is {\"type\":\"yaml\"}, not a type of text, json_object, json_schema or regex; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"prompt\": text"
  body=$(jq -cn --argjson tools "$TOOLS" \
    '{messages: [{role: "user", content: "describe the sea ."}], tools: $tools, tool_choice: "required", response_format: {type: "json_object"}}')
  ask 400 /v1/chat/completions "$body"
  told "reading a generation request to /v1/chat/completions: the request is not the HTTP request with a JSON object body /v1/chat/completions takes: response_format and a forcing tool_choice both say what the answer is, and an answer is one or the other; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"messages\": [{\"role\": ..., \"content\": ...}, ...]"
  passed a_format_or_a_forced_call_that_cannot_hold_is_refused
}

a_forced_tool_the_request_lacks_is_refused() {
  body=$(jq -cn --argjson tools "$TOOLS" \
    '{messages: [{role: "user", content: "describe the sea ."}], tools: $tools, tool_choice: {type: "function", function: {name: "tide"}}}')
  ask 400 /v1/chat/completions "$body"
  told "forcing the tool call tide: tool_choice names the function tide, and the request's tools declare weather; observed: tool_choice: tide; tools: weather; fix: name one of the functions the request declares in tools, or declare tide there"
  passed a_forced_tool_the_request_lacks_is_refused
}

a_pattern_holds_every_choice
a_schema_no_token_begins_answers_nothing
a_format_or_a_forced_call_that_cannot_hold_is_refused
a_forced_tool_the_request_lacks_is_refused
kill "$SERVER"
wait "$SERVER" 2>/dev/null || true

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
