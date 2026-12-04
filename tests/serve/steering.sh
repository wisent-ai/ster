#!/bin/sh
# Real test of what the program's `serve` answers beyond a plain completion, through
# the built binary on the four-layer fixture, each answer compared with
# what the same binary's program's `generate` draws for the same prompt, seed
# and steering at temperature 0:
#
# - a completion's own `steering` (a hand-written artifact added at a
#   strength, per layer, written out, or none) draws exactly the tokens
#   The program's `generate` draws with the same flags, two differently steered
#   requests sampled side by side included, and its answer says what was
#   applied; a condition that cannot hold leaves it unsteered;
# - a server started with --vector/--strength steers every completion that
#   names no steering of its own, `"steering": {}` samples unsteered, and a
#   weights swap to a model the default steering was not fitted for is
#   refused while the served weights keep answering;
# - default steering fitted for another model stops the server before it
#   listens;
# - `logprobs` answers each drawn token's log-probability and its most
#   likely alternatives, the drawn token the most likely of them at
#   temperature 0, on the chat and the text route;
# - `/v1/embeddings` answers one unit-length embedding per input, equal for
#   equal inputs, and refuses an empty input and a layer past the model;
# - a prompt that begins with the whole key-value blocks of an earlier
#   prompt answers exactly what the program's `generate` answers for it.
#
# Usage: tests/serve/steering.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=serve-steering
. "$(dirname "$0")/../runtime/harness.sh"

# The server serves the fixture with the example chat template, so its
# chat route answers; the program's `generate` reads it with --chat-template off,
# raw text as the text route reads it.
CHAT="$ROOT/chat"
cp -R "$MODEL" "$CHAT"
cp docs/examples/chat-template/tokenizer_config.json "$CHAT/tokenizer_config.json"
# Ports of this run's own among the dynamic ones, so two runs do not meet.
PORT=$((49152 + $$ % 16000))
SERVE="--batch-rows 2 --kv-block-tokens 4 --kv-blocks 64 --max-new-tokens 4 --temperature 0 --seed 1 --max-body-bytes 8192"
BEARER_VARIABLE="${OWN_PREFIX}SERVE_STEERING_BEARER"
BEARER="bearer-of-run-$$"
PROMPT="describe the sea ."

# layered NAME VALUE LAYER...: a steering artifact for FOR (default the
# served fixture) with one vector of 64 values of VALUE at each LAYER.
layered() {
  name=$1
  value=$2
  shift 2
  jq -n --arg model "${FOR:-$CHAT}" --argjson value "$value" --argjson layers "$(printf '%s\n' "$@" | jq -s -c .)" '{schema_version: 1,
    product: "'"${OWN_ID}"'", model: $model, model_revision: null, trait_name: "calm", method: "handmade",
    hidden_size: 64, vectors: [$layers[] | {layer: ., values: [range(64) | $value], train_margin: 0,
    train_accuracy: 0}]}' >"$ROOT/$name.json"
}
layered calm 0.5 1
layered both 0.5 1 2
FOR="$ROOT/elsewhere" layered foreign 0.5 1

# generated ARGS...: the four greedy tokens the program's `generate` draws for the
# prompt read as raw text with ARGS, in $generated.
generated() {
  run 0 generate --model "$CHAT" --chat-template off --prompt "$PROMPT" --max-new-tokens 4 --temperature 0 --seed 1 "$@"
  generated=$out
}

# serving NAME ARGS...: a server of the templated fixture on PORT with
# ARGS, its output under NAME and its pid in $SERVER, once it says it
# listens.
serving() {
  name=$1
  shift
  # shellcheck disable=SC2086
  isolated_exec "$BIN" serve --model "$CHAT" --listen "[::1]:$PORT" $SERVE "$@" >"$ROOT/$name.out" 2>"$ROOT/$name.err" &
  SERVER=$!
  until grep -q "serving " "$ROOT/$name.err"; do
    kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/$name.err")"
    sleep 1
  done
}
SERVER=
trap '[ -z "$SERVER" ] || kill "$SERVER" 2>/dev/null' EXIT

# ask EXPECTED PATH BODY: the server's answer to a POST of BODY to PATH, in
# $answer, its HTTP status required to be EXPECTED.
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
# completion STEERING: the text completion of the prompt under STEERING (a
# JSON value), its text in $text.
completion() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"seed\": 1, \"steering\": $1}"
  text=$(echo "$answer" | jq -r '.choices[0].text')
}

a_default_steering_for_another_model_stops_the_server() {
  # shellcheck disable=SC2086
  run 1 serve --model "$CHAT" --listen "[::1]:$PORT" $SERVE --vector "$ROOT/foreign.json" --strength 4
  said "Error: steering $CHAT with the calm artifact: the artifact was trained for model \"$ROOT/elsewhere\", current model is $CHAT; observed: trained for: \"$ROOT/elsewhere\"; fix: steer the model the artifact was trained for, --model \"$ROOT/elsewhere\", or train a vector for this one with $OWN_PROGRAM vector train"
  passed a_default_steering_for_another_model_stops_the_server
}

a_request_draws_what_generate_draws_under_its_own_steering() {
  generated --vector "$ROOT/calm.json" --strength 40
  completion "{\"vectors\": [{\"vector\": \"$ROOT/calm.json\", \"strength\": 40}]}"
  [ "$text" = "$generated" ] || fail "the steered request answered '$text', ${OWN_ID} generate '$generated'"
  echo "$answer" | jq -e '.steering == {source: "request", applied: true, steer_positions: "all"}' >/dev/null \
    || fail "the answer does not say its own steering was applied: $answer"
  generated --vector "$ROOT/both.json" --strength 1:40
  completion "{\"vectors\": [{\"vector\": \"$ROOT/both.json\", \"layer_strengths\": {\"1\": 40}}]}"
  [ "$text" = "$generated" ] || fail "a per-layer strength answered '$text', ${OWN_ID} generate '$generated'"
  generated --ablate-everywhere "$ROOT/calm.json"
  completion "{\"ablate_everywhere\": [\"$ROOT/calm.json\"]}"
  [ "$text" = "$generated" ] || fail "an ablated request answered '$text', ${OWN_ID} generate '$generated'"
  generated
  completion '{}'
  [ "$text" = "$generated" ] || fail "a request steered by nothing answered '$text', ${OWN_ID} generate '$generated'"
  echo "$answer" | jq -e '.steering.applied == false' >/dev/null || fail "an empty steering says it applied: $answer"
  passed a_request_draws_what_generate_draws_under_its_own_steering
}

two_requests_steered_apart_each_draw_their_own() {
  generated --vector "$ROOT/calm.json" --strength 40
  calm=$generated
  generated --vector "$ROOT/calm.json" --strength -40
  restless=$generated
  [ "$calm" != "$restless" ] || fail "strengths of 40 and -40 drew the same answer, '$calm'"
  curl --silent -X POST -H 'Content-Type: application/json' --output "$ROOT/calm.answer" \
    --data "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"seed\": 1, \"steering\": {\"vectors\": [{\"vector\": \"$ROOT/calm.json\", \"strength\": 40}]}}" \
    "http://[::1]:$PORT/v1/completions" &
  first=$!
  curl --silent -X POST -H 'Content-Type: application/json' --output "$ROOT/restless.answer" \
    --data "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"seed\": 1, \"steering\": {\"vectors\": [{\"vector\": \"$ROOT/calm.json\", \"strength\": -40}]}}" \
    "http://[::1]:$PORT/v1/completions" &
  second=$!
  wait "$first" "$second"
  [ "$(jq -r '.choices[0].text' "$ROOT/calm.answer")" = "$calm" ] \
    || fail "the request at 40 answered $(cat "$ROOT/calm.answer"), ${OWN_ID} generate '$calm'"
  [ "$(jq -r '.choices[0].text' "$ROOT/restless.answer")" = "$restless" ] \
    || fail "the request at -40 answered $(cat "$ROOT/restless.answer"), ${OWN_ID} generate '$restless'"
  passed two_requests_steered_apart_each_draw_their_own
}

a_condition_that_cannot_hold_leaves_the_request_unsteered() {
  generated
  completion "{\"vectors\": [{\"vector\": \"$ROOT/calm.json\", \"strength\": 40}], \"condition\": {\"vector\": \"$ROOT/calm.json\", \"layer\": 1, \"threshold\": 1}}"
  [ "$text" = "$generated" ] || fail "a condition that cannot hold answered '$text', unsteered '$generated'"
  echo "$answer" | jq -e '.steering.applied == false and .steering.condition.holds == false and .steering.condition.threshold == 1' >/dev/null \
    || fail "the answer does not report the condition that did not hold: $answer"
  passed a_condition_that_cannot_hold_leaves_the_request_unsteered
}

a_request_steering_that_does_not_fit_is_refused() {
  ask 400 /v1/completions "{\"prompt\": \"$PROMPT\", \"steering\": {\"vectors\": [{\"vector\": \"$ROOT/foreign.json\", \"strength\": 4}]}}"
  told "steering $CHAT with the calm artifact: the artifact was trained for model \"$ROOT/elsewhere\", current model is $CHAT; observed: trained for: \"$ROOT/elsewhere\"; fix: steer the model the artifact was trained for, --model \"$ROOT/elsewhere\", or train a vector for this one with $OWN_PROGRAM vector train"
  ask 400 /v1/completions "{\"prompt\": \"$PROMPT\", \"steering\": {\"steer_positions\": \"answer\"}}"
  told "reading which passes steering applies to: answer is not a set of positions steering applies to; observed: --steer-positions answer; expected one of all, prompt, generated; fix: give --steer-positions all, prompt or generated"
  body="{\"prompt\": \"$PROMPT\", \"steering\": {\"vectors\": [{\"vector\": \"$ROOT/calm.json\"}]}}"
  ask 400 /v1/completions "$body"
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes: steering.vectors[0] is {\"vector\":\"$ROOT/calm.json\"}, not {\"vector\": path, \"strength\": number} or {\"vector\": path, \"layer_strengths\": {\"layer\": number}}; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"prompt\": text"
  passed a_request_steering_that_does_not_fit_is_refused
}

logprobs_name_each_drawn_token_and_its_alternatives() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 3, \"temperature\": 0, \"seed\": 1, \"logprobs\": 2}"
  echo "$answer" | jq -e '.choices[0].logprobs as $l
    | ($l.tokens | length) == .usage.completion_tokens
    and ($l.token_logprobs | length) == ($l.tokens | length)
    and ($l.text_offset[0] == 0)
    and all(range($l.tokens | length); . as $i
      | ($l.top_logprobs[$i] | length) >= 1
      and ($l.token_logprobs[$i] <= 0)
      and ($l.top_logprobs[$i] | to_entries | max_by(.value) | .value) == $l.token_logprobs[$i])' >/dev/null \
    || fail "a text completion's logprobs do not name each greedy token as its most likely: $answer"
  ask 200 /v1/chat/completions "{\"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 3, \"temperature\": 0, \"seed\": 1, \"logprobs\": true, \"top_logprobs\": 3}"
  echo "$answer" | jq -e '.choices[0].logprobs.content as $c
    | ($c | length) == .usage.completion_tokens
    and all($c[]; (.top_logprobs | length) == 3
      and .top_logprobs[0].logprob == .logprob
      and .top_logprobs[0].token == .token
      and ([.top_logprobs[].logprob] == ([.top_logprobs[].logprob] | sort | reverse))
      and (.bytes | implode) == .token)' >/dev/null \
    || fail "a chat completion's logprobs do not list each greedy token first among its alternatives: $answer"
  body="{\"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"top_logprobs\": 3}"
  ask 400 /v1/chat/completions "$body"
  told "reading a generation request to /v1/chat/completions: the request is not the HTTP request with a JSON object body /v1/chat/completions takes: top_logprobs is 3, and it is read only with logprobs: true; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"messages\": [{\"role\": ..., \"content\": ...}, ...]"
  body="{\"prompt\": \"$PROMPT\", \"logprobs\": 6}"
  ask 400 /v1/completions "$body"
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes: logprobs is 6, not a whole number from 0 to 5; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"prompt\": text"
  passed logprobs_name_each_drawn_token_and_its_alternatives
}

embeddings_are_unit_length_and_equal_for_equal_inputs() {
  ask 200 /v1/embeddings "{\"input\": [\"$PROMPT\", \"$PROMPT\", \"the storm is loud\"]}"
  echo "$answer" | jq -e '.object == "list" and (.data | length) == 3
    and ([.data[].index] == [0, 1, 2])
    and all(.data[]; (.embedding | length) == 64
      and (([.embedding[] | . * .] | add | sqrt) - 1 | fabs) < 0.001)
    and .data[0].embedding == .data[1].embedding
    and .data[0].embedding != .data[2].embedding' >/dev/null \
    || fail "the embeddings are not one unit vector per input, equal for equal inputs: $answer"
  ask 200 /v1/embeddings "{\"input\": \"$PROMPT\", \"layer\": 1}"
  echo "$answer" | jq -e '(.data | length) == 1 and (.data[0].embedding | length) == 64' >/dev/null \
    || fail "a layer's embedding is not one 64-wide vector: $answer"
  ask 400 /v1/embeddings '{"input": [""]}'
  told "reading a generation request to /v1/embeddings: the request is not the HTTP request with a JSON object body /v1/embeddings takes: input 0 is an empty text, which has no state to average; observed: 15 bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"input\": text or [text, ...]"
  ask 400 /v1/embeddings "{\"input\": \"$PROMPT\", \"layer\": 7}"
  told "reading layer 7 of the model: layer 7 is outside the model's 4 layers; observed: layers named: 7; the model has layers 0 to 3; fix: name a layer from 0 to 3, or use the artifact with the model it was trained on"
  passed embeddings_are_unit_length_and_equal_for_equal_inputs
}

a_prompt_sharing_kept_blocks_answers_as_generate_does() {
  # Four-token blocks: the second prompt begins with the first one's two
  # whole blocks and reads only what follows them.
  first="the sea is calm and quiet tonight the"
  second="the sea is calm and quiet tonight waves crash"
  ask 200 /v1/completions "{\"prompt\": \"$first\", \"max_tokens\": 2, \"temperature\": 0, \"seed\": 1}"
  ask 200 /v1/completions "{\"prompt\": \"$second\", \"max_tokens\": 4, \"temperature\": 0, \"seed\": 1}"
  text=$(echo "$answer" | jq -r '.choices[0].text')
  run 0 generate --model "$CHAT" --chat-template off --prompt "$second" --max-new-tokens 4 --temperature 0 --seed 1
  [ "$text" = "$out" ] || fail "a prompt sharing kept blocks answered '$text', ${OWN_ID} generate '$out'"
  passed a_prompt_sharing_kept_blocks_answers_as_generate_does
}

a_server_steers_requests_that_name_no_steering() {
  generated --vector "$ROOT/calm.json" --strength 40
  steered=$generated
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"seed\": 1}"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$steered" ] \
    || fail "the server's default steering answered $answer, ${OWN_ID} generate '$steered'"
  echo "$answer" | jq -e '.steering == {source: "server", applied: true}' >/dev/null \
    || fail "the answer does not say the server's steering was applied: $answer"
  generated
  completion '{}'
  [ "$text" = "$generated" ] || fail "a request opting out of the default steering answered '$text', unsteered '$generated'"
  passed a_server_steers_requests_that_name_no_steering
}

a_swap_the_default_steering_does_not_fit_is_refused() {
  code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X POST -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $BEARER" --data "{\"version\": 1, \"model\": \"$MODEL\"}" "http://[::1]:$PORT/v1/${OWN_ID}/weights")
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X POST /v1/'"${OWN_ID}"'/weights\nstatus: %s\nanswer: %s\n\n' "$code" "$answer" >>"$REPORT"
  [ "$code" = 400 ] || fail "a swap the default steering does not fit answered $code: $answer"
  told "steering $MODEL with the calm artifact: the artifact was trained for model \"$CHAT\", current model is $MODEL; observed: trained for: \"$CHAT\"; fix: steer the model the artifact was trained for, --model \"$CHAT\", or train a vector for this one with $OWN_PROGRAM vector train"
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 1, \"temperature\": 0, \"seed\": 1}"
  echo "$answer" | jq -e --arg model "$CHAT" '.model == $model and .policy_version == 0' >/dev/null \
    || fail "the served weights did not keep answering after the refused swap: $answer"
  passed a_swap_the_default_steering_does_not_fit_is_refused
}

a_default_steering_for_another_model_stops_the_server

serving plain
a_request_draws_what_generate_draws_under_its_own_steering
two_requests_steered_apart_each_draw_their_own
a_condition_that_cannot_hold_leaves_the_request_unsteered
a_request_steering_that_does_not_fit_is_refused
logprobs_name_each_drawn_token_and_its_alternatives
embeddings_are_unit_length_and_equal_for_equal_inputs
a_prompt_sharing_kept_blocks_answers_as_generate_does
kill "$SERVER"
wait "$SERVER" 2>/dev/null || true

export "$BEARER_VARIABLE=$BEARER"
serving steered --vector "$ROOT/calm.json" --strength 40 --weights-token-env "$BEARER_VARIABLE"
a_server_steers_requests_that_name_no_steering
a_swap_the_default_steering_does_not_fit_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
