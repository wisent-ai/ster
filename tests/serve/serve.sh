#!/bin/sh
# Real test of how the generation engine (`<program>.runtime.engine`) and `<program>
# serve` (`<program>.serve`) fail, and of a chat request answered, through the
# built binary on the four-layer fixture with the example chat template.
#
# An engine of no rows and a pool of no blocks are refused with exit status 2
# before the model is looked for, and a --weights-token-env naming a variable
# the environment does not hold with exit status 1, also before; an address
# this machine does not have (192.0.2.1, a documentation address no host is
# given) after the model loads, with exit status 1. A server is then started
# on a local port with a weights bearer, and curl sends it a chat request it
# answers, and the requests it refuses with their HTTP status and the refusal
# in the body: a route it does not answer, a body that is not JSON, a request
# for the prompt echoed, a body past --max-body-bytes (413), a request whose
# prompt and max_tokens span more blocks than the whole pool holds, a sample
# of a token id past the vocabulary, a weights request without the bearer
# (401), and one with it whose version is not above the served one (409); a server
# then started without --weights-token-env refuses a weights request with any bearer (403).
#
# Usage: tests/serve/serve.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=serve
. "$(dirname "$0")/../runtime/harness.sh"

ABSENT="$ROOT/no-such-model"
CHAT="$ROOT/chat"
cp -R "$MODEL" "$CHAT"
cp docs/examples/chat-template/tokenizer_config.json "$CHAT/tokenizer_config.json"
# A port of this run's own among the dynamic ones, so two runs do not meet.
PORT=$((49152 + $$ % 16000))
SERVE="--listen [::1]:$PORT --batch-rows 2 --kv-block-tokens 4 --kv-blocks 16 --max-new-tokens 4 --temperature 0 --seed 1 --max-body-bytes 512"
# The variable the server reads its weights bearer from, and the bearer.
BEARER_VARIABLE="${OWN_PREFIX}SERVE_TEST_BEARER"
BEARER="bearer-of-run-$$"

no_batch_row_is_refused_before_the_model_loads() {
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --batch-rows 0
  said "Error: declaring the generation engine: the engine samples at least one continuation per forward pass; observed: --batch-rows 0; fix: give --batch-rows at least 1"
  passed no_batch_row_is_refused_before_the_model_loads
}

an_empty_pool_is_refused_before_the_model_loads() {
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --kv-blocks 0
  said "Error: declaring the generation engine's key-value pool: the key-value pool holds blocks of tokens, so it needs at least one block of at least one token; observed: --kv-block-tokens 4; --kv-blocks 0; fix: give --kv-block-tokens and --kv-blocks each at least 1"
  passed an_empty_pool_is_refused_before_the_model_loads
}

an_address_this_machine_lacks_is_refused() {
  # shellcheck disable=SC2086
  run 1 serve --model "$MODEL" $SERVE --listen 192.0.2.1:8080
  # The hole is the system's words for the address it would not bind.
  said "Error: listening for generation requests at 192.0.2.1:8080: this machine would not bind the address: it is not one of this machine's, or another program holds its port; observed: --listen 192.0.2.1:8080; the system answered: " \
    "; fix: give --listen an address of this machine with a free port, such as its loopback address and a port nothing else listens on"
  passed an_address_this_machine_lacks_is_refused
}

a_weights_bearer_variable_left_unset_is_refused() {
  unset "$BEARER_VARIABLE"
  # shellcheck disable=SC2086
  run 1 serve --model "$ABSENT" $SERVE --weights-token-env "$BEARER_VARIABLE"
  said "Error: guarding the weights route with the bearer in $BEARER_VARIABLE: --weights-token-env names $BEARER_VARIABLE, and the environment holds no bearer under it, so no request could prove it may replace the served weights; observed: --weights-token-env $BEARER_VARIABLE; $BEARER_VARIABLE is unset; fix: export $BEARER_VARIABLE holding the bearer the trainer sends, or leave --weights-token-env out so every weights request is refused"
  passed a_weights_bearer_variable_left_unset_is_refused
}

# ask EXPECTED METHOD PATH [BODY]: the server's answer to one request, its
# body in $answer, its HTTP status required to be EXPECTED.
ask() {
  expected=$1
  if [ $# -eq 4 ]; then
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X "$2" \
      -H 'Content-Type: application/json' --data "$4" "http://[::1]:$PORT$3")
  else
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X "$2" "http://[::1]:$PORT$3")
  fi
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X %s %s %s\nstatus: %s\nanswer: %s\n\n' "$2" "$3" "${4:-}" "$code" "$answer" >>"$REPORT"
  [ "$code" = "$expected" ] || fail "$2 $3 answered $code, expected $expected: $answer"
}
# told PART...: the answer's error message is the PARTs with one hole between each
# two (`holed`, tests/support/isolated.sh); one PART is it whole.
told() {
  holed "$(echo "$answer" | jq -r .error.message)" "$@" || fail "expected the answer '$*', got: $answer"
}

a_chat_request_is_answered() {
  ask 200 POST /v1/chat/completions '{"messages": [{"role": "user", "content": "describe the sea ."}], "max_tokens": 3, "seed": 5}'
  [ "$(echo "$answer" | jq -r .object)" = chat.completion ] || fail "not a chat completion: $answer"
  [ "$(echo "$answer" | jq -r '.choices[0].message.role')" = assistant ] || fail "no assistant message: $answer"
  [ "$(echo "$answer" | jq -r '.usage.completion_tokens')" -le 3 ] || fail "more tokens than max_tokens: $answer"
  passed a_chat_request_is_answered
}

an_unknown_route_is_refused() {
  ask 404 GET /v1/elsewhere
  told "answering GET /v1/elsewhere: the server answers POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings, GET /v1/models, POST /v1/${OWN_ID}/sample, POST /v1/${OWN_ID}/score and POST /v1/${OWN_ID}/weights, and nothing else; observed: GET /v1/elsewhere; fix: send the request to one of those seven routes"
  passed an_unknown_route_is_refused
}

a_body_that_is_not_json_is_refused() {
  ask 400 POST /v1/completions 'not json'
  # The hole is the JSON reader's words for what it could not read.
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes: " \
    "; observed: 8 bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"prompt\": text"
  passed a_body_that_is_not_json_is_refused
}

a_request_for_echo_is_refused() {
  ask 400 POST /v1/completions '{"prompt": "hi", "echo": true}'
  told "reading a generation request to /v1/completions: echo asks for the prompt repeated in the answer, which this server does not do, and answering without it would not be the answer asked for; observed: echo: true; fix: leave echo out of the request"
  passed a_request_for_echo_is_refused
}

a_body_past_the_limit_is_refused() {
  long=$(printf '%600s' '' | tr ' ' 'a')
  body="{\"prompt\": \"$long\"}"
  bytes=$(printf '%s' "$body" | wc -c | tr -d ' ')
  ask 413 POST /v1/completions "$body"
  told "reading a generation request to /v1/completions: its body is $bytes bytes, more than the 512 bytes this server reads; observed: Content-Length: $bytes; --max-body-bytes 512; fix: send a body of at most 512 bytes, or start the server with a larger --max-body-bytes"
  passed a_body_past_the_limit_is_refused
}

a_request_no_pool_could_hold_is_refused() {
  # Sixteen blocks of four slots hold 64 keys; 200 tokens need far more.
  ask 400 POST /v1/completions '{"prompt": "describe the sea .", "max_tokens": 200}'
  # Four prompt tokens and 200 sampled span 51 blocks of four.
  told "admitting a continuation of 4 prompt tokens to the generation engine: its prompt and its longest continuation span 51 blocks of 4 tokens, and the whole pool holds 16, so it could never be admitted; observed: prompt: 4 tokens; up to 200 sampled; --kv-block-tokens 4; --kv-blocks 16; fix: give --kv-blocks at least 51, larger --kv-block-tokens, or ask for fewer tokens"
  passed a_request_no_pool_could_hold_is_refused
}

a_token_past_the_vocabulary_is_refused() {
  # 4294967295 is the largest id a u32 holds, past any fixture's vocabulary.
  ask 400 POST /v1/${OWN_ID}/sample '{"tokens": [4294967295]}'
  told "reading the token ids of a request to /v1/${OWN_ID}/sample: tokens holds id 4294967295 at position 0, and this model reads ids 0 to 66 in sequences of at most 256 positions; observed: tokens: holds id 4294967295 at position 0; fix: send ids the model's own tokenizer produced, in sequences its context holds"
  passed a_token_past_the_vocabulary_is_refused
}

# weights EXPECTED BEARER BODY: ask, for a weights request sending BEARER
# as its Authorization header, or none when BEARER is empty.
weights() {
  if [ -n "$2" ]; then
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X POST \
      -H 'Content-Type: application/json' -H "Authorization: Bearer $2" --data "$3" "http://[::1]:$PORT/v1/${OWN_ID}/weights")
  else
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X POST \
      -H 'Content-Type: application/json' --data "$3" "http://[::1]:$PORT/v1/${OWN_ID}/weights")
  fi
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X POST /v1/'"${OWN_ID}"'/weights %s\nstatus: %s\nanswer: %s\n\n' "$3" "$code" "$answer" >>"$REPORT"
  [ "$code" = "$1" ] || fail "POST /v1/${OWN_ID}/weights answered $code, expected $1: $answer"
  case "$answer" in
    *"$BEARER"*) fail "the answer echoes the bearer: $answer" ;;
  esac
}

a_weights_request_without_the_bearer_is_refused() {
  weights 401 "" "{\"version\": 1, \"model\": \"$CHAT\"}"
  told "replacing the served weights: the request's Authorization header is absent, and only the bearer in $BEARER_VARIABLE may replace the served weights; observed: Authorization header is absent; fix: send Authorization: Bearer with the value $BEARER_VARIABLE held when the server started"
  weights 401 "not-$BEARER" "{\"version\": 1, \"model\": \"$CHAT\"}"
  told "replacing the served weights: the request's Authorization header holds another bearer, and only the bearer in $BEARER_VARIABLE may replace the served weights; observed: Authorization header holds another bearer; fix: send Authorization: Bearer with the value $BEARER_VARIABLE held when the server started"
  passed a_weights_request_without_the_bearer_is_refused
}

a_weights_version_not_above_the_served_one_is_refused() {
  weights 409 "$BEARER" "{\"version\": 0, \"model\": \"$CHAT\"}"
  told "replacing the served weights with policy version 0: the served weights are already policy version 0, and a replacement must carry a later one, so that every answer's version names one set of weights; observed: version: 0; served: 0; fix: send a version above 0"
  passed a_weights_version_not_above_the_served_one_is_refused
}

# A server started without --weights-token-env: it refuses every weights
# request, whatever bearer it carries. It takes the port of the server above,
# which is stopped first.
a_server_without_a_weights_bearer_refuses_every_weights_request() {
  kill "$SERVER"
  wait "$SERVER" 2>/dev/null || true  # failure: a server ended by a signal exits nonzero, which is what was asked
  unset "$BEARER_VARIABLE"
  # shellcheck disable=SC2086
  isolated_exec "$BIN" serve --model "$CHAT" $SERVE >"$ROOT/unguarded.out" 2>"$ROOT/unguarded.err" &
  SERVER=$!
  until grep -q "serving " "$ROOT/unguarded.err"; do
    kill -0 "$SERVER" 2>/dev/null || fail "the server without a bearer exited before it listened: $(cat "$ROOT/unguarded.err")"
    sleep 1
  done
  weights 403 "$BEARER" "{\"version\": 1, \"model\": \"$CHAT\"}"
  told "replacing the served weights: this server was started without --weights-token-env, so no bearer can prove a request may replace its weights, and it refuses every one; observed: POST /v1/${OWN_ID}/weights; --weights-token-env not given; fix: start the server with --weights-token-env naming a variable that holds the bearer, and send it as Authorization: Bearer"
  passed a_server_without_a_weights_bearer_refuses_every_weights_request
}

no_batch_row_is_refused_before_the_model_loads
an_empty_pool_is_refused_before_the_model_loads
an_address_this_machine_lacks_is_refused
a_weights_bearer_variable_left_unset_is_refused

export "$BEARER_VARIABLE=$BEARER"
# shellcheck disable=SC2086
isolated_exec "$BIN" serve --model "$CHAT" $SERVE --weights-token-env "$BEARER_VARIABLE" >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null' EXIT
# The server says where it serves once it listens; a server that exits
# before saying so has failed, and its output says why.
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done

a_chat_request_is_answered
an_unknown_route_is_refused
a_body_that_is_not_json_is_refused
a_request_for_echo_is_refused
a_body_past_the_limit_is_refused
a_request_no_pool_could_hold_is_refused
a_token_past_the_vocabulary_is_refused
a_weights_request_without_the_bearer_is_refused
a_weights_version_not_above_the_served_one_is_refused
a_server_without_a_weights_bearer_refuses_every_weights_request

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
