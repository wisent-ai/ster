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
# (401), and one with it whose version is not above the served one (409).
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
  said "Error: declaring the generation engine: the engine samples at least one continuation per forward pass; observed: --batch-rows 0"
  passed no_batch_row_is_refused_before_the_model_loads
}

an_empty_pool_is_refused_before_the_model_loads() {
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --kv-blocks 0
  said "Error: declaring the generation engine's key-value pool: the key-value pool holds blocks of tokens, so it needs at least one block of at least one token; observed: --kv-block-tokens 4; --kv-blocks 0"
  passed an_empty_pool_is_refused_before_the_model_loads
}

an_address_this_machine_lacks_is_refused() {
  # shellcheck disable=SC2086
  run 1 serve --model "$MODEL" $SERVE --listen 192.0.2.1:8080
  said "Error: listening for generation requests at 192.0.2.1:8080: this machine would not bind the address"
  passed an_address_this_machine_lacks_is_refused
}

a_weights_bearer_variable_left_unset_is_refused() {
  unset "$BEARER_VARIABLE"
  # shellcheck disable=SC2086
  run 1 serve --model "$ABSENT" $SERVE --weights-token-env "$BEARER_VARIABLE"
  said "Error: guarding the weights route with the bearer in $BEARER_VARIABLE: --weights-token-env names $BEARER_VARIABLE, and the environment holds no bearer under it"
  said "observed: --weights-token-env $BEARER_VARIABLE; $BEARER_VARIABLE is unset"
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
# told SENTENCE: the answer's error message holds SENTENCE.
told() {
  case "$(echo "$answer" | jq -r .error.message)" in
    *"$1"*) ;;
    *) fail "expected '$1' in the answer, got: $answer" ;;
  esac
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
  told "answering GET /v1/elsewhere: the server answers POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings, GET /v1/models, POST /v1/${OWN_ID}/sample, POST /v1/${OWN_ID}/score and POST /v1/${OWN_ID}/weights, and nothing else"
  passed an_unknown_route_is_refused
}

a_body_that_is_not_json_is_refused() {
  ask 400 POST /v1/completions 'not json'
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes"
  passed a_body_that_is_not_json_is_refused
}

a_request_for_echo_is_refused() {
  ask 400 POST /v1/completions '{"prompt": "hi", "echo": true}'
  told "echo asks for the prompt repeated in the answer, which this server does not do"
  passed a_request_for_echo_is_refused
}

a_body_past_the_limit_is_refused() {
  long=$(printf '%600s' '' | tr ' ' 'a')
  ask 413 POST /v1/completions "{\"prompt\": \"$long\"}"
  told "its body is"
  told "more than the 512 bytes this server reads"
  passed a_body_past_the_limit_is_refused
}

a_request_no_pool_could_hold_is_refused() {
  # Sixteen blocks of four slots hold 64 keys; 200 tokens need far more.
  ask 400 POST /v1/completions '{"prompt": "describe the sea .", "max_tokens": 200}'
  told "so it could never be admitted"
  passed a_request_no_pool_could_hold_is_refused
}

a_token_past_the_vocabulary_is_refused() {
  # 4294967295 is the largest id a u32 holds, past any fixture's vocabulary.
  ask 400 POST /v1/${OWN_ID}/sample '{"tokens": [4294967295]}'
  told "reading the token ids of a request to /v1/${OWN_ID}/sample: tokens holds id 4294967295 at position 0"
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
  told "replacing the served weights: the request's Authorization header is absent, and only the bearer in $BEARER_VARIABLE may replace the served weights"
  weights 401 "not-$BEARER" "{\"version\": 1, \"model\": \"$CHAT\"}"
  told "the request's Authorization header holds another bearer"
  passed a_weights_request_without_the_bearer_is_refused
}

a_weights_version_not_above_the_served_one_is_refused() {
  weights 409 "$BEARER" "{\"version\": 0, \"model\": \"$CHAT\"}"
  told "replacing the served weights with policy version 0: the served weights are already policy version 0"
  passed a_weights_version_not_above_the_served_one_is_refused
}

no_batch_row_is_refused_before_the_model_loads
an_empty_pool_is_refused_before_the_model_loads
an_address_this_machine_lacks_is_refused
a_weights_bearer_variable_left_unset_is_refused

export "$BEARER_VARIABLE=$BEARER"
# shellcheck disable=SC2086
"$BIN" serve --model "$CHAT" $SERVE --weights-token-env "$BEARER_VARIABLE" >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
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

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
