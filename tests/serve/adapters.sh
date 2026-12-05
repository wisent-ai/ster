#!/bin/sh
# Real test of adapters served by name (the program's `serve --lora name=path`),
# through the built binary on the four-layer fixture with an adapter `<program>
# tune sft` trains on it:
#
# - a request whose model names the adapter answers as `<program> generate
#   --adapter` does, one naming the served model or anything else as `<program>
#   generate` does, and the adapter's log-probabilities are not the base's;
# - /v1/models lists the adapter beside the served model;
# - a served adapter without its name, and a name given twice or taken by
#   the served model, are refused before the model loads.
#
# Usage: tests/serve/adapters.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=serve-adapters
. "$(dirname "$0")/../tuning/harness.sh"

PORT=$((49152 + ($$ + 5381) % 16000))
PROMPT="describe the sea ."
ABSENT="$ROOT/no-such-model"
GREEDY="--max-new-tokens 6 --temperature 0 --seed 1 --chat-template off"
SERVE="--listen [::1]:$PORT --batch-rows 2 --kv-block-tokens 4 --kv-blocks 64 --max-new-tokens 6 --temperature 0 --seed 1 --max-body-bytes 16384"

sft_adapter calm --learning-rate 0.05 --epochs 3
# shellcheck disable=SC2086
run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --adapter "$ADAPTER"
ADAPTED=$out
# shellcheck disable=SC2086
run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY
PLAIN=$out

# ask METHOD STATUS ROUTE [BODY]: the server's answer to ROUTE, which must
# be STATUS, in $answer; BODY sent as JSON when given.
ask() {
  if [ -n "${4:-}" ]; then
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X "$1" \
      -H 'Content-Type: application/json' --data "$4" "http://[::1]:$PORT$3")
  else
    code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X "$1" "http://[::1]:$PORT$3")
  fi
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X %s %s %s\nstatus: %s\nanswer: %s\n\n' "$1" "$3" "${4:-}" "$code" "$answer" >>"$REPORT"
  [ "$code" = "$2" ] || fail "$1 $3 answered $code, expected $2: $answer"
}

a_served_adapter_without_its_name_is_refused() {
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --lora "$ADAPTER"
  said "Error: reading the served adapter $ADAPTER: a served adapter is the name requests choose it by and its path, name=path, and $ADAPTER names no adapter after an =; observed: --lora $ADAPTER; fix: give each served adapter as name=path, such as --lora calm=calm-adapter.json"
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --lora "=$ADAPTER"
  said "Error: reading the served adapter =$ADAPTER: a served adapter is the name requests choose it by and its path, name=path, and =$ADAPTER names no model before its =; observed: --lora =$ADAPTER; fix: give each served adapter as name=path, such as --lora calm=calm-adapter.json"
  passed a_served_adapter_without_its_name_is_refused
}

a_served_adapter_name_given_twice_is_refused() {
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --lora "calm=$ADAPTER" --lora "calm=$ROOT/other.safetensors"
  said "Error: serving the adapter $ROOT/other.safetensors as calm: calm already names the adapter $ADAPTER, and a request's model must choose one set of weights; observed: --lora calm=$ROOT/other.safetensors; calm is the adapter $ADAPTER; fix: give every served adapter a name of its own, other than the served model's id $ABSENT"
  # shellcheck disable=SC2086
  run 2 serve --model "$ABSENT" $SERVE --lora "$ABSENT=$ADAPTER"
  said "Error: serving the adapter $ADAPTER as $ABSENT: $ABSENT already names the served model, and a request's model must choose one set of weights; observed: --lora $ABSENT=$ADAPTER; $ABSENT is the served model; fix: give every served adapter a name of its own, other than the served model's id $ABSENT"
  passed a_served_adapter_name_given_twice_is_refused
}

a_request_is_answered_under_the_adapter_its_model_names() {
  # shellcheck disable=SC2086
  isolated_exec "$BIN" serve --model "$MODEL" $SERVE --lora "calm=$ADAPTER" >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
  SERVER=$!
  trap 'kill "$SERVER" 2>/dev/null' EXIT
  until grep -q "serving " "$ROOT/serve.err"; do
    kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
    sleep 1
  done
  ask GET 200 /v1/models
  echo "$answer" | jq -e --arg model "$MODEL" '[.data[].id] == [$model, "calm"] and .data[1].parent == $model' >/dev/null \
    || fail "the model list is not the served model and calm over it: $answer"
  ask POST 200 /v1/completions "{\"model\": \"calm\", \"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 0, \"logprobs\": 1}"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$ADAPTED" ] || fail "calm answered otherwise than generate --adapter ($ADAPTED): $answer"
  adapted=$(echo "$answer" | jq -c '.choices[0].logprobs')
  ask POST 200 /v1/completions "{\"model\": \"$MODEL\", \"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 0, \"logprobs\": 1}"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$PLAIN" ] || fail "the served model answered otherwise than generate ($PLAIN): $answer"
  [ "$(echo "$answer" | jq -c '.choices[0].logprobs')" != "$adapted" ] || fail "the adapter's log-probabilities are the base's: $adapted"
  ask POST 200 /v1/completions "{\"model\": \"gpt-4o\", \"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 0}"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$PLAIN" ] || fail "a model no adapter is named for answered otherwise than the served model: $answer"
  kill "$SERVER"
  wait "$SERVER" 2>/dev/null || true
  passed a_request_is_answered_under_the_adapter_its_model_names
}

a_served_adapter_without_its_name_is_refused
a_served_adapter_name_given_twice_is_refused
a_request_is_answered_under_the_adapter_its_model_names

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
