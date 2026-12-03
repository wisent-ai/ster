#!/bin/sh
# Real test of the activation monitor — the program's `generate --monitor`, the
# generate request's `monitor` and the program's `serve`'s `monitor` — through the
# built binary on the four-layer fixture, with a direction `<program> vector
# train` fits at layer 1:
#
# - every answer token is scored once, the least, greatest and mean being
#   those of the scores, and a prompt answered alone, in a prompt set, by
#   the request and by the server is monitored to the same scores;
# - a steered answer is monitored under the steering it was sampled with;
# - a layer the artifact does not carry and a monitor of a streamed answer
#   are refused.
#
# Usage: tests/runtime/monitor.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=monitor
. "$(dirname "$0")/harness.sh"

PAIRS=docs/examples/pairs.json
PROMPT="describe the sea ."
run 0 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/calm.json" --layers 1 --chat-template off
GREEDY="--max-new-tokens 6 --temperature 0 --seed 1 --chat-template off"

# consistent DOCUMENT: the monitor of DOCUMENT names layer 1, a score per
# token, and the least, greatest and mean of those scores.
consistent() {
  printf '%s' "$1" | jq -e '.monitor | .layer == 1 and (.tokens | length) > 0
    and ([.tokens[].index] == [range(.tokens | length)])
    and .min == ([.tokens[].score] | min) and .max == ([.tokens[].score] | max)
    and ((.mean - ([.tokens[].score] | add / length)) | fabs) < 1e-9' >/dev/null \
    || fail "the monitor is not one score per token with their least, greatest and mean: $1"
}

an_answer_is_monitored_token_by_token() {
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --monitor "$ROOT/calm.json" --monitor-layer 1
  ALONE=$out
  consistent "$ALONE"
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY
  [ "$(printf '%s' "$ALONE" | jq -r .model_output)" = "$out" ] || fail "the monitored answer is not the answer generate gives unmonitored: $ALONE"
  passed an_answer_is_monitored_token_by_token
}

a_prompt_set_and_the_request_monitor_as_one_prompt_does() {
  jq -n --arg prompt "$PROMPT" '{prompts: [$prompt, "question : describe the evening lake ."]}' >"$ROOT/prompts.json"
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/answers.json" $GREEDY --monitor "$ROOT/calm.json" --monitor-layer 1
  [ "$(jq -cS '.[0].monitor' "$ROOT/answers.json")" = "$(printf '%s' "$ALONE" | jq -cS .monitor)" ] \
    || fail "the prompt set monitored its first prompt otherwise than the prompt alone: $(cat "$ROOT/answers.json")"
  request generate "{\"model\":\"$MODEL\",\"prompt\":\"$PROMPT\",\"maxNewTokens\":6,\"temperature\":0,\"seed\":1,\"chatTemplate\":\"off\",\"monitor\":{\"vector\":\"$ROOT/calm.json\",\"layer\":1}}"
  [ "$status" -eq 0 ] || fail "the generate request did not complete: $out"
  [ "$(echo "$result" | jq -cS .json.monitor)" = "$(printf '%s' "$ALONE" | jq -cS .monitor)" ] \
    || fail "the request monitored the answer otherwise than the command: $result"
  passed a_prompt_set_and_the_request_monitor_as_one_prompt_does
}

a_steered_answer_is_monitored_under_its_steering() {
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --vector "$ROOT/calm.json" --strength 8 --monitor "$ROOT/calm.json" --monitor-layer 1
  consistent "$out"
  steered=$out
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --vector "$ROOT/calm.json" --strength 8
  [ "$(printf '%s' "$steered" | jq -r .model_output)" = "$out" ] || fail "the monitored steered answer is not the steered answer: $steered"
  passed a_steered_answer_is_monitored_under_its_steering
}

a_layer_the_artifact_lacks_is_refused() {
  # shellcheck disable=SC2086
  run 2 generate --model "$MODEL" --prompt "$PROMPT" $GREEDY --monitor "$ROOT/calm.json" --monitor-layer 2
  said "the artifact carries no vector at layer 2; it carries layers 1"
  passed a_layer_the_artifact_lacks_is_refused
}

PORT=$((49152 + ($$ + 4099) % 16000))
"$BIN" serve --model "$MODEL" --listen "[::1]:$PORT" --batch-rows 2 --kv-block-tokens 4 --kv-blocks 64 \
  --max-new-tokens 6 --temperature 0 --seed 1 --max-body-bytes 8192 >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null' EXIT
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done
ask() {
  code=$(curl --silent --output "$ROOT/answer" --write-out '%{http_code}' -X POST \
    -H 'Content-Type: application/json' --data "$3" "http://[::1]:$PORT$2")
  answer=$(cat "$ROOT/answer")
  printf '$ curl -X POST %s %s\nstatus: %s\nanswer: %s\n\n' "$2" "$3" "$code" "$answer" >>"$REPORT"
  [ "$code" = "$1" ] || fail "POST $2 answered $code, expected $1: $answer"
}

the_server_monitors_as_generate_does() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 0, \"seed\": 1, \"monitor\": {\"vector\": \"$ROOT/calm.json\", \"layer\": 1}}"
  [ "$(echo "$answer" | jq -cS '.choices[0].monitor')" = "$(printf '%s' "$ALONE" | jq -cS .monitor)" ] \
    || fail "the server monitored the answer otherwise than generate: $answer"
  ask 400 /v1/completions "{\"prompt\": \"$PROMPT\", \"stream\": true, \"monitor\": {\"vector\": \"$ROOT/calm.json\", \"layer\": 1}}"
  case "$(echo "$answer" | jq -r .error.message)" in
    *"monitor asks for a monitor of a streamed answer, which is read once the answer is whole"*) ;;
    *) fail "a monitor of a streamed answer was not refused as such: $answer" ;;
  esac
  passed the_server_monitors_as_generate_does
}

an_answer_is_monitored_token_by_token
a_prompt_set_and_the_request_monitor_as_one_prompt_does
a_steered_answer_is_monitored_under_its_steering
a_layer_the_artifact_lacks_is_refused
the_server_monitors_as_generate_does
kill "$SERVER"
wait "$SERVER" 2>/dev/null || true

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
