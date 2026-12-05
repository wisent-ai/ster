#!/bin/sh
# Real test of the sampling fields the program's `serve` reads beside temperature and
# top_p, through the built binary on the four-layer fixture's text route:
#
# - `logit_bias` of -100 on every token but one draws that one token every
#   step at temperature 0, and on another token another;
# - `presence_penalty` large enough draws no token twice;
# - `top_k: 1` at temperature 1 draws the argmax answer;
# - a bias on a token past the vocabulary, a bias past OpenAI's bounds and a
#   sampling setting out of its range are refused with 400.
#
# Usage: tests/serve/sampling.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=serve-sampling
. "$(dirname "$0")/../runtime/harness.sh"

PORT=$((49152 + ($$ + 7919) % 16000))
PROMPT="describe the sea ."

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
# only TOKEN: a logit_bias object of -100 on every fixture token but TOKEN.
only() {
  jq -n -c --argjson keep "$1" '[range(67) | select(. != $keep) | {key: tostring, value: -100}] | from_entries'
}

isolated_exec "$BIN" serve --model "$MODEL" --listen "[::1]:$PORT" --batch-rows 2 --kv-block-tokens 4 --kv-blocks 64 \
  --max-new-tokens 4 --temperature 0 --seed 1 --max-body-bytes 16384 >"$ROOT/serve.out" 2>"$ROOT/serve.err" &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null' EXIT
until grep -q "serving " "$ROOT/serve.err"; do
  kill -0 "$SERVER" 2>/dev/null || fail "the server exited before it listened: $(cat "$ROOT/serve.err")"
  sleep 1
done

a_bias_leaves_only_the_token_it_spares() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"logprobs\": 0, \"logit_bias\": $(only 10)}"
  first=$(echo "$answer" | jq -c '.choices[0].logprobs.tokens')
  echo "$first" | jq -e 'length == 4 and (unique | length) == 1' >/dev/null \
    || fail "a bias sparing token 10 drew other tokens than one, four times: $answer"
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 4, \"temperature\": 0, \"logprobs\": 0, \"logit_bias\": $(only 11)}"
  second=$(echo "$answer" | jq -c '.choices[0].logprobs.tokens')
  echo "$second" | jq -e 'length == 4 and (unique | length) == 1' >/dev/null \
    || fail "a bias sparing token 11 drew other tokens than one, four times: $answer"
  [ "$first" != "$second" ] || fail "sparing token 10 and sparing token 11 drew the same token: $first"
  passed a_bias_leaves_only_the_token_it_spares
}

a_large_presence_penalty_draws_no_token_twice() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 8, \"temperature\": 0, \"logprobs\": 0, \"presence_penalty\": 1000}"
  echo "$answer" | jq -e '.choices[0].logprobs.tokens | length == (unique | length)' >/dev/null \
    || fail "a presence penalty of 1000 drew a token twice: $answer"
  passed a_large_presence_penalty_draws_no_token_twice
}

a_top_k_of_one_draws_the_argmax_answer() {
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 0, \"seed\": 5}"
  greedy=$(echo "$answer" | jq -r '.choices[0].text')
  ask 200 /v1/completions "{\"prompt\": \"$PROMPT\", \"max_tokens\": 6, \"temperature\": 1, \"seed\": 5, \"top_k\": 1}"
  [ "$(echo "$answer" | jq -r '.choices[0].text')" = "$greedy" ] || fail "top_k 1 drew another answer than the argmax '$greedy': $answer"
  passed a_top_k_of_one_draws_the_argmax_answer
}

a_bias_on_a_token_past_the_vocabulary_is_refused() {
  ask 400 /v1/completions "{\"prompt\": \"$PROMPT\", \"logit_bias\": {\"67\": 5}}"
  told "biasing the logits of the tokens a request names: logit_bias names token 67, and this model's tokens are 0 to 66; observed: logit_bias gives token 67 the bias 5; vocabulary of 67 tokens; fix: name only token ids from 0 to 66 in logit_bias"
  passed a_bias_on_a_token_past_the_vocabulary_is_refused
}

a_bias_past_its_bounds_and_a_setting_out_of_range_are_refused() {
  body="{\"prompt\": \"$PROMPT\", \"logit_bias\": {\"10\": 150}}"
  ask 400 /v1/completions "$body"
  told "reading a generation request to /v1/completions: the request is not the HTTP request with a JSON object body /v1/completions takes: logit_bias gives token 10 150, not a number from -100 to 100; observed: $(printf '%s' "$body" | wc -c | tr -d ' ') bytes of body; fix: send an HTTP/1.1 POST with Content-Length and a JSON object holding \"prompt\": text"
  ask 400 /v1/completions "{\"prompt\": \"$PROMPT\", \"top_k\": 0}"
  told "sampling a continuation: top_k 0 is not a whole number of at least 1, and the sampler takes no other; observed: top_k 0; fix: give top_k 40"
  passed a_bias_past_its_bounds_and_a_setting_out_of_range_are_refused
}

a_bias_leaves_only_the_token_it_spares
a_large_presence_penalty_draws_no_token_twice
a_top_k_of_one_draws_the_argmax_answer
a_bias_on_a_token_past_the_vocabulary_is_refused
a_bias_past_its_bounds_and_a_setting_out_of_range_are_refused
kill "$SERVER"
wait "$SERVER" 2>/dev/null || true

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
