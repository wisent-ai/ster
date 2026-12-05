#!/bin/sh
# Real test of how an environment `--environment` names fails
# (`<program>.tune.environment`), and of a run it pays, through the program's `tune grpo`
# on the four-layer fixture.
#
# An address that is no http(s) address is refused before the policy loads.
# An environment nothing listens at (port 1 of this machine) is refused
# after the first assistant turn, with the retry status 69. What a real
# environment answers is asked of httpbin.org, which answers every POST the
# run sends: an error status (/status/N), a JSON echo with none of the
# answer's fields (/anything), a body whose Content-Encoding header says gzip
# and is not (/response-headers), and, through a 303 redirect the client
# follows with a GET, a PNG image, its robots.txt, and JSON documents of its
# /base64 page: an answer without a reward, one that goes on without an
# observation, and one that ends the conversation paying 1. These runs need
# the network.
#
# Usage: tests/tuning/environment/protocol.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=environment
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"
LOCAL="http://[::1]:1/step"
HTTPBIN="https://httpbin.org"
# The run's defaults name --reward, which --environment replaces.
PLAYED=$(echo "$GRPO" | sed 's/ --reward length//')
no_adapter() {
  [ ! -e "$ROOT/grpo/adapter.safetensors" ] || fail "a refused run wrote an adapter"
}
# answered BASE64: the address that answers the JSON document BASE64 spells.
answered() {
  echo "$HTTPBIN/redirect-to?url=$HTTPBIN/base64/$1&status_code=303"
}
# played EXPECTED URL [FLAG VALUE]...: the fixture's policy optimized against
# the environment at URL, exiting EXPECTED.
played() {
  expected=$1
  url=$2
  shift 2
  tune "$expected" grpo "$PLAYED" --environment "$url" "$@"
}

an_environment_that_is_no_address_is_refused() {
  played 2 "ftp://[::1]/step" --model "$ABSENT"
  said "Error: reading the environment --environment names: the environment \"ftp://[::1]/step\" is not an http:// or https:// address, and an environment is asked over HTTP after every assistant turn; observed: --environment \"ftp://[::1]/step\"; fix: give --environment the http(s):// address that takes the conversation as a JSON object of messages, each a [role, text] pair"
  passed an_environment_that_is_no_address_is_refused
}

an_environment_nothing_listens_at_is_refused() {
  played 69 "$LOCAL"
  # The holes are the HTTP client's kind and words for the connection it could not make.
  said "Error: asking the environment $LOCAL for its answer to the conversation so far: no answer came from the environment $LOCAL: nothing listens there, its name does not resolve, or the connection broke; observed: url: $LOCAL; the client's error kind " \
    "; it answered: " \
    "; fix: start the environment at $LOCAL or name one that answers in --environment, then run again"
  no_adapter
  passed an_environment_nothing_listens_at_is_refused
}

an_environment_answering_an_error_status_is_refused() {
  URL="$HTTPBIN/status/400"
  played 1 "$URL"
  # httpbin answers an error status with no body.
  said "Error: asking the environment $URL for its answer to the conversation so far: the environment $URL answered HTTP 400, which says the request itself is wrong: it takes another body than an object of \`messages\` or another address; observed: HTTP 400; ${OWN_PREFIX}REWARD_BEARER unset; the environment's body: ; fix: name in --environment the address that takes an object of \`messages\`; the environment's body says what it expected"
  no_adapter
  passed an_environment_answering_an_error_status_is_refused
}

an_environment_refusing_the_bearer_is_refused() {
  URL="$HTTPBIN/status/401"
  export "${OWN_PREFIX}REWARD_BEARER"=juniper-vale-token
  played 1 "$URL"
  unset "${OWN_PREFIX}REWARD_BEARER"
  said "Error: asking the environment $URL for its answer to the conversation so far: the environment $URL answered HTTP 401: it does not accept the bearer token sent, or wants one and none was sent; observed: HTTP 401; ${OWN_PREFIX}REWARD_BEARER set; the environment's body: ; fix: set ${OWN_PREFIX}REWARD_BEARER to a token the environment at $URL accepts, then run again"
  passed an_environment_refusing_the_bearer_is_refused
}

an_environment_limiting_requests_is_refused() {
  URL="$HTTPBIN/status/429"
  played 69 "$URL"
  said "Error: asking the environment $URL for its answer to the conversation so far: the environment $URL answered HTTP 429: it limits how often it is asked, and this run passed the limit; observed: HTTP 429; the environment's body: ; fix: run again after a while, or play fewer conversations per prompt (--group)"
  passed an_environment_limiting_requests_is_refused
}

an_environment_failing_on_its_side_is_refused() {
  URL="$HTTPBIN/status/500"
  played 69 "$URL"
  said "Error: asking the environment $URL for its answer to the conversation so far: the environment $URL answered HTTP 500: it failed on its side, so the request was right and the environment could not answer it; observed: HTTP 500; the environment's body: ; fix: run again once the environment at $URL serves; its own log says why it failed"
  passed an_environment_failing_on_its_side_is_refused
}

an_environment_answer_that_does_not_decode_is_refused() {
  URL="$HTTPBIN/response-headers?Content-Encoding=gzip"
  played 69 "$URL"
  # The holes are the HTTP client's kind and words for the body it could not decode.
  said "Error: reading the environment's answer from $URL: the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the environment declared; observed: url: $URL; error kind " \
    "; the client answered: " \
    "; fix: run again; when it repeats, check that the environment at $URL finishes its answers and encodes them as its Content-Encoding header says"
  passed an_environment_answer_that_does_not_decode_is_refused
}

an_environment_answer_that_is_not_text_is_refused() {
  URL="$HTTPBIN/redirect-to?url=$HTTPBIN/image/png&status_code=303"
  played 1 "$URL"
  # The hole is the UTF-8 decoder's words for the first byte it could not read.
  said "Error: reading the environment's answer from $URL: the environment $URL answered bytes that are not UTF-8 text, and its answer is read from a JSON document; observed: url: $URL; reading the answer as UTF-8: " \
    "; fix: name an environment in --environment that answers a JSON document"
  passed an_environment_answer_that_is_not_text_is_refused
}

an_environment_answer_that_is_not_json_is_refused() {
  URL="$HTTPBIN/redirect-to?url=$HTTPBIN/robots.txt&status_code=303"
  played 1 "$URL"
  said "Error: reading the environment's answer from $URL: the environment $URL answered text that is not JSON"
  passed an_environment_answer_that_is_not_json_is_refused
}

# httpbin echoes the request it was sent, the conversation among it.
an_environment_answer_of_another_shape_is_refused() {
  URL="$HTTPBIN/anything"
  played 1 "$URL"
  said "Error: reading the environment's answer to assistant turn 1 from $URL: the environment $URL answered without a boolean at /done; observed: answer: {"
  said "\"messages\""
  no_adapter
  passed an_environment_answer_of_another_shape_is_refused
}

# {"observation":null,"done":true}
an_environment_answer_without_a_reward_is_refused() {
  URL=$(answered "eyJvYnNlcnZhdGlvbiI6bnVsbCwiZG9uZSI6dHJ1ZX0%3D")
  played 1 "$URL"
  said "Error: reading the environment's answer to assistant turn 1 from $URL: the environment $URL answered without a number at /reward, and a reward that is missing is not zero; observed: answer: {\"observation\":null,\"done\":true}; fix: have the environment answer the reward the turn it just saw earned as a JSON number at /reward"
  no_adapter
  passed an_environment_answer_without_a_reward_is_refused
}

# {"observation":null,"done":false,"reward":1}
an_environment_going_on_without_an_observation_is_refused() {
  URL=$(answered "eyJvYnNlcnZhdGlvbiI6bnVsbCwiZG9uZSI6ZmFsc2UsInJld2FyZCI6MX0%3D")
  played 1 "$URL" --turns 2
  said "Error: reading the environment's answer to assistant turn 1 from $URL: the environment $URL answered that the conversation goes on (done false) with no observation, so there is no user turn to continue it with; observed: turn 1 of at most 2; answer: {\"observation\":null,\"done\":false,\"reward\":1}; fix: have the environment answer the next user turn as text at /observation whenever done is false, or done true to end the conversation"
  no_adapter
  passed an_environment_going_on_without_an_observation_is_refused
}

# {"observation":null,"done":true,"reward":1}
an_environment_pays_each_turn() {
  URL=$(answered "eyJvYnNlcnZhdGlvbiI6bnVsbCwiZG9uZSI6dHJ1ZSwicmV3YXJkIjoxfQ%3D%3D")
  played 0 "$URL"
  [ -e "$ROOT/grpo/adapter.safetensors" ] || fail "a run the environment paid wrote no adapter"
  jq -e --arg url "$URL" '.train.reward == "environment:" + $url and .train.mean_reward == 1' \
    "$ROOT/grpo/adapter.json" >/dev/null || fail "the report does not name the environment's reward"
  passed an_environment_pays_each_turn
}

an_environment_that_is_no_address_is_refused
an_environment_nothing_listens_at_is_refused
an_environment_answering_an_error_status_is_refused
an_environment_refusing_the_bearer_is_refused
an_environment_limiting_requests_is_refused
an_environment_failing_on_its_side_is_refused
an_environment_answer_that_does_not_decode_is_refused
an_environment_answer_that_is_not_text_is_refused
an_environment_answer_that_is_not_json_is_refused
an_environment_answer_of_another_shape_is_refused
an_environment_answer_without_a_reward_is_refused
an_environment_going_on_without_an_observation_is_refused
an_environment_pays_each_turn

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
