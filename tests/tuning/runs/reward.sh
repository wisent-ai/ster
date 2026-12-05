#!/bin/sh
# Real test of how policy optimization's reward fails (`<program>.tune.reward`),
# through `<program> tune grpo` on the four-layer fixture.
#
# What `--reward` says is refused before the policy loads: the runs that
# only read it name a model that does not exist, so a refusal that came
# after the model was looked for would say so instead. A scorer address
# nothing listens at (port 1 of this machine) is refused once the first
# completion is scored, with the retry status 69. A reward artifact whose
# head is the largest f32 in every place scores the fixture's normalized
# residual stream past the f32 range, and the group is refused before a
# policy update.
#
# What a real scorer answers is asked of httpbin.org, which answers every
# POST the run sends: an error status (/status/N), a JSON echo without the
# number (/anything), a body whose Content-Encoding header says gzip and is
# not (/response-headers), and, through a 303 redirect the client follows
# with a GET, a PNG image, its robots.txt, and a JSON document of its
# /base64 page whose score is 1e308, which two conversations sum past the
# largest f64. These runs need the network.
#
# Usage: tests/tuning/runs/reward.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=reward
. "$(dirname "$0")/../harness.sh"

ABSENT="$ROOT/no-such-model"
SCORER="http://[::1]:1/score"
HTTPBIN="https://httpbin.org"
no_adapter() {
  [ ! -e "$ROOT/grpo/adapter.safetensors" ] || fail "a refused run wrote an adapter"
}

a_blank_reward_source_is_refused_before_the_model_loads() {
  tune 2 grpo "$GRPO" --model "$ABSENT" --reward " "
  said "Error: choosing where the reward comes from: group-relative policy optimization requires a reward source; pass length or a reward artifact; observed: --reward \" \""
  unsaid "finding model"
  passed a_blank_reward_source_is_refused_before_the_model_loads
}

a_reward_source_that_names_nothing_is_refused() {
  tune 1 grpo "$GRPO" --model "$ABSENT" --reward "$ROOT/no-such-reward.safetensors"
  said "Error: choosing where the reward comes from: reward source \"$ROOT/no-such-reward.safetensors\" is neither the keyword length nor a file that exists"
  unsaid "finding model"
  passed a_reward_source_that_names_nothing_is_refused
}

a_scorer_without_a_field_is_refused() {
  tune 2 grpo "$GRPO" --model "$ABSENT" --reward "$SCORER"
  said "Error: reading the reward scorer --reward names: reward scorer \"$SCORER\" names no field: end it with #/<json pointer> to the reward, for example #/score"
  passed a_scorer_without_a_field_is_refused
}

a_scorer_field_that_is_no_pointer_is_refused() {
  tune 2 grpo "$GRPO" --model "$ABSENT" --reward "$SCORER#score"
  said "Error: reading the reward scorer --reward names: reward scorer field \"score\" is not a JSON pointer; it starts with /"
  passed a_scorer_field_that_is_no_pointer_is_refused
}

an_empty_scorer_bearer_is_refused() {
  export "${OWN_PREFIX}REWARD_BEARER"=" "
  tune 1 grpo "$GRPO" --model "$ABSENT" --reward "$SCORER#/score"
  unset "${OWN_PREFIX}REWARD_BEARER"
  said "Error: reading ${OWN_PREFIX}REWARD_BEARER for the reward scorer: ${OWN_PREFIX}REWARD_BEARER is present but empty"
  passed an_empty_scorer_bearer_is_refused
}

a_scorer_bearer_that_is_not_text_is_refused() {
  export "${OWN_PREFIX}REWARD_BEARER"="$(printf 'token\377')"
  tune 1 grpo "$GRPO" --model "$ABSENT" --reward "$SCORER#/score"
  unset "${OWN_PREFIX}REWARD_BEARER"
  said "Error: reading ${OWN_PREFIX}REWARD_BEARER for the reward scorer: ${OWN_PREFIX}REWARD_BEARER is not valid Unicode, so it cannot be sent as a header"
  passed a_scorer_bearer_that_is_not_text_is_refused
}

a_scorer_nothing_listens_at_is_refused() {
  tune 69 grpo "$GRPO" --reward "$SCORER#/score"
  said "asking the reward scorer $SCORER for the score of one completion: no answer came from the reward scorer $SCORER: nothing listens there, its name does not resolve, or the connection broke; observed: url: $SCORER; the client's error kind "
  said "fix: start the scorer at $SCORER or name one that answers in --reward, then run again"
  no_adapter
  passed a_scorer_nothing_listens_at_is_refused
}

rewards_that_are_not_finite_are_refused() {
  jq -n --arg model "$MODEL" '{schema_version: 1, product: "'"${OWN_ID}"'", kind: "reward", model: $model,
    model_revision: null, rank: 1, alpha: 1, targets: ["query"], layers: [0], hidden_size: 64,
    train: {chat_template: "off", pair_prompts: false, pair_images: false}}' \
    >"$ROOT/huge.json"
  floats "$ROOT/huge.zeros" 128 "$ZERO"
  floats "$ROOT/huge.head" 64 "$HUGE"
  cat "$ROOT/huge.zeros" "$ROOT/huge.head" >"$ROOT/huge.data"
  safetensors "$ROOT/huge.safetensors" \
    '{"layers.0.query.a":{"dtype":"F32","shape":[1,64],"data_offsets":[0,256]},"layers.0.query.b":{"dtype":"F32","shape":[64,1],"data_offsets":[256,512]},"reward.head":{"dtype":"F32","shape":[1,64],"data_offsets":[512,768]}}' \
    "$ROOT/huge.data"
  run 0 tune inspect "$ROOT/huge.safetensors"
  tune 1 grpo "$GRPO" --reward "$ROOT/huge.safetensors"
  said "summing the rewards of conversation 1 of the 2 sampled for one prompt: the conversation's reward is not a finite number"
  said "; observed: after turn 1: this turn's reward "
  said "; reward source: a reward artifact's head"
  no_adapter
  passed rewards_that_are_not_finite_are_refused
}

# rendered NAME TRAIN: the huge artifact's tensors at $ROOT/NAME.safetensors
# with a sidecar whose training report is TRAIN.
rendered() {
  cp "$ROOT/huge.safetensors" "$ROOT/$1.safetensors"
  jq --argjson train "$2" '.train = $train' "$ROOT/huge.json" >"$ROOT/$1.json"
}

a_reward_artifact_without_its_rendering_is_refused() {
  rendered unrecorded '{"chat_template": "off"}'
  tune 1 grpo "$GRPO" --reward "$ROOT/unrecorded.safetensors"
  said "Error: loading the reward artifact $ROOT/unrecorded.safetensors as the judge: the artifact's training report does not record pair_prompts, so how its pairs were rendered is unknown"
  said "observed: the report's pair_prompts: absent"
  no_adapter
  rendered imageless '{"chat_template": "off", "pair_prompts": false}'
  tune 1 grpo "$GRPO" --reward "$ROOT/imageless.safetensors"
  said "Error: loading the reward artifact $ROOT/imageless.safetensors as the judge: the artifact's training report does not record pair_images"
  said "observed: the report's pair_images: absent"
  no_adapter
  passed a_reward_artifact_without_its_rendering_is_refused
}

# The fixture publishes no chat template, and the artifact says its pairs
# were rendered through one.
a_reward_artifact_whose_template_is_gone_is_refused() {
  rendered templated '{"chat_template": "applied", "pair_prompts": true, "pair_images": false}'
  tune 1 grpo "$GRPO" --reward "$ROOT/templated.safetensors"
  said "Error: loading the reward artifact $ROOT/templated.safetensors as the judge: the reward artifact was trained on pairs its model's chat template rendered, and the model now resolves no template"
  said "observed: chat template when trained: applied; now: absent"
  no_adapter
  passed a_reward_artifact_whose_template_is_gone_is_refused
}

# A prompt set whose second prompt shows an image, judged by the huge
# artifact, whose pairs showed none: refused before an image is read, so
# the fixture, which has no vision tower, never refuses the image itself.
a_text_reward_artifact_is_refused_for_prompts_with_images() {
  printf 'not decoded' >"$ROOT/drawing.png"
  jq -n '{prompts: ["Say hello.", {prompt: "What is drawn?", images: ["drawing.png"]}]}' >"$ROOT/shown.json"
  tune 1 grpo "$GRPO" --prompts "$ROOT/shown.json" --reward "$ROOT/huge.safetensors"
  said "Error: judging the completions of prompt 1 with the reward artifact $ROOT/huge.safetensors: prompt 1 shows 1 image(s), and the reward artifact was trained on pairs without images"
  said "observed: prompt 1: 1 image(s); the artifact's pair_images: false"
  unsaid "vision tower: absent"
  no_adapter
  passed a_text_reward_artifact_is_refused_for_prompts_with_images
}

# The huge artifact's tensors under a report whose pairs showed images:
# the judge says it reads each completion after its prompt's images, is
# not refused for the fixture's text prompts, and scores them as text, so
# the run reaches the head's overflow.
a_reward_artifact_trained_on_images_scores_text_prompts_as_text() {
  rendered pictured '{"chat_template": "off", "pair_prompts": false, "pair_images": true}'
  tune 1 grpo "$GRPO" --reward "$ROOT/pictured.safetensors"
  said "the reward model renders each completion as it was trained: chat template off, as one whole utterance, after its prompt's images"
  said "summing the rewards of conversation 1 of the 2 sampled for one prompt: the conversation's reward is not a finite number"
  unsaid "the reward artifact was trained on pairs without images"
  no_adapter
  passed a_reward_artifact_trained_on_images_scores_text_prompts_as_text
}

# scored EXPECTED URL: the fixture's policy optimized against the scorer
# at URL, its reward read at /score, refused with EXPECTED before an
# adapter is written.
scored() {
  tune "$1" grpo "$GRPO" --reward "$2#/score"
  no_adapter
}

a_scorer_answering_an_error_status_is_refused() {
  URL="$HTTPBIN/status/400"
  scored 1 "$URL"
  said "Error: asking the reward scorer $URL for the score of one completion: the reward scorer $URL answered HTTP 400, which says the request itself is wrong: it takes another body than an object of \`prompt\` and \`text\` or another address; observed: HTTP 400; ${OWN_PREFIX}REWARD_BEARER unset; the scorer's body: ; fix: name in --reward the scorer address that takes an object of \`prompt\` and \`text\`; the scorer's body says what it expected"
  passed a_scorer_answering_an_error_status_is_refused
}

a_scorer_refusing_the_bearer_is_refused() {
  URL="$HTTPBIN/status/401"
  export "${OWN_PREFIX}REWARD_BEARER"=juniper-vale-token
  scored 1 "$URL"
  unset "${OWN_PREFIX}REWARD_BEARER"
  said "Error: asking the reward scorer $URL for the score of one completion: the reward scorer $URL answered HTTP 401: it does not accept the bearer token sent, or wants one and none was sent; observed: HTTP 401; ${OWN_PREFIX}REWARD_BEARER set; the scorer's body: ; fix: set ${OWN_PREFIX}REWARD_BEARER to a token the scorer at $URL accepts, then run again"
  unsaid juniper-vale-token
  passed a_scorer_refusing_the_bearer_is_refused
}

a_scorer_limiting_requests_is_refused() {
  URL="$HTTPBIN/status/429"
  scored 69 "$URL"
  said "Error: asking the reward scorer $URL for the score of one completion: the reward scorer $URL answered HTTP 429: it limits how often it is asked, and this run passed the limit; observed: HTTP 429; the scorer's body: ; fix: run again after a while, or score fewer completions per prompt (--group)"
  passed a_scorer_limiting_requests_is_refused
}

a_scorer_failing_on_its_side_is_refused() {
  URL="$HTTPBIN/status/500"
  scored 69 "$URL"
  said "Error: asking the reward scorer $URL for the score of one completion: the reward scorer $URL answered HTTP 500: it failed on its side, so the request was right and the scorer could not score it; observed: HTTP 500; the scorer's body: ; fix: run again once the scorer at $URL serves; its own log says why it failed"
  passed a_scorer_failing_on_its_side_is_refused
}

a_scorer_answer_that_does_not_decode_is_refused() {
  URL="$HTTPBIN/response-headers?Content-Encoding=gzip"
  scored 69 "$URL"
  said "Error: reading the reward scorer's answer from $URL: the answer could not be read whole: the connection broke off midway, or its body does not decode as the Content-Encoding the scorer declared; observed: url: $URL; error kind InvalidInput; the client answered: invalid gzip header; fix: run again; when it repeats, check that the scorer at $URL finishes its answers and encodes them as its Content-Encoding header says"
  passed a_scorer_answer_that_does_not_decode_is_refused
}

a_scorer_answer_that_is_not_text_is_refused() {
  URL="$HTTPBIN/redirect-to?url=$HTTPBIN/image/png&status_code=303"
  scored 1 "$URL"
  said "Error: reading the reward scorer's answer from $URL: the scorer $URL answered bytes that are not UTF-8 text, and a score is read from a JSON document; observed: url: $URL; reading the answer as UTF-8: invalid utf-8 sequence of 1 bytes from index 0; fix: name a scorer address in --reward that answers a JSON document"
  passed a_scorer_answer_that_is_not_text_is_refused
}

a_scorer_answer_that_is_not_json_is_refused() {
  URL="$HTTPBIN/redirect-to?url=$HTTPBIN/robots.txt&status_code=303"
  scored 1 "$URL"
  # The hole is the answer's size; the answer is httpbin's robots.txt, its two lines.
  said "Error: reading the reward scorer's answer from $URL: the reward scorer $URL answered text that is not JSON, and a score is read from a JSON document; observed: answer (" \
    " bytes): User-agent: *
Disallow: /deny; the JSON reader stopped at line 1, column 1: expected value at line 1 column 1; fix: name a scorer address in --reward that answers a JSON document"
  passed a_scorer_answer_that_is_not_json_is_refused
}

# httpbin echoes the request it was sent, the completion's JSON among it.
a_scorer_answer_without_the_number_is_refused() {
  URL="$HTTPBIN/anything"
  scored 1 "$URL"
  # Between its first and last line the answer is httpbin's echo of the request, its words.
  [ "$(printf '%s\n' "$err" | sed -n 1p)" = "Error: reading the reward scorer's answer from $URL: the reward scorer $URL answered without a number at /score; observed: answer: {" ] \
    || fail "the refusal does not open with the declared sentence: $err"
  [ "$(printf '%s\n' "$err" | sed -n '$p')" = "}; fix: point the #/ fragment of --reward at the number the scorer answers" ] \
    || fail "the refusal does not close with the declared fix: $err"
  passed a_scorer_answer_without_the_number_is_refused
}

# Each of the two conversations scores 1e308, finite; their sum is not.
rewards_too_large_to_average_are_refused() {
  URL="$HTTPBIN/redirect-to?url=$HTTPBIN/base64/eyJzY29yZSI6MWUzMDh9&status_code=303"
  scored 1 "$URL"
  # The hole is the rest of the two rewards as f64 spells 1e308 out.
  said "Error: normalizing the rewards of the group sampled for one prompt: every conversation's reward is finite, and the group's mean or variance is not: the rewards are so large that their sum overflows, or lie so far apart that their squared spread does, so no advantage can be taken from them; the group is refused before a policy update; observed: 2 conversations, rewards 1000000000000000" \
    ": mean inf, variance inf; reward source: an outside scorer; fix: use a reward source whose numbers stay below 1e150, so their squares stay finite: rescale the scorer's answer"
  passed rewards_too_large_to_average_are_refused
}

a_blank_reward_source_is_refused_before_the_model_loads
a_reward_source_that_names_nothing_is_refused
a_scorer_without_a_field_is_refused
a_scorer_field_that_is_no_pointer_is_refused
an_empty_scorer_bearer_is_refused
a_scorer_bearer_that_is_not_text_is_refused
a_scorer_nothing_listens_at_is_refused
rewards_that_are_not_finite_are_refused
a_reward_artifact_without_its_rendering_is_refused
a_reward_artifact_whose_template_is_gone_is_refused
a_text_reward_artifact_is_refused_for_prompts_with_images
a_reward_artifact_trained_on_images_scores_text_prompts_as_text
a_scorer_answering_an_error_status_is_refused
a_scorer_refusing_the_bearer_is_refused
a_scorer_limiting_requests_is_refused
a_scorer_failing_on_its_side_is_refused
a_scorer_answer_that_does_not_decode_is_refused
a_scorer_answer_that_is_not_text_is_refused
a_scorer_answer_that_is_not_json_is_refused
a_scorer_answer_without_the_number_is_refused
rewards_too_large_to_average_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
