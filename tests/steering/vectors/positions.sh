#!/bin/sh
# Real test of the positions a read keeps (`--position last|mean|
# answer-mean`, `<program>.vector.direction` position-unknown, position-promptless,
# position-pairless), through the built binary on the four-layer fixture:
#
# - over a text of one token, the mean of every position is the last one,
#   so `<program> extract --position mean` writes exactly the states `--position
#   last` writes, and the output records the position;
# - over a longer text they differ, and each is written;
# - an artifact records the position it was fitted at, `vector evaluate`
#   reads its pairs there (an artifact fitted on means scores the same pairs
#   as one fitted on means by evaluate's own read), and `vector optimize
#   --positions` ranks every position beside every layer and method;
# - answer-mean reads each side as the answer to the pair's prompt and is
#   refused for a pair without one and for a prompt set.
#
# Usage: tests/steering/vectors/positions.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-positions . "$(dirname "$0")/../../runtime/harness.sh"

an_unknown_position_is_refused() {
  run 2 vector train --model "$MODEL" --pairs docs/examples/pairs.json --output "$ROOT/none.json" \
    --layers 1 --position first
  said "Error: choosing the positions a read keeps: first is not a position a read keeps; observed: --position first; expected last, mean or answer-mean; fix: give --position last (the last token), mean (every token) or answer-mean (the answer's tokens after a pair's prompt)"
  [ ! -e "$ROOT/none.json" ] || fail "a refused position wrote $ROOT/none.json"
  passed an_unknown_position_is_refused
}

the_mean_of_one_token_is_its_last_state() {
  printf '{"prompts": ["calm"]}' >"$ROOT/one.json"
  run 0 extract --model "$MODEL" --chat-template off --input "$ROOT/one.json" --output "$ROOT/last.json" \
    --layers 1,2 --position last
  run 0 extract --model "$MODEL" --chat-template off --input "$ROOT/one.json" --output "$ROOT/mean.json" \
    --layers 1,2 --position mean
  [ "$(jq -r .position "$ROOT/last.json")" = last ] || fail "the output does not record --position last"
  [ "$(jq -r .position "$ROOT/mean.json")" = mean ] || fail "the output does not record --position mean"
  [ "$(jq -c .records "$ROOT/last.json")" = "$(jq -c .records "$ROOT/mean.json")" ] \
    || fail "the mean over one token differs from its last state"
  passed the_mean_of_one_token_is_its_last_state
}

the_mean_of_a_sentence_is_not_its_last_state() {
  run 0 extract --model "$MODEL" --chat-template off --input docs/examples/prompts.json --output "$ROOT/last.json" \
    --layers 1 --position last
  run 0 extract --model "$MODEL" --chat-template off --input docs/examples/prompts.json --output "$ROOT/mean.json" \
    --layers 1 --position mean
  [ "$(jq -c '.records[0].layers' "$ROOT/last.json")" != "$(jq -c '.records[0].layers' "$ROOT/mean.json")" ] \
    || fail "the mean over a sentence equals its last state"
  jq -e '(.records | length) == 2 and all(.records[]; (.layers["1"] | length) == 64)' "$ROOT/mean.json" >/dev/null \
    || fail "the mean read is not one 64-wide state per prompt: $(cat "$ROOT/mean.json")"
  passed the_mean_of_a_sentence_is_not_its_last_state
}

an_artifact_is_scored_where_it_was_fitted() {
  run 0 vector train --model "$MODEL" --chat-template off --pairs docs/examples/pairs.json \
    --output "$ROOT/mean.${OWN_ID}.json" --layers 1,2 --position mean
  [ "$(jq -r .metadata.position "$ROOT/mean.$OWN_ID.json")" = mean ] \
    || fail "the artifact does not record the position it was fitted at: $(jq -c .metadata "$ROOT/mean.$OWN_ID.json")"
  run 0 vector evaluate --model "$MODEL" --chat-template off --pairs docs/examples/pairs.json --vector "$ROOT/mean.${OWN_ID}.json"
  # Fitted and scored on the same reads, every layer's evaluate accuracy is
  # the training accuracy the artifact records.
  [ "$(echo "$out" | jq -c '[.layers[] | .accuracy]')" = "$(jq -c '[.vectors[] | .train_accuracy]' "$ROOT/mean.$OWN_ID.json")" ] \
    || fail "evaluate did not read the pairs at the artifact's position: $out"
  passed an_artifact_is_scored_where_it_was_fitted
}

optimize_ranks_every_position() {
  run 0 vector optimize --model "$MODEL" --chat-template off --pairs docs/examples/pairs.json \
    --output "$ROOT/chosen.json" --layers 1,2 --holdout 0.5 --positions last,mean
  echo "$out" | jq -e '.selection.candidates as $c
    | ($c | map(.position) | unique) == ["last", "mean"]
    and ($c | length) == 2 * 2 * ([$c[] | .method] | unique | length)
    and ([$c[] | select(.selected)] | length) == 1' >/dev/null \
    || fail "optimize did not rank both positions at both layers: $out"
  chosen=$(echo "$out" | jq -r '.selection.candidates[] | select(.selected) | .position')
  [ "$(jq -r .metadata.position "$ROOT/chosen.json")" = "$chosen" ] \
    || fail "the chosen artifact does not record the chosen position $chosen"
  passed optimize_ranks_every_position
}

answer_mean_without_a_prompt_is_refused() {
  run 1 vector train --model "$MODEL" --chat-template off --pairs docs/examples/pairs.json \
    --output "$ROOT/none.json" --layers 1 --position answer-mean
  said "Error: reading pair 0 at --position answer-mean: answer-mean averages the tokens of each side's answer after the pair's prompt, and pair 0 states no prompt; observed: pair 0: no prompt; fix: give every pair a prompt, or read the sides with --position last or mean"
  passed answer_mean_without_a_prompt_is_refused
}

answer_mean_reads_the_answer_after_the_prompt() {
  jq '.pairs |= map(. + {prompt: "describe the sea ."})' docs/examples/pairs.json >"$ROOT/prompted.json"
  run 0 vector train --model "$MODEL" --chat-template off --pairs "$ROOT/prompted.json" \
    --output "$ROOT/answer.json" --layers 1 --position answer-mean
  run 0 vector train --model "$MODEL" --chat-template off --pairs "$ROOT/prompted.json" \
    --output "$ROOT/whole.json" --layers 1 --position mean
  [ "$(jq -r .metadata.position "$ROOT/answer.json")" = answer-mean ] || fail "the artifact does not record answer-mean"
  [ "$(jq -c '.vectors[0].values' "$ROOT/answer.json")" != "$(jq -c '.vectors[0].values' "$ROOT/whole.json")" ] \
    || fail "the answer's mean is the mean of the side read alone, so the prompt was not read"
  passed answer_mean_reads_the_answer_after_the_prompt
}

answer_mean_on_a_prompt_set_is_refused() {
  run 2 extract --model "$MODEL" --input docs/examples/prompts.json --output "$ROOT/none.json" --position answer-mean
  said "Error: exporting a prompt set's states at --position answer-mean: answer-mean reads the answer after a pair's prompt, and a prompt set holds prompts, not pairs; observed: --position answer-mean on extract; fix: give extract --position last or mean"
  [ ! -e "$ROOT/none.json" ] || fail "a refused extract wrote $ROOT/none.json"
  passed answer_mean_on_a_prompt_set_is_refused
}

an_unknown_position_is_refused
the_mean_of_one_token_is_its_last_state
the_mean_of_a_sentence_is_not_its_last_state
an_artifact_is_scored_where_it_was_fitted
optimize_ranks_every_position
answer_mean_without_a_prompt_is_refused
answer_mean_reads_the_answer_after_the_prompt
answer_mean_on_a_prompt_set_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
