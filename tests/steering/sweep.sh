#!/bin/sh
# Real test of the program's `vector sweep` (`<program>.vector.sweep`), through the built
# binary on the four-layer fixture, with a direction the program's `vector train`
# fits at layers 1 and 2 swept and read back as its own probe:
#
# - every cell's answers are the ones the program's `generate --prompts` gives at
#   that strength (strength 0 unsteered, a layer alone as layer:strength),
#   and each cell's means are the means of its answers' scores;
# - a sweep of no strength and a layer the artifact does not carry are
#   refused before any weight is read.
#
# Usage: tests/steering/sweep.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-sweep . "$(dirname "$0")/../runtime/harness.sh"
PAIRS=docs/examples/pairs.json
ABSENT="$ROOT/no-such-model"

run 0 vector train --model "$MODEL" --pairs "$PAIRS" --output "$ROOT/calm.json" --layers 1,2 --chat-template off
jq -n '{prompts: ["describe the sea .", "question : describe the evening lake ."]}' >"$ROOT/prompts.json"
GREEDY="--max-new-tokens 5 --temperature 0 --seed 1 --chat-template off"

# generated NAME ARGS...: the prompt set's answers with ARGS, as one JSON list
# of model outputs.
generated() {
  name=$1
  shift
  # shellcheck disable=SC2086
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/$name.json" $GREEDY "$@"
  jq -c '[.[].model_output]' "$ROOT/$name.json"
}

every_cell_answers_as_generate_does() {
  # shellcheck disable=SC2086
  run 0 vector sweep --model "$MODEL" --vector "$ROOT/calm.json" --prompts "$ROOT/prompts.json" --strengths 0,4 \
    --probe "$ROOT/calm.json" --probe-layer 1 $GREEDY
  swept=$out
  printf '%s' "$swept" | jq -e '.prompts == 2 and .probe_layer == 1 and ([.cells[] | [.layer, .strength]] == [[null, 0], [null, 4]])
    and all(.cells[]; ((.mean_probe - ([.answers[].probe] | add / length)) | fabs) < 1e-9
      and ((.mean_nll - ([.answers[].nll] | add / length)) | fabs) < 1e-9)' >/dev/null \
    || fail "the sweep is not two cells, each its answers' means: $swept"
  [ "$(printf '%s' "$swept" | jq -c '[.cells[0].answers[].model_output]')" = "$(generated plain)" ] \
    || fail "strength 0 answered otherwise than unsteered generate: $swept"
  [ "$(printf '%s' "$swept" | jq -c '[.cells[1].answers[].model_output]')" = "$(generated steered --vector "$ROOT/calm.json" --strength 4)" ] \
    || fail "strength 4 answered otherwise than generate at strength 4: $swept"
  passed every_cell_answers_as_generate_does
}

each_layer_is_swept_alone() {
  # shellcheck disable=SC2086
  run 0 vector sweep --model "$MODEL" --vector "$ROOT/calm.json" --prompts "$ROOT/prompts.json" --strengths 4 --layers 1,2 \
    --probe "$ROOT/calm.json" --probe-layer 1 $GREEDY
  swept=$out
  printf '%s' "$swept" | jq -e '[.cells[] | [.layer, .strength]] == [[1, 4], [2, 4]]' >/dev/null \
    || fail "the sweep is not layer 1 and layer 2 at strength 4: $swept"
  [ "$(printf '%s' "$swept" | jq -c '[.cells[1].answers[].model_output]')" = "$(generated layered --vector "$ROOT/calm.json" --strength 2:4)" ] \
    || fail "layer 2 alone answered otherwise than generate at --strength 2:4: $swept"
  passed each_layer_is_swept_alone
}

a_sweep_of_no_strength_is_refused() {
  # shellcheck disable=SC2086
  run 2 vector sweep --model "$ABSENT" --vector "$ROOT/calm.json" --prompts "$ROOT/prompts.json" --strengths "" \
    --probe "$ROOT/calm.json" --probe-layer 1 $GREEDY
  said "Error: sweeping the strengths of $ROOT/calm.json: a sweep answers the prompts at each strength it is given, and it was given none; observed: --strengths \"\"; fix: give the strengths to answer at, comma-separated, such as --strengths 0,2,4,8"
  passed a_sweep_of_no_strength_is_refused
}

a_layer_the_artifact_lacks_is_refused() {
  # shellcheck disable=SC2086
  run 2 vector sweep --model "$ABSENT" --vector "$ROOT/calm.json" --prompts "$ROOT/prompts.json" --strengths 4 --layers 1,3 \
    --probe "$ROOT/calm.json" --probe-layer 1 $GREEDY
  said "Error: sweeping the layers of $ROOT/calm.json: --layers names layer 3, and the artifact carries layers 1, 2, so it steers nothing there; observed: --layers 1,3; the artifact carries 1, 2; fix: give --layers some of 1, 2, or leave it out to steer every layer the artifact carries at once"
  passed a_layer_the_artifact_lacks_is_refused
}

every_cell_answers_as_generate_does
each_layer_is_swept_alone
a_sweep_of_no_strength_is_refused
a_layer_the_artifact_lacks_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
