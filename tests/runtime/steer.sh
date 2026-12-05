#!/bin/sh
# Real test of how steering a loaded model with an artifact fails
# (`<program>.runtime.steer`, `<program>.runtime.layers`), through `<program> generate
# --vector` on the four-layer fixture. The artifacts are written by hand
# with jq, each wrong in one way: trained for another model, at another
# width, or at a layer the fixture lacks; the strengths are refused before
# any vector is added.
#
# Usage: tests/runtime/steer.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steer
. "$(dirname "$0")/harness.sh"

# direction NAME MODEL LAYER WIDTH: a steering artifact for MODEL whose one
# vector, at LAYER, holds WIDTH values of 0.5.
direction() {
  VECTOR="$ROOT/$1.json"
  jq -n --arg model "$2" --argjson layer "$3" --argjson width "$4" '{schema_version: 1,
    product: "'"${OWN_ID}"'", model: $model, model_revision: null, trait_name: "calm", method: "handmade",
    hidden_size: $width, vectors: [{layer: $layer, values: [range($width) | 0.5], train_margin: 0,
    train_accuracy: 0}]}' >"$VECTOR"
}

a_vector_trained_for_the_fixture_steers_it() {
  direction calm "$MODEL" 1 64
  generate 0 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  [ -n "$out" ] || fail "a vector trained for the fixture steered no answer"
  passed a_vector_trained_for_the_fixture_steers_it
}

a_vector_for_another_model_is_refused() {
  direction other "$ROOT/other" 1 64
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: steering $MODEL with the calm artifact: the artifact was trained for model \"$ROOT/other\", current model is $MODEL; observed: trained for: \"$ROOT/other\"; fix: steer the model the artifact was trained for, --model \"$ROOT/other\", or train a vector for this one with $OWN_PROGRAM vector train"
  passed a_vector_for_another_model_is_refused
}

a_vector_of_another_width_is_refused() {
  direction narrow "$MODEL" 1 32
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: steering $MODEL with the calm artifact: artifact width 32 does not match model width 64; observed: artifact hidden_size: 32; model hidden_size: 64; fix: steer the model the artifact was trained for; a vector fits only the width it was trained at"
  passed a_vector_of_another_width_is_refused
}

a_vector_past_the_model_layers_is_refused() {
  direction past "$MODEL" 7 64
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: reading layer 7 of the model: layer 7 is outside the model's 4 layers; observed: layers named: 7; the model has layers 0 to 3; fix: name a layer from 0 to 3, or use the artifact with the model it was trained on"
  passed a_vector_past_the_model_layers_is_refused
}

a_strength_that_is_not_finite_is_refused() {
  direction calm "$MODEL" 1 64
  generate 2 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength inf
  said "Error: scaling the steering vectors: steering strength inf is not finite; observed: --strength inf; fix: give every --strength a finite number, such as 4"
  passed a_strength_that_is_not_finite_is_refused
}

strengths_of_zero_are_refused() {
  direction calm "$MODEL" 1 64
  generate 2 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 0
  said "Error: scaling the steering vectors: every steering strength is zero, so the vectors would steer nothing; observed: --strength 0; fix: give at least one --strength other than zero, or leave --vector out to generate unsteered"
  passed strengths_of_zero_are_refused
}

# layered NAME VALUE LAYER...: a steering artifact for the fixture with one
# vector of 64 values of VALUE at each LAYER.
layered() {
  name=$1
  value=$2
  shift 2
  VECTOR="$ROOT/$name.json"
  jq -n --arg model "$MODEL" --argjson value "$value" --argjson layers "$(printf '%s\n' "$@" | jq -s -c .)" '{schema_version: 1,
    product: "'"${OWN_ID}"'", model: $model, model_revision: null, trait_name: "calm", method: "handmade",
    hidden_size: 64, vectors: [$layers[] | {layer: ., values: [range(64) | $value], train_margin: 0,
    train_accuracy: 0}]}' >"$VECTOR"
}

# answer EXPECTED ARGS...: four greedy tokens of the fixture's answer to the
# sea prompt with ARGS, the answer in $out.
answer() {
  expected=$1
  shift
  run "$expected" generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 4 \
    --temperature 0 --seed 1 "$@"
}

# answered ARGS...: four greedy tokens of the fixture's answer to the sea
# prompt with ARGS, for a test's setup or read-back.
answered() {
  isolated "$BIN" generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 4 \
    --temperature 0 --seed 1 "$@" 2>>"$REPORT" || fail "the answer with $* failed"
}

STRENGTH_FIX="give one number, such as 4, or layer:strength pairs separated by commas, such as 8:4,9:2"

a_strength_that_is_no_number_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength calm
  said "Error: reading the steering strength calm: calm is neither a number nor a list of layer:strength pairs; observed: the part that is not either: calm; fix: $STRENGTH_FIX"
  answer 2 --vector "$VECTOR" --strength 1:4,two:3
  said "Error: reading the steering strength 1:4,two:3: 1:4,two:3 is neither a number nor a list of layer:strength pairs; observed: the part that is not either: two:3; fix: $STRENGTH_FIX"
  passed a_strength_that_is_no_number_is_refused
}

a_strength_for_a_layer_the_artifact_lacks_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 2:3
  said "Error: scaling the calm artifact layer by layer: --strength names layer 2, which the calm artifact carries no vector at; observed: the artifact carries layers 1; fix: name only layers the artifact carries, or give one number to scale every layer it carries"
  passed a_strength_for_a_layer_the_artifact_lacks_is_refused
}

ablating_everywhere_with_several_layers_is_refused() {
  layered calm 0.5 1 2
  answer 2 --ablate-everywhere "$VECTOR"
  said "Error: writing the calm direction out of every layer: --ablate-everywhere takes an artifact of one layer, and the calm artifact carries 2; observed: the artifact carries layers 1, 2; fix: train the direction at one layer (--layers N), or name the artifact with --ablate to write each layer's own direction out at that layer"
  passed ablating_everywhere_with_several_layers_is_refused
}

a_condition_at_a_layer_the_artifact_lacks_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --condition "$VECTOR" --condition-layer 2 --condition-threshold 0.1
  said "Error: reading the condition calm at layer 2: the calm artifact carries no vector at layer 2; observed: the artifact carries layers 1; fix: name one of the layers the condition artifact carries with --condition-layer"
  passed a_condition_at_a_layer_the_artifact_lacks_is_refused
}

a_condition_threshold_past_one_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1.5
  said "Error: reading the condition calm at layer 1: the condition threshold 1.5 is not a cosine similarity from -1 to 1; observed: --condition-threshold 1.5; fix: give a finite --condition-threshold from -1 to 1, such as 0.1"
  passed a_condition_threshold_past_one_is_refused
}

an_unknown_steering_scope_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --steer-positions answer
  said "Error: reading which passes steering applies to: answer is not a set of positions steering applies to; observed: --steer-positions answer; expected one of all, prompt, generated; fix: give --steer-positions all, prompt or generated"
  passed an_unknown_steering_scope_is_refused
}

# The fixture's answers below are compared token for token; each relation
# holds only if the plan does exactly what its flags say.

a_per_layer_strength_scales_only_the_layers_it_names() {
  # Setup: the unsteered answer and the one a strength of 40 at layer 1 gives.
  unsteered=$(answered)
  layered one 0.5 1
  one=$VECTOR
  steered=$(answered --vector "$one" --strength 40)
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 at layer 1 left the fixture's answer as it was: $steered"
  answer 0 --vector "$one" --strength 1:40
  [ "$out" = "$steered" ] || fail "--strength 1:40 answered '$out', --strength 40 answered '$steered'"
  layered two 0.5 1 2
  answer 0 --vector "$VECTOR" --strength 1:40
  [ "$out" = "$steered" ] || fail "--strength 1:40 on an artifact of layers 1 and 2 answered '$out', not the layer-1 answer '$steered'"
  passed a_per_layer_strength_scales_only_the_layers_it_names
}

# first ARGS...: the fixture's first greedy token for the sea prompt with
# ARGS, for a test's setup.
first() {
  isolated "$BIN" generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 \
    "$@" 2>>"$REPORT" || fail "the first token with $* failed"
}

steering_positions_choose_the_passes_steered() {
  layered calm 0.5 1
  # Setup: the unsteered first token and the one steering every pass draws.
  unsteered=$(first)
  steered=$(first --vector "$VECTOR" --strength 40)
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 left the fixture's first token as it was: $steered"
  run 0 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 \
    --vector "$VECTOR" --strength 40 --steer-positions generated
  [ "$out" = "$unsteered" ] || fail "steering only generated tokens drew '$out' as the first token, not the unsteered '$unsteered'"
  run 0 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 \
    --vector "$VECTOR" --strength 40 --steer-positions prompt
  [ "$out" = "$steered" ] || fail "steering only the prompt drew '$out' as the first token, not the steered '$steered'"
  passed steering_positions_choose_the_passes_steered
}

a_direction_and_its_negation_are_written_out_once() {
  layered calm 0.5 1
  calm=$VECTOR
  layered restless -0.5 1
  # Setup: the answer with the direction written out once.
  once=$(answered --ablate "$calm")
  answer 0 --ablate "$calm" --ablate "$calm"
  [ "$out" = "$once" ] || fail "ablating a direction twice answered '$out', once '$once'"
  answer 0 --ablate "$calm" --ablate "$VECTOR"
  [ "$out" = "$once" ] || fail "ablating a direction and its negation answered '$out', the direction alone '$once'"
  passed a_direction_and_its_negation_are_written_out_once
}

# condition_said OUTCOME [BELOW]: the progress line on standard error names the
# condition read at layer 1 against threshold 1 and its OUTCOME; the hole is
# the cosine similarity Candle computes.
condition_said() {
  line=$(printf '%s\n' "$err" | grep '^condition at layer ' || true)
  holed "$line" "condition at layer 1: similarity " " against threshold 1$2, so the answer is $1" \
    || fail "the condition was not said as read: $err"
}

a_condition_decides_whether_the_answer_is_steered() {
  layered calm 0.5 1
  # Setup: the unsteered answer and the one a strength of 40 gives.
  unsteered=$(answered)
  steered=$(answered --vector "$VECTOR" --strength 40)
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 left the fixture's answer as it was: $steered"
  # No cosine similarity is above 1, and every one is at most 1.
  answer 0 --vector "$VECTOR" --strength 40 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1
  [ "$out" = "$unsteered" ] || fail "a condition that cannot hold answered '$out', not the unsteered '$unsteered'"
  condition_said unsteered ""
  answer 0 --vector "$VECTOR" --strength 40 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1 --condition-below
  [ "$out" = "$steered" ] || fail "a condition that always holds answered '$out', not the steered '$steered'"
  condition_said steered " (steering at or below it)"
  passed a_condition_decides_whether_the_answer_is_steered
}

a_prompt_set_records_each_condition() {
  layered calm 0.5 1
  printf '{"prompts": ["describe the sea .", "describe the sea ."]}' >"$ROOT/prompts.json"
  run 0 generate --model "$MODEL" --prompts "$ROOT/prompts.json" --output "$ROOT/answers.json" \
    --max-new-tokens 2 --temperature 0 --seed 1 --vector "$VECTOR" --strength 40 \
    --condition "$VECTOR" --condition-layer 1 --condition-threshold -1 --condition-below
  jq -e 'length == 2 and all(.[]; .condition.layer == 1 and .condition.threshold == -1
    and .condition.below == true and .condition.holds == (.condition.similarity <= -1))' \
    "$ROOT/answers.json" >/dev/null || fail "the answers do not record each prompt's condition: $(cat "$ROOT/answers.json")"
  passed a_prompt_set_records_each_condition
}

a_vector_trained_for_the_fixture_steers_it
a_vector_for_another_model_is_refused
a_vector_of_another_width_is_refused
a_vector_past_the_model_layers_is_refused
a_strength_that_is_not_finite_is_refused
strengths_of_zero_are_refused
a_strength_that_is_no_number_is_refused
a_strength_for_a_layer_the_artifact_lacks_is_refused
ablating_everywhere_with_several_layers_is_refused
a_condition_at_a_layer_the_artifact_lacks_is_refused
a_condition_threshold_past_one_is_refused
an_unknown_steering_scope_is_refused
a_per_layer_strength_scales_only_the_layers_it_names
steering_positions_choose_the_passes_steered
a_direction_and_its_negation_are_written_out_once
a_condition_decides_whether_the_answer_is_steered
a_prompt_set_records_each_condition

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
