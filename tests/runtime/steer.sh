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
direction calm "$MODEL" 1 64
generate 0 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
passed "a vector trained for the fixture steers it"

a_vector_for_another_model_is_refused() {
  direction other "$ROOT/other" 1 64
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: steering $MODEL with the calm artifact: the artifact was trained for model \"$ROOT/other\", current model is $MODEL"
  passed a_vector_for_another_model_is_refused
}

a_vector_of_another_width_is_refused() {
  direction narrow "$MODEL" 1 32
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: steering $MODEL with the calm artifact: artifact width 32 does not match model width 64; observed: artifact hidden_size: 32; model hidden_size: 64"
  passed a_vector_of_another_width_is_refused
}

a_vector_past_the_model_layers_is_refused() {
  direction past "$MODEL" 7 64
  generate 1 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 2
  said "Error: reading layer 7 of the model: layer 7 is outside the model's 4 layers; observed: layers named: 7; the model has layers 0 to 3"
  passed a_vector_past_the_model_layers_is_refused
}

a_strength_that_is_not_finite_is_refused() {
  direction calm "$MODEL" 1 64
  generate 2 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength inf
  said "Error: scaling the steering vectors: steering strength inf is not finite; observed: --strength inf"
  passed a_strength_that_is_not_finite_is_refused
}

strengths_of_zero_are_refused() {
  direction calm "$MODEL" 1 64
  generate 2 "$MODEL" "describe the sea ." --vector "$VECTOR" --strength 0
  said "Error: scaling the steering vectors: every steering strength is zero, so the vectors would steer nothing; observed: --strength 0"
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

a_strength_that_is_no_number_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength calm
  said "Error: reading the steering strength calm: calm is neither a number nor a list of layer:strength pairs; observed: the part that is not either: calm"
  answer 2 --vector "$VECTOR" --strength 1:4,two:3
  said "Error: reading the steering strength 1:4,two:3: 1:4,two:3 is neither a number nor a list of layer:strength pairs; observed: the part that is not either: two:3"
  passed a_strength_that_is_no_number_is_refused
}

a_strength_for_a_layer_the_artifact_lacks_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 2:3
  said "Error: scaling the calm artifact layer by layer: --strength names layer 2, which the calm artifact carries no vector at; observed: the artifact carries layers 1"
  passed a_strength_for_a_layer_the_artifact_lacks_is_refused
}

ablating_everywhere_with_several_layers_is_refused() {
  layered calm 0.5 1 2
  answer 2 --ablate-everywhere "$VECTOR"
  said "Error: writing the calm direction out of every layer: --ablate-everywhere takes an artifact of one layer, and the calm artifact carries 2; observed: the artifact carries layers 1, 2"
  passed ablating_everywhere_with_several_layers_is_refused
}

a_condition_at_a_layer_the_artifact_lacks_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --condition "$VECTOR" --condition-layer 2 --condition-threshold 0.1
  said "Error: reading the condition calm at layer 2: the calm artifact carries no vector at layer 2; observed: the artifact carries layers 1"
  passed a_condition_at_a_layer_the_artifact_lacks_is_refused
}

a_condition_threshold_past_one_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1.5
  said "Error: reading the condition calm at layer 1: the condition threshold 1.5 is not a cosine similarity from -1 to 1; observed: --condition-threshold 1.5"
  passed a_condition_threshold_past_one_is_refused
}

an_unknown_steering_scope_is_refused() {
  layered calm 0.5 1
  answer 2 --vector "$VECTOR" --strength 4 --steer-positions answer
  said "Error: reading which passes steering applies to: answer is not a set of positions steering applies to; observed: --steer-positions answer; expected one of all, prompt, generated"
  passed an_unknown_steering_scope_is_refused
}

# The fixture's answers below are compared token for token; each relation
# holds only if the plan does exactly what its flags say.

a_per_layer_strength_scales_only_the_layers_it_names() {
  answer 0
  unsteered=$out
  layered one 0.5 1
  one=$VECTOR
  answer 0 --vector "$one" --strength 40
  steered=$out
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 at layer 1 left the fixture's answer as it was: $out"
  answer 0 --vector "$one" --strength 1:40
  [ "$out" = "$steered" ] || fail "--strength 1:40 answered '$out', --strength 40 answered '$steered'"
  layered two 0.5 1 2
  answer 0 --vector "$VECTOR" --strength 1:40
  [ "$out" = "$steered" ] || fail "--strength 1:40 on an artifact of layers 1 and 2 answered '$out', not the layer-1 answer '$steered'"
  passed a_per_layer_strength_scales_only_the_layers_it_names
}

steering_positions_choose_the_passes_steered() {
  layered calm 0.5 1
  run 0 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1
  unsteered=$out
  run 0 generate --model "$MODEL" --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1 \
    --vector "$VECTOR" --strength 40
  steered=$out
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 left the fixture's first token as it was: $out"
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
  answer 0 --ablate "$calm"
  once=$out
  answer 0 --ablate "$calm" --ablate "$calm"
  [ "$out" = "$once" ] || fail "ablating a direction twice answered '$out', once '$once'"
  answer 0 --ablate "$calm" --ablate "$VECTOR"
  [ "$out" = "$once" ] || fail "ablating a direction and its negation answered '$out', the direction alone '$once'"
  passed a_direction_and_its_negation_are_written_out_once
}

a_condition_decides_whether_the_answer_is_steered() {
  answer 0
  unsteered=$out
  layered calm 0.5 1
  answer 0 --vector "$VECTOR" --strength 40
  steered=$out
  [ "$steered" != "$unsteered" ] || fail "a strength of 40 left the fixture's answer as it was: $out"
  # No cosine similarity is above 1, and every one is at most 1.
  answer 0 --vector "$VECTOR" --strength 40 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1
  [ "$out" = "$unsteered" ] || fail "a condition that cannot hold answered '$out', not the unsteered '$unsteered'"
  said "against threshold 1, so the answer is unsteered"
  answer 0 --vector "$VECTOR" --strength 40 --condition "$VECTOR" --condition-layer 1 --condition-threshold 1 --condition-below
  [ "$out" = "$steered" ] || fail "a condition that always holds answered '$out', not the steered '$steered'"
  said "against threshold 1 (steering at or below it), so the answer is steered"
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
