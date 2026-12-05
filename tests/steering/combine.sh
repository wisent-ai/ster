#!/bin/sh
# Real test of the program's `vector combine` (`<program>.vector.combine`), through the
# built binary, on artifacts whose directions are unit basis vectors of a
# 64-wide stream, so every combination is known exactly:
#
# - the weighted sum at a layer two terms carry is their normalized sum, a
#   layer one term carries is that term's direction, and the length each
#   layer's sum had is kept;
# - a direction projected out leaves the sum orthogonal to it;
# - a term without its weight, no term, artifacts of two models and a sum
#   that cancels are refused.
#
# Usage: tests/steering/combine.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-combine . "$(dirname "$0")/../runtime/harness.sh"

# basis NAME MODEL SPEC: an artifact for MODEL whose vector at each layer
# SPEC names ({"1": 0, "2": 1}: layer 1 along axis 0, layer 2 along axis 1)
# is the unit vector along that axis.
basis() {
  jq -n --arg model "$2" --argjson spec "$3" '{schema_version: 1, product: "'"${OWN_ID}"'", model: $model,
    model_revision: null, trait_name: "basis", method: "handmade", hidden_size: 64,
    vectors: [$spec | to_entries[] | (.value) as $axis | {layer: (.key | tonumber),
      values: [range(64) | if . == $axis then 1 else 0 end], train_margin: 0, train_accuracy: 0}]}' >"$ROOT/$1.json"
}
basis a "$MODEL" '{"1": 0}'
basis b "$MODEL" '{"1": 1, "2": 1}'
basis c "$MODEL" '{"1": 1}'
basis foreign "$ROOT/other" '{"1": 0}'
HALF_ROOT=0.70710677

the_sum_is_normalized_layer_by_layer() {
  run 0 vector combine --term "$ROOT/a.json:1" --term "$ROOT/b.json:1" --trait-name both --output "$ROOT/both.json"
  jq -e --argjson h "$HALF_ROOT" '.method == "combined" and .trait_name == "both"
    and ([.vectors[].layer] == [1, 2])
    and ((.vectors[0].values[0] - $h) | fabs) < 1e-6 and ((.vectors[0].values[1] - $h) | fabs) < 1e-6
    and ([.vectors[0].values[2:][] | select(. != 0)] | length) == 0
    and .vectors[1].values[1] == 1 and ([.vectors[1].values[] | select(. != 0)] | length) == 1
    and (.metadata.combined_lengths | split(",") | map(split(":")) | .[0][0] == "1" and ((.[0][1] | tonumber) - 1.4142135623730951 | fabs) < 1e-9 and .[1] == ["2", "1"])' \
    "$ROOT/both.json" >/dev/null || fail "the combination is not the layer-wise normalized sum: $(cat "$ROOT/both.json")"
  passed the_sum_is_normalized_layer_by_layer
}

a_projected_direction_is_written_out() {
  run 0 vector combine --term "$ROOT/a.json:1" --term "$ROOT/b.json:1" --orthogonal-to "$ROOT/c.json" --trait-name apart --output "$ROOT/apart.json"
  jq -e '.vectors[0].values[0] == 1 and ([.vectors[0].values[] | select(. != 0)] | length) == 1
    and .vectors[1].values[1] == 1 and (.metadata.orthogonal_to | endswith("c.json"))' "$ROOT/apart.json" >/dev/null \
    || fail "projecting out axis 1 at layer 1 did not leave axis 0 there and axis 1 at layer 2: $(cat "$ROOT/apart.json")"
  passed a_projected_direction_is_written_out
}

a_term_without_its_weight_is_refused() {
  run 2 vector combine --term "$ROOT/a.json" --trait-name x --output "$ROOT/none.json"
  said "Error: reading the term $ROOT/a.json: a term is an artifact's path and the weight it is added at, path:weight, and $ROOT/a.json names no weight after a colon; observed: --term $ROOT/a.json; fix: give each term as path:weight, such as --term calm.json:1 --term verbose.json:-0.5"
  run 2 vector combine --term "$ROOT/a.json:much" --trait-name x --output "$ROOT/none.json"
  said "Error: reading the term $ROOT/a.json:much: a term is an artifact's path and the weight it is added at, path:weight, and $ROOT/a.json:much has a weight that is not a finite number; observed: --term $ROOT/a.json:much; fix: give each term as path:weight, such as --term calm.json:1 --term verbose.json:-0.5"
  passed a_term_without_its_weight_is_refused
}

a_combination_of_no_term_is_refused() {
  run 2 vector combine --trait-name x --output "$ROOT/none.json"
  said "Error: combining steering artifacts: a combination is the weighted sum of its terms, and it was given none; observed: --term given 0 times; fix: give at least one --term path:weight"
  passed a_combination_of_no_term_is_refused
}

artifacts_of_two_models_are_refused() {
  run 1 vector combine --term "$ROOT/a.json:1" --term "$ROOT/foreign.json:1" --trait-name x --output "$ROOT/none.json"
  said "Error: combining steering artifacts: $ROOT/foreign.json is a direction of $ROOT/other (64 wide), and $ROOT/a.json one of $MODEL (64 wide), so their sum is a direction of neither; observed: $ROOT/foreign.json: $ROOT/other, 64 wide; $ROOT/a.json: $MODEL, 64 wide; fix: combine artifacts trained for one model"
  passed artifacts_of_two_models_are_refused
}

a_sum_that_cancels_is_refused() {
  run 1 vector combine --term "$ROOT/a.json:1" --term "$ROOT/b.json:1" --orthogonal-to "$ROOT/b.json" --trait-name x --output "$ROOT/none.json"
  said "Error: combining steering artifacts at layer 2: the weighted sum at layer 2, with the directions it is made orthogonal to written out, has no length, so it points nowhere; observed: length 0 at layer 2; fix: change the weights, or project out fewer directions, so something of the sum is left at that layer"
  [ ! -e "$ROOT/none.json" ] || fail "a refused combination wrote $ROOT/none.json"
  passed a_sum_that_cancels_is_refused
}

the_sum_is_normalized_layer_by_layer
a_projected_direction_is_written_out
a_term_without_its_weight_is_refused
a_combination_of_no_term_is_refused
artifacts_of_two_models_are_refused
a_sum_that_cancels_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
