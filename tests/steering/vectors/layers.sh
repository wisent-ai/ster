#!/bin/sh
# Real test of how choosing the layers a run reads fails
# (`<program>.vector.layers`) and how naming the direction estimator fails
# (`<program>.vector.direction` method-unknown, seed-missing, seed-unused), through
# The program's `vector train` on the four-layer fixture. Each refusal of a selection
# is a usage refusal (exit 2) that names the selection, the segment at fault
# and the model's layers, and writes no artifact; a model without layers is
# refused (exit 1) whatever is selected; a seeded random direction is
# written like a fitted one and drawn again by its seed. The run's home and
# fixture are tests/runtime/harness.sh's.
#
# Usage: tests/steering/vectors/layers.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-layers . "$(dirname "$0")/../../runtime/harness.sh"
# train EXIT SELECTION [FLAG...]: vector train at --layers SELECTION.
train() {
  expected=$1
  selection=$2
  shift 2
  rm -f "$ROOT/out.json"
  run "$expected" vector train --model "$ROOT/base" --pairs docs/examples/pairs.json \
    --output "$ROOT/out.json" --layers "$selection" "$@"
}
unwritten() {
  [ ! -e "$ROOT/out.json" ] || fail "a refused run wrote $ROOT/out.json"
}

train 0 "1,2..4"
[ "$(echo "$out" | jq -c '[.artifact.layers[].layer]')" = "[1,2,3]" ] \
  || fail "--layers 1,2..4 trained layers other than 1, 2 and 3: $out"
passed "a comma list and a half-open range select layers 1, 2 and 3"

a_range_bound_that_is_not_a_number_is_refused() {
  train 2 "1..x"
  said "Error: choosing the layers --layers 1..x names: the range 1..x has a bound, \"x\", that is not a whole number of zero or more, and a range is START..END of two layer numbers; observed: --layers 1..x; segment 1..x; bound \"x\": invalid digit found in string; the model has 4 layers, 0 to 3; fix: write the range as two layer numbers, such as 0..4, or name the layers as a comma list"
  unwritten
  passed a_range_bound_that_is_not_a_number_is_refused
}

a_range_that_holds_no_layer_is_refused() {
  train 2 "3..1"
  said "Error: choosing the layers --layers 3..1 names: layer range 3..1 must have start < end: a range is half-open, so START..END reads START up to END-1 and 3..1 reads no layer; observed: --layers 3..1; segment 3..1: start 3, end 1; the model has 4 layers, 0 to 3; fix: give the smaller layer first, such as 1..4, or name one layer as 3"
  unwritten
  passed a_range_that_holds_no_layer_is_refused
}

a_layer_that_is_not_a_number_is_refused() {
  train 2 "1,two"
  said "Error: choosing the layers --layers 1,two names: \"two\" is not a layer number: --layers takes \`all\`, whole numbers of zero or more separated by commas, or a range START..END; observed: --layers 1,two; segment \"two\": invalid digit found in string; the model has 4 layers, 0 to 3; fix: name the layers as all, a comma list such as 0,1 or a range such as 0..4"
  unwritten
  passed a_layer_that_is_not_a_number_is_refused
}

a_selection_naming_no_layer_is_refused() {
  train 2 " , "
  said "Error: choosing the layers --layers  ,  names: no layers selected: the selection holds only commas and spaces, so it names no layer; observed: --layers \" , \"; the model has 4 layers, 0 to 3; fix: name at least one layer, such as 0..4, or every layer with all"
  unwritten
  passed a_selection_naming_no_layer_is_refused
}

a_layer_past_the_model_is_refused() {
  train 2 "1,9,2..6"
  said "Error: choosing the layers --layers 1,9,2..6 names: layer 9 is outside the model's 4 layers, counted from the first, so the model has layers 0 to 3; observed: --layers 1,9,2..6; every layer named past the model: 9, 4..6; fix: name layers from 0 to 3, such as 0..4, or all"
  unwritten
  passed a_layer_past_the_model_is_refused
}

# The fixture's copy whose config.json states num_hidden_layers 0: its
# weights map, and no layer is there to name, whatever --layers says.
a_model_without_layers_is_refused() {
  cp -R "$ROOT/base" "$ROOT/layerless"
  jq '.num_hidden_layers = 0' "$ROOT/base/config.json" >"$ROOT/layerless/config.json"
  rm -f "$ROOT/out.json"
  run 1 vector train --model "$ROOT/layerless" --pairs docs/examples/pairs.json \
    --output "$ROOT/out.json" --layers 1
  said "Error: choosing the layers --layers 1 names: the model's config names no decoder layer (num_hidden_layers is 0), so there is no layer to read or steer; observed: --layers 1; the model has 0 layers; fix: name a checkpoint whose config.json gives num_hidden_layers above 0"
  unwritten
  passed a_model_without_layers_is_refused
}

an_unknown_method_is_refused() {
  train 2 "1" --method qda
  said "error: invalid value 'qda' for '--method <METHOD>': choosing the direction estimator --method qda: unknown training method \"qda\": $OWN_NAME fits a direction by contrastive activation addition (caa), the leading principal direction (pca), a logistic probe (logistic), the median of the pair differences (median) or Fisher's discriminant (lda), or draws a seeded control direction (random), and by nothing else; observed: --method (a request's method) \"qda\"; expected caa, pca, logistic, median, lda, or random; fix: give --method caa, pca, logistic, median, lda or random

For more information, try '--help'."
  unwritten
  passed an_unknown_method_is_refused
}

a_random_method_without_a_seed_is_refused() {
  train 2 "1" --method random
  said "Error: drawing a random direction: --method random draws its direction from a seed, and none was given; $OWN_NAME assumes no seed; observed: --method random without --seed (a request and $OWN_PROGRAM vector curve take no seed); fix: give $OWN_PROGRAM vector train --method random a --seed, such as --seed 1, or fit the direction with caa, pca, logistic, median or lda"
  unwritten
  passed a_random_method_without_a_seed_is_refused
}

a_seed_for_a_fitted_method_is_refused() {
  train 2 "1" --method caa --seed 7
  said "Error: choosing the direction estimator --method caa: --seed 7 is read only by --method random, and caa fits its direction from the pairs with no seed; observed: --method caa --seed 7; fix: leave --seed out, or draw a control direction with --method random --seed 7"
  unwritten
  passed a_seed_for_a_fitted_method_is_refused
}

# A random direction is written as every fitted one is: one unit vector per
# layer, the same for one seed and one layer whichever other layers are
# named, another for another layer or another seed, and the seed kept.
a_seeded_random_direction_is_drawn_again_by_its_seed() {
  train 0 "1,2" --method random --seed 7
  first=$(jq -c '[.vectors[].values]' "$ROOT/out.json")
  [ "$(jq -r .method "$ROOT/out.json")" = random ] || fail "the artifact names another method: $(jq -r .method "$ROOT/out.json")"
  [ "$(jq -r .metadata.seed "$ROOT/out.json")" = 7 ] || fail "the artifact does not keep its seed"
  # Each value is a quotient by the vector's norm rounded once to binary32,
  # and the norm a sum of n squares and a square root, so to first order the
  # sum of squares is 1 within (n + 2) times binary32's machine epsilon 2^-23
  # (precision p = 24, IEEE 754-2019 §3.6; summation bound γ_n in Higham,
  # Accuracy and Stability of Numerical Algorithms, 2nd ed., §3.1).
  jq -e 'all(.vectors[]; (.values | length) as $n
    | ([.values[] | . * .] | add | . - 1 | fabs) <= ($n + 2) * pow(2; -23))' "$ROOT/out.json" >/dev/null \
    || fail "a random direction is not of unit length: $first"
  jq -e '.vectors[0].values != .vectors[1].values' "$ROOT/out.json" >/dev/null \
    || fail "layers 1 and 2 drew one direction"
  train 0 "1,2" --method random --seed 7
  [ "$(jq -c '[.vectors[].values]' "$ROOT/out.json")" = "$first" ] || fail "seed 7 drew another direction the second time"
  train 0 "2" --method random --seed 7
  [ "$(jq -c '.vectors[0].values' "$ROOT/out.json")" = "$(printf '%s' "$first" | jq -c '.[1]')" ] \
    || fail "layer 2's random direction changed when layer 1 was not named"
  train 0 "1,2" --method random --seed 8
  [ "$(jq -c '[.vectors[].values]' "$ROOT/out.json")" != "$first" ] || fail "seeds 7 and 8 drew one direction"
  passed a_seeded_random_direction_is_drawn_again_by_its_seed
}

a_range_bound_that_is_not_a_number_is_refused
a_range_that_holds_no_layer_is_refused
a_layer_that_is_not_a_number_is_refused
a_selection_naming_no_layer_is_refused
a_layer_past_the_model_is_refused
a_model_without_layers_is_refused
an_unknown_method_is_refused
a_random_method_without_a_seed_is_refused
a_seed_for_a_fitted_method_is_refused
a_seeded_random_direction_is_drawn_again_by_its_seed
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
