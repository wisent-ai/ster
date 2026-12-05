#!/bin/sh
# Real test of the program's `vector sae feature` and the program's `vector sae rank`
# (`<program>.vector.sae`), through the built binary on the four-layer fixture,
# with sparse autoencoders in SAELens' layout written byte by byte here:
#
# - a feature's decoder row is written as a one-layer unit artifact at the
#   layer asked for, its length kept in the metadata, and the artifact
#   steers the program's `generate` as any artifact does;
# - the ranking lists the features asked for, best first, each difference
#   its two means' difference, and a feature whose encoder column and bias
#   are zero is never active;
# - a directory without an autoencoder, weights of disagreeing shapes, an
#   autoencoder of another width, a feature past the last and ranking no
#   feature are refused, the last before anything is read.
#
# Usage: tests/steering/sae.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=steering-sae . "$(dirname "$0")/../runtime/harness.sh"
PAIRS=docs/examples/pairs.json

. tests/steering/autoencoder.sh

SAE="$ROOT/sae"
autoencoder "$SAE" 64 64

a_feature_is_written_as_its_unit_decoder_direction() {
  run 0 vector sae feature --model "$MODEL" --sae "$SAE" --layer 1 --feature 2 --output "$ROOT/feature.json"
  jq -e --arg model "$MODEL" --arg sae "$SAE" '.model == $model and .method == "sae-feature"
    and .trait_name == "sae feature 2" and .hidden_size == 64
    and (.vectors | length) == 1 and .vectors[0].layer == 1
    and ([.vectors[0].values[] | select(. != 0.125)] | length) == 0
    and (.vectors[0].values | length) == 64
    and .metadata.sae == $sae and .metadata.sae_layout == "saelens" and .metadata.feature == "2"
    and .metadata.decoder_length == "8" and .metadata.sae_hook == "blocks.1.hook_resid_post"' "$ROOT/feature.json" >/dev/null \
    || fail "feature 2 was not written as row 2 of W_dec (64 ones, length 8) made unit at layer 1: $(cat "$ROOT/feature.json")"
  generate 0 "$MODEL" "describe the sea ." --vector "$ROOT/feature.json" --strength 2
  passed a_feature_is_written_as_its_unit_decoder_direction
}

the_features_are_ranked_best_first() {
  run 0 vector sae rank --model "$MODEL" --sae "$SAE" --pairs "$PAIRS" --chat-template off --layer 1 --top 3
  pairs=$(jq '.pairs | length' "$PAIRS")
  echo "$out" | jq -e --arg sae "$SAE" --argjson pairs "$pairs" '.sae == $sae and .layout == "saelens"
    and .hook == "blocks.1.hook_resid_post" and .layer == 1 and .pairs == $pairs and .features == 4
    and (.top | length) == 3
    and all(.top[]; ((.difference - (.mean_positive - .mean_negative)) | fabs) < 1e-5
      and .pairs_higher >= 0 and .pairs_higher <= $pairs)
    and ([.top[].difference] as $d | [range(1; $d | length) | $d[. - 1] >= $d[.]] | all)
    and all(.top[] | select(.feature >= 2); .mean_positive == 0 and .mean_negative == 0 and .pairs_higher == 0)' >/dev/null \
    || fail "the ranking is not the 3 best of 4 features, best first, each its means' difference: $out"
  passed the_features_are_ranked_best_first
}

a_directory_without_an_autoencoder_is_refused() {
  empty="$ROOT/empty"
  mkdir -p "$empty"
  run 1 vector sae feature --model "$MODEL" --sae "$empty" --layer 1 --feature 0 --output "$ROOT/none.json"
  said "Error: reading the sparse autoencoder at $empty: $empty holds neither SAELens' cfg.json and sae_weights.safetensors nor Gemma Scope's params.npz: no cfg.json and sae_weights.safetensors, and no params.npz, in $empty; observed: $empty: no cfg.json and sae_weights.safetensors, and no params.npz, in $empty; fix: name a directory (or --sae-path inside a Hugging Face repository) that holds cfg.json and sae_weights.safetensors, or params.npz"
  passed a_directory_without_an_autoencoder_is_refused
}

weights_of_disagreeing_shapes_are_refused() {
  autoencoder "$ROOT/torn" 64 32
  run 1 vector sae feature --model "$MODEL" --sae "$ROOT/torn" --layer 1 --feature 0 --output "$ROOT/torn.json"
  said "Error: reading the sparse autoencoder at $ROOT/torn: its W_dec is [4, 32], where an autoencoder of 4 features over a 64-wide stream holds [4, 64]; observed: W_dec: [4, 32]; fix: name an autoencoder whose W_enc, W_dec, b_enc and b_dec agree on its width and feature count"
  passed weights_of_disagreeing_shapes_are_refused
}

an_autoencoder_of_another_width_is_refused() {
  autoencoder "$ROOT/narrow" 32 32
  run 1 vector sae feature --model "$MODEL" --sae "$ROOT/narrow" --layer 1 --feature 0 --output "$ROOT/narrow.json"
  said "Error: reading $MODEL's layer 1 through the sparse autoencoder at $ROOT/narrow: the autoencoder reads a 32-wide stream and the model's is 64 wide; observed: autoencoder d_in: 32; model hidden_size: 64; fix: use the autoencoder trained on this model's residual stream"
  passed an_autoencoder_of_another_width_is_refused
}

a_feature_past_the_autoencoder_is_refused() {
  run 1 vector sae feature --model "$MODEL" --sae "$SAE" --layer 1 --feature 4 --output "$ROOT/past.json"
  said "Error: taking feature 4 of the sparse autoencoder at $SAE: the autoencoder has features 0 to 3, and 4 is past them; observed: --feature 4; d_sae 4; fix: name a feature from 0 to 3"
  [ -e "$ROOT/past.json" ] && fail "a refused feature was written"
  passed a_feature_past_the_autoencoder_is_refused
}

ranking_no_feature_is_refused() {
  run 2 vector sae rank --model "$MODEL" --sae "$ROOT/absent" --pairs "$PAIRS" --layer 1 --top 0
  said "Error: ranking the sparse autoencoder's features: --top 0 ranks no feature; observed: --top 0; fix: give --top at least 1, such as 10"
  passed ranking_no_feature_is_refused
}

a_feature_is_written_as_its_unit_decoder_direction
the_features_are_ranked_best_first
a_directory_without_an_autoencoder_is_refused
weights_of_disagreeing_shapes_are_refused
an_autoencoder_of_another_width_is_refused
a_feature_past_the_autoencoder_is_refused
ranking_no_feature_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
