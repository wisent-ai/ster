#!/bin/sh
# Real test of the sidecar declarations no the product trainer writes
# (`<program>.lora.artifact`: rank-zero, alpha-invalid, hidden-size-zero,
# targets-none, layers-none, target-repeated, layer-repeated), through the
# built binary on the four-layer fixture.
#
# One real adapter is trained with `<program> tune sft`; each test copies it,
# rewrites one field of its sidecar through jq and reads the copy with `<program>
# tune inspect`, which refuses it before any tensor is trusted. Every
# refusal names the sidecar and the weights it read.
#
# Usage: tests/tuning/scales/sidecar.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=sidecar
. "$(dirname "$0")/../harness.sh"

sft_adapter trained
TRAINED="$ADAPTER"
# rewritten NAME JQ: a copy of the trained adapter whose sidecar is the
# trained one through JQ, as $ROOT/NAME.safetensors and $ROOT/NAME.json.
rewritten() {
  ADAPTER="$ROOT/$1.safetensors"
  SIDECAR="$ROOT/$1.json"
  cp "$TRAINED" "$ADAPTER"
  jq "$2" "$ROOT/trained/adapter.json" >"$SIDECAR"
}
inspect() {
  run "$1" tune inspect "$ADAPTER"
}
# The fix every refused declaration names, and the trained sidecar's own rank,
# layers and targets, which a refusal of another field shows beside it.
FIX="use the sidecar the $OWN_PROGRAM tune command wrote beside these weights, unedited (a sidecar is plain JSON; compare it with the one a fresh \`$OWN_PROGRAM tune sft\` writes), or train the adapter again"
RANK=$(jq -r .rank "$ROOT/trained/adapter.json")
LAYERS=$(jq -r '.layers | map(tostring) | join(",")' "$ROOT/trained/adapter.json")
TARGETS=$(jq -r '.targets | join(",")' "$ROOT/trained/adapter.json")

a_sidecar_declaring_rank_zero_is_refused() {
  rewritten rank-zero '.rank = 0'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar declares rank 0, and an adapter of rank 0 stores no update: every factor pair is zero columns wide, which no $OWN_NAME trainer writes; observed: rank: 0; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_declaring_rank_zero_is_refused
}

a_sidecar_declaring_alpha_zero_is_refused() {
  rewritten alpha-zero '.alpha = 0'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar declares an alpha that is not a positive finite number, so the update's scale, alpha over rank, is zero, negative or not a number; observed: alpha: 0; rank: $RANK; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_declaring_alpha_zero_is_refused
}

a_sidecar_declaring_hidden_size_zero_is_refused() {
  rewritten width-zero '.hidden_size = 0'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar declares hidden size 0, and an adapter is trained on a model whose residual stream is at least one wide; observed: hidden_size: 0; model: $MODEL; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_declaring_hidden_size_zero_is_refused
}

a_sidecar_naming_no_target_is_refused() {
  rewritten no-target '.targets = []'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar names no target projection, so the adapter adapts nothing; observed: targets: []; layers: $LAYERS; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_naming_no_target_is_refused
}

a_sidecar_naming_no_layer_is_refused() {
  rewritten no-layer '.layers = []'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar names no layer, so the adapter adapts nothing; observed: layers: []; targets: $TARGETS; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_naming_no_layer_is_refused
}

a_sidecar_naming_a_target_twice_is_refused() {
  rewritten target-twice '.targets = ["query", "query"]'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar names target query twice, and a projection holds one factor pair per layer, so the two entries would name the same tensors; observed: targets: query,query; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_naming_a_target_twice_is_refused
}

a_sidecar_naming_a_layer_twice_is_refused() {
  rewritten layer-twice '.layers = [0, 0]'
  inspect 1
  said "Error: checking the adapter artifact: the sidecar names layer 0 twice, and a layer holds one factor pair per target, so the two entries would name the same tensors; observed: layers: 0,0; sidecar $SIDECAR, weights $ADAPTER; fix: $FIX"
  passed a_sidecar_naming_a_layer_twice_is_refused
}

a_sidecar_declaring_rank_zero_is_refused
a_sidecar_declaring_alpha_zero_is_refused
a_sidecar_declaring_hidden_size_zero_is_refused
a_sidecar_naming_no_target_is_refused
a_sidecar_naming_no_layer_is_refused
a_sidecar_naming_a_target_twice_is_refused
a_sidecar_naming_a_layer_twice_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
