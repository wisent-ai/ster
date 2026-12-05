#!/bin/sh
# Real test of what the program's `tune inspect` and the program's `tune merge` make of a real
# adapter the program's `tune sft` trains on the four-layer fixture: inspect prints
# the sidecar and the tensors the weights file holds, and merge writes a
# checkpoint whose every tensor keeps its name, dtype and shape, beside
# copies of the base's config and tokenizer, that scores the examples as
# the base with the adapter attached scores them. Their refusals are tested
# in tests/tuning/runs/adapters.sh, tests/tuning/scales/sidecar.sh and
# rewrite.sh.
#
# Usage: tests/tuning/verbs/artifacts.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=artifacts
. "$(dirname "$0")/../harness.sh"

sft_adapter trained
# shapes FILE: the tensors of the safetensors FILE, by name, dtype and shape.
shapes() {
  header "$1" | jq -c '[to_entries[] | select(.key != "__metadata__")
    | {key, dtype: .value.dtype, shape: .value.shape}] | sort_by(.key)'
}
# evaluated [FLAG VALUE]...: the examples' loss under the program tune evaluate.
evaluated() {
  run 0 tune evaluate --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 "$@"
  printf '%s' "$out" | jq -e '.evaluated == 8 and .skipped_long == 0' >/dev/null \
    || fail "the evaluation scored another set than the 8 examples: $out"
  printf '%s' "$out" | jq .loss
}

an_adapter_is_inspected_as_its_sidecar_and_weights_hold_it() {
  run 0 tune inspect "$ADAPTER"
  [ "$(printf '%s' "$out" | jq -cS '.adapter | del(.scale, .tensors)')" = "$(jq -cS . "$SIDECAR")" ] \
    || fail "inspect printed another adapter than its sidecar $SIDECAR: $out"
  printf '%s' "$out" | jq -e '.adapter.scale == 2' >/dev/null || fail "inspect printed another scale than alpha 4 over rank 2: $out"
  [ "$(printf '%s' "$out" | jq -c '[.adapter.tensors[] | {key: .name, shape}] | sort_by(.key)')" = \
    "$(shapes "$ADAPTER" | jq -c 'map({key, shape})')" ] \
    || fail "inspect printed other tensors than $ADAPTER holds: $out"
  passed an_adapter_is_inspected_as_its_sidecar_and_weights_hold_it
}

a_merged_checkpoint_scores_as_the_adapter_on_its_base() {
  MERGED="$ROOT/merged"
  run 0 tune merge --model "$MODEL" --adapter "$ADAPTER" --output "$MERGED"
  total=$(shapes "$MODEL/model.safetensors" | jq length)
  printf '%s' "$out" | jq -e --arg model "$MODEL" --arg adapter "$ADAPTER" --arg output "$MERGED" \
    --argjson total "$total" '.report | .model == $model and .adapter == $adapter
    and .output == $output and .rank == 2 and .alpha == 4 and .scale == 2
    and .targets == ["query", "value"] and .layers == [0, 1, 2, 3] and .hidden_size == 64
    and .merged_tensors == 8 and .total_tensors == $total and .copied_tensors == $total - 8
    and .dtype == "F32"' >/dev/null || fail "the merge report is not that of the merge: $out"
  [ "$(printf '%s' "$out" | jq -c '.report.files | sort')" = "$(ls "$MERGED" | jq -R . | jq -s -c 'sort')" ] \
    || fail "the merge report lists other files than $MERGED holds: $out"
  [ "$(shapes "$MERGED/model.safetensors")" = "$(shapes "$MODEL/model.safetensors")" ] \
    || fail "the merged checkpoint holds other tensors than its base"
  cmp -s "$MERGED/model.safetensors" "$MODEL/model.safetensors" && fail "the merge wrote the base's weights unchanged"
  cmp -s "$MERGED/config.json" "$MODEL/config.json" || fail "the merge changed the base's config"
  cmp -s "$MERGED/tokenizer.json" "$MODEL/tokenizer.json" || fail "the merge changed the base's tokenizer"
  attached=$(evaluated --model "$MODEL" --adapter "$ADAPTER")
  merged=$(evaluated --model "$MERGED")
  jq -n -e --argjson a "$attached" --argjson m "$merged" '($a - $m | if . < 0 then -. else . end) < 0.0001' >/dev/null \
    || fail "the merged checkpoint scores $merged where the base with the adapter scores $attached"
  passed a_merged_checkpoint_scores_as_the_adapter_on_its_base
}

an_adapter_is_inspected_as_its_sidecar_and_weights_hold_it
a_merged_checkpoint_scores_as_the_adapter_on_its_base

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
