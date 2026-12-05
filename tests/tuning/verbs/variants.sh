#!/bin/sh
# Real test of the two LoRA variants every adapter trainer takes, on real
# adapters the program's `tune sft` trains on the four-layer fixture: a
# rank-stabilized adapter (--rank-stabilized) is scaled by alpha over the
# square root of its rank wherever it is read, and a weight-decomposed one
# (--dora) carries one trained magnitude per output row of every adapted
# projection, which the merge folds in exactly and the PEFT export hands on
# as PEFT's own lora_magnitude_vector.
#
# Usage: tests/tuning/verbs/variants.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=variants
. "$(dirname "$0")/../harness.sh"

# evaluated [FLAG VALUE]...: the examples' loss under the program tune evaluate.
evaluated() {
  run 0 tune evaluate --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 "$@"
  printf '%s' "$out" | jq -e '.evaluated == 8 and .skipped_long == 0' >/dev/null \
    || fail "the evaluation scored another set than the 8 examples: $out"
  printf '%s' "$out" | jq .loss
}
# same_loss A B WHAT: the losses A and B agree to 1e-4, or WHAT failed.
same_loss() {
  jq -n -e --argjson a "$1" --argjson b "$2" '($a - $b | if . < 0 then -. else . end) < 0.0001' >/dev/null \
    || fail "$3: $1 against $2"
}
# merged_scores ADAPTER OUTPUT: merges ADAPTER into the fixture at OUTPUT and
# requires the merged checkpoint to score the examples as the base with the
# adapter attached does, and to differ from the base.
merged_scores() {
  run 0 tune merge --model "$MODEL" --adapter "$1" --output "$2"
  MERGE_REPORT=$out
  cmp -s "$2/model.safetensors" "$MODEL/model.safetensors" && fail "the merge of $1 wrote the base's weights unchanged"
  attached=$(evaluated --model "$MODEL" --adapter "$1")
  merged=$(evaluated --model "$2")
  same_loss "$attached" "$merged" "the checkpoint merged from $1 scores otherwise than the base with it attached"
}

a_plain_adapter_states_no_variant() {
  sft_adapter plain
  jq -e 'has("rank_stabilized") or has("decomposed") | not' "$SIDECAR" >/dev/null \
    || fail "a plain adapter's sidecar states a variant: $(cat "$SIDECAR")"
  run 0 tune inspect "$ADAPTER"
  printf '%s' "$out" | jq -e '.adapter.scale == 2' >/dev/null \
    || fail "a plain adapter is not scaled by alpha 4 over rank 2: $out"
  passed a_plain_adapter_states_no_variant
}

a_rank_stabilized_adapter_is_scaled_by_alpha_over_the_root_of_its_rank() {
  sft_adapter stabilized --rank-stabilized
  jq -e '.rank_stabilized == true and (has("decomposed") | not)' "$SIDECAR" >/dev/null \
    || fail "the sidecar does not record a rank-stabilized adapter: $(cat "$SIDECAR")"
  run 0 tune inspect "$ADAPTER"
  printf '%s' "$out" | jq -e '(.adapter.scale - (4 / (2 | sqrt)) | fabs) < 1e-12 and .adapter.rank_stabilized == true' >/dev/null \
    || fail "a rank-stabilized adapter is not scaled by alpha 4 over the square root of rank 2: $out"
  merged_scores "$ADAPTER" "$ROOT/stabilized-merged"
  printf '%s' "$MERGE_REPORT" | jq -e '(.report.scale - (4 / (2 | sqrt)) | fabs) < 1e-12
    and .report.rank_stabilized == true and .report.decomposed == false' >/dev/null \
    || fail "the merge did not fold the adapter at alpha over the square root of its rank: $MERGE_REPORT"
  passed a_rank_stabilized_adapter_is_scaled_by_alpha_over_the_root_of_its_rank
}

a_decomposed_adapter_carries_one_magnitude_per_output_row() {
  sft_adapter decomposed --dora
  DORA="$ADAPTER"
  jq -e '.decomposed == true and (has("rank_stabilized") | not)' "$SIDECAR" >/dev/null \
    || fail "the sidecar does not record a weight-decomposed adapter: $(cat "$SIDECAR")"
  # Query writes four heads of sixteen, value two key-value heads of sixteen.
  expected=$(jq -n -c '[range(4) as $layer | ({key: "layers.\($layer).query.magnitude", dtype: "F32", shape: [64]},
    {key: "layers.\($layer).value.magnitude", dtype: "F32", shape: [32]})] | sort_by(.key)')
  found=$(header "$DORA" | jq -c '[to_entries[] | select(.key | endswith(".magnitude"))
    | {key, dtype: .value.dtype, shape: .value.shape}] | sort_by(.key)')
  [ "$found" = "$expected" ] || fail "the adapter holds the magnitudes $found, expected $expected"
  passed a_decomposed_adapter_carries_one_magnitude_per_output_row
}

a_merged_decomposed_adapter_scores_as_the_adapter_on_its_base() {
  merged_scores "$DORA" "$ROOT/decomposed-merged"
  printf '%s' "$MERGE_REPORT" | jq -e '.report.decomposed == true and .report.scale == 2 and .report.merged_tensors == 8' >/dev/null \
    || fail "the merge report is not that of a weight-decomposed adapter: $MERGE_REPORT"
  passed a_merged_decomposed_adapter_scores_as_the_adapter_on_its_base
}

a_decomposed_adapter_exports_its_magnitudes_to_peft() {
  output="$ROOT/decomposed-peft"
  run 0 tune export --model "$MODEL" --adapter "$DORA" --format peft --output "$output"
  printf '%s' "$out" | jq -e '.report.decomposed == true and .report.rank_stabilized == false' >/dev/null \
    || fail "the export report is not that of a weight-decomposed adapter: $out"
  jq -e '.use_dora == true and .use_rslora == false' "$output/adapter_config.json" >/dev/null \
    || fail "the PEFT configuration does not declare DoRA: $(cat "$output/adapter_config.json")"
  expected=$(jq -n -c '[range(4) as $layer | ({key: "base_model.model.model.layers.\($layer).self_attn.q_proj.lora_magnitude_vector", shape: [64]},
    {key: "base_model.model.model.layers.\($layer).self_attn.v_proj.lora_magnitude_vector", shape: [32]})] | sort_by(.key)')
  found=$(header "$output/adapter_model.safetensors" | jq -c '[to_entries[] | select(.key | endswith(".lora_magnitude_vector"))
    | {key, shape: .value.shape}] | sort_by(.key)')
  [ "$found" = "$expected" ] || fail "the PEFT adapter holds the magnitudes $found, expected $expected"
  passed a_decomposed_adapter_exports_its_magnitudes_to_peft
}

a_plain_adapter_states_no_variant
a_rank_stabilized_adapter_is_scaled_by_alpha_over_the_root_of_its_rank
a_decomposed_adapter_carries_one_magnitude_per_output_row
a_merged_decomposed_adapter_scores_as_the_adapter_on_its_base
a_decomposed_adapter_exports_its_magnitudes_to_peft

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
