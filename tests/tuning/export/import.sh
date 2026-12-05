#!/bin/sh
# Real test of the program's `tune import`, on the four-layer fixture: a PEFT adapter
# directory the program's `tune export` writes from a real adapter the program's `tune sft`
# trains — plain, rank-stabilized and weight-decomposed — is read back into
# a product adapter of the same rank, alpha, targets, layers and variant whose
# every pair is the one exported, so it scores the examples exactly as the
# adapter it came from. PEFT directories written byte by byte here are
# refused for each thing a product adapter cannot carry.
#
# Usage: tests/tuning/export/import.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=import
. "$(dirname "$0")/../harness.sh"

# evaluated ADAPTER: the examples' loss with ADAPTER attached.
evaluated() {
  run 0 tune evaluate --model "$MODEL" --adapter "$1" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1
  printf '%s' "$out" | jq .loss
}
# factors FILE: the tensors of the safetensors FILE, by name, dtype and shape.
factors() {
  header "$1" | jq -c '[to_entries[] | select(.key != "__metadata__") | {key, dtype: .value.dtype, shape: .value.shape}] | sort_by(.key)'
}
# round_trip NAME [FLAG]...: an adapter trained with FLAGs, exported to PEFT
# and imported back, the imported adapter at $IMPORTED.
round_trip() {
  name=$1
  shift
  sft_adapter "$name" "$@"
  run 0 tune export --model "$MODEL" --adapter "$ADAPTER" --format peft --output "$ROOT/$name-peft"
  IMPORTED="$ROOT/$name-imported/adapter.safetensors"
  run 0 tune import --model "$MODEL" --peft "$ROOT/$name-peft" --output "$IMPORTED"
  [ "$(printf '%s' "$out" | jq -r .path)" = "$IMPORTED" ] || fail "the import reported another path than $IMPORTED: $out"
  [ "$(jq -cS 'del(.train)' "${IMPORTED%.safetensors}.json")" = "$(jq -cS 'del(.train)' "$SIDECAR")" ] \
    || fail "the imported sidecar declares another adapter than the exported one: $(cat "${IMPORTED%.safetensors}.json")"
  [ "$(factors "$IMPORTED")" = "$(factors "$ADAPTER")" ] || fail "the imported adapter holds other tensors than the exported one"
  [ "$(evaluated "$IMPORTED")" = "$(evaluated "$ADAPTER")" ] || fail "the imported adapter scores otherwise than the one it was exported from"
}

an_exported_adapter_is_imported_as_it_was() {
  round_trip plain
  jq -e --arg from "$ROOT/plain-peft" '.train.imported.format == "peft" and .train.imported.from == $from' \
    "${IMPORTED%.safetensors}.json" >/dev/null || fail "the imported sidecar does not record where it came from"
  passed an_exported_adapter_is_imported_as_it_was
}

the_variants_are_imported_as_they_were() {
  round_trip stabilized --rank-stabilized
  round_trip decomposed --dora
  passed the_variants_are_imported_as_they_were
}

# peft NAME CONFIG PAIR...: a PEFT directory at $ROOT/NAME whose
# adapter_config.json is CONFIG and whose weights hold a rank-2 pair of
# zeros for each PAIR, a module path below base_model.model followed by its
# output width (64 for a query, 32 for a value).
peft() {
  dir="$ROOT/$1"
  mkdir -p "$dir"
  printf '%s' "$2" >"$dir/adapter_config.json"
  shift 2
  header='{'
  offset=0
  : >"$dir/data"
  for pair in "$@"; do
    module=${pair% *}
    outputs=${pair#* }
    a=$((2 * 64 * 4))
    b=$((outputs * 2 * 4))
    header="$header\"base_model.model.$module.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2,64],\"data_offsets\":[$offset,$((offset + a))]},"
    offset=$((offset + a))
    header="$header\"base_model.model.$module.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[$outputs,2],\"data_offsets\":[$offset,$((offset + b))]},"
    offset=$((offset + b))
    floats "$dir/a" 128 "$ZERO"
    floats "$dir/b" $((outputs * 2)) "$ZERO"
    cat "$dir/a" "$dir/b" >>"$dir/data"
  done
  header="${header%,}}"
  safetensors "$dir/adapter_model.safetensors" "$header" "$dir/data"
  rm -f "$dir/data" "$dir/a" "$dir/b"
}
CONFIG='{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}'
Q0="model.layers.0.self_attn.q_proj 64"
V0="model.layers.0.self_attn.v_proj 32"
Q1="model.layers.1.self_attn.q_proj 64"

a_gguf_base_is_refused() {
  peft gguf-source "$CONFIG" "$Q0"
  cp -R "$MODEL" "$ROOT/gguf"
  rm "$ROOT/gguf/model.safetensors"
  : >"$ROOT/gguf/model.gguf"
  run 1 tune import --model "$ROOT/gguf" --peft "$ROOT/gguf-source" --output "$ROOT/gguf-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/gguf-source: $ROOT/gguf is a GGUF checkpoint, and a PEFT adapter names the modules of the base model's safetensors release, which a GGUF file's tensor names are not; observed: $ROOT/gguf: a .gguf file; fix: import against the base model's safetensors release (\`$OWN_PROGRAM tune import --model <release> --peft $ROOT/gguf-source --output <adapter>\`)"
  [ ! -e "$ROOT/gguf-imported" ] || fail "a refused import wrote $ROOT/gguf-imported"
  passed a_gguf_base_is_refused
}

a_config_without_its_rank_is_refused() {
  peft rankless '{"peft_type": "LORA", "lora_alpha": 4}' "$Q0"
  run 1 tune import --model "$MODEL" --peft "$ROOT/rankless" --output "$ROOT/rankless-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/rankless: its adapter_config.json lacks r, which says the rank of every pair; observed: r: absent; fix: import an adapter_config.json PEFT wrote, unedited"
  passed a_config_without_its_rank_is_refused
}

a_setting_a_ster_adapter_cannot_carry_is_refused() {
  peft biased '{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "lora_only"}' "$Q0"
  run 1 tune import --model "$MODEL" --peft "$ROOT/biased" --output "$ROOT/biased-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/biased: its adapter_config.json states bias \"lora_only\", and a $OWN_NAME adapter trains no bias; observed: bias: \"lora_only\"; fix: import a LoRA adapter trained without it, or merge this one into its base with peft and load the merged checkpoint"
  peft prompt-tuning '{"peft_type": "PROMPT_TUNING", "r": 2, "lora_alpha": 4}' "$Q0"
  run 1 tune import --model "$MODEL" --peft "$ROOT/prompt-tuning" --output "$ROOT/prompt-tuning-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/prompt-tuning: its adapter_config.json states peft_type \"PROMPT_TUNING\", and a $OWN_NAME adapter is a LoRA adapter, and this is another PEFT method; observed: peft_type: \"PROMPT_TUNING\"; fix: import a LoRA adapter trained without it, or merge this one into its base with peft and load the merged checkpoint"
  passed a_setting_a_ster_adapter_cannot_carry_is_refused
}

a_tensor_of_another_model_is_refused() {
  peft foreign "$CONFIG" "$Q0" "model.layers.0.self_attn.qkv_proj 32"
  run 1 tune import --model "$MODEL" --peft "$ROOT/foreign" --output "$ROOT/foreign-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/foreign: its weights hold base_model.model.model.layers.0.self_attn.qkv_proj.lora_A.weight, which adapts no projection of $MODEL a LoRA pair can sit on; observed: base_model.model.model.layers.0.self_attn.qkv_proj.lora_A.weight; 4 adapter tensors in all; fix: import against the base model the adapter was trained for (its adapter_config.json names it as base_model_name_or_path)"
  passed a_tensor_of_another_model_is_refused
}

pairs_missing_from_a_layer_are_refused() {
  peft uneven "$CONFIG" "$Q0" "$V0" "$Q1"
  run 1 tune import --model "$MODEL" --peft "$ROOT/uneven" --output "$ROOT/uneven-imported/adapter.safetensors"
  said "Error: importing the PEFT adapter at $ROOT/uneven: it adapts query,value at layers 0,1, but value of layer 1 carries no pair, and a $OWN_NAME adapter holds one on every target of every layer it names; observed: 3 adapted projections of the 4 its targets and layers span; fix: import an adapter trained on the same targets at every layer it adapts"
  passed pairs_missing_from_a_layer_are_refused
}

an_exported_adapter_is_imported_as_it_was
the_variants_are_imported_as_they_were
a_gguf_base_is_refused
a_config_without_its_rank_is_refused
a_setting_a_ster_adapter_cannot_carry_is_refused
a_tensor_of_another_model_is_refused
pairs_missing_from_a_layer_are_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
