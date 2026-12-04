#!/bin/sh
# Real test of loading a checkpoint quantized by GPTQ, AWQ or MXFP4
# (src/runtime/load/quantized/mod.rs, `<program>.model.config` quantized,
# quantized-setting, quantized-tensor), through the built binary on the
# four-layer fixture.
#
# For each method, tests/models/loading/quantize.mjs writes the fixture's
# projections in that method's packed layout, and beside it the dense
# checkpoint of exactly the weights the packing stands for. The binary
# dequantizes the first as it maps it, so it must answer and read states
# exactly as it does the second: the same greedy tokens, and the same
# states the program's `extract` writes. A quantization of other bits, a method the product
# does not dequantize, and a packed weight of another shape are refused.
#
# Usage: tests/models/loading/quantized.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=quantized . "$(dirname "$0")/../../runtime/harness.sh"

# quantize METHOD: $ROOT/METHOD (quantized) and $ROOT/METHOD-dense.
quantize() {
  node tests/models/loading/quantize.mjs "$MODEL" "$1" "$ROOT/$1" "$ROOT/$1-dense" >>"$REPORT" 2>&1 \
    || fail "the $1 checkpoint could not be written"
}

# answers_as_dense METHOD: the quantized checkpoint answers as the dense one.
answers_as_dense() {
  # Setup: the dense weights' answer.
  run 0 generate --model "$ROOT/$1-dense" --chat-template off --prompt "describe the sea ." --max-new-tokens 6 --temperature 0 --seed 1
  dense=$out
  run 0 generate --model "$ROOT/$1" --chat-template off --prompt "describe the sea ." --max-new-tokens 6 --temperature 0 --seed 1
  [ "$out" = "$dense" ] || fail "the $1 checkpoint answered '$out', its dense weights '$dense'"
}

# reads_as_dense METHOD: the quantized checkpoint reads the states the dense one does.
reads_as_dense() {
  # Setup: the dense weights' states.
  run 0 extract --model "$ROOT/$1-dense" --chat-template off --input docs/examples/prompts.json --output "$ROOT/$1-dense.states.json" --layers all
  run 0 extract --model "$ROOT/$1" --chat-template off --input docs/examples/prompts.json --output "$ROOT/$1.states.json" --layers all
  [ "$(jq -c .records "$ROOT/$1.states.json")" = "$(jq -c .records "$ROOT/$1-dense.states.json")" ] \
    || fail "the $1 checkpoint read other states than its dense weights"
}

a_gptq_checkpoint_answers_as_its_dense_weights() {
  quantize gptq
  answers_as_dense gptq
  passed a_gptq_checkpoint_answers_as_its_dense_weights
}

a_gptq_checkpoint_reads_as_its_dense_weights() {
  reads_as_dense gptq
  passed a_gptq_checkpoint_reads_as_its_dense_weights
}

an_awq_checkpoint_answers_as_its_dense_weights() {
  quantize awq
  answers_as_dense awq
  passed an_awq_checkpoint_answers_as_its_dense_weights
}

an_awq_checkpoint_reads_as_its_dense_weights() {
  reads_as_dense awq
  passed an_awq_checkpoint_reads_as_its_dense_weights
}

an_mxfp4_checkpoint_answers_as_its_dense_weights() {
  quantize mxfp4
  answers_as_dense mxfp4
  passed an_mxfp4_checkpoint_answers_as_its_dense_weights
}

an_mxfp4_checkpoint_reads_as_its_dense_weights() {
  reads_as_dense mxfp4
  passed an_mxfp4_checkpoint_reads_as_its_dense_weights
}

a_quantization_of_other_bits_is_refused() {
  cp -R "$ROOT/gptq" "$ROOT/gptq3"
  jq '.quantization_config.bits = 3' "$ROOT/gptq/config.json" >"$ROOT/gptq3/config.json"
  run 1 generate --model "$ROOT/gptq3" --chat-template off --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1
  said "Error: reading how $ROOT/gptq3/config.json is quantized: its gptq quantization_config states bits 3, and bits of 4 or 8, the widths GPTQ packs into int32 evenly; observed: quantization_config: " \
    "; fix: use a checkpoint whose quantization_config states bits of 4 or 8, the widths GPTQ packs into int32 evenly"
  passed a_quantization_of_other_bits_is_refused
}

a_packed_weight_of_another_shape_is_refused() {
  cp -R "$ROOT/awq" "$ROOT/awq-group"
  jq '.quantization_config.group_size = 16' "$ROOT/awq/config.json" >"$ROOT/awq-group/config.json"
  run 1 generate --model "$ROOT/awq-group" --chat-template off --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1
  # Groups of 16 inputs are twice as many as the 32-input groups written,
  # whichever projection is mapped first (the holes: the tensor, its part and shapes).
  said "Error: dequantizing model.layers." " of $ROOT/awq-group/model.safetensors: its model.layers." \
    ", where a awq weight of this shape stores [" "; observed: model.layers." \
    "; fix: use a checkpoint written by the quantizer its quantization_config names, unaltered"
  passed a_packed_weight_of_another_shape_is_refused
}

a_method_ster_does_not_dequantize_is_refused() {
  cp -R "$ROOT/gptq" "$ROOT/bnb"
  jq '.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": true}' "$ROOT/gptq/config.json" >"$ROOT/bnb/config.json"
  run 1 generate --model "$ROOT/bnb" --chat-template off --prompt "describe the sea ." --max-new-tokens 1 --temperature 0 --seed 1
  said "Error: choosing the decoder for $ROOT/bnb/config.json: $ROOT/bnb/config.json is a checkpoint quantized by bitsandbytes; $OWN_NAME dequantizes gptq (4 and 8 bits), awq (4 bits, its gemm layout) and mxfp4 as it maps the weights, and no other quantization; observed: quantization_config: " \
    "; fix: use the checkpoint it was quantized from, or a gptq, awq or mxfp4 quantization of it"
  passed a_method_ster_does_not_dequantize_is_refused
}

a_gptq_checkpoint_answers_as_its_dense_weights
a_gptq_checkpoint_reads_as_its_dense_weights
an_awq_checkpoint_answers_as_its_dense_weights
an_awq_checkpoint_reads_as_its_dense_weights
an_mxfp4_checkpoint_answers_as_its_dense_weights
an_mxfp4_checkpoint_reads_as_its_dense_weights
a_quantization_of_other_bits_is_refused
a_packed_weight_of_another_shape_is_refused
a_method_ster_does_not_dequantize_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
