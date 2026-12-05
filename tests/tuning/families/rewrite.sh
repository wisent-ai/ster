#!/bin/sh
# Real test of the rewrites a checkpoint's family rules out
# (`<program>.tune.fit`), through the program's `tune export` and the program's `vector ablate` on
# tiny random checkpoints the Hugging Face Hub publishes, downloaded into
# this run's cache: GPT-2, which stores query, key and value fused in one
# Conv1D `c_attn` and its attention output transposed in `c_proj`, and
# Mixtral, whose feed-forward is experts with no single down projection.
#
# The GPT-2 adapters are real ones the program's `tune sft` trains on its layer 0;
# the Mixtral direction is written by hand for its 64-wide residual stream,
# as tests/tuning/scales/rewrite.sh writes the directions it ablates. Every
# refusal exits 1 and writes no output directory. These runs need the
# network.
#
# Usage: tests/tuning/families/rewrite.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=families
. "$(dirname "$0")/../harness.sh"

GPT2=hf-internal-testing/tiny-random-gpt2
MIXTRAL=hf-internal-testing/tiny-random-MixtralForCausalLM
# gpt2_adapter TARGET: a real adapter of TARGET on GPT-2's layer 0, at
# $ADAPTER, its sidecar naming GPT-2.
gpt2_adapter() {
  ADAPTER="$ROOT/gpt2-$1/adapter.safetensors"
  tune 0 sft "$SFT" --model "$GPT2" --targets "$1" --layers 0 --output "$ADAPTER"
  [ "$(jq -r .model "$ROOT/gpt2-$1/adapter.json")" = "$GPT2" ] || fail "the adapter names another model than $GPT2"
}
# exported NAME: the program tune export of $ADAPTER on GPT-2 into $ROOT/NAME,
# refused before the directory is created.
exported() {
  run 1 tune export --model "$GPT2" --adapter "$ADAPTER" --format peft --output "$ROOT/$1"
  [ ! -e "$ROOT/$1" ] || fail "a refused export wrote $ROOT/$1"
}

a_fused_projection_is_refused_for_export() {
  gpt2_adapter query
  exported peft-query
  said "Error: exporting the query projection of layer 0: this model stores the query projection fused with others in one tensor, and PEFT has no module of its own for one part of a fused tensor; observed: tensor: transformer.h.0.attn.c_attn.weight; fix: merge the adapter with \`${OWN_ID} tune merge --model $GPT2 --adapter $ADAPTER\` instead, which writes the update into the rows the projection owns"
  passed a_fused_projection_is_refused_for_export
}

a_transposed_projection_is_refused_for_export() {
  gpt2_adapter output
  exported peft-output
  said "Error: exporting the output projection of layer 0: this model stores the output projection transposed (GPT-2's Conv1D), and a PEFT LoRA module's factors are laid out for a Linear weight, so PEFT would apply them to the wrong axes; observed: tensor: transformer.h.0.attn.c_proj.weight; fix: merge the adapter with \`${OWN_ID} tune merge --model $GPT2 --adapter $ADAPTER\` instead"
  passed a_transposed_projection_is_refused_for_export
}

# An ablation rewrites the attention output and the down projection of
# every layer its direction names; Mixtral's down projections are experts.
a_layer_without_the_projection_is_refused() {
  VECTOR="$ROOT/mixtral-calm.json"
  jq -n --arg model "$MIXTRAL" '{schema_version: 1, product: "'"${OWN_ID}"'", model: $model,
    model_revision: null, trait_name: "calm", method: "handmade", hidden_size: 64,
    vectors: [{layer: 0, values: [range(64) | 0.5], train_margin: 0, train_accuracy: 0}]}' >"$VECTOR"
  run 1 vector ablate --model "$MIXTRAL" --vector "$VECTOR" --strength 1 --output "$ROOT/ablated-mixtral"
  said "Error: ablating the down projection of layer 0: this model has no single down projection at layer 0: its family keeps that weight in experts, in a state-space or linear-attention mixer, or in no one tensor, so there is none to rewrite; observed: model: $MIXTRAL; artifact: $VECTOR; fix: use the artifact at run time on this model (\`${OWN_ID} generate --model $MIXTRAL\` with it), since a family without a down projection has none to rewrite"
  [ ! -e "$ROOT/ablated-mixtral" ] || fail "a refused ablation wrote $ROOT/ablated-mixtral"
  passed a_layer_without_the_projection_is_refused
}

a_fused_projection_is_refused_for_export
a_transposed_projection_is_refused_for_export
a_layer_without_the_projection_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
