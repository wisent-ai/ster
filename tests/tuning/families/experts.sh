#!/bin/sh
# Real test of adapters shared by a layer's routed experts (`expert_gate`,
# `expert_up`, `expert_down`), through `<program> tune sft`, `<program> tune
# evaluate` and `<program> tune merge` on the tiny random Mixtral the Hugging
# Face Hub publishes, downloaded into this run's cache:
#
# - trained shared expert adapters lower the loss on the examples they were
#   trained on below the bare model's, so the update reaches the experts;
# - the adapter lists the expert targets it was trained with;
# - merging is refused, since the update belongs to every expert's tensor
#   and to no one tensor.
#
# These runs need the network.
#
# Usage: tests/tuning/families/experts.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=families-experts
. "$(dirname "$0")/../harness.sh"

MIXTRAL=hf-internal-testing/tiny-random-MixtralForCausalLM
ADAPTER="$ROOT/experts/adapter.safetensors"
# loss ARGS...: the mean loss the program's `tune evaluate` reports on the examples.
loss() {
  run 0 tune evaluate --model "$MIXTRAL" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 "$@"
  printf '%s' "$out" | jq -r '.loss'
}

shared_expert_adapters_lower_the_loss() {
  tune 0 sft "$SFT" --model "$MIXTRAL" --targets expert_gate,expert_up,expert_down --layers all \
    --learning-rate 0.01 --epochs 4 --output "$ADAPTER"
  jq -e '.targets == ["expert_gate", "expert_up", "expert_down"]' "$ROOT/experts/adapter.json" >/dev/null \
    || fail "the adapter does not list the expert targets: $(cat "$ROOT/experts/adapter.json")"
  bare=$(loss)
  adapted=$(loss --adapter "$ADAPTER")
  jq -en --argjson bare "$bare" --argjson adapted "$adapted" '$adapted < $bare' >/dev/null \
    || fail "the shared expert adapters did not lower the loss: bare $bare, adapted $adapted"
  passed shared_expert_adapters_lower_the_loss
}

a_shared_expert_adapter_is_not_merged() {
  run 1 tune merge --model "$MIXTRAL" --adapter "$ADAPTER" --output "$ROOT/merged"
  said "Error: merging the expert_gate projection of layer 0: this model has no single expert_gate projection at layer 0: its family keeps that weight in experts, in a state-space or linear-attention mixer, or in no one tensor, so there is none to rewrite; observed: model: $MIXTRAL; artifact: $ADAPTER; fix: use the artifact at run time on this model (\`$OWN_PROGRAM generate --model $MIXTRAL\` with it), since a family without a expert_gate projection has none to rewrite"
  [ ! -e "$ROOT/merged" ] || fail "a refused merge wrote $ROOT/merged"
  passed a_shared_expert_adapter_is_not_merged
}

shared_expert_adapters_lower_the_loss
a_shared_expert_adapter_is_not_merged

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
