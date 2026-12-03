#!/bin/sh
# Real test of adapters on a state-space model's mixers (`state_in`,
# `state_out`), through `<program> tune sft`, `<program> tune evaluate` and `<program> tune
# merge` on the tiny random Mamba the Hugging Face Hub publishes,
# downloaded into this run's cache:
#
# - trained mixer adapters lower the loss on the examples they were trained
#   on below the bare model's, so the update reaches the mixers;
# - attention targets stay refused on the family, and merging a mixer
#   adapter is refused, since it is applied at run time alone.
#
# These runs need the network.
#
# Usage: tests/tuning/families/state.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=families-state
. "$(dirname "$0")/../harness.sh"

MAMBA=hf-internal-testing/tiny-random-MambaForCausalLM
ADAPTER="$ROOT/mixers/adapter.safetensors"
# loss ARGS...: the loss the program's `tune evaluate` reports on the examples.
loss() {
  run 0 tune evaluate --model "$MAMBA" --examples "$ROOT/examples.json" --max-sequence 64 --batch-size 1 "$@"
  printf '%s' "$out" | jq -r '.loss'
}

mixer_adapters_lower_the_loss() {
  tune 0 sft "$SFT" --model "$MAMBA" --targets state_in,state_out --layers all \
    --learning-rate 0.01 --epochs 4 --output "$ADAPTER"
  jq -e '.targets == ["state_in", "state_out"]' "$ROOT/mixers/adapter.json" >/dev/null \
    || fail "the adapter does not list the mixer targets: $(cat "$ROOT/mixers/adapter.json")"
  bare=$(loss)
  adapted=$(loss --adapter "$ADAPTER")
  jq -en --argjson bare "$bare" --argjson adapted "$adapted" '$adapted < $bare' >/dev/null \
    || fail "the mixer adapters did not lower the loss: bare $bare, adapted $adapted"
  passed mixer_adapters_lower_the_loss
}

a_mixer_adapter_beside_an_attention_target_is_refused() {
  tune 1 sft "$SFT" --model "$MAMBA" --targets state_out,query --layers all --output "$ROOT/both/adapter.safetensors"
  said "this model's blocks are state-space mixers (Mamba) with no attention or feed-forward projection to adapt"
  passed a_mixer_adapter_beside_an_attention_target_is_refused
}

a_mixer_adapter_is_not_merged() {
  run 1 tune merge --model "$MAMBA" --adapter "$ADAPTER" --output "$ROOT/merged"
  said "projection of layer 0: this model has no single state_in projection at layer 0"
  [ ! -e "$ROOT/merged" ] || fail "a refused merge wrote $ROOT/merged"
  passed a_mixer_adapter_is_not_merged
}

mixer_adapters_lower_the_loss
a_mixer_adapter_beside_an_attention_target_is_refused
a_mixer_adapter_is_not_merged

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
