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
  # The hole is the list of the Hub checkpoint's state-space layers.
  said "Error: placing LoRA adapters on $MAMBA: this model's blocks are state-space mixers (Mamba) with no attention or feed-forward projection to adapt; adapters on it sit on the mixers' input and output projections (state_in, state_out) alone; observed: the family's state-space layers: " \
    "; targets asked for: state_out, query; fix: adapt the mixers with --targets state_in,state_out, or steer this model with a steering vector (\`$OWN_PROGRAM vector train --model $MAMBA\`)"
  passed a_mixer_adapter_beside_an_attention_target_is_refused
}

a_mixer_adapter_is_not_merged() {
  run 1 tune merge --model "$MAMBA" --adapter "$ADAPTER" --output "$ROOT/merged"
  said "Error: merging the state_in projection of layer 0: this model has no single state_in projection at layer 0: its family keeps that weight in experts, in a state-space or linear-attention mixer, or in no one tensor, so there is none to rewrite; observed: model: $MAMBA; artifact: $ADAPTER; fix: use the artifact at run time on this model (\`$OWN_PROGRAM generate --model $MAMBA\` with it), since a family without a state_in projection has none to rewrite"
  [ ! -e "$ROOT/merged" ] || fail "a refused merge wrote $ROOT/merged"
  passed a_mixer_adapter_is_not_merged
}

mixer_adapters_lower_the_loss
a_mixer_adapter_beside_an_attention_target_is_refused
a_mixer_adapter_is_not_merged

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
