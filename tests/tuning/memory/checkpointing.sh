#!/bin/sh
# Real test of activation checkpointing (`--checkpoint-activations`,
# `<program>.model.memory`, docs/guide/tuning/fine-tuning.md#long-contexts)
# through the built binary on the four-layer fixture.
#
# A checkpointed run keeps each layer's input and runs the layer again
# during the backward pass; its gradients are those of the run that keeps
# every activation, so the two runs must report the same losses and write
# the same adapter to TOLERANCE (compare.sh): adapters on every layer, rows
# padded into one batch, tiled attention under it, and a steering vector
# trained after the first layer, whose later layers reach no adapter. The
# refusals are of models a checkpointed layer could not rerun exactly: a T5
# checkpoint, a DeepSeek-V4 one whose layers carry hyper-connection streams
# beside the hidden state, and a Gemma 4 one whose layers share their keys
# and values with later layers.
#
# Usage: tests/tuning/memory/checkpointing.sh   (BINARY selects the binary, default .build/kompilator/debug/<program>)
AREA=checkpointing
. "$(dirname "$0")/../harness.sh"
. "$(dirname "$0")/compare.sh"

a_checkpointed_run_trains_the_stored_runs_adapter() {
  trained stored adapter.safetensors sft "$SFT"
  trained checkpointed adapter.safetensors sft "$SFT" --checkpoint-activations
  same_adapters stored checkpointed
  passed a_checkpointed_run_trains_the_stored_runs_adapter
}

a_checkpointed_batch_trains_the_stored_batchs_adapter() {
  trained batch-stored adapter.safetensors sft "$SFT" --batch-size 2
  trained batch-checkpointed adapter.safetensors sft "$SFT" --batch-size 2 --checkpoint-activations
  same_adapters batch-stored batch-checkpointed
  passed a_checkpointed_batch_trains_the_stored_batchs_adapter
}

a_checkpointed_tiled_run_trains_the_stored_runs_adapter() {
  trained whole adapter.safetensors sft "$SFT"
  # shellcheck disable=SC2086
  trained tiled-checkpointed adapter.safetensors sft "$SFT" --checkpoint-activations $TILES
  same_adapters whole tiled-checkpointed
  passed a_checkpointed_tiled_run_trains_the_stored_runs_adapter
}

a_checkpointed_steering_vector_trains_as_stored() {
  trained vector-stored vector.json bipo "$BIPO"
  trained vector-checkpointed vector.json bipo "$BIPO" --checkpoint-activations
  same_losses vector-stored vector-checkpointed
  passed a_checkpointed_steering_vector_trains_as_stored
}

a_t5_checkpoint_is_refused() {
  tune 1 bipo "$BIPO" --model google-t5/t5-small --checkpoint-activations \
    --output "$ROOT/t5/vector.json"
  said "Error: setting --checkpoint-activations on the T5 checkpoint: tiled attention and activation checkpointing are built into the causal decoder's attention and layer loop, and a T5 model runs its own encoder and decoder blocks; observed: network: encoder-decoder (T5); asked: --checkpoint-activations; fix: leave out --attention-query-tile, --attention-key-tile and --checkpoint-activations, or run the command on a causal-decoder checkpoint"
  [ ! -e "$ROOT/t5/vector.json" ] || fail "a refused run wrote a vector"
  passed a_t5_checkpoint_is_refused
}

a_model_with_streams_beside_the_hidden_state_is_refused() {
  model=yujiepan/deepseek-v4-bf16-tiny-random
  tune 1 bipo "$BIPO" --model "$model" --checkpoint-activations \
    --output "$ROOT/streams/vector.json"
  said "Error: checkpointing the activations of $model: $model's layers carry hyper-connection streams beside the hidden state from one layer to the next, and a checkpointed layer keeps only its hidden state, so its rerun could not reach what those carry; observed: $model: hyper-connection streams; fix: leave out --checkpoint-activations for this model"
  [ ! -e "$ROOT/streams/vector.json" ] || fail "a refused run wrote a vector"
  passed a_model_with_streams_beside_the_hidden_state_is_refused
}

a_layer_sharing_its_keys_is_refused() {
  tune 1 sft "$SFT" --model yujiepan/gemma-4-e-tiny-random --targets query \
    --checkpoint-activations --output "$ROOT/shared/adapter.safetensors"
  # The holes are the layer the Hub checkpoint's config shares its keys from.
  said "Error: checkpointing the activations of layer " ": layer " " leaves its keys and values in the forward pass for a later layer, which reads it past layer " \
    "'s hidden state, so the gradient that later layer sends back through it would not reach the input a checkpointed layer keeps; observed: layer " \
    ": its keys and values left for a later layer; fix: leave out --checkpoint-activations for this model"
  [ ! -e "$ROOT/shared/adapter.safetensors" ] || fail "a refused run wrote an adapter"
  passed a_layer_sharing_its_keys_is_refused
}

a_checkpointed_run_trains_the_stored_runs_adapter
a_checkpointed_batch_trains_the_stored_batchs_adapter
a_checkpointed_tiled_run_trains_the_stored_runs_adapter
a_checkpointed_steering_vector_trains_as_stored
a_t5_checkpoint_is_refused
a_model_with_streams_beside_the_hidden_state_is_refused
a_layer_sharing_its_keys_is_refused

touch "$ROOT/passed"
echo "PASS" >>"$REPORT"
echo "PASS: $REPORT"
