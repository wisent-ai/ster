//! How a forward pass's memory settings fail: tiled attention and activation
//! checkpointing asked of a network that cannot take them, and a
//! checkpointed layer that would cut a gradient (src/model/memory/).

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static MEMORY_CAUSAL_ONLY: Cause = Cause {
    id: "memory-causal-only",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "setting {settings} on the T5 checkpoint",
    cause: "tiled attention and activation checkpointing are built into the causal decoder's attention and layer loop, and a T5 model runs its own encoder and decoder blocks",
    observed: "network: encoder-decoder (T5); asked: {settings}",
    remedy: "leave out --attention-query-tile, --attention-key-tile and --checkpoint-activations, or run the command on a causal-decoder checkpoint",
    test: "tests/tuning/memory/checkpointing.sh::a_t5_checkpoint_is_refused",
};

pub static CHECKPOINT_UNSUPPORTED: Cause = Cause {
    id: "checkpoint-unsupported",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "checkpointing the activations of {model}",
    cause: "{model}'s layers carry {streams} beside the hidden state from one layer to the next, and a checkpointed layer keeps only its hidden state, so its rerun could not reach what those carry",
    observed: "{model}: {streams}",
    remedy: "leave out --checkpoint-activations for this model",
    test: "tests/tuning/memory/checkpointing.sh::a_model_with_streams_beside_the_hidden_state_is_refused",
};

pub static CHECKPOINT_CROSSING: Cause = Cause {
    id: "checkpoint-crossing",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "checkpointing the activations of layer {layer}",
    cause: "layer {layer} leaves {left} in the forward pass for a later layer, which reads it past layer {layer}'s hidden state, so the gradient that later layer sends back through it would not reach the input a checkpointed layer keeps",
    observed: "layer {layer}: {left} left for a later layer",
    remedy: "leave out --checkpoint-activations for this model",
    test: "tests/tuning/memory/checkpointing.sh::a_layer_sharing_its_keys_is_refused",
};

pub static TILES_UNSUPPORTED: Cause = Cause {
    id: "tiles-unsupported",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "attending in tiles ({flags}) through {model}",
    cause: "{model} runs {attention}, which takes each query's scores over every key as one matrix the tiles do not compute, so under these flags it would still form that matrix whole",
    observed: "{model}: {attention}",
    remedy: "leave out --attention-query-tile and --attention-key-tile for this model",
    test: "tests/tuning/memory/tiles.sh::an_attention_tiles_do_not_compute_is_refused",
};

/// What a forward pass keeps for its backward pass and how it attends: in
/// tiles, and with each layer rerun during the backward pass.
pub static MEMORY: Operation = Operation {
    id: "ster.model.memory",
    entries: &[],
    uses: &[],
    summary: "attend in tiles that never form the whole score matrix, and keep only each layer's input in a training pass, running the layer again during the backward pass",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &MEMORY_CAUSAL_ONLY,
        &CHECKPOINT_UNSUPPORTED,
        &CHECKPOINT_CROSSING,
        &TILES_UNSUPPORTED,
    ],
};
