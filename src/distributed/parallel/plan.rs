//! What a tensor-parallel rank reads of a model: the families the split
//! cannot divide, refused by name, and the config a rank's decoder is built
//! from, whose head counts and widths are its own slice's.

use wisent_errors::Fallible as Result;
use candle_transformers::models::llama::Config;

use crate::failures::{
    refuse,
    tune::parallel::{TP_INDIVISIBLE, TP_UNSPLITTABLE},
};
use crate::model::{Architecture, ExpertLayout, Positions, QkvLayout, QueryKeyNorm};

use super::super::World;

/// What `architecture` has that the column and row split of separate
/// projections does not divide, each named as a refusal names it.
fn unsplittable(architecture: &Architecture) -> Vec<&'static str> {
    let a = architecture;
    let moe = a.experts.as_ref().is_some_and(|experts| {
        experts.layout != ExpertLayout::Mixtral || experts.shared.is_some() || experts.latent.is_some()
    });
    let recurrent = a.state_space.is_some()
        || a.delta_rule.is_some()
        || a.lightning.is_some()
        || a.short_convolution.is_some()
        || a.recurrence.is_some();
    let found = [
        (a.qkv_layout != QkvLayout::Separate, "fused query, key and value projections"),
        (a.latent.is_some() || a.window_latent.is_some(), "multi-head latent attention"),
        (recurrent, "recurrent layers"),
        (a.fused_feed_forward, "a fused gate and up projection"),
        (a.conv1d, "projections stored inputs first (GPT-2's Conv1D)"),
        (
            !matches!(a.query_key_norm, QueryKeyNorm::None | QueryKeyNorm::PerHead),
            "query and key norms over the whole projection or with weights per head",
        ),
        (a.attention_sinks != u128::default(), "attention sinks per head"),
        (
            matches!(a.positions, Positions::Alibi { .. } | Positions::AlibiRoot),
            "ALiBi slopes per head",
        ),
        (
            a.output_gate || a.head_gate.is_some() || a.attention_gate.is_some(),
            "gates on attention's output",
        ),
        (
            a.value_experts.is_some() || a.side_experts.is_some() || a.shortcut_experts.is_some(),
            "value, side or shortcut experts",
        ),
        (moe, "a mixture of experts other than Mixtral's module per expert"),
        (a.query_bottleneck.is_some(), "a query bottleneck"),
        (
            a.global_attention.is_some() || a.layer_plans.is_some() || a.shared_key_values.is_some(),
            "layers with head counts or widths of their own",
        ),
        (
            a.shared_blocks.is_some()
                || a.per_layer_input.is_some()
                || a.altup_streams.is_some()
                || a.laurel_rank.is_some(),
            "shared blocks or per-layer inputs",
        ),
        (a.activation_sparsity.is_some(), "activation sparsity over the feed-forward's width"),
        (
            a.sparse_index.is_some() || a.block_index.is_some() || a.compressed.is_some() || a.inkling.is_some(),
            "sparse or compressed attention",
        ),
        (a.loops.is_some(), "looped layers"),
    ];
    found.into_iter().filter(|(present, _)| *present).map(|(_, name)| name).collect()
}

/// Refuses `model`, read as `architecture`, when `world` splits it across
/// tensor-parallel ranks and the split cannot divide it.
fn refuse_unsplittable(model: &str, architecture: &Architecture, world: &World) -> Result<()> {
    let tensor = world.mesh().tensor;
    let features = unsplittable(architecture);
    if tensor == 1 || features.is_empty() {
        return Ok(());
    }
    Err(refuse(
        &TP_UNSPLITTABLE,
        &[("model", model), ("tensor", &tensor.to_string()), ("features", &features.join(", "))],
    ))
}

/// The config and architecture `world`'s tensor-parallel rank builds its
/// decoder from: `config`'s head counts and feed-forward widths, and each
/// expert's, divided by the tensor-parallel size, refused when one does not
/// divide.
pub(crate) fn split_reading(
    model: &str,
    world: &World,
    config: &Config,
    architecture: &Architecture,
) -> Result<(Config, Architecture)> {
    let tensor = world.mesh().tensor;
    let (mut config, mut architecture) = (config.clone(), architecture.clone());
    if tensor == 1 {
        return Ok((config, architecture));
    }
    refuse_unsplittable(model, &architecture, world)?;
    let divided = |what: &str, count: usize| -> Result<usize> {
        if count.is_multiple_of(tensor) {
            return Ok(count / tensor);
        }
        Err(refuse(
            &TP_INDIVISIBLE,
            &[("model", model), ("tensor", &tensor.to_string()), ("what", what), ("count", &count.to_string())],
        ))
    };
    config.num_attention_heads = divided("the attention heads", config.num_attention_heads)?;
    config.num_key_value_heads = divided("the key-value heads", config.num_key_value_heads)?;
    config.intermediate_size = divided("the feed-forward's width", config.intermediate_size)?;
    if let Some(experts) = architecture.experts.as_mut() {
        experts.intermediate = divided("each expert's width", experts.intermediate)?;
    }
    Ok((config, architecture))
}
