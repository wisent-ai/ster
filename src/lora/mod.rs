//! Low-rank adapters: the only weights Ster ever trains, and the document that carries them.
//!
//! Ster's base model is mapped read-only from safetensors and never enters a
//! [`VarMap`], so the tensors registered here are by construction the complete
//! trainable set. An adapter is a pair `(a, b)` with `a: [rank, in]` and
//! `b: [out, rank]`; the update applied to a projection is
//! `scale * x @ a^T @ b^T`, which is the low-rank factorisation written in the
//! order that never materialises the dense `out x in` product.
//!
//! The live weights are in `adapter`; the document they are written to and
//! read back from is in `artifact`. What stays here is the shape an operator
//! asks for: which projections carry adapters, and at what rank.

use wisent_errors::Fallible as Result;
use dane::{FromData, ToData};

use crate::failures::{
    lora::{
        ALPHA_UNUSABLE, EXPERT_DECOMPOSED, LAYER_PAST, LAYERS_NONE, RANK_ZERO, TARGET_TWICE,
        TARGET_UNKNOWN, TARGETS_NONE,
    },
    refuse,
};

mod adapter;
mod artifact;
pub mod served;
mod spec;
mod vision;

pub use adapter::{Adapter, Adapters, Magnitude};
pub use artifact::{ARTIFACT_SCHEMA_VERSION, Artifact, Kind, REWARD_HEAD_TENSOR};
pub use served::Site;
pub use spec::Spec;
pub(crate) use adapter::normal_draw;
pub use vision::{VisionSite, VisionTraining, refuse_full};
pub(crate) use vision::sites as vision_sites;

/// The widths a model's projections have, which an adapter's factors must
/// match: the residual stream, the query projection, the attention output
/// (narrower than the query when a head's value is narrower than its query,
/// as in DeepSeek's latent attention), one key or value projection, the
/// feed-forward, and one routed expert's feed-forward on a mixture of
/// experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Widths {
    pub hidden: usize,
    pub attention: usize,
    pub attention_output: usize,
    pub key_value: usize,
    pub intermediate: usize,
    pub expert_intermediate: Option<usize>,
    /// A Mamba mixer's inner width, on a state-space model.
    pub state_inner: Option<usize>,
}

impl Widths {
    /// Projection dimensions of the shared causal decoder, including unequal head widths.
    pub(crate) fn for_decoder(
        config: &candle_transformers::models::llama::Config,
        architecture: &crate::model::Architecture,
    ) -> Self {
        Self {
            hidden: config.hidden_size,
            attention: architecture.attention_width(config.num_attention_heads),
            attention_output: config.num_attention_heads * architecture.value_dim(),
            key_value: config.num_key_value_heads * architecture.head_dim,
            intermediate: config.intermediate_size,
            expert_intermediate: architecture.experts.as_ref().map(|experts| experts.intermediate),
            state_inner: architecture.state_space.as_ref().map(|state_space| state_space.inner),
        }
    }
}

/// Which projections carry adapters.
///
/// `Ord` is derived because [`Adapters`] keys a [`BTreeMap`] by
/// `(layer, target)`, which is what makes adapter construction — and therefore
/// the sequence of draws from the random initialiser — reproducible for a seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, ToData, FromData)]
#[data(rename_all = "snake_case")]
pub enum Target {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
    /// One adapter shared by every routed expert's gate projection on a
    /// layer of a mixture of experts.
    ExpertGate,
    /// One adapter shared by every routed expert's up projection.
    ExpertUp,
    /// One adapter shared by every routed expert's down projection.
    ExpertDown,
    /// A Mamba mixer's input projection (`in_proj`), on a state-space model.
    StateIn,
    /// A Mamba mixer's output projection (`out_proj`).
    StateOut,
}

impl Target {
    /// Every target, in the order the refusal sentences and the CLI list them.
    pub const ALL: [Target; 12] = [
        Target::Query,
        Target::Key,
        Target::Value,
        Target::Output,
        Target::Gate,
        Target::Up,
        Target::Down,
        Target::ExpertGate,
        Target::ExpertUp,
        Target::ExpertDown,
        Target::StateIn,
        Target::StateOut,
    ];

    /// Reads a target from operator input.
    ///
    /// Both spellings are accepted: the short name Ster prints, and the
    /// Hugging Face projection name operators read off a model card. Neither is
    /// ambiguous, and refusing `q_proj` would only teach a translation table.
    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "query" | "q_proj" | "q" => Ok(Self::Query),
            "key" | "k_proj" | "k" => Ok(Self::Key),
            "value" | "v_proj" | "v" => Ok(Self::Value),
            "output" | "o_proj" | "o" => Ok(Self::Output),
            "gate" | "gate_proj" => Ok(Self::Gate),
            "up" | "up_proj" => Ok(Self::Up),
            "down" | "down_proj" => Ok(Self::Down),
            "expert_gate" | "experts.gate_proj" | "w1" => Ok(Self::ExpertGate),
            "expert_up" | "experts.up_proj" | "w3" => Ok(Self::ExpertUp),
            "expert_down" | "experts.down_proj" | "w2" => Ok(Self::ExpertDown),
            "state_in" | "in_proj" => Ok(Self::StateIn),
            "state_out" | "out_proj" => Ok(Self::StateOut),
            _ => Err(refuse(
                &TARGET_UNKNOWN,
                &[("target", &format!("{text:?}")), ("targets", text)],
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Key => "key",
            Self::Value => "value",
            Self::Output => "output",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
            Self::ExpertGate => "expert_gate",
            Self::ExpertUp => "expert_up",
            Self::ExpertDown => "expert_down",
            Self::StateIn => "state_in",
            Self::StateOut => "state_out",
        }
    }

    /// Whether the target is shared by a layer's routed experts.
    pub fn is_expert(self) -> bool {
        matches!(self, Self::ExpertGate | Self::ExpertUp | Self::ExpertDown)
    }

    /// Whether the target sits on a state-space mixer.
    pub fn is_state(self) -> bool {
        matches!(self, Self::StateIn | Self::StateOut)
    }

    /// The `(outputs, inputs)` shape of the projection this target adapts.
    ///
    /// Grouped-query attention makes key and value narrower than query, a
    /// stated `head_dim` can make the attention width differ from the
    /// residual width, and the feed-forward block is wider than the residual
    /// stream, so the adapter factors are not square and cannot be derived
    /// from `hidden` alone.
    fn widths(self, widths: Widths) -> (usize, usize) {
        // fallback: a model without experts or state-space mixers is refused
        // their targets before any adapter is sized
        // (`Architecture::check_targets`); the dense feed-forward's width
        // stands in for a width nothing reads.
        let expert = widths.expert_intermediate.unwrap_or(widths.intermediate);
        // fallback: as for the experts' width above.
        let state = widths.state_inner.unwrap_or(widths.intermediate);
        match self {
            Self::Query => (widths.attention, widths.hidden),
            Self::Output => (widths.hidden, widths.attention_output),
            Self::Key | Self::Value => (widths.key_value, widths.hidden),
            Self::Gate | Self::Up => (widths.intermediate, widths.hidden),
            Self::Down => (widths.hidden, widths.intermediate),
            Self::ExpertGate | Self::ExpertUp => (expert, widths.hidden),
            Self::ExpertDown => (widths.hidden, expert),
            Self::StateIn => (2 * state, widths.hidden),
            Self::StateOut => (widths.hidden, state),
        }
    }

    /// Whether the projection reads the residual stream, so `a` is `[rank, hidden_size]`.
    /// The output projection reads the attention width instead, which a
    /// stated `head_dim` can make different.
    fn reads_hidden(self) -> bool {
        !matches!(self, Self::Down | Self::Output | Self::ExpertDown | Self::StateOut)
    }

    /// Whether the projection writes the residual stream, so `b` is `[hidden_size, rank]`.
    /// Query writes the attention width, which need not equal the residual width.
    fn writes_hidden(self) -> bool {
        matches!(self, Self::Output | Self::Down | Self::ExpertDown | Self::StateOut)
    }
}

/// `alpha / rank`, or `alpha / sqrt(rank)` when `rank_stabilized`: the one
/// place an adapter's scale is computed, for a run, a loaded artifact, a
/// merge and an export alike.
pub fn scale(alpha: f64, rank: usize, rank_stabilized: bool) -> f64 {
    if rank_stabilized {
        alpha / (rank as f64).sqrt()
    } else {
        alpha / rank as f64
    }
}
