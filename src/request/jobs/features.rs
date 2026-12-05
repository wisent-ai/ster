//! The jobs of `vector/iti`, `vector/sae-feature` and `vector/sae-rank`:
//! each mirrors its CLI arm in src/cli/vectors — the same reads in the same
//! order, the same workflow call — and returns the document the CLI prints.

use std::path::Path;

use wisent_errors::Fallible as Result;
use dane::Value;

use ster::{
    ChatChoice, PairSet,
    sae::Autoencoder,
    workflow::{self, parse_layers},
};

use super::super::requests::{ItiRequest, SaeFeatureRequest, SaeRankRequest};

/// Mirrors `ster vector iti`.
pub(in crate::request) fn iti_job(request: ItiRequest) -> Result<Value> {
    workflow::check_heads(request.heads)?;
    let pair_set = PairSet::load(Path::new(&request.pairs))?;
    workflow::split_holdout(&pair_set, request.holdout)?;
    let mut runtime = request.model.load_runtime_at(request.precision)?;
    let chat = runtime.set_chat_template(ChatChoice::or_own(request.chat_template))?;
    let layers = crate::cli::input::layers(request.layers.as_deref(), runtime.layer_count())?;
    let intervention = workflow::iti(&runtime, &pair_set, &layers, request.heads, request.holdout)?;
    intervention.artifact.save(Path::new(&request.output))?;
    let mut summary = intervention.summary();
    chat.annotate(&mut summary)?;
    Ok(summary)
}

/// Mirrors `ster vector sae feature`.
pub(in crate::request) fn sae_feature_job(request: SaeFeatureRequest) -> Result<Value> {
    let sae = &request.sae;
    let autoencoder = Autoencoder::read(&sae.sae, sae.sae_path.as_deref(), sae.sae_revision.as_deref())?;
    autoencoder.direction(request.feature)?;
    let runtime = request.model.load_runtime_at(request.precision)?;
    parse_layers(&request.layer.to_string(), runtime.layer_count())?;
    let artifact = workflow::sae_feature(&runtime, &autoencoder, request.layer, request.feature)?;
    artifact.save(Path::new(&request.output))?;
    Ok(workflow::artifact_summary(&artifact))
}

/// Mirrors `ster vector sae rank`.
pub(in crate::request) fn sae_rank_job(request: SaeRankRequest) -> Result<Value> {
    workflow::check_top(request.top)?;
    let pair_set = PairSet::load(Path::new(&request.pairs))?;
    let sae = &request.sae;
    let autoencoder = Autoencoder::read(&sae.sae, sae.sae_path.as_deref(), sae.sae_revision.as_deref())?;
    let mut runtime = request.model.load_runtime_at(request.precision)?;
    let chat = runtime.set_chat_template(ChatChoice::or_own(request.chat_template))?;
    parse_layers(&request.layer.to_string(), runtime.layer_count())?;
    let ranking = workflow::sae_rank(&runtime, &autoencoder, &pair_set, request.layer, request.top)?;
    let mut summary = ster::json::value(&ranking);
    chat.annotate(&mut summary)?;
    Ok(summary)
}
