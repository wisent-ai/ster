//! Sampling many continuations at once through the generation engine
//! ([`Runtime::engine`]): every request submitted, and the engine stepped
//! until the last is done.
//!
//! Each completion is the one [`Runtime::sample_tokens`] draws for its own
//! context and options — the same prompt pass, positions and keys, the
//! sampler its `options.seed` seeds, the same stopping rule — as the engine
//! states and bounds: a product over several rows may round its last bit
//! differently from one over a single row.

use wisent_errors::Fallible as Result;

use crate::model::Network;

use super::super::Runtime;
use super::Completion;
use super::engine::{PoolSettings, Submission};

impl Runtime {
    /// One unsteered sampled continuation of each of `requests` — a context,
    /// already tokenized, the options it is drawn with, and the image
    /// features its prompt pass reads, if any — in the order given, with at
    /// most `rows` continuations in any one forward pass and their keys and
    /// values in `pool`. Requests with the same tokens and the very same
    /// image features share one prompt pass.
    ///
    /// Without a declared pool, every row's sequence is one block: blocks
    /// as long as the longest any request may reach, as many as `rows`
    /// requests need when none shares a prompt with another. A request
    /// this refuses — no token to sample, a temperature past f32, a context
    /// the model has no room after, more blocks than the pool holds — is
    /// refused before any pass runs.
    pub fn sample_batch(
        &self,
        requests: Vec<Submission>,
        rows: usize,
        pool: Option<PoolSettings>,
    ) -> Result<Vec<Completion>> {
        // Every caller states its width from a setting it refuses at zero.
        assert!(rows > 0, "a batch of continuations holds at least one row per pass");
        let model = match &self.model {
            Network::Causal(model) => model,
            // T5's decoder reads an encoder output of its own request, which
            // the engine keeps no row of, so each request takes the one path
            // a single continuation takes: under its steering plan, drawn by
            // a sampler with its shaping, biases and grammar, its text cut at
            // its earliest stop text as the engine cuts a row's.
            Network::EncoderDecoder(network) => {
                return requests
                    .into_iter()
                    .map(|request| {
                        assert!(request.adapter.is_none(), "only the server chooses adapters, and its engine refuses a T5 checkpoint");
                        assert!(request.images.is_none(), "a T5 checkpoint has no vision tower, so its image features are refused before");
                        if let Some(bias) = &request.bias {
                            self.check_bias(bias)?;
                        }
                        let mut sampler = self
                            .sampler(&request.tokens, request.options)?
                            .with_bias(request.bias)
                            .with_grammar(request.grammar);
                        let mut completion = self.sample_encoder_decoder(
                            network,
                            request.tokens,
                            request.steering.as_deref(),
                            None,
                            request.options.max_new_tokens,
                            &mut sampler,
                        )?;
                        if let Some(at) = request.stops.iter().filter_map(|stop| completion.text.find(stop.as_str())).min() {
                            completion.text.truncate(at);
                        }
                        Ok(completion)
                    })
                    .collect();
            }
        };
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut longest = Vec::with_capacity(requests.len());
        for request in &requests {
            let prompt = request.tokens.len();
            self.sampler(&request.tokens, request.options)?;
            let context = self.context_room(model, prompt)?;
            // The keys a row keeps: its prompt's and every sampled token's
            // but the last.
            longest.push((prompt, prompt + request.options.max_new_tokens.min(context - prompt) - 1));
        }
        let pool = match pool {
            Some(pool) => pool,
            None => super::engine::whole_sequences(&longest, rows),
        };
        let mut engine = self.engine(rows, pool)?;
        let mut finished: Vec<Option<Completion>> = Vec::with_capacity(requests.len());
        for request in requests {
            engine.submit(request)?;
            finished.push(None);
        }
        while engine.busy() {
            for ended in engine.step()?.finished {
                finished[ended.ticket.0] = Some(ended.completion);
            }
        }
        Ok(finished
            .into_iter()
            .map(|completion| completion.expect("the engine ends every request it was given"))
            .collect())
    }
}
