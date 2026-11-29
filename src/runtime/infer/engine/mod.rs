//! The generation engine: many continuations sampled at once, a request
//! admitted the moment a row is free, every row's keys and values in a
//! declared pool of blocks ([`pool`]).
//!
//! A request waits in line until a row and the blocks its longest
//! continuation could need are free. Its prompt is read by a prompt pass of
//! its own — the pass a single continuation starts with — once per distinct
//! prompt and plan: a request whose prompt token for token is one the engine
//! keeps, under the same steering plan, starts from that pass's state and
//! shares its blocks, and one that begins with a kept prompt's leading whole
//! blocks shares those and reads only the rest. A prompt is kept after its
//! last row ends, until the pool needs its blocks, the least recently used
//! dropped first. Its first token is drawn from that pass's last logits.
//! From there a row reads the token it last sampled at the position it
//! stands at, and rows standing at one position under one plan step in one
//! forward pass; rows at different positions or under different plans step
//! in different passes, the one furthest behind first, so a row admitted
//! later catches up and joins the others where their positions meet. A row
//! that samples an end of sequence, its `max_new_tokens` or the model's
//! context leaves, its blocks go back to the pool, and the next request in
//! line takes its place at once.
//!
//! The decoder takes one position per pass, so rows are never padded: a
//! padded row runs its tokens at shifted positions, which is another
//! sequence. Each row's keys are gathered from its blocks before a pass and
//! its new key written into them after, both copies, so a row's arithmetic
//! is a single continuation's on its own request, and its draws come from
//! its own sampler, seeded by its own `options.seed`. What can differ is
//! below the model: a product over several rows may round its last bit
//! differently from one over a single row.

mod admit;
mod pool;
mod step;
mod submission;

use std::collections::VecDeque;
use std::sync::Arc;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use super::sampler::Sampler;

use crate::{
    failures::{
        refuse,
        runtime::engine::{POOL_EMPTY, ROWS_NONE},
    },
    model::{Cache, Images, SteeringLlama, SteeringPlan},
};

use super::super::Runtime;
use super::{Completion, GenerationOptions};
use pool::{BlockId, Pool};
pub(in crate::runtime::infer) use pool::whole_sequences;
pub use submission::Submission;
pub use step::{Finish, Finished, Reported, Stepped};

/// What a refusal of a T5 checkpoint names as the pass it cannot run.
const ENGINE_PASS: &str = concat!("the generation engine (", crate::own_program!(), " serve and tune grpo's rollouts)");

/// The key-value pool an engine is declared with: `blocks` blocks of
/// `block_tokens` token slots each, every layer's keys and values.
#[derive(Debug, Clone, Copy)]
pub struct PoolSettings {
    pub block_tokens: usize,
    pub blocks: usize,
}

/// How the pool stands: its blocks, those free, and those promised to
/// admitted rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolUsage {
    pub blocks: usize,
    pub free: usize,
    pub reserved: usize,
}

/// A request's place in its engine: the order it was submitted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket(pub usize);

/// Refuses an engine of no rows, `rows_flag` naming the setting, or of a
/// pool with no block or no slot in a block, before any weight is read.
pub fn check_engine(rows_flag: &str, rows: usize, pool: PoolSettings) -> Result<()> {
    if rows == 0 {
        return Err(refuse(&ROWS_NONE, &[("flag", rows_flag), ("rows", &rows.to_string())]));
    }
    if pool.block_tokens == 0 || pool.blocks == 0 {
        return Err(refuse(
            &POOL_EMPTY,
            &[
                ("block_tokens", &pool.block_tokens.to_string()),
                ("blocks", &pool.blocks.to_string()),
            ],
        ));
    }
    Ok(())
}

/// A request in line.
struct Request {
    ticket: Ticket,
    tokens: Vec<u32>,
    budget: usize,
    sampler: Sampler,
    /// The temperature its sampler draws at, which its log-probs are read at.
    temperature: f64,
    /// Blocks its prompt fills, and blocks its continuation may write.
    prompt_blocks: usize,
    own: usize,
    /// Texts any of which, once its sampled text holds it, ends it.
    stops: Vec<String>,
    images: Option<Images>,
    plan: Option<Arc<SteeringPlan>>,
    adapter: Option<Arc<crate::lora::Adapters>>,
    top_logprobs: Option<usize>,
}

/// A row being sampled.
struct Row {
    ticket: Ticket,
    tokens: Vec<u32>,
    prompt: usize,
    budget: usize,
    sampler: Sampler,
    temperature: f64,
    /// The log-probability of each token it drew, at its temperature.
    logprobs: Vec<f32>,
    /// How many alternatives each drawn token reports, when it asked.
    top_logprobs: Option<usize>,
    /// What each drawn token reports, when it asked.
    reported: Vec<step::Reported>,
    table: Vec<BlockId>,
    /// Blocks promised to it and not yet taken.
    promised: usize,
    /// The prompt pass it started from.
    prefix: usize,
    stops: Vec<String>,
    /// Where its text is cut: the start of the stop text it sampled.
    cut: Option<usize>,
    plan: Option<Arc<SteeringPlan>>,
}

/// A prompt's pass, kept while a row from it is sampling or a request for
/// it waits, and after until the pool needs its blocks: its blocks, its last
/// logits, the rest of its state, and the plan it ran under.
struct Prefix {
    id: usize,
    tokens: Vec<u32>,
    images: Option<Images>,
    plan: Option<Arc<SteeringPlan>>,
    adapter: Option<Arc<crate::lora::Adapters>>,
    blocks: Vec<BlockId>,
    logits: Tensor,
    state: Cache,
    users: usize,
    /// When it was last started from, read or left, in the engine's uses.
    used: usize,
    /// Whether its state is its keys and values alone, so another prompt
    /// may start from its leading blocks.
    reusable: bool,
}

/// Rows standing at one position under one plan and adapter set, with
/// every state but their keys and values, one row each.
struct Cohort {
    rows: Vec<Row>,
    state: Cache,
    position: usize,
    plan: Option<Arc<SteeringPlan>>,
    adapter: Option<Arc<crate::lora::Adapters>>,
}

pub struct Engine<'r> {
    runtime: &'r Runtime,
    model: &'r SteeringLlama,
    rows: usize,
    context_length: usize,
    pool: Pool,
    waiting: VecDeque<Request>,
    prefixes: Vec<Prefix>,
    cohorts: Vec<Cohort>,
    tickets: usize,
    passes: usize,
    /// Uses of kept prompts so far, which orders their dropping.
    uses: usize,
    /// Every token drawn since the last step returned, by ticket.
    drawn: Vec<(Ticket, u32)>,
    /// What each token a row that asked for log-probabilities drew since
    /// the last step returned reports, by ticket.
    reported: Vec<(Ticket, Reported)>,
}

impl Runtime {
    /// An engine of at most `rows` rows per forward pass over a pool of
    /// `pool`; refused for a T5 checkpoint, whose decoder reads an encoder
    /// output of each request's own. The settings are checked by
    /// [`check_engine`] before any weight is read.
    pub fn engine(&self, rows: usize, pool: PoolSettings) -> Result<Engine<'_>> {
        let model = self.model.causal(ENGINE_PASS)?;
        assert!(rows > 0 && pool.block_tokens > 0 && pool.blocks > 0, "an engine's settings are checked before it is made");
        Ok(Engine {
            runtime: self,
            model,
            rows,
            context_length: model.config().max_position_embeddings,
            pool: Pool::new(pool.block_tokens, pool.blocks, &self.device),
            waiting: VecDeque::new(),
            prefixes: Vec::new(),
            cohorts: Vec::new(),
            tickets: Default::default(),
            passes: Default::default(),
            uses: Default::default(),
            drawn: Vec::new(),
            reported: Vec::new(),
        })
    }

    /// Whether `token` is one this model ends a sequence with.
    pub fn ends_sequence(&self, token: u32) -> bool {
        self.eos_tokens.contains(&token)
    }

    /// The prompt `tokens` closes on and the tokens sampled after it.
    pub(super) fn spelled(&self, mut tokens: Vec<u32>, prompt: usize) -> Result<Completion> {
        let text = self.spell(&tokens[prompt..])?;
        let sampled = tokens.split_off(prompt);
        Ok(Completion {
            prompt: tokens,
            tokens: sampled,
            text,
        })
    }
}

impl Engine<'_> {
    /// Whether a request waits or a row is sampling.
    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.cohorts.is_empty()
    }

    /// How the pool stands. Blocks only kept prompts no row reads hold are
    /// counted free: they are handed out the moment a request needs them.
    pub fn usage(&self) -> PoolUsage {
        PoolUsage {
            blocks: self.pool.blocks(),
            free: self.pool.free() + self.retained(),
            reserved: self.pool.reserved(),
        }
    }

    /// Forward passes run so far, prompt passes included.
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// Admits every request a free row and the pool's free blocks allow,
    /// then runs one pass of the rows furthest behind under one plan and
    /// adapter set: every token drawn, and the continuations that ended.
    pub fn step(&mut self) -> Result<Stepped> {
        let mut finished = Vec::new();
        self.admit(&mut finished)?;
        if let Some(lowest) = self.cohorts.iter().map(|cohort| cohort.position).min() {
            let (plan, adapter) = self
                .cohorts
                .iter()
                .find(|cohort| cohort.position == lowest)
                .map(|cohort| (cohort.plan.clone(), cohort.adapter.clone()))
                .expect("the lowest position is some cohort's");
            let (level, rest): (Vec<Cohort>, Vec<Cohort>) = std::mem::take(&mut self.cohorts)
                .into_iter()
                .partition(|cohort| {
                    cohort.position == lowest
                        && submission::same_plan(cohort.plan.as_ref(), plan.as_ref())
                        && submission::same_adapter(cohort.adapter.as_ref(), adapter.as_ref())
                });
            self.cohorts = rest;
            let mut rows = Vec::new();
            let mut states = Vec::with_capacity(level.len());
            for cohort in level {
                rows.extend(cohort.rows);
                states.push(cohort.state);
            }
            let state = Cache::join_rows(&states)?;
            self.advance(rows, state, lowest, (plan, adapter), &mut finished)?;
        }
        Ok(Stepped {
            drawn: std::mem::take(&mut self.drawn),
            reported: std::mem::take(&mut self.reported),
            finished,
        })
    }
}
