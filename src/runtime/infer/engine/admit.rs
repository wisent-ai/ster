//! Letting requests in: the line, the prompt passes rows start from, and
//! the prompts kept while a row or a request needs them — and after, until
//! the pool needs their blocks, so a later prompt that begins with one's
//! whole blocks starts from them.

use wisent_errors::Fallible as Result;
use candle_core::{IndexOp, Tensor};

use crate::model::Mode;

use super::step::draw;
use super::submission::{same_adapter, same_plan, same_prompt};
use super::{Cohort, Engine, Finished, Prefix, Request, Row};

impl Engine<'_> {
    /// Admits requests from the front of the line while a row is free and
    /// the pool can promise the front one its blocks — those of its prompt
    /// unless its prompt's pass is kept (or, past the leading whole blocks
    /// it shares with a kept prompt, those of the rest), and those its
    /// continuation may write. Kept prompts no row reads are dropped, least
    /// recently used first, while the front needs their blocks. The front
    /// request that still cannot be promised them waits, and every request
    /// behind it, so the line keeps its order.
    pub(super) fn admit(&mut self, finished: &mut Vec<Finished>) -> Result<()> {
        while self.live() < self.rows {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let kept = self.prefixes.iter().position(|prefix| {
                same_prompt(
                    &prefix.tokens,
                    prefix.images.as_ref(),
                    (prefix.plan.as_ref(), prefix.adapter.as_ref()),
                    &front.tokens,
                    front.images.as_ref(),
                    (front.plan.as_ref(), front.adapter.as_ref()),
                )
            });
            let donor = match kept {
                Some(_) => None,
                None => self.donor(front),
            };
            let prompt_blocks = match (kept, donor) {
                (Some(_), _) => Default::default(),
                (None, Some((_, shared))) => front.prompt_blocks - shared,
                (None, None) => front.prompt_blocks,
            };
            if prompt_blocks + front.own > self.pool.available() {
                let spared = [kept, donor.map(|(at, _)| at)];
                if self.evict_one(&spared) {
                    continue;
                }
                break;
            }
            let request = self.waiting.pop_front().expect("the front of the line was read above");
            let at = match (kept, donor) {
                (Some(at), _) => at,
                (None, Some((at, shared))) => self.prefill(&request, Some((at, shared)))?,
                (None, None) => self.prefill(&request, None)?,
            };
            self.start(request, at, finished)?;
        }
        Ok(())
    }

    /// Rows sampling now.
    fn live(&self) -> usize {
        self.cohorts.iter().map(|cohort| cohort.rows.len()).sum()
    }

    /// The kept prompt `request` shares the most leading whole blocks with,
    /// and how many, when it shares at least one and has a token left past
    /// them: read without images, under the same plan, by a model whose
    /// prompt state is its keys and values alone.
    fn donor(&self, request: &Request) -> Option<(usize, usize)> {
        if request.images.is_some() {
            return None;
        }
        let block = self.pool.block_tokens();
        self.prefixes
            .iter()
            .enumerate()
            .filter(|(_, prefix)| {
                prefix.images.is_none()
                    && prefix.reusable
                    && same_plan(prefix.plan.as_ref(), request.plan.as_ref())
                    && same_adapter(prefix.adapter.as_ref(), request.adapter.as_ref())
            })
            .map(|(at, prefix)| {
                let common = prefix
                    .tokens
                    .iter()
                    .zip(&request.tokens)
                    .take_while(|(left, right)| left == right)
                    .count();
                // A block is shared only when the prompt that wrote it
                // filled it, and the request keeps a token to run after.
                let whole = common.min(prefix.tokens.len()).min(request.tokens.len() - 1) / block;
                (at, whole.min(prefix.tokens.len() / block))
            })
            .filter(|(_, shared)| *shared > 0)
            .max_by_key(|(at, shared)| (*shared, std::cmp::Reverse(*at)))
    }

    /// Drops the least recently used kept prompt no row reads, other than
    /// the ones at `spared`, handing its blocks back; says whether one was
    /// dropped.
    fn evict_one(&mut self, spared: &[Option<usize>]) -> bool {
        let oldest = self
            .prefixes
            .iter()
            .enumerate()
            .filter(|(at, prefix)| prefix.users == 0 && !spared.contains(&Some(*at)))
            .min_by_key(|(_, prefix)| prefix.used)
            .map(|(at, _)| at);
        let Some(at) = oldest else {
            return false;
        };
        let dropped = self.prefixes.remove(at);
        self.pool.release(&dropped.blocks);
        true
    }

    /// The prompt pass of `request`, alone, as a single continuation runs
    /// it, under the request's plan: its keys and values written into
    /// blocks taken now, its last logits and its other state kept. With a
    /// `donor` — a kept prompt and how many of its leading whole blocks the
    /// request shares — those blocks are shared, their keys and values
    /// gathered, and the pass reads only the tokens after them. Its index
    /// among the kept prompts.
    fn prefill(&mut self, request: &Request, donor: Option<(usize, usize)>) -> Result<usize> {
        let mut cache = self.runtime.cache(self.model, true)?;
        // The image features fill the image tokens of this pass alone, as
        // they fill a single continuation's first pass.
        if let Some(images) = request.images.clone() {
            cache.set_images(images);
        }
        let block = self.pool.block_tokens();
        let (mut table, start) = match donor {
            Some((at, shared)) => {
                let table: Vec<_> = self.prefixes[at].blocks[..shared].to_vec();
                self.pool.share(&table);
                let start = shared * block;
                let slots: Vec<u32> = (0..start).map(|position| self.pool.slot(&table, position) as u32).collect();
                let slots = Tensor::from_vec(slots, start, self.runtime.device())?;
                cache.put_keys_values(self.pool.gather(&slots, 1, start)?);
                self.prefixes[at].used = self.tick();
                (table, start)
            }
            None => (Vec::new(), 0),
        };
        let input = Tensor::new(&request.tokens[start..], self.runtime.device())?.unsqueeze(0)?;
        let plan = request.plan.as_deref().and_then(|plan| plan.for_pass(true));
        let logits = crate::lora::served::with(request.adapter.as_ref(), || {
            self.model.forward_clamped(&input, start, &mut cache, plan, None)
        })?
        .into_logits(Mode::DECODE.readout)?;
        self.passes += 1;
        let kvs = cache.take_keys_values();
        let shared = table.len();
        table.extend((shared..request.prompt_blocks).map(|_| self.pool.take()));
        self.pool.write_prompt(&kvs, &table, shared)?;
        let reusable = cache.holds_only_keys_values();
        let used = self.tick();
        self.prefixes.push(Prefix {
            id: request.ticket.0,
            tokens: request.tokens.clone(),
            images: request.images.clone(),
            plan: request.plan.clone(),
            adapter: request.adapter.clone(),
            blocks: table,
            logits: logits.i(0)?,
            state: cache,
            users: Default::default(),
            used,
            reusable,
        });
        Ok(self.prefixes.len() - 1)
    }

    /// The next use count, by which kept prompts are dropped oldest first.
    fn tick(&mut self) -> usize {
        self.uses += 1;
        self.uses
    }

    /// `request` as a row from the kept prompt at `at`: its blocks shared,
    /// its own promised, its first token drawn from the prompt's logits.
    fn start(&mut self, request: Request, at: usize, finished: &mut Vec<Finished>) -> Result<()> {
        let used = self.tick();
        let prefix = &mut self.prefixes[at];
        prefix.users += 1;
        prefix.used = used;
        let table = prefix.blocks.clone();
        let logits = prefix.logits.clone();
        let state = prefix.state.clone();
        let id = prefix.id;
        self.pool.share(&table);
        self.pool.reserve(request.own);
        let plan = request.plan.clone();
        let adapter = request.adapter.clone();
        let mut row = Row {
            ticket: request.ticket,
            prompt: request.tokens.len(),
            tokens: request.tokens,
            budget: request.budget,
            sampler: request.sampler,
            temperature: request.temperature,
            logprobs: Vec::new(),
            top_logprobs: request.top_logprobs,
            reported: Vec::new(),
            table,
            promised: request.own,
            prefix: id,
            stops: request.stops,
            cut: None,
            plan: plan.clone(),
        };
        let drawn = draw(&mut row, &logits)?;
        if let Some(row) = self.drew(row, drawn, finished)? {
            self.cohorts.push(Cohort {
                position: row.tokens.len() - 1,
                rows: vec![row],
                state,
                plan,
                adapter,
            });
        }
        Ok(())
    }

    /// A row of the kept prompt `id` is done: the prompt stays kept, its
    /// blocks held, so a later request for it or for its leading blocks
    /// starts from it; [`Engine::admit`] drops it once the pool needs them.
    pub(super) fn leave(&mut self, id: usize) {
        let used = self.tick();
        if let Some(prefix) = self.prefixes.iter_mut().find(|prefix| prefix.id == id) {
            prefix.users -= 1;
            prefix.used = used;
        }
    }

    /// Blocks only kept prompts no row reads hold: free to take once those
    /// prompts are dropped.
    pub(super) fn retained(&self) -> usize {
        self.prefixes
            .iter()
            .filter(|prefix| prefix.users == 0)
            .flat_map(|prefix| prefix.blocks.iter())
            .filter(|&&block| self.pool.held_once(block))
            .count()
    }
}
