//! One pass of the rows standing at one position under one plan: their keys
//! gathered from their blocks, the pass, the new keys written back, and each
//! row's draw — and how a row ends.

use std::sync::Arc;

use wisent_errors::Fallible as Result;
use candle_core::{D, DType, IndexOp, Tensor};
use candle_nn::ops::log_softmax;

use crate::model::{Cache, Mode, SteeringPlan};

use super::{Cohort, Completion, Engine, Row, Ticket};

/// Why a continuation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// It sampled an end of sequence.
    End,
    /// Its sampled text came to hold one of its stop texts, and is cut
    /// where that text starts.
    Stop,
    /// It sampled its `max_new_tokens`, or filled the model's context.
    Length,
}

/// What a continuation that asked for log-probabilities reports of one
/// token it drew: the token's log-probability and its `top_logprobs` most
/// likely tokens' with theirs, most likely first, all read from the
/// distribution it was drawn from — `log_softmax(logits / temperature)`,
/// the raw `log_softmax(logits)` at a temperature of zero.
#[derive(Debug, Clone, PartialEq)]
pub struct Reported {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// A continuation that ended, why, the log-probability of each token it
/// drew at its temperature ([`draw`]), and, when it asked for them, what
/// each token reports ([`Reported`]).
#[derive(Debug, Clone)]
pub struct Finished {
    pub ticket: Ticket,
    pub completion: Completion,
    pub finish: Finish,
    pub logprobs: Vec<f32>,
    pub reported: Vec<Reported>,
}

/// What one step did: every token drawn, by ticket and in order, what each
/// token of a continuation that asked for log-probabilities reports, and
/// the continuations that ended.
#[derive(Debug, Clone)]
pub struct Stepped {
    pub drawn: Vec<(Ticket, u32)>,
    pub reported: Vec<(Ticket, Reported)>,
    pub finished: Vec<Finished>,
}

/// One token a row drew: the token, its log-probability at the row's
/// temperature, and what it reports when the row asked.
pub(super) struct Drawn {
    token: u32,
    logprob: f32,
    reported: Option<Reported>,
}

impl Engine<'_> {
    /// One pass of `rows`, all at `position` and all under `plan` and the
    /// served adapter set `adapter`, and their draws.
    pub(super) fn advance(
        &mut self,
        mut rows: Vec<Row>,
        mut state: Cache,
        position: usize,
        (plan, adapter): (Option<Arc<SteeringPlan>>, Option<Arc<crate::lora::Adapters>>),
        finished: &mut Vec<Finished>,
    ) -> Result<()> {
        let device = self.runtime.device().clone();
        let mut slots = Vec::with_capacity(rows.len() * position);
        for row in &mut rows {
            self.pool.prepare(&mut row.table, &mut row.promised, position)?;
            slots.extend((0..position).map(|earlier| self.pool.slot(&row.table, earlier) as u32));
        }
        let slots = Tensor::from_vec(slots, rows.len() * position, &device)?;
        state.put_keys_values(self.pool.gather(&slots, rows.len(), position)?);
        let last: Vec<u32> = rows
            .iter()
            .map(|row| *row.tokens.last().expect("a sampling row has drawn a token"))
            .collect();
        let input = Tensor::from_vec(last, (rows.len(), 1), &device)?;
        // Every pass after the prompt's reads a sampled token.
        let steering = plan.as_deref().and_then(|plan| plan.for_pass(false));
        // `SteeringLlama::forward_clamped` runs `Mode::DECODE`.
        let logits = crate::lora::served::with(adapter.as_ref(), || {
            self.model.forward_clamped(&input, position, &mut state, steering, None)
        })?
        .into_logits(Mode::DECODE.readout)?;
        self.passes += 1;
        let kvs = state.take_keys_values();
        let written: Vec<usize> = rows.iter().map(|row| self.pool.slot(&row.table, position)).collect();
        self.pool.write_step(&kvs, &written, position)?;
        let count = rows.len();
        let mut kept = Vec::with_capacity(count);
        let mut slabs = Vec::with_capacity(count);
        for (slab, mut row) in rows.into_iter().enumerate() {
            let drawn = draw(&mut row, &logits.i(slab)?)?;
            if let Some(row) = self.drew(row, drawn, finished)? {
                slabs.push(slab);
                kept.push(row);
            }
        }
        if kept.is_empty() {
            return Ok(());
        }
        let state = if slabs.len() == count { state } else { state.select_rows(&slabs)? };
        self.cohorts.push(Cohort {
            rows: kept,
            state,
            position: position + 1,
            plan,
            adapter,
        });
        Ok(())
    }

    /// `row` having drawn `drawn`: the token recorded, and the row handed
    /// back to go on, or retired into `finished` when it ended — at an end
    /// of sequence, at a stop text its sampled text now holds, or at its
    /// budget or the model's context.
    pub(super) fn drew(&mut self, mut row: Row, drawn: Drawn, finished: &mut Vec<Finished>) -> Result<Option<Row>> {
        let next = drawn.token;
        row.tokens.push(next);
        row.logprobs.push(drawn.logprob);
        if let Some(reported) = drawn.reported {
            self.reported.push((row.ticket, reported.clone()));
            row.reported.push(reported);
        }
        self.drawn.push((row.ticket, next));
        let finish = if self.runtime.eos_tokens.contains(&next) {
            Some(Finish::End)
        } else if let Some(at) = self.stopped(&row)? {
            row.cut = Some(at);
            Some(Finish::Stop)
        } else if row.tokens.len() >= self.context_length || row.tokens.len() - row.prompt >= row.budget {
            Some(Finish::Length)
        } else {
            None
        };
        match finish {
            Some(finish) => {
                self.retire(row, finish, finished)?;
                Ok(None)
            }
            None => Ok(Some(row)),
        }
    }

    /// Where the earliest of `row`'s stop texts starts in its sampled text,
    /// when the text holds one.
    fn stopped(&self, row: &Row) -> Result<Option<usize>> {
        if row.stops.is_empty() {
            return Ok(None);
        }
        let text = self.runtime.spell(&row.tokens[row.prompt..])?;
        Ok(row.stops.iter().filter_map(|stop| text.find(stop.as_str())).min())
    }

    /// Hands `row`'s blocks and promises back and its completion out, its
    /// text cut where its stop text starts.
    fn retire(&mut self, row: Row, finish: Finish, finished: &mut Vec<Finished>) -> Result<()> {
        self.pool.release(&row.table);
        self.pool.unreserve(row.promised);
        self.leave(row.prefix);
        let mut completion = self.runtime.spelled(row.tokens, row.prompt)?;
        if let Some(at) = row.cut {
            completion.text.truncate(at);
        }
        finished.push(Finished {
            ticket: row.ticket,
            completion,
            finish,
            logprobs: row.logprobs,
            reported: row.reported,
        });
        Ok(())
    }
}

/// `row`'s next token drawn from `logits`, its `[vocab]` logits, shaped as
/// its sampler shapes them (penalties, biases, min-p; untouched when it was
/// asked none); the token's log-probability at the row's temperature: the
/// log-softmax of the shaped logits divided by it, the distribution the
/// sampler draws from before any top-k or top-p cut. At a temperature of
/// zero the sampler takes the most likely token, which it draws with
/// probability one, so its log-probability is 0. A row that asked for
/// log-probabilities also gets what the token reports.
pub(super) fn draw(row: &mut Row, logits: &Tensor) -> Result<Drawn> {
    let logits = &row.sampler.shape(logits)?;
    let token = row.sampler.sample_shaped(logits)?;
    let wide = logits.to_dtype(DType::F32)?;
    let logprob = if row.temperature <= 0.0 {
        0.0
    } else {
        log_softmax(&(&wide / row.temperature)?, D::Minus1)?
            .i(token as usize)?
            .to_scalar::<f32>()?
    };
    let reported = match row.top_logprobs {
        None => None,
        Some(top) => {
            let scaled = if row.temperature <= 0.0 { wide } else { (&wide / row.temperature)? };
            let all = log_softmax(&scaled, D::Minus1)?.to_vec1::<f32>()?;
            let mut ranked: Vec<(u32, f32)> = all
                .iter()
                .enumerate()
                .map(|(id, value)| (id as u32, *value))
                .collect();
            // Most likely first; equal ones by id, so a report is stable.
            ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
            ranked.truncate(top);
            Some(Reported {
                token,
                logprob: all[token as usize],
                top: ranked,
            })
        }
    };
    Ok(Drawn {
        token,
        logprob,
        reported,
    })
}
