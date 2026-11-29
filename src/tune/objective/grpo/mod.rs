//! Group-relative policy optimization.
//!
//! The other trainers here learn from text someone already wrote. This one
//! learns from text the policy writes: for each prompt it draws a group of
//! completions, scores them, and pushes the policy toward the ones that scored
//! above their own group's average. There is no target sequence anywhere in it.
//!
//! The pieces that are decisions rather than details:
//!
//! * **The baseline is the group.** Classic policy gradient needs a value model
//!   to tell it whether a reward was good. GRPO does not: it samples several
//!   completions for the same prompt and uses their mean as the baseline, which
//!   removes an entire second network and makes the advantage scale-free. The
//!   advantage divides by the group's *sample* standard deviation (`n - 1`),
//!   the estimator DeepSeekMath and TRL's `GRPOTrainer` use. What it costs is
//!   `--group` generations per prompt, and that is the dominant cost of the
//!   whole loop.
//!
//! * **A degenerate group teaches nothing, and says so quietly.** If every
//!   completion in a group scores the same, the deviations are all zero and so
//!   are the advantages, and the group contributes only its KL term. That falls
//!   out of the arithmetic rather than being special-cased, and it is why an
//!   epsilon in the denominator would be wrong: it would turn "no signal" into
//!   "amplify the rounding".
//!
//! * **Every token is scored where it was sampled.** The sampler draws each
//!   token from the logits divided by `--temperature`, and the policy and the
//!   reference are scored on the same divided logits, as TRL's
//!   `GRPOTrainer` scores them. `--top-p` is refused below 1: a nucleus
//!   truncates the distribution the tokens come from, and log-probabilities
//!   of the whole distribution would then describe a policy nothing was
//!   sampled from.
//!
//! * **By default the ratio is exactly one, and is written anyway.** GRPO's
//!   objective carries the importance ratio `pi_theta / pi_old`. With one
//!   gradient step per sampling round — the default — `pi_old` *is*
//!   `pi_theta` at the moment of the step, and both are the very
//!   temperature-scaled distribution the completions were drawn from, so the
//!   ratio is exactly one in value and its gradient is exactly the policy
//!   gradient. Writing it as `exp(logp - logp.detach())` rather than
//!   collapsing it to `logp * A` costs one exponential, needs no second
//!   forward pass to recover `logp_old`, and keeps the reported loss on the
//!   same scale as the published objective: `-A + beta * KL` rather than an
//!   unbounded log-probability. Several steps per round, the clipped and
//!   sequence ratios, token aggregation, unscaled advantages, dynamic
//!   sampling, overlong shaping and truncated importance sampling are each
//!   behind a flag, in `loss/`.
//!
//! * **The KL is the k3 estimator.** `exp(d) - d - 1` for `d = logp_ref -
//!   logp_theta`, both at the sampling temperature, is non-negative for every
//!   sample and, the tokens being drawn from `pi_theta` itself, unbiased for
//!   the divergence, where the naive `-d` is neither. The reference is the
//!   frozen base — the same weights with the adapters skipped — for the same
//!   reason preference optimization uses it: it is already mapped.
//!
//! * **The prompts are shuffled every iteration** from the run's seed, as
//!   the other trainers shuffle every epoch, so the groups folded into one
//!   step are not the same neighbours every pass.
//!
//! A run given a checkpoint directory writes its state there every
//! `--checkpoint-every` steps, and a run given `--resume` continues from the
//! newest one exactly where it stopped: the draw counter that seeds every
//! sample, the optimizer's moments and steps, the iteration's prompt order,
//! and the totals of the iteration in progress are the ones the stopped run
//! had. A checkpoint is refused when the reward changed under it — a reward
//! artifact by the digest of its files, a scorer or an environment by its
//! address.

use std::path::Path;

use wisent_errors::Fallible as Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::super::{checkpoint::Position, preflight::Trainable, run};
use crate::{
    runtime::Runtime,
    workflow::{self, PromptSet},
};

mod group;
mod loss;
mod reward;
mod rollout;
mod running;
mod totals;

pub use group::Play;
pub use loss::{AdvantageScale, Aggregate, Clip, Objective, Ratio, Resample};
pub use reward::{Environment, GrpoIteration, GrpoOptions, GrpoReport, Reward};
pub use rollout::{Partner, ReferenceSource, RolloutSettings, Rollout, Servers, UserSimulator, rollout};

use group::{Group, fingerprint_images, fitting_prompts, prompt_pixels, sample_groups};
use loss::Session;
use running::{Running, SUBJECT};

/// Runs the loop against `prompts`, playing each conversation as `play`
/// says: scored by a reward, with a simulated user writing the user's turns
/// when `options.turns` is above one, or against an environment.
///
/// `runtime` must be the one `Runtime::load_trainable` returned alongside
/// `varmap`. It plays three roles at once and can, because they differ only in
/// which forward mode they ask for: it is the policy being sampled from, the
/// policy being scored with a gradient, and — with the adapters skipped — the
/// frozen reference the KL is measured against.
pub fn grpo(
    runtime: &Runtime,
    varmap: &VarMap,
    prompts: &PromptSet,
    play: Play<'_>,
    options: &GrpoOptions,
) -> Result<GrpoReport> {
    options.check(play.user_model(), play.environment())?;
    play.check_images(prompts)?;
    let max_new_tokens = options.generation.max_new_tokens;
    // The judge is a different model from the policy, but it reads the same
    // kind of residual stream, and it was fitted in whatever encoding and
    // precision trained it. A reward artifact from an f16 run scoring an f32
    // policy is reading a space it was not fitted in, and the reward it
    // returns looks perfectly ordinary, so the run says so.
    if let Play::Scored {
        reward: Reward::Model(_),
        requested,
        ..
    } = &play
    {
        crate::tune::warn_on_provenance(Path::new(requested), "reward model", runtime);
    }
    let Trainable {
        spec,
        vars: _,
        tensors,
        parameters,
        limit,
    } = options.preflight().open(runtime, varmap, &options.spec)?;

    let usable = fitting_prompts(runtime, prompts, max_new_tokens, limit)?;
    let pixels = prompt_pixels(runtime, prompts)?;
    let (rollout_server, reference) = rollout::open_servers(options, &play, prompts)?;

    let mut fingerprint = options.fingerprint(&play)?;
    fingerprint_images(&mut fingerprint, prompts)?;
    // Every draw gets its own seed, advanced from the operator's and counted in
    // `running.draw`: a fixed seed would draw one completion `--group` times
    // over, and a group with no variety has no baseline.
    let (mut optimizer, resumed, mut running) = run::start::<Running>(
        varmap,
        options.learning_rate,
        options.max_grad_norm,
        &options.durable,
        &fingerprint,
        SUBJECT,
    )?;
    let mut checkpoints = Vec::new();
    let total_steps = options.objective.total_steps(usable.len(), options.accumulation, options.iterations);

    for iteration in 0..options.iterations {
        if resumed.as_ref().is_some_and(|position| position.pass > iteration) {
            continue;
        }
        // Reseeded per iteration from the run's seed, so the order depends on
        // the iteration alone and a resumed run takes the very order the
        // stopped one was taking.
        let mut order = usable.clone();
        order.shuffle(&mut StdRng::seed_from_u64(
            options.generation.seed.wrapping_add(iteration as u64),
        ));
        let mut sample = |slots: &[usize], draw: &mut u64, steps: usize| -> Result<Vec<Group>> {
            let step: Vec<(usize, &str)> = slots.iter().map(|&index| (index, prompts.prompts[index].as_str())).collect();
            let shown: Vec<Vec<Tensor>> = slots.iter().map(|&index| pixels[index].clone()).collect();
            let sampler = rollout::sampler_at(rollout_server.as_ref(), varmap, steps)?;
            sample_groups(runtime, sampler, &reference, &play, &step, &shown, options, limit, draw)
        };
        let mut session = Session {
            runtime,
            options,
            optimizer: &mut optimizer,
            running: &mut running,
            fingerprint: &fingerprint,
            checkpoints: &mut checkpoints,
            total_steps,
        };
        let totals = loss::iteration(&mut session, iteration, &order, resumed.as_ref(), &mut sample)?;

        let done = running.history.len() + 1;
        let mut summary = totals.finish(iteration);
        // The report counts iterations from one, as an operator does.
        summary.iteration = done;
        workflow::progress(format!(
            "iterations done {done}/{} mean reward {:.4} spread {:.4} mean kl {:.5} policy loss {:.4}",
            options.iterations,
            summary.mean_reward,
            summary.reward_spread,
            summary.mean_kl,
            summary.policy_loss
        ));
        running.history.push(summary);
    }

    // The last iteration describes the adapter that was written; the whole
    // history is beside it for the trend.
    let (Some(first_loss), Some(final_loss), Some(last)) = (
        running.first_loss,
        running.final_loss,
        running.history.last().cloned(),
    ) else {
        return Err(Position::unreported(resumed.as_ref(), SUBJECT));
    };
    Ok(GrpoReport {
        reward: play.label(),
        prompts: prompts.prompts.len(),
        trained_prompts: usable.len(),
        skipped_long: prompts.prompts.len() - usable.len(),
        group: options.group,
        turns: options.turns,
        user_model: play.user_model().map(str::to_owned),
        environment: play.environment().map(str::to_owned),
        max_grad_norm: options.max_grad_norm,
        iterations: options.iterations,
        steps: optimizer.rates.len(),
        beta: options.beta,
        trainable_tensors: tensors,
        trainable_parameters: parameters,
        first_loss,
        final_loss,
        mean_reward: last.mean_reward,
        mean_kl: last.mean_kl,
        policy_loss: last.policy_loss,
        history: running.history,
        max_new_tokens,
        temperature: options.generation.temperature,
        top_p: options.generation.top_p,
        seed: options.generation.seed,
        rank: spec.rank,
        alpha: spec.alpha,
        targets: spec
            .targets
            .iter()
            .map(|target| target.name().to_owned())
            .collect(),
        layers: spec.layers.clone(),
        learning_rate: options.learning_rate,
        accumulation: options.accumulation,
        objective: options.objective.clone(),
        resumed_from: resumed.map(|position| position.step),
        checkpoints,
    })
}
