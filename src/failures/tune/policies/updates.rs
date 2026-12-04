//! How the per-token objective of policy optimization fails
//! (src/tune/objective/grpo/loss/): the updates one rollout batch takes and
//! the clip that bounds them, the train/inference correction, overlong
//! shaping and the checkpoints between batches, each refused before any
//! model is read, and dynamic sampling, refused once its declared cap on
//! extra draws is spent.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static UPDATE_COUNT_NONE: Cause = Cause {
    id: "update-count-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization requires {flag} of at least one",
    observed: "{flag} 0",
    remedy: "give {flag} a count of at least 1",
    test: "tests/tuning/updates/refusals.sh::a_count_of_zero_is_refused_before_the_model_loads",
};

pub static UPDATES_UNCLIPPED: Cause = Cause {
    id: "updates-unclipped",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "{steps} optimizer steps on one rollout batch move the policy away from the one that sampled it, and only a clipped ratio bounds how far a token's weight follows it",
    observed: "--updates-per-batch {updates}; --mini-batches {mini}; --ratio {ratio}; no {low} or {high}",
    remedy: "give {low} and {high}: DAPO clips the token ratio at 0.2 below and 0.28 above, GSPO the sequence ratio at 0.0003 and 0.0004",
    test: "tests/tuning/updates/refusals.sh::several_updates_without_a_clip_are_refused",
};

pub static CLIP_UNUSABLE: Cause = Cause {
    id: "clip-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "a clip bound is how far the ratio may move from one, so {flag} must be a finite number above zero, and a lower bound below one, because a ratio is never negative",
    observed: "{flag} {value}",
    remedy: "give {flag} a finite number above zero, below 1 for a -low bound",
    test: "tests/tuning/updates/refusals.sh::an_unusable_clip_is_refused_before_the_model_loads",
};

pub static CLIP_UNUSED: Cause = Cause {
    id: "clip-unused",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "{flag} clips the {kind} ratio, and --ratio {ratio} computes the other one, so the bound would clip nothing",
    observed: "{flag} {value}; --ratio {ratio}",
    remedy: "give --ratio {kind}, or leave {flag} out",
    test: "tests/tuning/updates/refusals.sh::a_clip_of_the_other_ratio_is_refused",
};

pub static MINI_BATCHES_EXCEED_GROUPS: Cause = Cause {
    id: "mini-batches-exceed-groups",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "each mini-batch steps on at least one of the step's {groups} groups, so {mini} mini-batches would leave some with nothing to step on",
    observed: "--mini-batches {mini}; {source} {groups}",
    remedy: "give --mini-batches at most {groups}",
    test: "tests/tuning/updates/refusals.sh::more_mini_batches_than_groups_are_refused",
};

pub static TIS_CAP_UNUSABLE: Cause = Cause {
    id: "tis-cap-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "each token's importance weight between the trainer and the sampler is truncated at --tis-cap, which must be a finite number above zero",
    observed: "--tis-cap {value}",
    remedy: "give --tis-cap a finite number above zero; Yao et al. truncate at 2",
    test: "tests/tuning/updates/refusals.sh::an_unusable_tis_cap_is_refused_before_the_model_loads",
};

pub static OVERLONG_BUFFER_UNFIT: Cause = Cause {
    id: "overlong-buffer-unfit",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "the overlong penalty grows over the last --overlong-buffer tokens before --max-new-tokens, so the buffer holds at least one token and no more than the budget",
    observed: "--overlong-buffer {buffer}; --max-new-tokens {budget}",
    remedy: "give --overlong-buffer from 1 to {budget}",
    test: "tests/tuning/updates/refusals.sh::an_overlong_buffer_past_the_budget_is_refused",
};

pub static CHECKPOINT_MID_BATCH: Cause = Cause {
    id: "checkpoint-mid-batch",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "a checkpoint is written between rollout batches, and each batch takes {steps} optimizer steps, so --checkpoint-every must count whole batches",
    observed: "--checkpoint-every {every}; --updates-per-batch {updates}; --mini-batches {mini}",
    remedy: "give --checkpoint-every a multiple of {steps}",
    test: "tests/tuning/updates/refusals.sh::a_checkpoint_inside_a_batch_is_refused",
};

pub static RESAMPLE_CAP_REACHED: Cause = Cause {
    id: "resample-cap-reached",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "drawing the groups of optimizer step {step}",
    cause: "dynamic sampling drew the {cap} extra prompts --max-extra-draws allows and holds {kept} of the {wanted} groups whose rewards differ that --groups-per-step asks for",
    observed: "prompts drawn {drawn}; groups whose rewards were all equal {dropped}",
    remedy: "raise --max-extra-draws, lower --groups-per-step, or give a reward that tells this policy's completions apart",
    test: "tests/tuning/updates/resample.sh::a_spent_resampling_cap_is_refused",
};

pub static GROUPS_UNIFORM: Cause = Cause {
    id: "groups-uniform",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "drawing the groups of iteration {iteration}",
    cause: "dynamic sampling drew every prompt of the iteration and every group's rewards were all equal, so the iteration has no group to step on",
    observed: "groups whose rewards were all equal {dropped}; --max-extra-draws {cap}",
    remedy: "give a reward that tells this policy's completions apart, or raise --temperature or --max-new-tokens so its completions differ",
    test: "tests/tuning/updates/resample.sh::an_iteration_of_uniform_groups_is_refused",
};

pub static TRUNCATED_ALL: Cause = Cause {
    id: "truncated-all",
    code: Code::Refused,
    usage: false,
    exit: None,
    failed: "stepping on the groups of iteration {iteration}",
    cause: "every completion of the iteration ran to --max-new-tokens and --mask-truncated leaves every such completion out of the loss, so the iteration has no token to step on",
    observed: "--mask-truncated; --max-new-tokens {budget}",
    remedy: "raise --max-new-tokens so completions can end on their own, or leave --mask-truncated out",
    test: "tests/tuning/updates/runs.sh::an_iteration_of_truncated_completions_is_refused",
};

/// The per-token objective of policy optimization and dynamic sampling.
pub static UPDATE: Operation = Operation {
    id: "ster.tune.update",
    entries: &[],
    uses: &[],
    summary: "check how policy optimization updates on one rollout batch: the updates and mini-batches it takes, the clip of the token or sequence ratio, the truncated importance cap, the overlong buffer and the checkpoints between batches, and draw groups whose rewards differ within the declared cap",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &UPDATE_COUNT_NONE,
        &UPDATES_UNCLIPPED,
        &CLIP_UNUSABLE,
        &CLIP_UNUSED,
        &MINI_BATCHES_EXCEED_GROUPS,
        &TIS_CAP_UNUSABLE,
        &OVERLONG_BUFFER_UNFIT,
        &CHECKPOINT_MID_BATCH,
        &RESAMPLE_CAP_REACHED,
        &GROUPS_UNIFORM,
        &TRUNCATED_ALL,
    ],
};
