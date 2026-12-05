//! How the settings only one objective takes fail: the preference loss and
//! its beta, the steering vector BiPO learns, and the groups and
//! conversations policy optimization samples. Each is refused before any
//! model or data is read, except the layer BiPO trains, which only the model
//! can answer.

use wisent_errors::{Cause, Code, Operation};

use super::DOCS;

pub static LOSS_UNKNOWN: Cause = Cause {
    id: "loss-unknown",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "reading the preference loss",
    cause: "unknown preference loss {value}; expected dpo, ipo, kto, orpo or simpo",
    observed: "--loss {value}",
    remedy: "give --loss dpo for the sigmoid loss of DPO, ipo for IPO's squared loss, kto for KTO's prospect loss, orpo for ORPO's odds ratio beside the chosen side's likelihood, or simpo for SimPO's reference-free margin",
    test: "tests/tuning/runs/objectives.sh::an_unknown_preference_loss_is_refused",
};

pub static BETA_UNUSABLE: Cause = Cause {
    id: "beta-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject}",
    cause: "{subject} requires a finite beta above zero; at zero every pair's loss is the constant log 2 and no gradient reaches the model",
    observed: "--beta {value}",
    remedy: "give --beta a finite number above zero; 0.1 is the value the DPO paper reports across its settings",
    test: "tests/tuning/runs/objectives.sh::a_beta_of_zero_is_refused_before_the_model_loads",
};

pub static STRENGTH_UNUSABLE: Cause = Cause {
    id: "strength-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting bi-directional preference optimization",
    cause: "bi-directional preference optimization requires a finite strength above zero, the scale +v and -v are added at",
    observed: "--strength {value}",
    remedy: "give --strength a finite number above zero, such as 1",
    test: "tests/tuning/runs/objectives.sh::a_strength_of_zero_is_refused_before_the_model_loads",
};

pub static LAYER_OUTSIDE: Cause = Cause {
    id: "layer-outside",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "placing the steering vector bi-directional preference optimization learns",
    cause: "layer {layer} is outside the model's {layers} layers",
    observed: "--layer {layer}; the model has layers 0 to {last}",
    remedy: "give --layer a layer from 0 to {last}",
    test: "tests/tuning/runs/objectives.sh::a_layer_past_the_model_is_refused",
};

pub static GROUP_TOO_SMALL: Cause = Cause {
    id: "group-too-small",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization requires a group of at least two completions, because the group is the baseline",
    observed: "--group {group}",
    remedy: "give --group at least 2",
    test: "tests/tuning/runs/objectives.sh::a_group_of_one_is_refused_before_the_model_loads",
};

pub static TURNS_NONE: Cause = Cause {
    id: "turns-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization requires at least one assistant turn",
    observed: "--turns {turns}; --group {group}",
    remedy: "give --turns at least 1",
    test: "tests/tuning/runs/objectives.sh::no_assistant_turn_is_refused_before_the_model_loads",
};

pub static ROLLOUT_BATCH_NONE: Cause = Cause {
    id: "rollout-batch-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization samples at least one completion per forward pass",
    observed: "--rollout-batch {rows}; --group {group}",
    remedy: "give --rollout-batch at least 1; 1 samples one completion at a time, --group samples a whole group per pass",
    test: "tests/tuning/runs/objectives.sh::no_rollout_row_is_refused_before_the_model_loads",
};

pub static USER_UNNEEDED: Cause = Cause {
    id: "user-unneeded",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "a simulated user writes turns between assistant turns, so it needs turns above one; this run asked for one",
    observed: "--turns 1 --user-model {user_model}",
    remedy: "give --turns 2 or more for a conversation, or leave out --user-model",
    test: "tests/tuning/runs/objectives.sh::a_simulated_user_for_one_turn_is_refused",
};

pub static USER_MISSING: Cause = Cause {
    id: "user-missing",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "a conversation of {turns} assistant turns needs a simulated user model or an environment to write the turns in between",
    observed: "--turns {turns}, no --user-model, no --environment",
    remedy: "name the model that writes the user's turns with --user-model, or the environment that answers each turn with --environment, or give --turns 1",
    test: "tests/tuning/runs/objectives.sh::a_conversation_without_a_simulated_user_is_refused",
};

pub static POLICY_BETA_NEGATIVE: Cause = Cause {
    id: "policy-beta-negative",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization requires a finite beta of zero or more",
    observed: "--beta {value}",
    remedy: "give --beta 0 to switch the KL term off, or a finite number above zero",
    test: "tests/tuning/runs/objectives.sh::a_negative_policy_beta_is_refused_before_the_model_loads",
};

pub static TEMPERATURE_UNUSABLE: Cause = Cause {
    id: "temperature-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization requires a temperature above zero; argmax sampling would draw one identical completion per group",
    observed: "--temperature {value}",
    remedy: "give --temperature a number above zero, such as 1",
    test: "tests/tuning/runs/objectives.sh::a_temperature_of_zero_is_refused_before_the_model_loads",
};

pub static NEW_TOKENS_NONE: Cause = Cause {
    id: "new-tokens-none",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "max_new_tokens must be greater than zero, or no completion has a token to reward",
    observed: "--max-new-tokens {tokens}; --max-sequence {max_sequence}",
    remedy: "give --max-new-tokens at least 1",
    test: "tests/tuning/runs/objectives.sh::no_new_token_is_refused_before_the_model_loads",
};

pub static NUCLEUS_UNSCORED: Cause = Cause {
    id: "nucleus-unscored",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "group-relative policy optimization scores every sampled token under the whole temperature-scaled distribution it was drawn from; a nucleus below 1 draws from a truncated distribution those log-probabilities do not describe, so the update would not be the policy gradient and the KL estimate would be biased",
    observed: "--top-p {value}",
    remedy: "give --top-p 1, so every completion is drawn from the whole distribution at --temperature",
    test: "tests/tuning/runs/objectives.sh::a_nucleus_below_one_is_refused_before_the_model_loads",
};

pub static ENVIRONMENT_WITH_USER: Cause = Cause {
    id: "environment-with-user",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting group-relative policy optimization",
    cause: "an environment writes the user's turns itself, so a simulated user beside it would write them a second time",
    observed: "--environment {environment} --user-model {user_model}",
    remedy: "give either --environment or --user-model, not both",
    test: "tests/tuning/runs/objectives.sh::an_environment_beside_a_simulated_user_is_refused",
};

pub static IPO_PROMPT_ABSENT: Cause = Cause {
    id: "ipo-prompt-absent",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "starting {subject} with the {loss} loss",
    cause: "{loss} divides each side's log-probability by the number of completion tokens, and pair {index} states no prompt, so which of its tokens are the completion is unknown: a question written into both sides would be counted as completion and shrink the margin by its length",
    observed: "{missing} of {pairs} pairs have no prompt field, the first pair {index}",
    remedy: "give every pair a \"prompt\" field holding the text both sides answer and write only the answers as positive and negative, or train these pairs with --loss dpo",
    test: "tests/tuning/runs/objectives.sh::ipo_on_pairs_without_a_prompt_is_refused",
};

pub static LOSS_SETTING_MISSING: Cause = Cause {
    id: "loss-setting-missing",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject} with the {loss} loss",
    cause: concat!("the {loss} loss needs --{flag}, {meaning}, and ", crate::own_name!(), " assumes none"),
    observed: "--loss {loss} without --{flag}",
    remedy: "give --{flag}, {example}",
    test: "tests/tuning/verbs/preference.sh::a_loss_without_its_setting_is_refused",
};

pub static LOSS_SETTING_UNUSABLE: Cause = Cause {
    id: "loss-setting-unusable",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject} with the {loss} loss",
    cause: "--{flag} {value} is not {bound}, and the {loss} loss takes no other",
    observed: "--{flag} {value}",
    remedy: "give --{flag} {example}",
    test: "tests/tuning/verbs/preference.sh::a_loss_setting_out_of_range_is_refused",
};

pub static LOSS_SETTING_UNUSED: Cause = Cause {
    id: "loss-setting-unused",
    code: Code::Config,
    usage: true,
    exit: None,
    failed: "starting {subject} with the {loss} loss",
    cause: "--{flag} is read only by the {reader} loss, and the {loss} loss would ignore it",
    observed: "--loss {loss} --{flag} {value}",
    remedy: "leave --{flag} out, or train with --loss {reader}",
    test: "tests/tuning/verbs/preference.sh::a_setting_another_loss_reads_is_refused",
};

pub static REWARD_PROMPTS_MIXED: Cause = Cause {
    id: "reward-prompts-mixed",
    code: Code::Config,
    usage: false,
    exit: None,
    failed: "starting reward modeling",
    cause: "the reward model scores a completion inside policy optimization in exactly the rendering it was trained on, prompt and answer or answer alone, and this pair set mixes both, so no one rendering describes it",
    observed: "{prompted} of {pairs} pairs carry a prompt field; pair {index} does not",
    remedy: "give every pair a \"prompt\" field, or remove it from every pair",
    test: "tests/tuning/runs/objectives.sh::a_reward_set_mixing_prompted_and_bare_pairs_is_refused",
};

/// The settings one objective takes beside the shared ones.
pub static OBJECTIVES: Operation = Operation {
    id: "ster.tune.objective",
    entries: &[],
    uses: &[],
    summary: "check the settings only one objective takes: the preference loss (dpo, ipo, kto, orpo, simpo), its beta and the settings each loss reads, the prompts length-normalized losses and reward modeling need, the strength and layer of BiPO's vector, and the group, turns, rollout batch, simulated user or environment, beta, temperature, nucleus and token budget of policy optimization",
    docs: DOCS,
    warnings: &[],
    causes: &[
        &LOSS_UNKNOWN,
        &BETA_UNUSABLE,
        &STRENGTH_UNUSABLE,
        &LAYER_OUTSIDE,
        &GROUP_TOO_SMALL,
        &TURNS_NONE,
        &ROLLOUT_BATCH_NONE,
        &USER_UNNEEDED,
        &USER_MISSING,
        &POLICY_BETA_NEGATIVE,
        &TEMPERATURE_UNUSABLE,
        &NEW_TOKENS_NONE,
        &NUCLEUS_UNSCORED,
        &ENVIRONMENT_WITH_USER,
        &IPO_PROMPT_ABSENT,
        &LOSS_SETTING_MISSING,
        &LOSS_SETTING_UNUSABLE,
        &LOSS_SETTING_UNUSED,
        &REWARD_PROMPTS_MIXED,
    ],
};
